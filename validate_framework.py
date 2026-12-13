import itertools
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch
import torch.nn.functional as F

from detectron2.config import get_cfg
from detectron2.data import DatasetCatalog
from detectron2.modeling import build_model
from detectron2.modeling.backbone.MOEIR import MOEIR, MultiSpaceL1Loss
from detectron2.modeling.backbone.fpn import JSDivergenceLoss, SEFM
from detectron2.structures import Boxes, Instances
from diffusiondet import add_diffusiondet_config
from diffusiondet.dataset_mapper import DiffusionDetDatasetMapper
from diffusiondet.data import register_manifest, read_degradation_label
from train_net import Trainer, BalancedDegradationSampler, attach_paired_references


def main():
    torch.set_num_threads(4)
    torch.manual_seed(17)
    cfg = get_cfg()
    add_diffusiondet_config(cfg)
    cfg.merge_from_file(str(Path(__file__).parent / "configs/AdverseMoE.yaml"))
    cfg.MODEL.DEVICE = "cpu"
    cfg.DATALOADER.NUM_WORKERS = 0
    assert cfg.SOLVER.WEIGHT_DECAY == 0.001
    assert cfg.SOLVER.IMS_PER_BATCH == 12 and cfg.INPUT.FIXED_SIZE == 512
    assert cfg.MODEL.DiffusionDet.NUM_PROPOSALS == 500

    x, y = torch.randn(2, 8, 3, 3), torch.randn(2, 8, 3, 3)
    p, q = x.mean((2, 3)).softmax(1), y.mean((2, 3)).softmax(1)
    m = (p + q) / 2
    expected = ((p * (p.log() - m.log())).sum() + (q * (q.log() - m.log())).sum()) / 4
    js = JSDivergenceLoss()
    torch.testing.assert_close(js(x, y), expected)
    torch.testing.assert_close(js(x, x), torch.tensor(0.), atol=1e-7, rtol=0)
    torch.testing.assert_close(js(x, y), js(y, x))
    extreme = (torch.randn(2,8,3,3)*1000).requires_grad_()
    js(extreme, -extreme).backward()
    assert torch.isfinite(extreme.grad).all()
    rgb_x, rgb_y = torch.rand(2, 3, 8, 8), torch.rand(2, 3, 8, 8)
    torch.testing.assert_close(MultiSpaceL1Loss(0., 0.)(rgb_x, rgb_y), F.l1_loss(rgb_x, rgb_y))
    fusion = SEFM(8)
    fused, token = fusion(x, y)
    torch.testing.assert_close(token, fusion.fc2(fusion.fc1((x+y).mean((2,3)))))
    weight = token.sigmoid()[:, :, None, None]
    torch.testing.assert_close(fused, weight*x + (1-weight)*y)
    for n in range(1, 5):
        restored, _, routing = MOEIR(top_k=n)(rgb_x)
        assert ((routing > 0).sum(1) == n).all()
        torch.testing.assert_close(routing.sum(1), torch.ones(2))
        assert restored.min() >= 0 and restored.max() <= 1


    paired = attach_paired_references(
        [{"image_id": 1}, {"image_id": 2}],
        [{"image_id": 2, "file_name": "two"}, {"image_id": 1, "file_name": "one"}],
    )
    assert [r["clean_file_name"] for r in paired] == ["one", "two"]
    with tempfile.TemporaryDirectory() as folder:
        filename = str(Path(folder) / "scene.png")
        Image.fromarray(np.random.default_rng(17).integers(0, 256, (40, 80, 3), dtype=np.uint8)).save(filename)
        record = dict(file_name=filename, clean_file_name=filename, height=40, width=80,
                      image_id=1, annotations=[], degradation_probs=[.7,.1,.1,.1], text_feature=torch.rand(512))
        mapper = DiffusionDetDatasetMapper(cfg, True)
        for _ in range(8):
            mapped = mapper(record)
            assert torch.equal(mapped["image"], mapped["clean_image"])
        name = "paper_alignment_rectangular_check"
        DatasetCatalog.register(name, lambda: [record])
        try:
            mapped = next(iter(Trainer.build_test_loader(cfg, name)))[0]
            assert mapped["image"].shape == (3, 512, 512)
            assert not any(k in mapped for k in ("clean_image", "clean_file_name", "text_feature", "degradation_probs"))
        finally:
            DatasetCatalog.remove(name)


        folder = Path(folder)
        annotation = dict(images=[dict(id=1, file_name="scene.png", height=40, width=80)],
                          annotations=[], categories=[dict(id=1, name="car")])
        (folder/"annotations.json").write_text(json.dumps(annotation), encoding="utf-8")
        (folder/"labels.json").write_text(json.dumps({"1": {"degradation_probs": [.7,.1,.1,.1], "text_key": "scene.txt"}}), encoding="utf-8")
        torch.save({"scene.txt": torch.rand(1,512)}, folder/"features.pt")
        (folder/"degradation").mkdir()
        (folder/"degradation/scene.txt").write_text(json.dumps(dict(foggy="0.70", dusty="0.10", lowlight="0.10", clear="0.10")), encoding="utf-8")
        torch.testing.assert_close(torch.tensor(read_degradation_label(folder/"degradation/scene.txt")), torch.tensor([.7,.1,.1,.1]))
        (folder/"invalid.txt").write_text(json.dumps(dict(foggy="nan", dusty="0", lowlight="0", clear="1")), encoding="utf-8")
        try:
            read_degradation_label(folder/"invalid.txt")
        except ValueError:
            pass
        else:
            raise AssertionError("Invalid string probability was accepted")
        manifest = dict(
            manifest_train=dict(annotations="annotations.json", images=".", clean_images=".", is_train=True,
                                supervision="labels.json", degradation_labels="degradation", text_features="features.pt", degradation_type="foggy"),
            manifest_eval=dict(annotations="annotations.json", images=".", is_train=False,
                               supervision="does_not_exist.json", text_features="does_not_exist.pt"))
        (folder/"manifest.json").write_text(json.dumps(manifest), encoding="utf-8")
        names = register_manifest(folder/"manifest.json")
        try:
            train_record = DatasetCatalog.get("manifest_train")[0]
            assert train_record["text_feature"].shape == (512,)
            mapped = mapper(train_record)
            assert torch.equal(mapped["image"], mapped["clean_image"])
            assert "text_feature" not in DatasetCatalog.get("manifest_eval")[0]
        finally:
            for name in names:
                DatasetCatalog.remove(name)

    records = [{"degradation_type": name} for name in ("clear", "foggy", "dusty", "low-light") for _ in range(5)]
    balanced = cfg.DATALOADER.BALANCED_DEGRADATION
    indices = list(itertools.islice(iter(BalancedDegradationSampler(
        records, balanced.GROUP_NAMES, balanced.GROUP_COUNTS, balanced, seed=17)), 24))
    for start in (0, 12):
        groups = [records[i]["degradation_type"] for i in indices[start:start+12]]
        assert all(groups.count(name) == 3 for name in balanced.GROUP_NAMES)


    cfg.MODEL.DiffusionDet.NUM_PROPOSALS = 10
    model = build_model(cfg).train()
    batch = []
    for _ in range(2):
        instances = Instances((64, 64))
        instances.gt_boxes = Boxes(torch.tensor([[10., 10., 40., 40.]]))
        instances.gt_classes = torch.tensor([1])
        batch.append(dict(image=torch.randint(0,256,(3,64,64),dtype=torch.uint8),
                          clean_image=torch.randint(0,256,(3,64,64),dtype=torch.uint8),
                          instances=instances, degradation_probs=torch.tensor([.7,.1,.1,.1]),
                          text_feature=torch.randn(512)))
    losses = model(batch)
    assert {"loss_ce", "loss_bbox", "loss_giou", "loss_dsal", "loss_restoration", "loss_degradation", "loss_tgccl"} <= losses.keys()
    assert all(torch.isfinite(value).all() for value in losses.values())
    sum(losses.values()).backward()
    assert all(p.grad is None or torch.isfinite(p.grad).all() for p in model.parameters())
    modules = {"router": model.backbone.restoration.gate, "trunk": model.backbone.restoration.trunk,
               "experts": model.backbone.restoration.experts, "fusion": model.backbone.fusion_modules,
               "text_projection": model.text_losses, "detection_head": model.head}
    gradients = {name: any(p.grad is not None and torch.isfinite(p.grad).all() and p.grad.abs().sum() > 0
                           for p in module.parameters()) for name, module in modules.items()}
    assert all(gradients.values()), gradients
    with torch.no_grad():
        _, aux = model.backbone(torch.rand(2,3,64,64)*255.)
    for key in ("clean_image", "degradation_probs", "text_feature"):
        incomplete = [dict(item) for item in batch]
        incomplete[0].pop(key)
        try:
            model.add_auxiliary_losses({}, incomplete, aux)
        except ValueError:
            pass
        else:
            raise AssertionError(f"Missing {key} must not silently skip supervision")
    unpaired = [dict(batch[0]), dict(batch[1])]
    unpaired[1].pop("clean_image")
    unpaired[1]["restoration_supervision"] = False
    mixed_losses = {}
    model.add_auxiliary_losses(mixed_losses, unpaired, aux)
    assert "loss_restoration" in mixed_losses
    model.eval()
    def training_only(*args, **kwargs):
        raise AssertionError("Inference executed a training-only loss")
    model.backbone.alignment.forward = training_only
    for module in model.text_losses.values():
        module.forward = training_only
    with torch.no_grad():
        detections = model([{"image": batch[0]["image"], "height": 64, "width": 64}])
    assert len(detections) == 1 and "instances" in detections[0]
    report = dict(status="passed", formulas="JS/RGB/fusion/top-n passed", paired_transforms=8,
                  fixed_test_size="rectangular input -> 512x512", balanced_batches=2,
                  synthetic_batch=2, synthetic_size=64, synthetic_proposals=10,
                  loss_values={k: float(v.detach()) for k,v in losses.items()}, nonzero_gradients=gradients,
                  missing_supervision="rejected", mixed_paired_unpaired="passed", image_only_inference="passed")
    report["manifest_text_and_eval_isolation"] = "passed"
    report["per_image_degradation_json_txt"] = "passed"
    output = Path(__file__).parent / "validation/paper_alignment.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
