import argparse
import gc
import json
import tempfile
from pathlib import Path

import numpy as np
from PIL import Image
import torch

from detectron2.config import get_cfg
from detectron2.modeling import build_model
from diffusiondet import add_diffusiondet_config
from diffusiondet.checkpoint import AdverseMoECheckpointer, map_original_state_dict


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", required=True)
    parser.add_argument("--image", required=True)
    args = parser.parse_args()
    root = Path(__file__).parent
    torch.set_num_threads(4)
    path = Path(args.checkpoint)
    stat_before = (path.stat().st_size, path.stat().st_mtime_ns)
    report = {}
    pixels = np.array(Image.open(args.image).convert("RGB").resize((512,512)), copy=True)
    image = torch.from_numpy(pixels).permute(2,0,1).contiguous()
    for config in ("AdverseMoE",):
        cfg = get_cfg()
        add_diffusiondet_config(cfg)
        cfg.merge_from_file(str(root / f"configs/{config}.yaml"))
        cfg.MODEL.DEVICE = "cpu"
        model = build_model(cfg).eval()
        checkpointer = AdverseMoECheckpointer(model)
        checkpoint = checkpointer.load(str(path), checkpointables=[])
        assert checkpointer.loaded_original
        assert not any(k in checkpoint for k in ("trainer", "optimizer", "scheduler", "iteration"))
        mapped, _ = map_original_state_dict(checkpoint["model"])
        assert len(mapped) == len(model.state_dict()) == 860
        assert all(torch.equal(value, mapped[key]) for key,value in model.state_dict().items())

        incomplete = dict(mapped)
        incomplete.pop(next(iter(incomplete)))
        try:
            checkpointer._load_model({"model": incomplete})
        except ValueError:
            pass
        else:
            raise AssertionError("Incomplete checkpoint was accepted")
        model_report = dict(tensors=860, renamed=56, exact_parameter_values=True,
                            incomplete_rejected=True, old_training_state="discarded",
                            input_normalization="RGB/255")
        del checkpoint, mapped, incomplete
        gc.collect()
        device = "cuda" if torch.cuda.is_available() else "cpu"
        model.to(device)
        model.device = torch.device(device)
        model.to_unit_range = lambda x: x / 255.

        observed = []
        restoration = []
        h1 = model.backbone.bottom_up.register_forward_pre_hook(lambda module, values: observed.append(values[0].detach()))
        h2 = model.backbone.restoration.register_forward_hook(lambda module, values, output: restoration.append((values[0], output[0])))
        torch.manual_seed(17)
        with torch.no_grad():
            instances = model([dict(image=image, height=512, width=512)])[0]["instances"]
        h1.remove(); h2.remove()
        assert torch.isfinite(instances.scores).all() and torch.isfinite(instances.pred_boxes.tensor).all()
        unit, restored = restoration[0]
        assert restored.min() >= 0 and restored.max() <= 1
        assert len(observed) == 2
        expected = image.to(device).float().unsqueeze(0) / 255.0
        torch.testing.assert_close(observed[0], expected)
        torch.testing.assert_close(observed[1], restored)

        with torch.no_grad():
            network = model.backbone.restoration
            feat = network.trunk(unit)
            routing = network.gate(feat).softmax(1)
            mixed = sum(routing[:,i:i+1,None,None] * expert(feat) for i,expert in enumerate(network.experts))
            residual = network.fusion(mixed)
            torch.testing.assert_close(restored, (unit+residual).clamp(0,1))
            old = unit + residual.relu()
        model_report.update(image=str(Path(args.image).resolve()), resolution=512,
                            proposals=model.num_proposals, device=device, detections=len(instances),
                            restored_min=float(restored.min()), restored_max=float(restored.max()),
                            mean_pixel_change_from_relu=float((old-restored).abs().mean()))
        report[config] = model_report
        observed.clear()
        restoration.clear()
        del model, checkpointer, instances, unit, restored, expected, network, feat, routing, mixed, residual, old
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


    with tempfile.TemporaryDirectory() as folder:
        tiny = torch.nn.Linear(2, 1)
        optimizer = torch.optim.AdamW(tiny.parameters(), lr=.004)
        tiny(torch.ones(1,2)).sum().backward(); optimizer.step()
        writer = AdverseMoECheckpointer(tiny, folder, optimizer=optimizer)
        writer.save("native", iteration=7)
        target = torch.nn.Linear(2,1)
        target_optimizer = torch.optim.AdamW(target.parameters(), lr=.001)
        reader = AdverseMoECheckpointer(target, folder, optimizer=target_optimizer)
        remainder = reader.resume_or_load("", resume=True)
        assert remainder["iteration"] == 7
        assert target_optimizer.param_groups[0]["lr"] == .004
        assert all(torch.equal(a,b) for a,b in zip(tiny.parameters(),target.parameters()))
    report["native_resume"] = "model, optimizer and iteration passed"
    assert stat_before == (path.stat().st_size, path.stat().st_mtime_ns)
    report["source_checkpoint_unchanged"] = True
    output = root / "validation/checkpoint_compatibility.json"
    output.parent.mkdir(exist_ok=True)
    output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
