import math
import random
from collections import namedtuple

import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers import batched_nms
from detectron2.modeling import META_ARCH_REGISTRY, build_backbone, detector_postprocess
from detectron2.structures import Boxes, ImageList, Instances

from .head import DynamicHead
from .loss import HungarianMatcherDynamicK, SetCriterionDynamicK
from .util.box_ops import box_cxcywh_to_xyxy, box_xyxy_to_cxcywh
from .util.misc import nested_tensor_from_tensor_list
from detectron2.modeling.backbone.MOEIR import MultiSpaceL1Loss

__all__ = ["DiffusionDet"]

ModelPrediction = namedtuple("ModelPrediction", ["pred_noise", "pred_x_start"])


def exists(x):
    return x is not None


def default(val, d):
    if exists(val):
        return val
    return d() if callable(d) else d


def extract(a, t, x_shape):
    batch_size = t.shape[0]
    out = a.gather(-1, t)
    return out.reshape(batch_size, *((1,) * (len(x_shape) - 1)))


def cosine_beta_schedule(timesteps, s=0.008):
    steps = timesteps + 1
    x = torch.linspace(0, timesteps, steps, dtype=torch.float64)
    alphas_cumprod = torch.cos(((x / timesteps) + s) / (1 + s) * math.pi * 0.5) ** 2
    alphas_cumprod = alphas_cumprod / alphas_cumprod[0]
    betas = 1 - (alphas_cumprod[1:] / alphas_cumprod[:-1])
    return torch.clip(betas, 0, 0.999)


class TextConsistencyLoss(nn.Module):

    def __init__(self, img_ch, txt_ch=512, margin=0.0):
        super().__init__()
        self.txt_proj = nn.Linear(txt_ch, img_ch)
        self.criterion = nn.CosineEmbeddingLoss(margin=margin)

    def forward(self, img_vec, txt_vec):
        if txt_vec.dim() == 1:
            txt_vec = txt_vec.unsqueeze(0)
        if txt_vec.size(0) == 1 and img_vec.size(0) > 1:
            txt_vec = txt_vec.expand(img_vec.size(0), -1)
        txt_vec = txt_vec.to(dtype=img_vec.dtype, device=img_vec.device)
        txt_vec = self.txt_proj(txt_vec)
        target = torch.ones(img_vec.size(0), device=img_vec.device)
        return self.criterion(img_vec, txt_vec, target)


def soft_cross_entropy(logits, soft_targets):
    return -(soft_targets * F.log_softmax(logits, dim=-1)).sum(dim=-1).mean()


@META_ARCH_REGISTRY.register()
class DiffusionDet(nn.Module):

    def __init__(self, cfg):
        super().__init__()
        self.device = torch.device(cfg.MODEL.DEVICE)
        self.in_features = cfg.MODEL.ROI_HEADS.IN_FEATURES
        self.num_classes = cfg.MODEL.DiffusionDet.NUM_CLASSES
        self.num_proposals = cfg.MODEL.DiffusionDet.NUM_PROPOSALS
        self.hidden_dim = cfg.MODEL.DiffusionDet.HIDDEN_DIM
        self.num_heads = cfg.MODEL.DiffusionDet.NUM_HEADS

        self.backbone = build_backbone(cfg)
        self.size_divisibility = self.backbone.size_divisibility

        timesteps = 1000
        sampling_timesteps = cfg.MODEL.DiffusionDet.SAMPLE_STEP
        self.objective = "pred_x0"
        betas = cosine_beta_schedule(timesteps)
        alphas = 1.0 - betas
        alphas_cumprod = torch.cumprod(alphas, dim=0)
        alphas_cumprod_prev = F.pad(alphas_cumprod[:-1], (1, 0), value=1.0)
        timesteps, = betas.shape
        self.num_timesteps = int(timesteps)
        self.sampling_timesteps = default(sampling_timesteps, timesteps)
        assert self.sampling_timesteps <= timesteps
        self.is_ddim_sampling = self.sampling_timesteps < timesteps
        self.ddim_sampling_eta = 1.0
        self.self_condition = False
        self.scale = cfg.MODEL.DiffusionDet.SNR_SCALE
        self.box_renewal = True
        self.use_ensemble = True

        self.register_buffer("betas", betas)
        self.register_buffer("alphas_cumprod", alphas_cumprod)
        self.register_buffer("alphas_cumprod_prev", alphas_cumprod_prev)
        self.register_buffer("sqrt_alphas_cumprod", torch.sqrt(alphas_cumprod))
        self.register_buffer("sqrt_one_minus_alphas_cumprod", torch.sqrt(1.0 - alphas_cumprod))
        self.register_buffer("log_one_minus_alphas_cumprod", torch.log(1.0 - alphas_cumprod))
        self.register_buffer("sqrt_recip_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod))
        self.register_buffer("sqrt_recipm1_alphas_cumprod", torch.sqrt(1.0 / alphas_cumprod - 1))

        posterior_variance = betas * (1.0 - alphas_cumprod_prev) / (1.0 - alphas_cumprod)
        self.register_buffer("posterior_variance", posterior_variance)
        self.register_buffer("posterior_log_variance_clipped", torch.log(posterior_variance.clamp(min=1e-20)))
        self.register_buffer("posterior_mean_coef1", betas * torch.sqrt(alphas_cumprod_prev) / (1.0 - alphas_cumprod))
        self.register_buffer(
            "posterior_mean_coef2",
            (1.0 - alphas_cumprod_prev) * torch.sqrt(alphas) / (1.0 - alphas_cumprod),
        )

        self.head = DynamicHead(cfg=cfg, roi_input_shape=self.backbone.output_shape())

        class_weight = cfg.MODEL.DiffusionDet.CLASS_WEIGHT
        giou_weight = cfg.MODEL.DiffusionDet.GIOU_WEIGHT
        l1_weight = cfg.MODEL.DiffusionDet.L1_WEIGHT
        no_object_weight = cfg.MODEL.DiffusionDet.NO_OBJECT_WEIGHT
        self.deep_supervision = cfg.MODEL.DiffusionDet.DEEP_SUPERVISION
        self.use_focal = cfg.MODEL.DiffusionDet.USE_FOCAL
        self.use_fed_loss = cfg.MODEL.DiffusionDet.USE_FED_LOSS
        self.use_nms = cfg.MODEL.DiffusionDet.USE_NMS

        matcher = HungarianMatcherDynamicK(
            cfg=cfg,
            cost_class=class_weight,
            cost_bbox=l1_weight,
            cost_giou=giou_weight,
            use_focal=self.use_focal,
        )
        weight_dict = {"loss_ce": class_weight, "loss_bbox": l1_weight, "loss_giou": giou_weight}
        if self.deep_supervision:
            aux_weight_dict = {}
            for i in range(self.num_heads - 1):
                aux_weight_dict.update({k + f"_{i}": v for k, v in weight_dict.items()})
            weight_dict.update(aux_weight_dict)

        self.criterion = SetCriterionDynamicK(
            cfg=cfg,
            num_classes=self.num_classes,
            matcher=matcher,
            weight_dict=weight_dict,
            eos_coef=no_object_weight,
            losses=["labels", "boxes"],
            use_focal=self.use_focal,
        )

        adversemoe_cfg = cfg.MODEL.ADVERSEMOE
        self.restoration_loss = MultiSpaceL1Loss(
            w_hsv=adversemoe_cfg.RESTORATION_HSV_WEIGHT,
            w_lab=adversemoe_cfg.RESTORATION_LAB_WEIGHT,
        )
        self.degradation_loss = nn.CrossEntropyLoss()
        self.text_losses = nn.ModuleDict(
            {
                "stem": TextConsistencyLoss(64),
                "res2": TextConsistencyLoss(256),
                "res3": TextConsistencyLoss(512),
                "res4": TextConsistencyLoss(1024),
            }
        )
        self.lambda_restoration = adversemoe_cfg.RESTORATION_LOSS_WEIGHT
        self.lambda_degradation = adversemoe_cfg.DEGRADATION_LOSS_WEIGHT
        self.lambda_alignment = adversemoe_cfg.ALIGNMENT_LOSS_WEIGHT
        self.lambda_text = adversemoe_cfg.TEXT_LOSS_WEIGHT

        self.to_unit_range = lambda x: x / 255.0
        self.to(self.device)

    def predict_noise_from_start(self, x_t, t, x0):
        return (extract(self.sqrt_recip_alphas_cumprod, t, x_t.shape) * x_t - x0) / extract(
            self.sqrt_recipm1_alphas_cumprod, t, x_t.shape
        )

    def model_predictions(self, backbone_feats, images_whwh, x, t, x_self_cond=None, clip_x_start=False):
        x_boxes = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        x_boxes = ((x_boxes / self.scale) + 1) / 2
        x_boxes = box_cxcywh_to_xyxy(x_boxes)
        x_boxes = x_boxes * images_whwh[:, None, :]
        outputs_class, outputs_coord = self.head(backbone_feats, x_boxes, t, None)
        x_start = outputs_coord[-1]
        x_start = x_start / images_whwh[:, None, :]
        x_start = box_xyxy_to_cxcywh(x_start)
        x_start = (x_start * 2 - 1.0) * self.scale
        x_start = torch.clamp(x_start, min=-1 * self.scale, max=self.scale)
        pred_noise = self.predict_noise_from_start(x, t, x_start)
        return ModelPrediction(pred_noise, x_start), outputs_class, outputs_coord

    @torch.no_grad()
    def ddim_sample(self, batched_inputs, backbone_feats, images_whwh, images, clip_denoised=True, do_postprocess=True):
        batch = images_whwh.shape[0]
        shape = (batch, self.num_proposals, 4)
        times = torch.linspace(-1, self.num_timesteps - 1, steps=self.sampling_timesteps + 1)
        times = list(reversed(times.int().tolist()))
        time_pairs = list(zip(times[:-1], times[1:]))
        img = torch.randn(shape, device=self.device)

        ensemble_score, ensemble_label, ensemble_coord = [], [], []
        x_start = None
        for time, time_next in time_pairs:
            time_cond = torch.full((batch,), time, device=self.device, dtype=torch.long)
            self_cond = x_start if self.self_condition else None
            preds, outputs_class, outputs_coord = self.model_predictions(
                backbone_feats, images_whwh, img, time_cond, self_cond, clip_x_start=clip_denoised
            )
            pred_noise, x_start = preds.pred_noise, preds.pred_x_start

            if self.box_renewal:
                score_per_image = outputs_class[-1][0]
                score_per_image = torch.sigmoid(score_per_image)
                value, _ = torch.max(score_per_image, -1, keepdim=False)
                keep_idx = value > 0.5
                num_remain = torch.sum(keep_idx)
                pred_noise = pred_noise[:, keep_idx, :]
                x_start = x_start[:, keep_idx, :]
                img = img[:, keep_idx, :]

            if time_next < 0:
                img = x_start
                continue

            alpha = self.alphas_cumprod[time]
            alpha_next = self.alphas_cumprod[time_next]
            sigma = self.ddim_sampling_eta * ((1 - alpha / alpha_next) * (1 - alpha_next) / (1 - alpha)).sqrt()
            c = (1 - alpha_next - sigma ** 2).sqrt()
            noise = torch.randn_like(img)
            img = x_start * alpha_next.sqrt() + c * pred_noise + sigma * noise

            if self.box_renewal:
                img = torch.cat((img, torch.randn(batch, self.num_proposals - num_remain, 4, device=img.device)), dim=1)

            if self.use_ensemble and self.sampling_timesteps > 1:
                box_pred_per_image, scores_per_image, labels_per_image = self.inference(
                    outputs_class[-1], outputs_coord[-1], images.image_sizes
                )
                ensemble_score.append(scores_per_image)
                ensemble_label.append(labels_per_image)
                ensemble_coord.append(box_pred_per_image)

        if self.use_ensemble and self.sampling_timesteps > 1:
            box_pred_per_image = torch.cat(ensemble_coord, dim=0)
            scores_per_image = torch.cat(ensemble_score, dim=0)
            labels_per_image = torch.cat(ensemble_label, dim=0)
            if self.use_nms:
                keep = batched_nms(box_pred_per_image, scores_per_image, labels_per_image, 0.5)
                box_pred_per_image = box_pred_per_image[keep]
                scores_per_image = scores_per_image[keep]
                labels_per_image = labels_per_image[keep]
            result = Instances(images.image_sizes[0])
            result.pred_boxes = Boxes(box_pred_per_image)
            result.scores = scores_per_image
            result.pred_classes = labels_per_image
            results = [result]
        else:
            results = self.inference(outputs_class[-1], outputs_coord[-1], images.image_sizes)

        if do_postprocess:
            processed_results = []
            for results_per_image, input_per_image, image_size in zip(results, batched_inputs, images.image_sizes):
                height = input_per_image.get("height", image_size[0])
                width = input_per_image.get("width", image_size[1])
                processed_results.append({"instances": detector_postprocess(results_per_image, height, width)})
            return processed_results
        return results

    def q_sample(self, x_start, t, noise=None):
        if noise is None:
            noise = torch.randn_like(x_start)
        sqrt_alphas_cumprod_t = extract(self.sqrt_alphas_cumprod, t, x_start.shape)
        sqrt_one_minus_alphas_cumprod_t = extract(self.sqrt_one_minus_alphas_cumprod, t, x_start.shape)
        return sqrt_alphas_cumprod_t * x_start + sqrt_one_minus_alphas_cumprod_t * noise

    def forward(self, batched_inputs, do_postprocess=True):
        images, images_whwh = self.preprocess_image(batched_inputs)
        if isinstance(images, (list, torch.Tensor)):
            images = nested_tensor_from_tensor_list(images)

        backbone_out = self.backbone(images.tensor)
        if isinstance(backbone_out, tuple):
            src, aux = backbone_out
        else:
            src, aux = backbone_out, {}

        features = [src[f] for f in self.in_features]
        if not self.training:
            return self.ddim_sample(batched_inputs, features, images_whwh, images, do_postprocess=do_postprocess)

        gt_instances = [x["instances"].to(self.device) for x in batched_inputs]
        targets, x_boxes, _, t = self.prepare_targets(gt_instances)
        t = t.squeeze(-1)
        x_boxes = x_boxes * images_whwh[:, None, :]

        head_out = self.head(features, x_boxes, t, None)
        outputs_class, outputs_coord = head_out[:2]
        output = {"pred_logits": outputs_class[-1], "pred_boxes": outputs_coord[-1]}
        if self.deep_supervision:
            output["aux_outputs"] = [
                {"pred_logits": a, "pred_boxes": b} for a, b in zip(outputs_class[:-1], outputs_coord[:-1])
            ]

        loss_dict = self.criterion(output, targets)
        for key in list(loss_dict.keys()):
            if key in self.criterion.weight_dict:
                loss_dict[key] = loss_dict[key] * self.criterion.weight_dict[key]

        self.add_auxiliary_losses(loss_dict, batched_inputs, aux)
        return loss_dict

    def add_auxiliary_losses(self, loss_dict, batched_inputs, aux):
        if self.lambda_alignment > 0 and "alignment_loss" in aux:
            loss_dict["loss_dsal"] = aux["alignment_loss"] * self.lambda_alignment

        if self.lambda_restoration > 0:
            terms = []
            for i, item in enumerate(batched_inputs):

                if not item.get("restoration_supervision", True):
                    continue
                if item.get("clean_image") is None:
                    raise ValueError("Restoration requires a paired clean_file_name, or restoration_supervision=False for unpaired images.")
                h, w = item["image"].shape[-2:]
                clean = self.to_unit_range(item["clean_image"].to(self.device).float()).unsqueeze(0)
                pred = aux["restored"][i:i+1, :, :h, :w]
                if clean.shape != pred.shape:
                    raise ValueError("Clean and degraded images must share geometry and transforms.")
                terms.append(self.restoration_loss(pred, clean))
            if terms:
                loss_dict["loss_restoration"] = torch.stack(terms).mean() * self.lambda_restoration

        if self.lambda_degradation > 0 and "degradation_logits" in aux:
            soft_labels = self.collect_optional_tensor(batched_inputs, "degradation_probs")
            logits = aux["degradation_logits"]
            if soft_labels is None:
                raise ValueError("DMDP requires degradation_probs for every image; hard labels do not replace soft supervision.")
            if (soft_labels.shape != logits.shape or not torch.isfinite(soft_labels).all()
                    or (soft_labels < 0).any() or not torch.allclose(
                        soft_labels.sum(-1), torch.ones_like(soft_labels[:, 0]), atol=1e-4)):
                raise ValueError("degradation_probs must be finite, nonnegative four-vectors summing to one.")

            loss_dict["loss_degradation"] = soft_cross_entropy(logits, soft_labels) * self.lambda_degradation

        text_features = self.collect_optional_tensor(batched_inputs, "text_feature")
        if self.lambda_text > 0:
            if text_features is None or text_features.shape != (len(batched_inputs), 512) or not torch.isfinite(text_features).all():
                raise ValueError("TGCCL requires a finite cached 512-dimensional text_feature for every image.")
            text_loss = aux["restored"].new_tensor(0.0)
            for name, token in aux["fusion_tokens"].items():
                text_loss = text_loss + self.text_losses[name](token, text_features)
            loss_dict["loss_tgccl"] = text_loss * self.lambda_text

    def collect_optional_tensor(self, batched_inputs, key, dtype=torch.float32):
        values = [item.get(key) for item in batched_inputs if item.get(key) is not None]
        if len(values) != len(batched_inputs):
            return None
        tensors = []
        for value in values:
            if torch.is_tensor(value):
                tensor = value.to(self.device)
            else:
                tensor = torch.as_tensor(value, device=self.device)
            tensors.append(tensor.to(dtype=dtype))
        return torch.stack(tensors, dim=0)

    def prepare_diffusion_concat(self, gt_boxes):
        t = torch.randint(0, self.num_timesteps, (1,), device=self.device).long()
        noise = torch.randn(self.num_proposals, 4, device=self.device)
        num_gt = gt_boxes.shape[0]
        if not num_gt:
            gt_boxes = torch.as_tensor([[0.5, 0.5, 1.0, 1.0]], dtype=torch.float, device=self.device)
            num_gt = 1

        if num_gt < self.num_proposals:
            box_placeholder = torch.randn(self.num_proposals - num_gt, 4, device=self.device) / 6.0 + 0.5
            box_placeholder[:, 2:] = torch.clip(box_placeholder[:, 2:], min=1e-4)
            x_start = torch.cat((gt_boxes, box_placeholder), dim=0)
        elif num_gt > self.num_proposals:
            select_mask = [True] * self.num_proposals + [False] * (num_gt - self.num_proposals)
            random.shuffle(select_mask)
            x_start = gt_boxes[select_mask]
        else:
            x_start = gt_boxes

        x_start = (x_start * 2.0 - 1.0) * self.scale
        x = self.q_sample(x_start=x_start, t=t, noise=noise)
        x = torch.clamp(x, min=-1 * self.scale, max=self.scale)
        x = ((x / self.scale) + 1) / 2.0
        return box_cxcywh_to_xyxy(x), noise, t

    def prepare_targets(self, targets):
        new_targets = []
        diffused_boxes = []
        noises = []
        ts = []
        for targets_per_image in targets:
            target = {}
            h, w = targets_per_image.image_size
            image_size_xyxy = torch.as_tensor([w, h, w, h], dtype=torch.float, device=self.device)
            gt_classes = targets_per_image.gt_classes
            gt_boxes = targets_per_image.gt_boxes.tensor / image_size_xyxy
            gt_boxes = box_xyxy_to_cxcywh(gt_boxes)
            d_boxes, d_noise, d_t = self.prepare_diffusion_concat(gt_boxes)
            diffused_boxes.append(d_boxes)
            noises.append(d_noise)
            ts.append(d_t)
            target["labels"] = gt_classes.to(self.device)
            target["boxes"] = gt_boxes.to(self.device)
            target["boxes_xyxy"] = targets_per_image.gt_boxes.tensor.to(self.device)
            target["image_size_xyxy"] = image_size_xyxy.to(self.device)
            target["image_size_xyxy_tgt"] = image_size_xyxy.unsqueeze(0).repeat(len(gt_boxes), 1).to(self.device)
            target["area"] = targets_per_image.gt_boxes.area().to(self.device)
            new_targets.append(target)
        return new_targets, torch.stack(diffused_boxes), torch.stack(noises), torch.stack(ts)

    def inference(self, box_cls, box_pred, image_sizes):
        assert len(box_cls) == len(image_sizes)
        results = []
        if self.use_focal or self.use_fed_loss:
            scores = torch.sigmoid(box_cls)
            labels = torch.arange(self.num_classes, device=self.device).unsqueeze(0).repeat(self.num_proposals, 1)
            labels = labels.flatten(0, 1)
            for scores_per_image, box_pred_per_image, image_size in zip(scores, box_pred, image_sizes):
                result = Instances(image_size)
                scores_per_image, topk_indices = scores_per_image.flatten(0, 1).topk(self.num_proposals, sorted=False)
                labels_per_image = labels[topk_indices]
                box_pred_per_image = box_pred_per_image.view(-1, 1, 4).repeat(1, self.num_classes, 1).view(-1, 4)
                box_pred_per_image = box_pred_per_image[topk_indices]
                if self.use_ensemble and self.sampling_timesteps > 1:
                    return box_pred_per_image, scores_per_image, labels_per_image
                if self.use_nms:
                    keep = batched_nms(box_pred_per_image, scores_per_image, labels_per_image, 0.5)
                    box_pred_per_image = box_pred_per_image[keep]
                    scores_per_image = scores_per_image[keep]
                    labels_per_image = labels_per_image[keep]
                result.pred_boxes = Boxes(box_pred_per_image)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                results.append(result)
        else:
            scores, labels = F.softmax(box_cls, dim=-1)[:, :, :-1].max(-1)
            for scores_per_image, labels_per_image, box_pred_per_image, image_size in zip(
                scores, labels, box_pred, image_sizes
            ):
                if self.use_ensemble and self.sampling_timesteps > 1:
                    return box_pred_per_image, scores_per_image, labels_per_image
                if self.use_nms:
                    keep = batched_nms(box_pred_per_image, scores_per_image, labels_per_image, 0.5)
                    box_pred_per_image = box_pred_per_image[keep]
                    scores_per_image = scores_per_image[keep]
                    labels_per_image = labels_per_image[keep]
                result = Instances(image_size)
                result.pred_boxes = Boxes(box_pred_per_image)
                result.scores = scores_per_image
                result.pred_classes = labels_per_image
                results.append(result)
        return results

    def preprocess_image(self, batched_inputs):
        images = [x["image"].to(self.device) for x in batched_inputs]
        images = ImageList.from_tensors(images, self.size_divisibility)
        images_whwh = []
        for bi in batched_inputs:
            h, w = bi["image"].shape[-2:]
            images_whwh.append(torch.tensor([w, h, w, h], dtype=torch.float32, device=self.device))
        return images, torch.stack(images_whwh)
