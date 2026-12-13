# Copyright (c) Facebook, Inc. and its affiliates.
import math

import fvcore.nn.weight_init as weight_init
import torch
import torch.nn.functional as F
from torch import nn

from detectron2.layers import Conv2d, ShapeSpec, get_norm

from .backbone import Backbone
from .build import BACKBONE_REGISTRY
from .resnet import build_resnet_backbone
from .MOEIR import MOEIR

__all__ = ["build_resnet_fpn_backbone", "build_retinanet_resnet_fpn_backbone", "FPN"]


class JSDivergenceLoss(nn.Module):

    def forward(self, x, y):
        p = F.softmax(F.adaptive_avg_pool2d(x, 1).flatten(1), dim=1)
        q = F.softmax(F.adaptive_avg_pool2d(y, 1).flatten(1), dim=1)
        m = 0.5 * (p + q)


        log_m = m.clamp_min(1e-8).log()
        kl_pm = (p * (p.clamp_min(1e-8).log() - log_m)).sum(1).mean()
        kl_qm = (q * (q.clamp_min(1e-8).log() - log_m)).sum(1).mean()
        return 0.5 * (kl_pm + kl_qm)


class SEFM(nn.Module):

    def __init__(self, num_channel, reduction=16):
        super().__init__()
        hidden = max(num_channel // reduction, 1)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Linear(num_channel, hidden)
        self.fc2 = nn.Linear(hidden, num_channel)

    def forward(self, original_feat, restored_feat):
        token = self.pool(original_feat + restored_feat).flatten(1)
        token = self.fc2(self.fc1(token))
        weight = torch.sigmoid(token).view(token.shape[0], token.shape[1], 1, 1)
        fused = weight * original_feat + (1.0 - weight) * restored_feat
        return fused, token


class FPN(Backbone):
    _fuse_type: torch.jit.Final[str]

    def __init__(
        self,
        bottom_up,
        in_features,
        out_channels,
        norm="",
        top_block=None,
        fuse_type="sum",
        square_pad=0,
    ):
        super(FPN, self).__init__()
        assert isinstance(bottom_up, Backbone)
        assert in_features, in_features

        input_shapes = bottom_up.output_shape()
        strides = [input_shapes[f].stride for f in in_features]
        in_channels_per_feature = [input_shapes[f].channels for f in in_features]
        _assert_strides_are_log2_contiguous(strides)

        lateral_convs = []
        output_convs = []
        use_bias = norm == ""
        for idx, in_channels in enumerate(in_channels_per_feature):
            lateral_norm = get_norm(norm, out_channels)
            output_norm = get_norm(norm, out_channels)
            lateral_conv = Conv2d(in_channels, out_channels, kernel_size=1, bias=use_bias, norm=lateral_norm)
            output_conv = Conv2d(
                out_channels,
                out_channels,
                kernel_size=3,
                stride=1,
                padding=1,
                bias=use_bias,
                norm=output_norm,
            )
            weight_init.c2_xavier_fill(lateral_conv)
            weight_init.c2_xavier_fill(output_conv)
            stage = int(math.log2(strides[idx]))
            self.add_module("fpn_lateral{}".format(stage), lateral_conv)
            self.add_module("fpn_output{}".format(stage), output_conv)
            lateral_convs.append(lateral_conv)
            output_convs.append(output_conv)

        self.lateral_convs = lateral_convs[::-1]
        self.output_convs = output_convs[::-1]
        self.top_block = top_block
        self.in_features = tuple(in_features)
        self.bottom_up = bottom_up

        self._out_feature_strides = {"p{}".format(int(math.log2(s))): s for s in strides}
        if self.top_block is not None:
            stage = int(math.log2(strides[-1]))
            for s in range(stage, stage + self.top_block.num_levels):
                self._out_feature_strides["p{}".format(s + 1)] = 2 ** (s + 1)

        self._out_features = list(self._out_feature_strides.keys())
        self._out_feature_channels = {k: out_channels for k in self._out_features}
        self._size_divisibility = strides[-1]
        self._square_pad = square_pad
        assert fuse_type in {"avg", "sum"}
        self._fuse_type = fuse_type

        self.restoration = MOEIR(n_expert=4, top_k=4, inter_ch=8)
        self.fusion_modules = nn.ModuleDict(
            {
                "stem": SEFM(64),
                "res2": SEFM(256),
                "res3": SEFM(512),
                "res4": SEFM(1024),
            }
        )
        self.alignment = JSDivergenceLoss()

    @property
    def size_divisibility(self):
        return self._size_divisibility

    @property
    def padding_constraints(self):
        return {"square_size": self._square_pad}

    def forward(self, x):
        unit_x = x / 255.0
        restored, degradation_logits, routing = self.restoration(unit_x)
        original_features = self.bottom_up(unit_x)
        restored_features = self.bottom_up(restored)

        alignment_loss = x.new_tensor(0.0)
        fusion_tokens = {}
        for name in ("stem", "res2", "res3", "res4"):
            if self.training:
                alignment_loss = alignment_loss + self.alignment(original_features[name], restored_features[name])
            original_features[name], fusion_tokens[name] = self.fusion_modules[name](
                original_features[name], restored_features[name]
            )


        results = []
        prev_features = self.lateral_convs[0](original_features[self.in_features[-1]])
        results.append(self.output_convs[0](prev_features))

        for idx, (lateral_conv, output_conv) in enumerate(zip(self.lateral_convs, self.output_convs)):
            if idx > 0:
                features = self.in_features[-idx - 1]
                features = original_features[features]
                top_down_features = F.interpolate(prev_features, scale_factor=2.0, mode="nearest")
                lateral_features = lateral_conv(features)
                prev_features = lateral_features + top_down_features
                if self._fuse_type == "avg":
                    prev_features /= 2
                results.insert(0, output_conv(prev_features))

        if self.top_block is not None:
            if self.top_block.in_feature in original_features:
                top_block_in_feature = original_features[self.top_block.in_feature]
            else:
                top_block_in_feature = results[self._out_features.index(self.top_block.in_feature)]
            results.extend(self.top_block(top_block_in_feature))

        assert len(self._out_features) == len(results)
        pyramid = {f: res for f, res in zip(self._out_features, results)}
        aux = {
            "restored": restored,
            "degradation_logits": degradation_logits,
            "routing": routing,
            "alignment_loss": alignment_loss,
            "fusion_tokens": fusion_tokens,
        }
        return pyramid, aux

    def output_shape(self):
        return {
            name: ShapeSpec(channels=self._out_feature_channels[name], stride=self._out_feature_strides[name])
            for name in self._out_features
        }


def _assert_strides_are_log2_contiguous(strides):
    for i, stride in enumerate(strides[1:], 1):
        assert stride == 2 * strides[i - 1], "Strides {} {} are not log2 contiguous".format(stride, strides[i - 1])


class LastLevelMaxPool(nn.Module):
    num_levels = 1
    in_feature = "p5"

    def forward(self, x):
        return [F.max_pool2d(x, kernel_size=1, stride=2, padding=0)]


class LastLevelP6P7(nn.Module):
    num_levels = 2

    def __init__(self, in_channels, out_channels, in_feature="res5"):
        super().__init__()
        self.num_levels = 2
        self.in_feature = in_feature
        self.p6 = nn.Conv2d(in_channels, out_channels, 3, 2, 1)
        self.p7 = nn.Conv2d(out_channels, out_channels, 3, 2, 1)
        for module in [self.p6, self.p7]:
            weight_init.c2_xavier_fill(module)

    def forward(self, c5):
        p6 = self.p6(c5)
        p7 = self.p7(F.relu(p6))
        return [p6, p7]


@BACKBONE_REGISTRY.register()
def build_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    bottom_up = build_resnet_backbone(cfg, input_shape)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    backbone = FPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=cfg.MODEL.FPN.NORM,
        top_block=LastLevelMaxPool(),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
    backbone.restoration.top_k = cfg.MODEL.ADVERSEMOE.ACTIVE_EXPERTS
    if not 1 <= backbone.restoration.top_k <= backbone.restoration.n_expert:
        raise ValueError("ACTIVE_EXPERTS must be between 1 and 4.")
    return backbone


@BACKBONE_REGISTRY.register()
def build_retinanet_resnet_fpn_backbone(cfg, input_shape: ShapeSpec):
    bottom_up = build_resnet_backbone(cfg, input_shape)
    in_features = cfg.MODEL.FPN.IN_FEATURES
    out_channels = cfg.MODEL.FPN.OUT_CHANNELS
    in_channels_p6p7 = bottom_up.output_shape()["res5"].channels
    backbone = FPN(
        bottom_up=bottom_up,
        in_features=in_features,
        out_channels=out_channels,
        norm=cfg.MODEL.FPN.NORM,
        top_block=LastLevelP6P7(in_channels_p6p7, out_channels),
        fuse_type=cfg.MODEL.FPN.FUSE_TYPE,
    )
    backbone.restoration.top_k = cfg.MODEL.ADVERSEMOE.ACTIVE_EXPERTS
    if not 1 <= backbone.restoration.top_k <= backbone.restoration.n_expert:
        raise ValueError("ACTIVE_EXPERTS must be between 1 and 4.")
    return backbone
