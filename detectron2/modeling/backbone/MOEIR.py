import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import kornia
except ImportError:
    kornia = None


class SharedTrunk(nn.Module):

    def __init__(self, inter_ch=8):
        super().__init__()
        self.proj = nn.Conv2d(3, inter_ch, kernel_size=1, stride=1, padding=0, bias=True)
        self.context = nn.Conv2d(inter_ch, inter_ch, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, x):
        x = F.relu(self.proj(x), inplace=True)
        x = F.relu(self.context(x), inplace=True)
        return x


class ExpertMultiScaleConcat(nn.Module):

    def __init__(self, inter_ch=8):
        super().__init__()
        self.conv5 = nn.Conv2d(inter_ch, inter_ch, kernel_size=5, stride=1, padding=2, bias=True)
        self.conv7 = nn.Conv2d(inter_ch, inter_ch, kernel_size=7, stride=1, padding=3, bias=True)
        self.conv3 = nn.Conv2d(inter_ch, inter_ch, kernel_size=3, stride=1, padding=1, bias=True)

    def forward(self, feat):
        feat_5 = F.relu(self.conv5(feat), inplace=True)
        feat_7 = F.relu(self.conv7(feat_5), inplace=True)
        feat_3 = F.relu(self.conv3(feat_7), inplace=True)
        return torch.cat([feat_5, feat_7, feat_3], dim=1)


class MOEIR(nn.Module):

    def __init__(self, n_expert=4, top_k=4, inter_ch=8):
        super().__init__()
        self.n_expert = n_expert
        self.top_k = top_k
        if not 1 <= top_k <= n_expert:
            raise ValueError("top_k must be between 1 and n_expert.")
        self.trunk = SharedTrunk(inter_ch)
        self.gate = nn.Sequential(
            nn.AdaptiveAvgPool2d(1),
            nn.Flatten(),
            nn.Linear(inter_ch, n_expert),
        )
        self.experts = nn.ModuleList([ExpertMultiScaleConcat(inter_ch) for _ in range(n_expert)])
        self.fusion = nn.Conv2d(3 * inter_ch, 3, kernel_size=1, stride=1, padding=0, bias=True)

    def forward(self, x):
        feat = self.trunk(x)
        logits = self.gate(feat)
        routing = F.softmax(logits, dim=1)

        k = min(self.top_k, self.n_expert)
        if k < self.n_expert:
            topk_val, topk_idx = torch.topk(routing, k, dim=1)
            sparse = torch.zeros_like(routing).scatter_(1, topk_idx, topk_val)
            routing = sparse / (sparse.sum(dim=1, keepdim=True) + 1e-8)

        expert_outs = [expert(feat) for expert in self.experts]
        mixed = sum(routing[:, idx:idx + 1, None, None] * expert_outs[idx] for idx in range(self.n_expert))
        residual = self.fusion(mixed)
        restored = torch.clamp(x + residual, 0.0, 1.0)
        return restored, logits, routing


class MultiSpaceL1Loss(nn.Module):

    def __init__(self, w_hsv=1.0, w_lab=1.0):
        super().__init__()
        self.w_hsv = w_hsv
        self.w_lab = w_lab
        self.l1 = nn.L1Loss()

    def forward(self, pred, target):
        if kornia is None:
            raise ImportError("MultiSpaceL1Loss requires kornia. Install it with `pip install kornia`.")

        pred = pred.clamp(0.0, 1.0)
        target = target.clamp(0.0, 1.0)

        pred_hsv = kornia.color.rgb_to_hsv(pred)
        tgt_hsv = kornia.color.rgb_to_hsv(target)
        loss_hsv = self.l1(pred_hsv, tgt_hsv)

        pred_lab = kornia.color.rgb_to_lab(pred)
        tgt_lab = kornia.color.rgb_to_lab(target)
        loss_lab = self.l1(pred_lab, tgt_lab)

        return self.l1(pred, target) + self.w_hsv * loss_hsv + self.w_lab * loss_lab
