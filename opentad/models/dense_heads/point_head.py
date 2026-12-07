"""GRU point head: 6-class point (1s event) probabilities at each temporal position.

Attached in parallel to the ActionFormer segment head on top of the shared backbone
features [B, C, T]. Point soft-labels are built in-model from gt_segments/gt_labels (the
point classes are the first 6 labels of the 24-class annotation), so no dataset change is
needed. The parameter names / initialization are kept identical to the standalone head in
tools/hok_point/common.py so a checkpoint trained on frozen features can be hot-started
with strict=True.
"""
import torch
import torch.nn as nn
from torch.nn import functional as F

from ..builder import HEADS


class ChannelNorm(nn.Module):
    """Normalize channels at each time independently, so padding cannot change valid statistics."""

    def __init__(self, channels):
        super().__init__()
        self.norm = nn.LayerNorm(channels)

    def forward(self, x):
        return self.norm(x.transpose(1, 2)).transpose(1, 2)


@HEADS.register_module()
class GRUHead(nn.Module):
    """E2E-Spot style temporal head for point events (ported from tools/hok_point/common.py).

    proj (ChannelNorm + Conv1d + GELU) -> single bidirectional GRU -> per-position classifier.
    """

    def __init__(
        self,
        num_classes=6,
        in_channels=768,
        hidden_channels=256,
        num_layers=1,
        dropout=0.2,
        bidirectional=True,
        point_label_indices=None,
        target_radius=1.0,
        target_sigma=0.5,
        pos_weight=50.0,
        loss_weight=1.0,
        event_duration=1.0,
        **kwargs,
    ):
        super().__init__()
        self.num_classes = num_classes
        # maps a global 24-class gt label (0..5 are point classes) -> local 0..num_classes-1
        self.point_label_indices = point_label_indices
        self.target_radius = float(target_radius)
        self.target_sigma = float(target_sigma)
        self.pos_weight = float(pos_weight)
        self.loss_weight = float(loss_weight)
        self.event_duration = float(event_duration)
        if self.event_duration <= 0:
            raise ValueError("event_duration must be positive")

        self.proj = nn.Sequential(
            ChannelNorm(in_channels), nn.Conv1d(in_channels, hidden_channels, 1), nn.GELU()
        )
        self.gru = nn.GRU(
            hidden_channels,
            hidden_channels,
            num_layers=num_layers,
            batch_first=False,
            bidirectional=bidirectional,
            dropout=dropout if num_layers > 1 else 0.0,
        )
        self.classifier = nn.Conv1d(hidden_channels * 2, num_classes, 1)
        nn.init.constant_(self.classifier.bias, -2.0)

    def forward(self, x, mask=None):
        if mask is None:
            mask = torch.ones(x.shape[0], x.shape[-1], device=x.device, dtype=torch.bool)
        mask = mask[:, None].to(x.dtype)  # [B, 1, T]
        h = self.proj(x * mask) * mask  # [B, H, T]
        out, _ = self.gru(h.permute(2, 0, 1))  # [T, B, 2H]
        out = out.permute(1, 2, 0)  # [B, 2H, T]
        return self.classifier(out) * mask  # [B, C, T]

    def _map_labels(self, labels):
        if self.point_label_indices is not None:
            idx = torch.tensor(self.point_label_indices, device=labels.device, dtype=torch.long)
            return idx[labels.long()]
        return labels.long()

    def build_targets(self, gt_segments, gt_labels, metas, length, device):
        """Build per-position soft Gaussian targets in snippet units.

        Point classes are gt_label < 6; their left endpoint is the point timestamp.
        radius / sigma (seconds) are converted to snippet units with fps / snippet_stride.
        """
        targets = torch.zeros(len(gt_segments), self.num_classes, length, device=device)
        positions = torch.arange(length, device=device, dtype=torch.float32)
        for i, (segs, labels) in enumerate(zip(gt_segments, gt_labels)):
            if segs is None or segs.numel() == 0:
                continue
            segs = segs.to(device)
            labels = labels.to(device)
            keep = labels < 6
            if not keep.any():
                continue
            segs = segs[keep]
            local_labels = self._map_labels(labels[keep])
            fps = float(metas[i]["fps"])
            stride = float(metas[i].get("snippet_stride", 4.0))
            radius = self.target_radius * fps / max(stride, 1e-6)
            sigma = self.target_sigma * fps / max(stride, 1e-6)
            for seg, lab in zip(segs, local_labels):
                t = seg[0]  # left endpoint (snippet units)
                dist = (positions - t).abs()
                value = torch.where(
                    dist <= radius, torch.exp(-0.5 * (dist / sigma) ** 2), torch.zeros_like(dist)
                )
                targets[i, lab] = torch.maximum(targets[i, lab], value)
        return targets

    def masked_bce(self, logits, targets, mask):
        logits = logits.float()
        targets = targets.float()
        pw = logits.new_full((self.num_classes,), self.pos_weight)
        loss = F.binary_cross_entropy_with_logits(
            logits, targets, reduction="none", pos_weight=pw[None, :, None]
        )
        valid = mask[:, None].to(loss.dtype)
        return (loss * valid).sum() / (valid.sum() * self.num_classes).clamp_min(1)

    def forward_train(self, x, masks, gt_segments, gt_labels, metas=None, **kwargs):
        targets = self.build_targets(gt_segments, gt_labels, metas, x.shape[-1], x.device)
        logits = self.forward(x, masks)
        loss = self.masked_bce(logits, targets, masks)
        return {"point_cls_loss": loss * self.loss_weight}

    def forward_test(self, x, masks, **kwargs):
        return self.forward(x, masks)
