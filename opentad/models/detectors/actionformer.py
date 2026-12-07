import torch
import torch.nn as nn

from ..builder import DETECTORS, build_head
from .single_stage import SingleStageDetector
from ..bricks import Scale, AffineDropPath


@DETECTORS.register_module()
class ActionFormer(SingleStageDetector):
    def __init__(
        self,
        projection,
        rpn_head,
        neck=None,
        backbone=None,
        point_head=None,
    ):
        super().__init__(
            backbone=backbone,
            neck=neck,
            projection=projection,
            rpn_head=rpn_head,
        )

        # optional parallel GRU point head (outputs the 6 point classes on backbone features)
        self.point_head = build_head(point_head) if point_head is not None else None

        n_mha_win_size = self.projection.n_mha_win_size
        if isinstance(n_mha_win_size, int):
            self.mha_win_size = [n_mha_win_size] * (1 + projection.arch[-1])
        else:
            assert len(n_mha_win_size) == (1 + projection.arch[-1])
            self.mha_win_size = n_mha_win_size
        self.max_seq_len = self.projection.max_seq_len

        max_div_factor = 1
        for s, w in zip(rpn_head.prior_generator.strides, self.mha_win_size):
            stride = s * (w // 2) * 2 if w > 1 else s
            assert (
                self.max_seq_len % stride == 0
            ), f"max_seq_len {self.max_seq_len} must be divisible by fpn stride and window size {stride}"
            if max_div_factor < stride:
                max_div_factor = stride
        self.max_div_factor = max_div_factor

    def pad_data(self, inputs, masks):
        feat_len = inputs.shape[-1]
        if feat_len == self.max_seq_len:
            return inputs, masks
        elif feat_len < self.max_seq_len:
            max_len = self.max_seq_len
        else:  # feat_len > self.max_seq_len
            max_len = feat_len
            # pad the input to the next divisible size
            stride = self.max_div_factor
            max_len = (max_len + (stride - 1)) // stride * stride

        padding_size = [0, max_len - feat_len]
        inputs = torch.nn.functional.pad(inputs, padding_size, value=0)
        pad_masks = torch.zeros((inputs.shape[0], max_len), device=masks.device).bool()
        pad_masks[:, :feat_len] = masks
        return inputs, pad_masks

    def forward_train(self, inputs, masks, metas, gt_segments, gt_labels, **kwargs):
        losses = dict()
        if self.with_backbone:
            x = self.backbone(inputs)
        else:
            x = inputs

        # pad the features and unsqueeze the mask for actionformer
        x, masks = self.pad_data(x, masks)

        # parallel point head on the backbone features (always run so DDP static_graph
        # sees no unused params); it filters gt_label < 6 and builds its own soft targets
        if self.point_head is not None:
            point_losses = self.point_head.forward_train(
                x,
                masks,
                gt_segments=gt_segments,
                gt_labels=gt_labels,
                metas=metas,
                **kwargs,
            )
            losses.update(point_losses)

        if self.with_projection:
            x, masks = self.projection(x, masks)

        if self.with_neck:
            x, masks = self.neck(x, masks)

        # route segment labels: gt_label >= 6 are the 18 segment classes -> subtract 6 so
        # they align with the hok_18 class order (the rpn_head only does segments now)
        seg_segments, seg_labels = gt_segments, gt_labels
        if self.point_head is not None:
            num_point_classes = self.point_head.num_classes
            seg_segments, seg_labels = [], []
            for segs, labs in zip(gt_segments, gt_labels):
                if segs is None or segs.numel() == 0:
                    seg_segments.append(segs)
                    seg_labels.append(labs)
                else:
                    keep = labs >= num_point_classes
                    seg_segments.append(segs[keep])
                    seg_labels.append(labs[keep] - num_point_classes)

        loc_losses = self.rpn_head.forward_train(
            x,
            masks,
            gt_segments=seg_segments,
            gt_labels=seg_labels,
            **kwargs,
        )
        losses.update(loc_losses)

        # only key has loss will be record
        losses["cost"] = sum(_value for _key, _value in losses.items())
        return losses

    def forward_test(self, inputs, masks, metas=None, infer_cfg=None, **kwargs):
        if self.with_backbone:
            x = self.backbone(inputs)
        else:
            x = inputs

        x, masks = self.pad_data(x, masks)

        point_masks = masks
        point_logits = self.point_head.forward_test(x, point_masks) if self.point_head is not None else None

        if self.with_projection:
            x, masks = self.projection(x, masks)

        if self.with_neck:
            x, masks = self.neck(x, masks)

        rpn_proposals, rpn_scores = self.rpn_head.forward_test(x, masks, **kwargs)
        if point_logits is not None:
            rpn_proposals, rpn_scores = self.merge_point_predictions(
                rpn_proposals, rpn_scores, point_logits, point_masks, metas
            )
        predictions = rpn_proposals, rpn_scores
        return predictions

    def merge_point_predictions(self, proposals, scores, point_logits, masks, metas):
        """Return all joint classes in the annotation's order and snippet coordinates.

        Point targets use the left endpoint of a one-second interval. Decode local
        maxima before the existing shared top-k, seconds conversion and sliding-window
        segment NMS, so the joint model follows the same detection evaluation path.
        """
        if metas is None:
            raise ValueError("Joint point inference requires fps and snippet_stride in metas")
        num_point_classes = self.point_head.num_classes
        indices = self.point_head.point_label_indices
        if indices is None:
            indices = list(range(num_point_classes))
        if sorted(indices) != list(range(num_point_classes)):
            raise ValueError("point_label_indices must map every global point class exactly once")
        local_to_global = torch.argsort(torch.tensor(indices, device=point_logits.device))
        curves = point_logits.sigmoid().masked_fill(~masks[:, None].bool(), -float("inf"))
        left = torch.nn.functional.pad(curves[..., :-1], (1, 0), value=-float("inf"))
        right = torch.nn.functional.pad(curves[..., 1:], (0, 1), value=-float("inf"))
        peaks = (curves > left) & (curves >= right) & masks[:, None].bool()
        joint_proposals, joint_scores = [], []
        for i, (segments, segment_scores, meta) in enumerate(zip(proposals, scores, metas)):
            fps, stride = float(meta["fps"]), float(meta["snippet_stride"])
            if fps <= 0 or stride <= 0:
                raise ValueError("Joint point inference requires positive fps and snippet_stride")
            local_labels, positions = peaks[i].nonzero(as_tuple=True)
            starts = positions.to(segments.dtype)
            width = self.point_head.event_duration * fps / stride
            point_segments = torch.stack((starts, starts + width), dim=-1)
            num_classes = num_point_classes + segment_scores.shape[-1]
            point_scores = segment_scores.new_zeros((len(positions), num_classes))
            point_scores[torch.arange(len(positions), device=positions.device), local_to_global[local_labels]] = (
                curves[i, local_labels, positions].to(point_scores.dtype)
            )
            segment_scores = torch.nn.functional.pad(segment_scores, (num_point_classes, 0))
            joint_proposals.append(torch.cat((segments, point_segments), dim=0))
            joint_scores.append(torch.cat((segment_scores, point_scores), dim=0))
        return joint_proposals, joint_scores

    def get_optim_groups(self, cfg):
        # separate out all parameters that with / without weight decay
        # see https://github.com/karpathy/minGPT/blob/master/mingpt/model.py#L134
        decay = set()
        no_decay = set()
        whitelist_weight_modules = (nn.Linear, nn.Conv1d)
        blacklist_weight_modules = (nn.LayerNorm, nn.GroupNorm)

        # loop over all modules / params
        for mn, m in self.named_modules():
            for pn, p in m.named_parameters():
                fpn = "%s.%s" % (mn, pn) if mn else pn  # full param name

                # exclude the backbone parameters
                if fpn.startswith("backbone"):
                    continue

                if pn.endswith("bias"):
                    # all biases will not be decayed
                    no_decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, whitelist_weight_modules):
                    # weights of whitelist modules will be weight decayed
                    decay.add(fpn)
                elif pn.endswith("weight") and isinstance(m, blacklist_weight_modules):
                    # weights of blacklist modules will NOT be weight decayed
                    no_decay.add(fpn)
                elif pn.endswith("scale") and isinstance(m, (Scale, AffineDropPath)):
                    # corner case of our scale layer
                    no_decay.add(fpn)
                elif pn.endswith("rel_pe"):
                    # corner case for relative position encoding
                    no_decay.add(fpn)
                elif isinstance(m, nn.GRU) and pn.startswith("weight"):
                    # GRU params are named weight_ih_l0 / weight_hh_l0[_reverse]
                    decay.add(fpn)
                elif isinstance(m, nn.GRU) and pn.startswith("bias"):
                    # GRU params are named bias_ih_l0 / bias_hh_l0[_reverse]
                    no_decay.add(fpn)

        # validate that we considered every parameter
        param_dict = {pn: p for pn, p in self.named_parameters() if not pn.startswith("backbone")}
        inter_params = decay & no_decay
        union_params = decay | no_decay
        assert len(inter_params) == 0, "parameters %s made it into both decay/no_decay sets!" % (str(inter_params),)
        assert (
            len(param_dict.keys() - union_params) == 0
        ), "parameters %s were not separated into either decay/no_decay set!" % (str(param_dict.keys() - union_params),)

        # create the pytorch optimizer object
        optim_groups = [
            {
                "params": [param_dict[pn] for pn in sorted(list(decay))],
                "weight_decay": cfg["weight_decay"],
                "lr": cfg["lr"],
            },
            {"params": [param_dict[pn] for pn in sorted(list(no_decay))], "weight_decay": 0.0, "lr": cfg["lr"]},
        ]
        return optim_groups
