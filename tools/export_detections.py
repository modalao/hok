"""导出 18 类或 24 类检测 JSON，用于查看预测和生成时间轴字幕。

输出包含 meta 和 results，--threshold 用于过滤低置信度预测。
用 --config 显式指定配置，或从两套发布权重的目录名自动识别。
"""

import argparse
import json
import sys
from collections import defaultdict
from datetime import datetime
from pathlib import Path

_REPO = Path(__file__).resolve().parent.parent
if str(_REPO) not in sys.path:
    sys.path.insert(0, str(_REPO))

import torch
from torch.utils.data import Subset
from tqdm import tqdm
from mmengine.config import Config

from opentad.models import build_detector
from opentad.datasets import build_dataset, build_dataloader
from opentad.models.utils.post_processing import batched_nms

# hok NMS 口径（与 hok-actionformer-videomae 的 test_cfg 一致）
HOK_NMS = dict(
    use_soft_nms=True, sigma=0.3, max_seg_num=200, min_score=0.001,
    multiclass=True, voting_thresh=0.7,
)

# 实验目录名对应发布配置。
CONFIG_MAP = {
    "adatad_18cls_merged247_videomae_b_768x1_224_adapter": "configs/adatad/hok/hok_18cls.py",
    "adatad_24cls_first_person_videomae_b_768x1_224_adapter": "configs/adatad/hok/hok_24cls.py",
}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--checkpoint", type=Path, required=True, help="checkpoint 路径 (.pth)")
    p.add_argument("--config", type=Path, default=None, help="配置文件（默认从 checkpoint 目录自动推断）")
    p.add_argument("--threshold", "--thr", dest="threshold", type=float, default=0.3,
                   help="分数阈值，只输出 score>=阈值的框（默认 0.3）")
    p.add_argument("--videos", nargs="+", default=None, help="只推理指定的验证集视频 ID（默认全部验证视频）")
    p.add_argument("--output", "-o", type=Path, default=None, help="输出 json 路径（默认写到实验目录下自动命名）")
    p.add_argument("--gpu", type=int, default=0, help="GPU id（默认 0）")
    p.add_argument("--no-ema", action="store_true", help="用 state_dict 而非 state_dict_ema")
    return p.parse_args()


def resolve_config(checkpoint, config):
    if config is not None:
        return config
    # 从 checkpoint 路径向上找实验目录名
    for parent in checkpoint.parents:
        if parent.name in CONFIG_MAP:
            return _REPO / CONFIG_MAP[parent.name]
    raise SystemExit(
        f"无法从 checkpoint 目录自动推断 config，请用 --config 指定。已知实验目录：\n  "
        + "\n  ".join(CONFIG_MAP)
    )


def load_model_state(checkpoint, device, use_ema):
    ckpt = torch.load(str(checkpoint), map_location=device)
    if use_ema and "state_dict_ema" in ckpt:
        state, tag = ckpt["state_dict_ema"], "state_dict_ema"
    elif "state_dict" in ckpt:
        state, tag = ckpt["state_dict"], "state_dict"
    else:
        raise SystemExit("checkpoint 中没有 state_dict / state_dict_ema")
    # DDP 保存的权重带 module. 前缀，单卡加载时去掉
    state = {k[len("module."):] if k.startswith("module.") else k: v for k, v in state.items()}
    return state, tag, ckpt.get("epoch")


def apply_nms(result_dict, post_cfg):
    """滑窗聚合后按视频做 NMS（等价 test_engine.gather_ddp_results 里的 NMS 部分，去掉 DDP）。"""
    out = {}
    for vid, dets in result_dict.items():
        segments = torch.Tensor([d["segment"] for d in dets])
        scores = torch.Tensor([d["score"] for d in dets])
        class_idx, labels = [], []
        for d in dets:
            if d["label"] not in class_idx:
                class_idx.append(d["label"])
            labels.append(class_idx.index(d["label"]))
        labels = torch.Tensor(labels)
        segments, scores, labels = batched_nms(segments, scores, labels, **post_cfg.nms)
        out[vid] = [
            dict(segment=[round(s.item(), 2) for s in seg],
                 label=class_idx[int(l.item())],
                 score=round(sc.item(), 4))
            for seg, l, sc in zip(segments, labels, scores)
        ]
    return out


def segment_iou(a, b):
    s1, e1 = a
    s2, e2 = b
    inter = max(0.0, min(e1, e2) - max(s1, s2))
    union = (e1 - s1) + (e2 - s2) - inter
    return inter / union if union > 0 else 0.0


def compute_prf(gts, results_out, tiou=0.5):
    """贪心匹配算 precision / recall / f1（tIoU 阈值匹配，与评测口径一致）。"""
    gt_by = defaultdict(list)
    for vid, s, e, l in gts:
        gt_by[(vid, l)].append((s, e))
    matched, tp, fp = set(), 0, 0
    for vid, dets in results_out.items():
        for d in dets:
            l, s, e = d["label"], d["segment"][0], d["segment"][1]
            best, bi = -1, -1.0
            for gi, (gs, ge) in enumerate(gt_by.get((vid, l), [])):
                if (vid, l, gi) in matched:
                    continue
                ii = segment_iou((s, e), (gs, ge))
                if ii > bi:
                    bi, best = ii, gi
            if best >= 0 and bi >= tiou:
                matched.add((vid, l, best))
                tp += 1
            else:
                fp += 1
    n_gt = len(gts)
    precision = tp / (tp + fp) if tp + fp > 0 else 0.0
    recall = tp / n_gt if n_gt > 0 else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall > 0 else 0.0
    return precision, recall, f1


def main():
    args = parse_args()
    config_path = resolve_config(args.checkpoint, args.config)
    print(f"配置: {config_path}")
    print(f"Checkpoint: {args.checkpoint}")

    cfg = Config.fromfile(str(config_path))

    # 数据路径覆盖为 OpenTAD 内迁入的视频/标注（自包含，不依赖外部 hok 仓库）
    for split in cfg.dataset:
        d = cfg.dataset[split]
        d.ann_file = str(_REPO / Path(d.ann_file))
        d.class_map = str(_REPO / Path(d.class_map))
        d.data_path = str(_REPO / "data/hok/videos")

    # hok NMS 口径 + 滑窗
    cfg.post_processing.nms = HOK_NMS
    cfg.post_processing.sliding_window = True

    device = f"cuda:{args.gpu}"
    torch.cuda.set_device(args.gpu)

    # 完整检测权重包含视频骨干。
    cfg.model.backbone.custom.pretrain = None
    model = build_detector(cfg.model).to(device)
    state, tag, epoch = load_model_state(args.checkpoint, device, use_ema=not args.no_ema)
    model.load_state_dict(state)
    model.eval()
    print(f"加载权重: {tag} (epoch {epoch})")

    # 数据集 + 单卡 dataloader
    test_dataset = build_dataset(cfg.dataset.test)
    class_names = test_dataset.class_map
    inference_dataset = test_dataset
    if args.videos:
        requested = set(args.videos)
        available = {window[0] for window in test_dataset.data_list}
        missing = sorted(requested - available)
        if missing:
            raise SystemExit(f"验证集找不到指定视频：{', '.join(missing)}")
        indices = [i for i, window in enumerate(test_dataset.data_list) if window[0] in requested]
        inference_dataset = Subset(test_dataset, indices)
        print(f"只推理 {len(requested)} 个视频，共 {len(indices)} 个窗口")
    test_loader = build_dataloader(
        inference_dataset, rank=0, world_size=1, shuffle=False, drop_last=False,
        **cfg.solver.test,
    )

    # 推理
    use_amp = getattr(cfg.solver, "amp", False)
    result_dict = {}
    with torch.no_grad():
        for data_dict in tqdm(test_loader, desc="推理"):
            # 单卡推理：把 tensor 移到 GPU（metas 是 dict 列表，保留在 CPU）
            data_dict = {k: (v.to(device) if torch.is_tensor(v) else v)
                         for k, v in data_dict.items()}
            with torch.cuda.amp.autocast(dtype=torch.float16, enabled=use_amp):
                results = model(**data_dict, return_loss=False,
                                infer_cfg=cfg.inference, post_cfg=cfg.post_processing,
                                ext_cls=class_names)
            for k, v in results.items():
                result_dict.setdefault(k, []).extend(v)

    # NMS（滑窗聚合后按视频）
    result_dict = apply_nms(result_dict, cfg.post_processing)

    # GT（label -> id，类别名列表）
    gt_json = _REPO / Path(cfg.evaluation.ground_truth_filename)
    gt_db = json.load(open(gt_json, encoding="utf-8"))["database"]
    label2id = {name: index for index, name in enumerate(class_names)}

    # 选视频
    if args.videos:
        video_ids = args.videos
    else:
        video_ids = sorted(vid for vid, v in gt_db.items() if v["subset"] == "validation")

    gts = []
    for vid in video_ids:
        for a in gt_db[vid]["annotations"]:
            gts.append((vid, a["segment"][0], a["segment"][1], a["label"]))

    # 阈值过滤
    results_out, n_pred = {}, 0
    for vid in video_ids:
        kept = sorted([d for d in result_dict.get(vid, []) if d["score"] >= args.threshold],
                      key=lambda d: -d["score"])
        results_out[vid] = [
            {"segment": d["segment"], "label": d["label"],
             "label_id": label2id[d["label"]], "score": d["score"]}
            for d in kept
        ]
        n_pred += len(kept)

    precision, recall, f1 = compute_prf(gts, results_out, tiou=0.5)

    out = {
        "meta": {
            "description": f"AdaTAD 在王者荣耀测试集上的动作检测结果（score >= {args.threshold}）",
            "checkpoint": str(args.checkpoint),
            "config": str(config_path),
            "score_threshold": args.threshold,
            "matching_tiou": 0.5,
            "nms": HOK_NMS,
            "test_videos": len(video_ids),
            "gt_instances": len(gts),
            "predicted_instances": n_pred,
            "precision": round(precision, 4),
            "recall": round(recall, 4),
            "f1": round(f1, 4),
            "class_names": class_names,
            "generated_at": datetime.now().isoformat(timespec="seconds"),
        },
        "results": results_out,
    }

    out_path = args.output or (
        args.checkpoint.parents[2]
        / f"final_detections_{args.checkpoint.stem}_thr{args.threshold:.2f}.json"
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"\n完成：{len(video_ids)} 个视频，输出 {n_pred} 条检测")
    print(f"阈值 {args.threshold} 下 P={precision:.4f} R={recall:.4f} F1={f1:.4f}")
    print(f"已保存: {out_path}")


if __name__ == "__main__":
    main()
