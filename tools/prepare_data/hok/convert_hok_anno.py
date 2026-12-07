#!/usr/bin/env python3
"""将 hok-actionformer-videomae 的标注转换为 OpenTAD 的 THUMOS14 格式。

输入 (hok 仓库):
    data/processed/annotations/kpl_thumos14.json           24 类 (含 6 个线优/线劣点类别)
    data/processed/annotations/kpl_thumos14_segments.json  18 类 (去掉点类别)
    data/processed/video_manifest.json                     每个视频的真实帧数

输出 (OpenTAD 仓库):
    data/hok/hok_18/annotations/hok_18.json + category_idx.txt
    data/hok/hok_24/annotations/hok_24.json + category_idx.txt

转换内容:
    1. 补充 OpenTAD 需要的 `frame` 字段 (优先取 manifest 的 frame_count);
    2. subset 重命名: hok 的 validation -> training, test -> validation;
    3. 生成按字典序排序的 category_idx.txt 类别表。
"""
import argparse
import json
import os

OUT_ROOT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "..", "data", "hok")

TASKS = {
    18: "kpl_thumos14_segments.json",
    24: "kpl_thumos14.json",
}

# hok 用 validation/test 表示训练/测试；OpenTAD THUMOS 配置用 training/validation
SUBSET_MAP = {"validation": "training", "test": "validation"}


def convert(hok_root, ncls, src_name):
    src = os.path.join(hok_root, "data", "processed", "annotations", src_name)
    manifest_path = os.path.join(hok_root, "data", "processed", "video_manifest.json")

    with open(src, encoding="utf8") as f:
        database = json.load(f)["database"]
    with open(manifest_path, encoding="utf8") as f:
        manifest = json.load(f)

    new_db = {}
    for name, info in database.items():
        frame = manifest[name].get("frame_count") or int(round(info["duration"] * info["fps"]))
        new_db[name] = {
            "duration": info["duration"],
            "fps": info["fps"],
            "frame": frame,
            "subset": SUBSET_MAP[info["subset"]],
            "annotations": info["annotations"],
        }

    dst_dir = os.path.join(OUT_ROOT, f"hok_{ncls}", "annotations")
    os.makedirs(dst_dir, exist_ok=True)

    json_path = os.path.join(dst_dir, f"hok_{ncls}.json")
    with open(json_path, "w", encoding="utf8") as f:
        json.dump({"database": new_db}, f, ensure_ascii=False, indent=2)

    # 类别表 (与 OpenTAD 的 get_class_index 一致: 扫描全部标注并按字典序排序)
    labels = sorted({a["label"] for v in new_db.values() for a in v["annotations"]})
    assert len(labels) == ncls, f"期望 {ncls} 类, 实际 {len(labels)} 类"
    with open(os.path.join(dst_dir, "category_idx.txt"), "w", encoding="utf8") as f:
        f.write("\n".join(labels) + "\n")

    n_train = sum(1 for v in new_db.values() if v["subset"] == "training")
    n_val = sum(1 for v in new_db.values() if v["subset"] == "validation")
    print(f"[{ncls}cls] videos={len(new_db)} (train={n_train}, val={n_val}), classes={len(labels)}")
    print(f"  -> {json_path}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--source-root", required=True, help="旧标注工程的根目录")
    args = parser.parse_args()
    for ncls in sorted(TASKS):
        convert(args.source_root, ncls, TASKS[ncls])
