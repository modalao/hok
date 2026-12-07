#!/usr/bin/env python3
"""Append the 247-video release without changing any original annotations.

Run from any directory: python tools/prepare_data/hok/merge_hok_new.py
Existing output files are accepted only when their bytes match exactly.
Use --update-24 once to replace the previous partial 24-class merged output,
keeping a backup. Original annotations and the 18-class output stay protected.
"""
import argparse
import copy
import hashlib
import json
import math
import shutil
import zipfile
from collections import Counter
from pathlib import Path


ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data/hok"
NEW = ROOT / "kpl_new_video"


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def stream_digest(stream):
    checksum = hashlib.sha256()
    for block in iter(lambda: stream.read(1024 * 1024), b""):
        checksum.update(block)
    return checksum.hexdigest()


def digest(path):
    with path.open("rb") as stream:
        return stream_digest(stream)


def save_new(path, content, update=False):
    content = content.encode("utf-8")
    if path.exists():
        if path.read_bytes() != content:
            if update:
                backup = path.with_name(path.stem + ".before_full24" + path.suffix)
                save_new(backup, path.read_text(encoding="utf-8"))
                temporary = path.with_suffix(path.suffix + ".partial")
                with temporary.open("xb") as stream:
                    stream.write(content)
                temporary.replace(path)
                return
            raise ValueError(f"Refusing to overwrite different existing file: {path}")
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("xb") as stream:
        stream.write(content)


def save_json(path, value, update=False):
    save_new(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n", update=update)


def validate(database, labels):
    for name, video in database.items():
        assert Path(name).name == name and "\\" not in name, name
        assert video["subset"] in ("training", "validation"), name
        assert math.isfinite(video["duration"]) and video["duration"] > 0, name
        assert math.isfinite(video["fps"]) and video["fps"] > 0, name
        assert isinstance(video["frame"], int) and video["frame"] > 0, name
        for annotation in video["annotations"]:
            assert annotation["label"] in labels, (name, annotation)
            start, end = annotation["segment"]
            assert 0 <= start < end <= video["duration"], (name, annotation)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--update-24", action="store_true",
                        help="Back up and replace only the derived 24-class JSON and merge report")
    args = parser.parse_args()
    sources = [NEW / "hok_18_247.json", NEW / "hok_18_247_video_mapping.json",
               NEW / "hok_18_247_summary.json", NEW / "hok_24_247.json",
               NEW / "hok_24_247_summary.json", DATA / "video_manifest.json"]
    for classes in (18, 24):
        sources.extend((DATA / f"hok_{classes}/annotations/hok_{classes}.json",
                        DATA / f"hok_{classes}/annotations/category_idx.txt"))
    before = {str(p.relative_to(ROOT)): digest(p) for p in sources}
    new_db = read_json(NEW / "hok_18_247.json")["database"]
    mapping = {item["video_id"]: item for item in read_json(NEW / "hok_18_247_video_mapping.json")}
    assert set(mapping) == set(new_db)
    assert all(mapping[k]["subset"] == v["subset"] for k, v in new_db.items())
    summary = read_json(NEW / "hok_18_247_summary.json")
    assert len(new_db) == summary["videos"]
    assert sum(len(v["annotations"]) for v in new_db.values()) == summary["annotations"]
    new_by_class = {18: new_db, 24: read_json(NEW / "hok_24_247.json")["database"]}
    summary24 = read_json(NEW / "hok_24_247_summary.json")
    assert set(new_by_class[24]) == set(new_db)
    assert len(new_by_class[24]) == summary24["videos"]
    assert sum(len(v["annotations"]) for v in new_by_class[24].values()) == summary24["annotations"]
    event_labels = set(summary["label_mapping"])
    for name, video in new_by_class[24].items():
        assert all(video[k] == new_db[name][k] for k in ("duration", "fps", "frame", "subset")), name
        event_key = lambda a: (a["label"], tuple(a["segment"]))
        assert Counter(event_key(a) for a in video["annotations"] if a["label"] in event_labels) == Counter(
            event_key(a) for a in new_db[name]["annotations"]), name
    products = {}
    repairs = []
    conversions = {}
    for classes in (18, 24):
        old_dir = DATA / f"hok_{classes}/annotations"
        labels = (old_dir / "category_idx.txt").read_text(encoding="utf-8").splitlines()
        assert len(labels) == len(set(labels)) == classes
        old_db = read_json(old_dir / f"hok_{classes}.json")["database"]
        assert not (set(old_db) & set(new_db)), "Video ID collision"
        for name, video in old_db.items():
            for annotation in video["annotations"]:
                start, end = annotation["segment"]
                if 0 <= start < video["duration"] < end:
                    repairs.append(dict(classes=classes, video_id=name,
                                        label=annotation["label"], original_segment=[start, end],
                                        merged_segment=[start, video["duration"]]))
                    annotation["segment"] = [start, video["duration"]]
        validate(old_db, labels)
        validate(new_by_class[classes], labels)
        conversions[str(classes)] = [
            dict(label=label, source_label_id=source_id, merged_label_id=labels.index(label))
            for label, source_id in sorted({(a["label"], a["label_id"])
                                            for v in new_by_class[classes].values()
                                            for a in v["annotations"]})]
        merged = copy.deepcopy({**old_db, **new_by_class[classes]})
        # The loader uses label strings + category_idx.txt, not the source label_id.
        # Normalize both sources in the NEW file so external consumers agree too.
        for video in merged.values():
            for annotation in video["annotations"]:
                annotation["label_id"] = labels.index(annotation["label"])
        products[classes] = (merged, labels)

    videos = DATA / "videos"
    old_ids = set().union(*(set(db) - set(new_db) for db, _ in products.values()))
    assert all((videos / f"{name}.mp4").is_file() for name in old_ids)
    # Use archive basenames as data, never as extraction paths.
    with zipfile.ZipFile(NEW / "videos_224.zip") as archive:
        entries = {Path(info.filename).stem: info for info in archive.infolist()
                   if not info.is_dir() and Path(info.filename).suffix.lower() == ".mp4"}
        assert len(entries) == len(archive.infolist()) == len(new_db)
        assert set(entries) == set(new_db), "Archive/annotation mismatch"
        for name, info in entries.items():
            target = videos / f"{name}.mp4"
            if target.exists():
                with archive.open(info) as stream:
                    expected = stream_digest(stream)
                assert digest(target) == expected, f"Video collision: {target}"
                continue
            temporary = target.with_suffix(".mp4.partial")
            try:
                with archive.open(info) as source, temporary.open("xb") as output:
                    shutil.copyfileobj(source, output)
                assert temporary.stat().st_size == info.file_size
                temporary.rename(target)
            finally:
                temporary.unlink(missing_ok=True)

    report = {"source_sha256": before, "new_videos": len(new_db),
              "new_annotations": summary["annotations"],
              "new_annotations_by_class": {"18": summary["annotations"], "24": summary24["annotations"]},
              "new_label_id_conversions": conversions,
              "video_directory": "data/hok/videos",
              "label_id_policy": "zero-based index in each unchanged category_idx.txt",
              "subset_policy": "preserve training/validation from both input annotations",
              "new_video_lane_annotations": "provided by hok_24_247.json; merged by label name",
              "segment_repairs_in_merged_only": repairs,
              "datasets": {}}
    for classes, (database, labels) in products.items():
        output_dir = DATA / f"hok_{classes}_merged/annotations"
        save_json(output_dir / f"hok_{classes}_merged.json", {"database": database},
                  update=args.update_24 and classes == 24)
        save_new(output_dir / "category_idx.txt", "\n".join(labels) + "\n")
        report["datasets"][str(classes)] = {
            "videos": len(database),
            "subsets": dict(Counter(v["subset"] for v in database.values())),
            "annotations": sum(len(v["annotations"]) for v in database.values()),
            "annotations_by_label": dict(Counter(a["label"] for v in database.values()
                                                 for a in v["annotations"])),
        }
    assert all(digest(ROOT / name) == sha for name, sha in before.items())
    save_json(DATA / "merge_247_report.json", report, update=args.update_24)
    print(json.dumps(report["datasets"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
