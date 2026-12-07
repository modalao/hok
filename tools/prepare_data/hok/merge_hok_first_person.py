#!/usr/bin/env python3
"""Build old + new first-person datasets from the validated full merge.

Run merge_hok_new.py first if the full merged annotations do not exist.
Preserve both input splits, normalized label IDs and the existing boundary repair.
"""
from collections import Counter

from merge_hok_new import DATA, NEW, ROOT, digest, read_json, save_json, save_new, validate


def main():
    mapping_path = NEW / "hok_18_247_video_mapping.json"
    entries = read_json(mapping_path)
    mapping = {item["video_id"]: item for item in entries}
    assert len(mapping) == len(entries), "Duplicate video mapping"
    assert {v["perspective"] for v in entries} == {"observer", "mid_first_person"}
    keep = {k for k, v in mapping.items() if v["perspective"] == "mid_first_person"}
    report = {"perspective": "mid_first_person", "subset_policy": "preserve input splits",
              "old_video_perspective": "first person, supplied by dataset owner",
              "source_sha256": {str(mapping_path.relative_to(ROOT)): digest(mapping_path)},
              "new_videos_by_perspective_and_subset": {
                  perspective: dict(Counter(v["subset"] for v in entries
                                            if v["perspective"] == perspective))
                  for perspective in ("mid_first_person", "observer")}, "datasets": {}}
    for classes in (18, 24):
        source = DATA / f"hok_{classes}_merged/annotations/hok_{classes}_merged.json"
        old_path = DATA / f"hok_{classes}/annotations/hok_{classes}.json"
        class_path = DATA / f"hok_{classes}/annotations/category_idx.txt"
        new_path = NEW / f"hok_{classes}_247.json"
        for path in (source, old_path, class_path, new_path):
            report["source_sha256"][str(path.relative_to(ROOT))] = digest(path)
        merged = read_json(source)["database"]
        old = read_json(old_path)["database"]
        new = read_json(new_path)["database"]
        assert set(new) == set(mapping)
        assert not set(old) & set(new)
        assert set(merged) == set(old) | set(new)
        assert all(merged[k]["subset"] == mapping[k]["subset"] for k in new)
        assert all(merged[k]["subset"] == old[k]["subset"] for k in old)
        database = {k: v for k, v in merged.items() if k in old or k in keep}
        labels = class_path.read_text(encoding="utf-8").splitlines()
        # Reject stale/partial merged exports, including the former event-only 24-class export.
        for name, video in database.items():
            original = old[name] if name in old else new[name]
            assert all(video[key] == original[key] for key in ("subset", "duration", "fps", "frame"))
            expected = Counter((a["label"], a["segment"][0],
                                min(a["segment"][1], video["duration"]))
                               for a in original["annotations"])
            actual = Counter((a["label"], *a["segment"]) for a in video["annotations"])
            assert actual == expected, ("Merged annotations differ from source", name)
        validate(database, labels)
        for name, video in database.items():
            assert (DATA / "videos" / f"{name}.mp4").is_file(), name
            assert all(a["label_id"] == labels.index(a["label"]) for a in video["annotations"])
        directory = DATA / f"hok_{classes}_first_person/annotations"
        save_json(directory / f"hok_{classes}_first_person.json", {"database": database})
        save_new(directory / "category_idx.txt", class_path.read_text(encoding="utf-8"))
        subsets = {}
        for subset in ("training", "validation"):
            videos = {k: v for k, v in database.items() if v["subset"] == subset}
            subsets[subset] = {
                "videos": len(videos), "old_videos": sum(k in old for k in videos),
                "new_first_person_videos": sum(k in keep for k in videos),
                "annotations": sum(len(v["annotations"]) for v in videos.values()),
                "annotations_by_label": dict(Counter(a["label"] for v in videos.values()
                                                       for a in v["annotations"]))}
        report["datasets"][str(classes)] = subsets
    assert all(digest(ROOT / path) == sha for path, sha in report["source_sha256"].items())
    save_json(DATA / "merge_first_person_report.json", report)
    import json
    print(json.dumps(report["datasets"], ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
