_base_ = ["../../_base_/models/hok_videomae_b.py"]

ann_file = "data/hok/hok_18_merged/annotations/hok_18_merged.json"
class_map_file = "data/hok/hok_18_merged/annotations/category_idx.txt"

dataset = dict(
    train=dict(ann_file=ann_file, class_map=class_map_file),
    val=dict(ann_file=ann_file, class_map=class_map_file),
    test=dict(ann_file=ann_file, class_map=class_map_file),
)
evaluation = dict(ground_truth_filename=ann_file)
model = dict(rpn_head=dict(num_classes=18))
work_dir = "exps/hok/eval_18cls"
