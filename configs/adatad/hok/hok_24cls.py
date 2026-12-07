_base_ = ["../../_base_/models/hok_videomae_b.py"]

train_ann_file = "data/hok/hok_24_first_person/annotations/hok_24_first_person.json"
ann_file = "data/hok/hok_24_merged/annotations/hok_24_merged.json"
class_map_file = "data/hok/hok_24_merged/annotations/category_idx.txt"

dataset = dict(
    train=dict(ann_file=train_ann_file, class_map=class_map_file),
    val=dict(ann_file=ann_file, class_map=class_map_file),
    test=dict(ann_file=ann_file, class_map=class_map_file),
)
evaluation = dict(ground_truth_filename=ann_file)
model = dict(rpn_head=dict(num_classes=24))
work_dir = "exps/hok/eval_24cls"
