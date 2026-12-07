import unittest
from types import SimpleNamespace

import torch
from torch import nn

from mmengine.config import Config
from opentad.models.detectors.actionformer import ActionFormer
from opentad.models.utils.post_processing import convert_to_seconds


class HeadSpy(nn.Module):
    def forward_train(self, x, masks, gt_segments, gt_labels, **kwargs):
        self.labels = gt_labels
        return {"cls_loss": x.sum() * 0}


class JointInferenceTest(unittest.TestCase):
    def detector(self, joint=True):
        model = ActionFormer.__new__(ActionFormer)
        nn.Module.__init__(model)
        model.max_seq_len, model.max_div_factor = 4, 1
        model.rpn_head = HeadSpy()
        model.point_head = SimpleNamespace(num_classes=6, point_label_indices=[0, 1, 4, 5, 2, 3],
                                           event_duration=1.0) if joint else None
        return model

    def test_global_class_mapping_seconds_and_padding(self):
        model = self.detector()
        logits = torch.full((1, 6, 4), -20.)
        logits[0, :, 1] = 5.
        logits[0, :, 3] = 10.  # padding must never create a point prediction
        mask = torch.tensor([[True, True, True, False]])
        meta = dict(fps=30., snippet_stride=4, offset_frames=0, window_start_frame=120, duration=20.)
        proposals, scores = model.merge_point_predictions(
            [torch.tensor([[0., 2.]])], [torch.ones(1, 18)], logits, mask, [meta])
        self.assertEqual(scores[0].shape, (7, 24))
        self.assertTrue(torch.equal(scores[0][0, :6], torch.zeros(6)))
        self.assertTrue(torch.equal(scores[0][0, 6:], torch.ones(18)))
        self.assertEqual(scores[0][1:].argmax(-1).tolist(), [0, 1, 4, 5, 2, 3])
        seconds = convert_to_seconds(proposals[0][1:].clone(), meta)
        torch.testing.assert_close(seconds[:, 0], torch.full((6,), 124 / 30))
        torch.testing.assert_close(seconds[:, 1] - seconds[:, 0], torch.ones(6))

    def test_no_points_from_fully_masked_window(self):
        model = self.detector()
        p, s = model.merge_point_predictions([torch.empty(0, 2)], [torch.empty(0, 18)],
                                             torch.zeros(1, 6, 4), torch.zeros(1, 4, dtype=torch.bool),
                                             [dict(fps=30, snippet_stride=4)])
        self.assertEqual(p[0].shape, (0, 2))
        self.assertEqual(s[0].shape, (0, 24))

    def test_single_head_training_preserves_labels(self):
        model = self.detector(joint=False)
        labels = [torch.tensor([0, 5, 6, 17, 23])]
        model.forward_train(torch.zeros(1, 2, 4), torch.ones(1, 4, dtype=torch.bool), [{}],
                            [torch.zeros(5, 2)], labels)
        self.assertIs(model.rpn_head.labels, labels)

    def test_joint_training_routes_only_segment_labels(self):
        model = self.detector()
        model.point_head.forward_train = lambda *a, **kw: {"point_cls_loss": torch.tensor(0.)}
        model.forward_train(torch.zeros(1, 2, 4), torch.ones(1, 4, dtype=torch.bool), [{}],
                            [torch.zeros(5, 2)], [torch.tensor([0, 5, 6, 17, 23])])
        self.assertEqual(model.rpn_head.labels[0].tolist(), [0, 11, 17])

    def test_hok_configs_evaluate_the_combined_validation_set(self):
        for num_classes in (18, 24):
            with self.subTest(num_classes=num_classes):
                cfg = Config.fromfile(f"configs/adatad/hok/hok_{num_classes}cls.py")
                merged = f"data/hok/hok_{num_classes}_merged/annotations/hok_{num_classes}_merged.json"
                self.assertEqual(cfg.dataset.val.ann_file, merged)
                self.assertEqual(cfg.dataset.test.ann_file, merged)
                self.assertEqual(cfg.evaluation.ground_truth_filename, merged)
                self.assertEqual(cfg.dataset.test.subset_name, "validation")
                self.assertEqual(cfg.model.rpn_head.num_classes, num_classes)
                self.assertIsNone(cfg.model.get("point_head"))


if __name__ == "__main__":
    unittest.main()
