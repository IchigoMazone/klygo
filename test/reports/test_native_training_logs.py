"""Native artifact fixtures, missing metrics and coordinate-based aggregation."""

import json
from tempfile import TemporaryDirectory
import unittest
from klygo import files, reports


class TestNativeTrainingLogs(unittest.TestCase):
    def setUp(self):
        self.tmp = TemporaryDirectory()
        self.root = files.path(self.tmp.name)

    def tearDown(self):
        self.tmp.cleanup()

    def jsonl(self, name, rows):
        path = self.root / name
        files.mkdir(path.parent)
        with path.open("w", encoding="utf-8") as stream:
            stream.write("\n".join(json.dumps(row) for row in rows))

    def test_hf_sparse_step_logs_and_missing_time(self):
        files.save(self.root / "trainer_state.json", {"log_history": [
            {"step": 1, "loss": 3}, {"step": 3, "eval_map": .4}, {"step": 3, "eval_loss": 2},
            {"step": 4, "eval_map": .3}]}, verbose=False)
        run = reports.load(self.root, format="transformers")
        self.assertIsNone(run["best_epoch"])
        self.assertIsNone(run["total_time_s"])
        self.assertEqual(run["config"]["best_step"], 3)
        self.assertEqual(run["history"]["mAP50-95"], [None, .4, .3])
        self.assertEqual(run["history"]["val/loss"], [None, 2, None])

    def test_detectron_and_mmdet_scales_are_explicit(self):
        self.jsonl("metrics.json", [{"iteration": 10, "bbox/AP": 45, "bbox/AP50": 60}])
        self.jsonl("vis_data/scalars.json", [{"iter": 10, "coco/bbox_mAP": .45}])
        d2 = reports.load(self.root, format="detectron2")
        mm = reports.load(self.root, format="mmdet")
        self.assertEqual(d2["best_metrics"]["mAP50-95"], .45)
        self.assertEqual(mm["best_metrics"]["mAP50-95"], .45)
        with self.assertRaisesRegex(ValueError, "evaluation_protocol"):
            reports.aggregate_runs({"a": [d2], "b": [mm]}, compare_pair=("a", "b"))

    def test_mmdet_combines_timestamped_native_resume_logs(self):
        self.jsonl("20261208_120000/vis_data/scalars.json", [{"epoch":1,"iter":2,"coco/bbox_mAP":.2}])
        self.jsonl("20261208_120100/vis_data/scalars.json", [{"epoch":2,"iter":4,"coco/bbox_mAP":.3}])
        run=reports.load(self.root,format="mmdet")
        self.assertEqual(run["history"]["epoch"],[1,2])
        self.assertEqual(run["history"]["mAP50-95"],[.2,.3])
        self.assertEqual(run["best_epoch"],2)

    def test_csv_missing_min_loss_f1_and_real_epoch_alignment(self):
        first = self.root / "first"
        second = self.root / "second"
        for root, epochs in ((first, [0, 2]), (second, [1, 2])):
            files.mkdir(root)
            files.save(root / "results.csv", [{"epoch": ep, "val_loss": 3-ep, "precision": "", "recall": .5} for ep in epochs], verbose=False)
        a = reports.load(first, format="torch", best="val/loss")
        b = reports.load(second, format="torch", best="val/loss")
        self.assertNotIn("f1", a["best_metrics"])
        self.assertIsNone(a["history"]["precision"][0])
        self.assertEqual(a["best_epoch"], 2)
        result = reports.aggregate_runs({"group": [a,b]}, metric_names=("val/loss",))
        group = result["groups"]["group"]
        self.assertEqual(group["history_mean"]["epoch"], [0,1,2])
        self.assertEqual(group["history_mean"]["val/loss"], [3,2,1])
        self.assertEqual(group["history_n_valid"]["val/loss"], [1,1,2])
        self.assertIsNone(result["table"][0]["time_mean_s"])

    def test_rfdetr_lightning_csv_preserves_sparse_metrics_and_invalid_values(self):
        files.save(self.root/"metrics.csv", [
            {"epoch":0,"step":1,"val/mAP_50_95":.4,"train/loss":""},
            {"epoch":0,"step":2,"val/mAP_50_95":"","train/loss":3},
            {"epoch":1,"step":3,"val/mAP_50_95":.5,"train/loss":""},
            {"epoch":1,"step":4,"val/mAP_50_95":"nan","train/loss":2},
        ], verbose=False)
        run=reports.load(self.root,format="rfdetr")
        self.assertEqual(run["history"]["epoch"],[1,2])
        self.assertEqual(run["history"]["mAP50-95"],[.4,None])
        self.assertEqual(run["history"]["train/loss"],[3,2])
        self.assertEqual(run["best_epoch"],1)

    def test_native_sg_and_tf_metric_tags(self):
        from torch.utils.tensorboard import SummaryWriter
        for format, values in (("super_gradients", {"valid_map@0.50":.4,"train_ppyoloeloss/loss":2.}),
                               ("tensorflow", {"Loss/total_loss":3.})):
            with SummaryWriter(str(self.root/format)) as writer:
                for tag,value in values.items(): writer.add_scalar(tag,value,1)
            run=reports.load(self.root/format,format=format)
            self.assertEqual(run["best_metrics"]["train/loss"],2 if format=="super_gradients" else 3)
            if format=="super_gradients": self.assertAlmostEqual(run["best_metrics"]["mAP50"],.4)

    def test_native_tensorboard_and_csv_formats(self):
        from torch.utils.tensorboard import SummaryWriter
        for format,tag in (("super_gradients","mAP@0.50:0.95"),("tensorflow","DetectionBoxes_Precision/mAP")):
            root = self.root/format
            with SummaryWriter(str(root)) as writer:
                writer.add_text("configuration","native training configuration",0)
                if format == "super_gradients": writer.add_scalar("System/gpu.usage_percent",99,999)
                writer.add_scalar(tag,.4,1)
                writer.add_scalar(tag,.5,3)
            run = reports.load(root,format=format)
            self.assertEqual(run["history"]["step"],[1,3])
            self.assertIsNone(run["best_epoch"])
            self.assertAlmostEqual(run["best_metrics"]["mAP50-95"],.5)
        root = self.root/"keras"
        files.mkdir(root)
        files.save(root/"history.csv",[{"epoch":0,"val_loss":2},{"epoch":1,"val_loss":1}],verbose=False)
        run = reports.load(root,format="keras",best="val/loss")
        self.assertEqual(run["history"]["epoch"],[1,2])
        self.assertEqual(run["history"]["native_epoch"],[0,1])
        self.assertEqual(run["best_epoch"],2)
        rf = self.root/"rfdetr"
        self.jsonl("rfdetr/log.txt",[{"epoch":0,"test_coco_eval_bbox":[.3,.6]}])
        self.assertEqual(reports.load(rf,format="rfdetr")["best_metrics"]["mAP50"],.6)


if __name__ == "__main__":
    unittest.main()
