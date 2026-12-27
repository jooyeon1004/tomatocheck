"""Offline checks with fake Firestore and YOLO objects. No network, GPU or hardware."""
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

import firestore_sync as sync
import tomato_model as model


def sample():
    obj = sync.TomatoProjectConnector("Zone_A")
    obj.collect_data(["ripe", "half_ripe", "sunscald"])
    return obj


class TestAggregation(unittest.TestCase):
    def test_five_samples(self):
        self.assertEqual(sync.simulate(), {
            "zone": "Zone_A", "stats": {"ripe": 5, "unripe": 5,
                "infectious_disease": 5, "non_infectious_disease": 0},
            "total_count": 15, "health_score": 66.67})

    def test_all_classes(self):
        z = sync.TomatoProjectConnector("Zone_B")
        z.collect_data(list(sync.CLASS_MAPPING))
        self.assertEqual(z.summary()["stats"], {"ripe": 1, "unripe": 2,
            "infectious_disease": 4, "non_infectious_disease": 3})
        self.assertEqual(z.summary()["health_score"], 30.0)

    def test_empty_and_unknown(self):
        z, db = sync.TomatoProjectConnector("Zone_A"), Mock()
        self.assertIsNone(z.aggregate_and_upload(db))
        z.collect_data(["unknown"])
        self.assertIsNone(z.aggregate_and_upload(db))
        self.assertEqual(z.unknown["unknown"], 1)
        db.batch.assert_not_called()
        z.collect_data(["ripe"])
        self.assertEqual(z.summary()["health_score"], 100)

    def test_zones(self):
        first, second = sample(), sync.TomatoProjectConnector("Zone_B")
        second.collect_data(["mold"])
        self.assertEqual(first.summary()["total_count"], 3)
        self.assertEqual(second.summary()["health_score"], 0)

    def test_bad_inputs(self):
        with self.assertRaises(ValueError):
            sync.TomatoProjectConnector("zone/name")
        with self.assertRaises(TypeError):
            sample().collect_data("ripe")

    @patch("firestore_sync.server_time", return_value="server")
    def test_batch(self, _):
        obj, db = sample(), Mock()
        ref = db.collection.return_value.document.return_value
        batch = db.batch.return_value
        obj.aggregate_and_upload(db)
        db.collection.assert_called_once_with("farm_data")
        db.collection.return_value.document.assert_called_once_with("Zone_A")
        ref.collection.assert_called_once_with("history")
        self.assertEqual(batch.set.call_count, 2)
        first, second = batch.set.call_args_list
        self.assertIs(first.args[0], ref)
        self.assertTrue(first.kwargs["merge"])
        self.assertIs(second.args[0], ref.collection.return_value.document.return_value)
        self.assertEqual(first.args[1], second.args[1])
        self.assertEqual(first.args[1]["last_updated"], "server")
        batch.commit.assert_called_once()
        self.assertIsNone(obj.summary())

    @patch("firestore_sync.server_time", return_value="server")
    def test_retry(self, _):
        z, db = sample(), Mock()
        db.batch.return_value.commit.side_effect = [RuntimeError("offline"), None]
        with self.assertRaises(RuntimeError):
            z.aggregate_and_upload(db)
        self.assertEqual(z.summary()["total_count"], 3)
        with self.assertRaises(RuntimeError):
            z.collect_data(["ripe"])
        z.aggregate_and_upload(db)
        ids = db.collection.return_value.document.return_value.collection.return_value.document
        self.assertEqual(ids.call_args_list[0], ids.call_args_list[1])

    def test_read_only(self):
        db = Mock()
        sync.check_connection(db)
        ref = db.collection.return_value.document.return_value
        ref.get.assert_called_once()
        ref.set.assert_not_called()

    def test_stop(self):
        for fields in (sync.command_fields("FORWARD", 80, False),
                       sync.command_fields("STOP", 80)):
            self.assertEqual((fields["command"], fields["speed"]), ("STOP", 0))
        for speed in (-1, 101, True):
            with self.assertRaises(ValueError):
                sync.command_fields("FORWARD", speed)

    @patch("firestore_sync.server_time", return_value="server")
    def test_robot_mock_only(self, _):
        db = Mock()
        robot = sync.RobotController(db, "demo_robot")
        robot.initialize_robot()
        robot.send_command("FORWARD", 80)
        db.collection.assert_called_once_with("tank_control")
        self.assertFalse(robot.doc_ref.set.call_args.args[0]["power"])
        self.assertEqual(robot.doc_ref.update.call_args.args[0]["speed"], 80)


class TestModel(unittest.TestCase):
    def test_missing_files(self):
        with tempfile.TemporaryDirectory() as folder:
            with self.assertRaises(FileNotFoundError):
                model.train_tomato_model(Path(folder) / "missing.yaml")
            with self.assertRaises(FileNotFoundError):
                model.export_to_onnx(Path(folder) / "missing.pt")

    def test_training_and_export_options(self):
        fake = Mock()
        with tempfile.TemporaryDirectory() as folder, patch.dict(sys.modules, {"ultralytics": fake}):
            data, pt, onnx = [Path(folder).resolve() / name for name in
                              ("tomato.yaml", "best.pt", "best.onnx")]
            for path in (data, pt, onnx):
                path.touch()
            yolo = fake.YOLO.return_value
            yolo.trainer.best = pt
            yolo.export.return_value = str(onnx)
            weights = model.train_tomato_model(data)
            fake.YOLO.assert_called_once_with("yolov8n.pt")
            self.assertEqual(yolo.train.call_args.kwargs["epochs"], 100)
            self.assertEqual(yolo.train.call_args.kwargs["batch"], 16)
            self.assertEqual(model.export_to_onnx(weights), onnx)
            fake.YOLO.assert_called_with(str(pt))
            yolo.export.assert_called_once_with(format="onnx", imgsz=640, dynamic=False, opset=12)


if __name__ == "__main__":
    unittest.main()
