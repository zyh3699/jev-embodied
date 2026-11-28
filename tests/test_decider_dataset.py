"""Offline fixtures for the archived Decider dataset contract."""
import hashlib
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest

MODULE = Path(__file__).resolve().parents[1] / "experiments/decider_replan/validate_data.py"
SPEC = importlib.util.spec_from_file_location("decider_data_validation", MODULE)
validator = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(validator)


class DeciderDatasetTests(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.root = Path(self.tmp.name)
        (self.root / "images").mkdir()
        self.rows = {}
        for split in ("train", "validation", "test"):
            self.rows[split] = []
            for label in (0, 1):
                content = f"{split}-{label}".encode()
                image = f"images/{split}-{label}.jpg"
                (self.root / image).write_bytes(content)
                self.rows[split].append({"label": label, "weight": 1.0,
                    "image": image, "sha256": hashlib.sha256(content).hexdigest(),
                    "task_id": f"{split}_task_ep1", "task": f"Do {split} task"})
        self.save()

    def save(self):
        for split, rows in self.rows.items():
            (self.root / f"{split}.jsonl").write_text(
                "".join(json.dumps(row) + "\n" for row in rows), encoding="utf-8")

    def check(self, **kwargs):
        return validator.validate_dataset(self.root,
            expected_counts={"train": 2, "validation": 2, "test": 2}, **kwargs)

    def test_valid_metadata_and_image_hashes(self):
        self.assertEqual(self.check()["unique_image_hashes"], 6)
        self.assertTrue(self.check(verify_images=True)["image_bytes_verified"])

    def test_metadata_mode_does_not_require_images(self):
        (self.root / "images/train-0.jpg").unlink()
        self.assertEqual(self.check()["status"], "passed")
        with self.assertRaises(FileNotFoundError):
            self.check(verify_images=True)

    def test_duplicate_hash_rejected(self):
        self.rows["test"][0]["sha256"] = self.rows["train"][0]["sha256"]
        self.save()
        with self.assertRaisesRegex(ValueError, "duplicate"):
            self.check()

    def test_split_task_leakage_rejected(self):
        self.rows["test"][0]["task_id"] = "train_task_ep2"
        self.save()
        with self.assertRaisesRegex(ValueError, "overlapping family"):
            self.check()

    def test_image_path_escape_rejected(self):
        for path in ("../outside.jpg", "/tmp/outside.jpg", "images/../outside.jpg"):
            with self.subTest(path=path):
                self.rows["test"][0]["image"] = path
                self.save()
                with self.assertRaisesRegex(ValueError, "unsafe image path"):
                    self.check()

    def test_invalid_label_and_weight_rejected(self):
        for key, value in (("label", True), ("label", 2), ("weight", 0), ("weight", float("inf"))):
            with self.subTest(key=key, value=value):
                old = self.rows["test"][0][key]
                self.rows["test"][0][key] = value
                self.save()
                with self.assertRaises(ValueError):
                    self.check()
                self.rows["test"][0][key] = old

    def test_image_hash_mismatch_rejected(self):
        (self.root / "images/test-0.jpg").write_bytes(b"changed")
        with self.assertRaisesRegex(ValueError, "hash mismatch"):
            self.check(verify_images=True)

    def test_count_mismatch_rejected(self):
        self.rows["test"].pop()
        self.save()
        with self.assertRaisesRegex(ValueError, "balanced examples"):
            self.check()


if __name__ == "__main__":
    unittest.main()
