import contextlib
import hashlib
import importlib.util
import io
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import tarfile
import zipfile
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))
spec = importlib.util.spec_from_file_location("robotwin_preparation", ROOT / "scripts/prepare_robotwin2.py")
preparation = importlib.util.module_from_spec(spec)
spec.loader.exec_module(preparation)
stage_spec = importlib.util.spec_from_file_location("robotwin_staging", ROOT / "scripts/stage_robotwin2.py")
staging = importlib.util.module_from_spec(stage_spec)
stage_spec.loader.exec_module(staging)
checkpoint_spec = importlib.util.spec_from_file_location("robotwin_checkpoint", ROOT / "scripts/stage_robotwin_checkpoint.py")
checkpoint = importlib.util.module_from_spec(checkpoint_spec)
checkpoint_spec.loader.exec_module(checkpoint)


class RoboTwinPreparationTests(unittest.TestCase):
    def test_plan_has_no_writes_or_network(self):
        lock = ROOT / "deployment/robotwin2/assets-lock.json"
        with patch.object(sys, "argv", ["prepare", "--lock", str(lock)]), \
                patch.object(Path, "write_text", side_effect=AssertionError("write")), \
                patch.object(preparation, "download_parallel", side_effect=AssertionError("network")), \
                contextlib.redirect_stdout(io.StringIO()) as output:
            preparation.main()
        plan = json.loads(output.getvalue())
        self.assertEqual(plan["total_download_bytes"], 27371414218)
        self.assertFalse(plan["oss_unpacked"])
        self.assertFalse(plan["writes"])

    def test_destination_paths_are_explicit_and_task_scoped(self):
        lock = json.loads((ROOT / "deployment/robotwin2/assets-lock.json").read_text())
        self.assertTrue(all(i["name"].endswith((".zip", ".tar.gz")) for i in lock["files"]))
        self.assertEqual(lock["asset_root"], "/mnt/oss/users/zyh/data/robotwin2")
        lock["checkpoint_root"] = "/mnt/data/share/checkpoints"
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            preparation.check_paths(lock)

    def test_publish_never_overwrites_and_retains_source(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source, target = root / "source", root / "destination"
            source.write_bytes(b"verified")
            item = {"size": 8, "sha256": hashlib.sha256(b"verified").hexdigest()}
            preparation.publish(source, target, item)
            self.assertEqual(target.read_bytes(), b"verified")
            self.assertTrue(source.exists())
            preparation.publish(source, target, item)
            target.write_bytes(b"user-owned")
            with self.assertRaisesRegex(ValueError, "overwrite"):
                preparation.publish(source, target, item)
            self.assertEqual(target.read_bytes(), b"user-owned")

    def test_verify_only_never_creates_scratch(self):
        lock = json.loads((ROOT / "deployment/robotwin2/assets-lock.json").read_text())
        with patch.object(preparation, "check_paths"), \
                patch.object(preparation, "scratch_identity", side_effect=AssertionError("write")), \
                patch.object(preparation, "targets", return_value=[(lock["files"][0], Path("/missing-robotwin-archive"))]):
            with self.assertRaisesRegex(ValueError, "Missing"):
                preparation.run(lock, endpoint="https://hf-mirror.com", workers=4, verify_only=True)

    def test_unknown_selection_is_an_error(self):
        result = subprocess.run([sys.executable, str(ROOT / "scripts/prepare_robotwin2.py"),
                                 "--only", "not-a-file"], capture_output=True, text=True)
        self.assertEqual(result.returncode, 2)
        self.assertIn("Unknown", result.stderr)

    def test_zip_checks_all_members_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "assets.zip"
            destination = root / "out"
            destination.mkdir()
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("objects/good", b"good")
                stream.writestr("objects/../../outside", b"bad")
            with self.assertRaisesRegex(ValueError, "Unsafe"):
                staging.unpack_asset(archive, destination, "objects")
            self.assertEqual(list(destination.iterdir()), [])

    def test_tar_rejects_escaping_symlink_before_writing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "source.tar.gz"
            destination = root / "out"
            destination.mkdir()
            with tarfile.open(archive, "w:gz") as stream:
                link = tarfile.TarInfo("repo/link")
                link.type = tarfile.SYMTYPE
                link.linkname = "../../outside"
                stream.addfile(link)
            with self.assertRaises(tarfile.FilterError):
                staging.unpack_source(archive, destination, "repo")
            self.assertEqual(list(destination.iterdir()), [])

    def test_local_zip_extraction_preserves_asset_root(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "objects.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("objects/item/model.json", b"{}")
            result = staging.unpack_asset(archive, root, "objects")
            self.assertEqual(result["entries"], 1)
            self.assertEqual((root / "objects/item/model.json").read_bytes(), b"{}")

    def test_other_xpolicylab_policies_are_not_extracted(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "source.tar.gz"
            with tarfile.open(archive, "w:gz") as stream:
                unwanted = tarfile.TarInfo("XPolicyLab-commit/policy/Other/data")
                unwanted.type = tarfile.SYMTYPE
                unwanted.linkname = "/another-persons/dataset"
                stream.addfile(unwanted)
                needed = tarfile.TarInfo("XPolicyLab-commit/policy/Pi_05/model.py")
                needed.size = 4
                stream.addfile(needed, io.BytesIO(b"pass"))
            staging.unpack_source(archive, root, "XPolicyLab-commit")
            self.assertFalse((root / "XPolicyLab-commit/policy/Other").exists())
            self.assertEqual((root / "XPolicyLab-commit/policy/Pi_05/model.py").read_bytes(), b"pass")

    def test_checkpoint_extracts_inference_only_and_rejects_escape(self):
        prefix = checkpoint.RUN_NAME + "/29999/"
        self.assertIsNone(checkpoint.selected_path(prefix + "train_state/optimizer/data"))
        self.assertEqual(checkpoint.selected_path(prefix + "params/_METADATA"),
                         Path(prefix + "params/_METADATA"))
        with self.assertRaisesRegex(ValueError, "Unsafe"):
            checkpoint.selected_path(prefix + "params/../../outside")
        with self.assertRaisesRegex(ValueError, "prefix"):
            checkpoint.selected_path("another-run/29999/params/data")

    def test_official_zip_macos_metadata_is_skipped(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            archive = root / "embodiments.zip"
            with zipfile.ZipFile(archive, "w") as stream:
                stream.writestr("embodiments/config.yml", b"robot")
                stream.writestr("__MACOSX/._embodiments", b"metadata")
                stream.writestr("embodiments/.DS_Store", b"metadata")
            staging.unpack_asset(archive, root, "embodiments")
            self.assertFalse((root / "__MACOSX").exists())
            self.assertFalse((root / "embodiments/.DS_Store").exists())
            self.assertEqual((root / "embodiments/config.yml").read_bytes(), b"robot")


if __name__ == "__main__":
    unittest.main()
