"""CPU-only regression checks for the offline source checkout preflight."""
import contextlib
import importlib.util
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch


ROOT = Path(__file__).resolve().parents[1]
SPEC = importlib.util.spec_from_file_location("repository_check", ROOT / "scripts/check_repository.py")
checker = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(checker)


def fixture(root):
    for relative in checker.REQUIRED_DIRECTORIES:
        (root / relative).mkdir(parents=True, exist_ok=True)
    for relative in checker.REQUIRED_FILES:
        target = root / relative
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text("{}" if target.suffix == ".json" else "", encoding="utf-8")
    catalog = {"schema_version": 1, "experiments": [{
        "id": "cpu-fixture", "title": "Offline fixture", "status": "test",
        "entrypoints": ["src/embodied_jev/cli.py"],
        "configs": ["benchmarks/robotwin2-full50.json"],
        "docs": ["docs/ROBOTWIN2_RESEARCH_DLC.md"],
    }]}
    (root / checker.CATALOG).write_text(json.dumps(catalog), encoding="utf-8")
    return catalog


class RepositoryStructureTests(unittest.TestCase):
    def test_current_checkout_satisfies_offline_contract(self):
        report = checker.check_repository(ROOT)
        self.assertTrue(report["ok"], json.dumps(report, indent=2))
        self.assertGreater(report["checked"]["experiments"], 0)
        self.assertGreater(report["checked"]["python_files"], 0)

    def test_minimal_fixture_and_json_cli_are_read_only(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()}
            output = io.StringIO()
            with contextlib.redirect_stdout(output):
                status = checker.main(["--root", str(root), "--json"])
            self.assertEqual(status, 0)
            self.assertTrue(json.loads(output.getvalue())["ok"])
            self.assertEqual(before, {p.relative_to(root): p.read_bytes() for p in root.rglob("*") if p.is_file()})

    def test_missing_packager_input_is_detected(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            missing = "docs/results/robotwin2-full50-preparation-20261021/dlc-job.json"
            (root / missing).unlink()
            report = checker.check_repository(root)
            self.assertFalse(report["ok"])
            self.assertTrue(any(error["path"] == missing for error in report["errors"]))

    def test_catalog_requires_schema_fields_unique_ids_and_existing_files(self):
        mutations = (
            lambda c: c.clear(),
            lambda c: c.update(schema_version=True),
            lambda c: c["experiments"][0].pop("status"),
            lambda c: c["experiments"].append(dict(c["experiments"][0])),
            lambda c: c["experiments"][0].update(configs="benchmarks/robotwin2-full50.json"),
            lambda c: c["experiments"][0].update(entrypoints=["scripts/missing.py"]),
        )
        for mutate in mutations:
            with self.subTest(mutation=mutate), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                catalog = fixture(root)
                mutate(catalog)
                (root / checker.CATALOG).write_text(json.dumps(catalog))
                self.assertFalse(checker.check_repository(root)["ok"])

    def test_catalog_rejects_escape_absolute_private_and_ambiguous_paths(self):
        for reference in ("../outside.py", "/tmp/outside.py", "scripts/../README.md",
                          "scripts//example.py", "scripts/./example.py", "C:/outside.py",
                          "scripts\\example.py", ".ssh/config", ".env", "runs/result.json"):
            with self.subTest(reference=reference), tempfile.TemporaryDirectory() as temporary:
                root = Path(temporary)
                catalog = fixture(root)
                catalog["experiments"][0]["entrypoints"] = [reference]
                (root / checker.CATALOG).write_text(json.dumps(catalog))
                report = checker.check_repository(root)
                self.assertTrue(any(error["kind"] == "catalog_path" for error in report["errors"]))

    def test_catalog_rejects_symlinks_without_reading_the_target(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary) / "repo"
            catalog = fixture(root)
            outside = Path(temporary) / "outside.py"
            outside.write_text("this is not python")
            (root / "scripts/link.py").symlink_to(outside)
            catalog["experiments"][0]["entrypoints"] = ["scripts/link.py"]
            (root / checker.CATALOG).write_text(json.dumps(catalog))
            report = checker.check_repository(root)
            self.assertFalse(report["ok"])
            self.assertFalse(any(error["kind"] == "python" for error in report["errors"]))

    def test_python_syntax_is_checked_without_importing_dependencies_or_executing(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            source = root / "scripts/never_execute.py"
            source.write_text("import missing_gpu_dependency\nraise RuntimeError('must not execute')\n")
            self.assertTrue(checker.check_repository(root)["ok"])
            source.write_text("def broken(:\n")
            self.assertTrue(any(error["kind"] == "python" for error in checker.check_repository(root)["errors"]))

    def test_invalid_config_json_is_detected_without_echoing_content(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            (root / "deployment/invalid.json").write_text('{"private-value": invalid}')
            report = checker.check_repository(root)
            self.assertTrue(any(error["kind"] == "json" for error in report["errors"]))
            self.assertNotIn("private-value", json.dumps(report))

    def test_secret_scan_reports_only_the_filename_not_the_matched_value(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            # Split fixture construction keeps this test source free of a credential literal.
            token = "ghp" + "_" + "A" * 36
            (root / "docs/private-example.md").write_text("token = " + token)
            report = checker.check_repository(root)
            self.assertFalse(report["ok"])
            self.assertEqual([error["path"] for error in report["errors"] if error["kind"] == "secret"],
                             ["docs/private-example.md"])
            self.assertNotIn(token, json.dumps(report))

    def test_runtime_archives_history_and_large_html_are_not_read(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            fixture(root)
            omitted = (".venv/invalid.py", "runs/invalid.py", "scripts/__pycache__/invalid.py",
                       "experiments/data/invalid.py", "experiments/logs/invalid.py",
                       ".ssh/invalid.py", "docs/results/unrelated/invalid.py", "docs/runtime.tar.gz")
            for relative in omitted:
                path = root / relative
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text("invalid source (")
            html = root / "docs/large.html"
            html.write_text("x" * 129)
            original_scan = checker.scan_text
            def checked_scan(path):
                self.assertNotEqual(path, html)
                return original_scan(path)
            with patch.object(checker, "MAX_SCAN_BYTES", 128), patch.object(checker, "scan_text", checked_scan):
                report = checker.check_repository(root)
            self.assertTrue(report["ok"], report)
            self.assertIn("docs/large.html", report["skipped_large_text"])


if __name__ == "__main__":
    unittest.main()
