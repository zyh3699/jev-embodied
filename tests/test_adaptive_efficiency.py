import argparse
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from PIL import Image

from embodied_jev.adaptive_codec import compact_gate_state, serialize_gate_state
from embodied_jev.adaptive_policy import ActionQueue, public_state, sparse_gate_due
from embodied_jev.adaptive_compare import (add_arguments, gate_inputs, gate_settings,
                                          run_episode, summarize, warmup_models, PROTOCOL_V2)
from test_adaptive import observation, FakeGate, FakePi, FakeWorker


def args_for(**overrides):
    parser = argparse.ArgumentParser()
    add_arguments(parser)
    args = parser.parse_args(["--manifest", "unused", "--output", "unused", "--worker-python", "unused"])
    vars(args).update(max_steps=50, settle_steps=0, timeout=30, **overrides)
    return args


class TenStepPi(FakePi):
    def infer(self, observation):
        return [[.012345678901, 0, 0, .0000012345678, 0, 0, -1] for _ in range(10)], 1., {}


class LongerWorker(FakeWorker):
    def request(self, request, **kwargs):
        packet = super().request(request, **kwargs)
        packet["success"] = self.step >= 45
        return packet


class ModerateGate(FakeGate):
    def choose(self, state, image):
        answer = super().choose(state, image)
        answer.update(probabilities={"continue": .6, "replan": .4},
                      evidence_probabilities={"sufficient": .72, "uncertain": .28})
        return answer


class EfficiencyTests(unittest.TestCase):
    def test_compaction_keeps_all_evidence_and_never_mutates_executed_actions(self):
        queue = ActionQueue(20)
        actions = [[.012345678901, 0, 0, .0000012345678, 0, 0, -1] for _ in range(10)]
        queue.replace(actions)
        queue.take(5)
        recent = [{"action": actions[0], "state_delta": [.000000123456789] * 8}] * 5
        state = public_state(observation(), observation(5), queue, 5, recent)
        before = copy.deepcopy(state)
        compact = compact_gate_state(state)
        self.assertEqual(state, before)
        self.assertEqual(queue.peek(5), actions[5:])
        self.assertEqual(set(state) - set(compact), set())
        self.assertEqual(compact["recent_row_fields"], ["action", "state_delta"])
        self.assertEqual(compact["next_actions"][0][3], .000001235)
        self.assertEqual(compact["recent_executed_actions"][0][1][0], .0000001235)
        self.assertLess(len(serialize_gate_state(compact, "compact-v2")), len(serialize_gate_state(state)))
        self.assertNotIn("success", compact)
        self.assertNotIn("private_object_pose", compact)

    def test_serialization_preserves_legacy_whitespace_and_rejects_unknown_format_and_nan(self):
        state = {"state": [1., 2.]}
        self.assertEqual(serialize_gate_state(state), json.dumps(state, allow_nan=False, ensure_ascii=False))
        with self.assertRaises(ValueError):
            serialize_gate_state(state, "unknown")
        with self.assertRaises(ValueError):
            compact_gate_state({"bad": float("nan")})

    def test_schedule_spans_generations_and_audits_the_first_opportunity(self):
        self.assertEqual([i for i in range(18) if sparse_gate_due(i, 8)], [0, 8, 16])
        for opportunity, interval in ((-1, 8), (0, 0), (True, 8), (0, True)):
            with self.assertRaises(ValueError):
                sparse_gate_due(opportunity, interval)

    def test_variants_change_one_factor_at_a_time(self):
        args = args_for()
        legacy = gate_settings(args, "pi05-decider")
        relaxed = gate_settings(args, "pi05-decider-relaxed")
        compact = gate_settings(args, "pi05-decider-compact")
        self.assertEqual((legacy["continue_threshold"], legacy["evidence_threshold"]), (.8, .8))
        self.assertEqual((relaxed["continue_threshold"], relaxed["evidence_threshold"]), (.55, .65))
        self.assertFalse(relaxed["compact"])
        self.assertEqual({k: v for k, v in compact.items() if k not in {"compact", "tile"}},
                         {k: v for k, v in relaxed.items() if k not in {"compact", "tile"}})

    def test_both_cameras_and_both_times_remain_in_compact_image(self):
        queue = ActionQueue(10)
        queue.replace([[0.] * 7] * 10)
        queue.take(5)
        state, pixels = gate_inputs(observation(), observation(5), queue, [], 5,
                                   gate_settings(args_for(), "pi05-decider-compact"))
        self.assertEqual(Image.open(io.BytesIO(pixels)).size, (256, 304))
        self.assertEqual(state["context_format"], "compact-v2")
        self.assertEqual(state["remaining_steps"], 5)

    @patch("embodied_jev.adaptive_compare.Worker", LongerWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", TenStepPi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_sparse_audits_and_unaudited_reuse_are_reported_separately(self):
        mode = "pi05-decider-sparse"
        args = args_for(modes=["pi05-fixed", mode], sparse_audit_interval=2)
        with tempfile.TemporaryDirectory() as root:
            row = run_episode(args, {"id": "case"}, mode, Path(root) / "episode")
        self.assertTrue(row["success"])
        self.assertEqual(row["protocol"], PROTOCOL_V2)
        self.assertEqual(row["pi05_calls"], 5)
        self.assertEqual(row["gate_calls"], 2)
        self.assertEqual(row["gate_skipped"], 2)
        self.assertEqual(row["reused_steps"], 20)
        self.assertEqual(row["audited_reused_steps"], 10)
        self.assertEqual(row["unaudited_reused_steps"], 10)
        self.assertEqual([d["gate_opportunity"] for d in row["decisions"] if "gate" in d], [0, 2])
        self.assertTrue(all(d["action_chunk"][0][0] == .012345678901 for d in row["decisions"]))
        summary = summarize([row], [mode], 1)[mode]
        self.assertEqual(summary["unaudited_reused_steps"], 10)
        self.assertEqual(summary["latency"]["decider"]["count"], 2)

    @patch("embodied_jev.adaptive_compare.Worker", LongerWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", TenStepPi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_compact_gate_failure_replans_without_authorizing_reuse(self):
        args = args_for(modes=["pi05-decider-compact"])
        with tempfile.TemporaryDirectory() as root, patch.object(FakeGate, "fail", True):
            row = run_episode(args, {"id": "case"}, args.modes[0], Path(root) / "episode")
        self.assertTrue(row["success"])
        self.assertEqual(row["pi05_calls"], 9)
        self.assertEqual(row["reused_steps"], 0)
        self.assertEqual(len(row["gate_errors"]), 8)

    @patch("embodied_jev.adaptive_compare.Worker", LongerWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", TenStepPi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_sparse_failure_disables_unaudited_reuse_for_rest_of_episode(self):
        args = args_for(modes=["pi05-decider-sparse"])
        with tempfile.TemporaryDirectory() as root, patch.object(FakeGate, "fail", True):
            row = run_episode(args, {"id": "case"}, args.modes[0], Path(root) / "episode")
        self.assertTrue(row["success"])
        self.assertEqual(row["pi05_calls"], 9)
        self.assertEqual(row["gate_calls"], 1)
        self.assertEqual(row["unaudited_reused_steps"], 0)
        self.assertEqual(row["gate_fault_fallbacks"], 7)

    @patch("embodied_jev.adaptive_compare.Worker", FakeWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", TenStepPi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", ModerateGate)
    def test_lower_operating_point_reuses_but_legacy_stays_unchanged(self):
        args = args_for(modes=["pi05-decider", "pi05-decider-relaxed"])
        with tempfile.TemporaryDirectory() as root:
            old = run_episode(args, {"id": "case"}, args.modes[0], Path(root) / "legacy")
            new = run_episode(args, {"id": "case"}, args.modes[1], Path(root) / "experimental")
        self.assertEqual(old["reused_steps"], 0)
        self.assertEqual(new["reused_steps"], 5)
        self.assertEqual((args.continue_threshold, args.evidence_threshold), (.8, .8))

    def test_v2_reuses_immutable_runtime_and_has_72_development_rollouts(self):
        root = Path(__file__).resolve().parents[1]
        original = json.loads((root / "deployment/adaptive/job.json").read_text())
        new = json.loads((root / "deployment/adaptive/job-efficiency-v2.json").read_text())
        for key in ("runtime_archive", "runtime_id", "runtime_lock", "pi05_model", "gate_model", "gate_source"):
            self.assertEqual(new[key], original[key])
        self.assertNotEqual(new["project_dir"], original["project_dir"])
        self.assertNotEqual(new["output_root"], original["output_root"])
        manifest = json.loads((root / new["profiles"]["development"]["manifest"]).read_text())
        self.assertEqual(len(manifest["cases"]) * len(new["profiles"]["development"]["modes"]), 72)

    @patch("embodied_jev.adaptive_compare.Worker", FakeWorker)
    @patch("embodied_jev.adaptive_compare.Pi05Client", TenStepPi)
    @patch("embodied_jev.adaptive_compare.VisionGateClient", FakeGate)
    def test_warmup_has_separate_worker_and_no_evaluation_success_claim(self):
        args = args_for(modes=["pi05-fixed", "pi05-decider-compact"], warmup_calls=3)
        with tempfile.TemporaryDirectory() as root:
            record = warmup_models(args, {"id": "case"}, Path(root) / "warmup")
            row = run_episode(args, {"id": "case"}, "pi05-fixed", Path(root) / "episode")
        self.assertTrue(record["complete"])
        self.assertEqual(len(record["pi05"]), 3)
        self.assertEqual(len(record["gate"]["pi05-decider-compact"]), 3)
        self.assertNotIn("success", record)
        self.assertEqual(row["steps"], 15)
        self.assertEqual(row["pi05_calls"], 3)


if __name__ == "__main__":
    unittest.main()
