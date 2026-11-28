import base64
from copy import deepcopy
import hashlib
import unittest

from embodied_jev.robotwin_counterfactual import (
    REFERENCE_POLICY_VERSION, branch_noise_seed, budget_plan, export_labels, validate_replay,
)
from embodied_jev.robotwin_protocol import CAMERAS


def observation(step=0):
    data = f"RGB-{step}".encode()
    packet = {"encoding": "png", "data": base64.b64encode(data).decode(), "sha256": hashlib.sha256(data).hexdigest()}
    return {"state": [step/100.] * 14, "prompt": "Move object", "images": {k: deepcopy(packet) for k in CAMERAS}}


def audit(step=0):
    pose = {"p": [step/100., 0., 0.], "q": [1., 0., 0., 0.]}
    return {"schema": "robotwin-audit-v1", "complete": True, "errors": [],
            "actors": {"object#0": {"pose": pose, "linear_velocity": [0.]*3, "angular_velocity": [0.]*3}},
            "articulations": {"robot#0": {"pose": deepcopy(pose), "qpos": [0.]*14, "qvel": [0.]*14,
                                           "root_linear_velocity": [0.]*3, "root_angular_velocity": [0.]*3}},
            "rng_sha256": {k: "a"*64 for k in ("python", "numpy", "torch_cpu")},
            "task_counters": {"take_action_cnt": step}}


def snapshot(step=0):
    return {"observation": observation(step), "audit_state": audit(step)}


def label_record(c=(False, False), r5=(False, False), r10=(True, True)):
    record = {"anchor_id": "move-3000--t10", "case": {"id": "move-3000", "task": "move", "seed": 3000},
              "step": 10, "phase": "intervention_budget", "replicates": 2, "valid": True,
              "matched_state_id": "same", "reference_policy_version": REFERENCE_POLICY_VERSION,
              "public_input": {"task": "Move", "audit_state": {"privileged": True}}, "branches": []}
    for branch, values in (("C", c), ("R5", r5), ("R10", r10)):
        for rep, success in enumerate(values):
            record["branches"].append({"branch": branch, "replicate": rep, "success": success, "valid": True,
                "anchor_id": record["anchor_id"], "case": record["case"],
                "matched_state_id": "same", "reference_policy_version": REFERENCE_POLICY_VERSION,
                "status": "success" if success else "native_step_budget", "cost": {"wall_seconds": 1.}})
    return record


class ReplayTests(unittest.TestCase):
    def test_identical_complete_audit_matches(self):
        self.assertTrue(validate_replay(snapshot(), snapshot())["valid"])

    def test_missing_or_incomplete_audit_is_fail_closed(self):
        for field in ("audit_state", "observation"):
            value = snapshot(); del value[field]
            self.assertFalse(validate_replay(snapshot(), value)["valid"])
        for field in ("actors", "articulations", "rng_sha256", "task_counters"):
            value = snapshot(); value["audit_state"][field] = {}
            self.assertFalse(validate_replay(snapshot(), value)["valid"])
        value = snapshot(); value["audit_state"]["complete"] = False
        self.assertFalse(validate_replay(snapshot(), value)["valid"])

    def test_pose_velocity_qvel_rng_and_rgb_mismatch_rejected(self):
        values = []
        a = snapshot(); a["audit_state"]["actors"]["object#0"]["linear_velocity"][0] = 1e-4; values.append(a)
        a = snapshot(); a["audit_state"]["articulations"]["robot#0"]["qvel"][0] = 1e-4; values.append(a)
        a = snapshot(); a["audit_state"]["rng_sha256"]["python"] = "b"*64; values.append(a)
        a = snapshot(); a["observation"]["images"] = observation(1)["images"]; values.append(a)
        a = snapshot(); del a["audit_state"]["actors"]["object#0"]["angular_velocity"]; values.append(a)
        for changed in values:
            self.assertFalse(validate_replay(snapshot(), changed)["valid"])

    def test_tolerance_is_recorded_and_nonfinite_fails(self):
        a = snapshot(); a["observation"]["state"][0] = 5e-8
        result = validate_replay(snapshot(), a)
        self.assertTrue(result["valid"]); self.assertEqual(result["tolerances"]["rtol"], 0)
        a["observation"]["state"][0] = float("nan")
        self.assertFalse(validate_replay(snapshot(), a)["valid"])

    def test_zero_dof_articulation_is_valid_but_missing_qvel_is_not(self):
        a = snapshot(); a["audit_state"]["articulations"]["robot#0"].update(qpos=[], qvel=[])
        self.assertTrue(validate_replay(a, deepcopy(a))["valid"])
        b = deepcopy(a); del b["audit_state"]["articulations"]["robot#0"]["qvel"]
        self.assertFalse(validate_replay(a, b)["valid"])

    def test_sampler_pairs_are_budget_independent_and_replicates_differ(self):
        self.assertEqual(branch_noise_seed("move-3000", 10, 0), branch_noise_seed("move-3000", 10, 0))
        self.assertNotEqual(branch_noise_seed("move-3000", 10, 0), branch_noise_seed("move-3000", 10, 1))
        self.assertNotEqual(branch_noise_seed("move-3000", 10, 0), branch_noise_seed("move-3000", 10, 0, 20))

    def test_plan_denominator(self):
        plan = budget_plan(["a", "b", "c", "d"], 2, 1, 2)
        self.assertEqual((plan["scenes"], plan["maximum_branch_executions"]), (8, 48))


class LabelTests(unittest.TestCase):
    def test_intervention_and_budget_are_conditional_not_oracle(self):
        value = export_labels([label_record()])["samples"][0]
        self.assertEqual(value["targets"]["intervention"]["target"], 1)
        self.assertEqual(value["targets"]["budget"]["target"], 10)
        oracle = export_labels([label_record(c=(True, True), r5=(True, True), r10=(False, False))])["samples"][0]
        self.assertEqual(oracle["targets"]["intervention"]["target"], 0)
        self.assertFalse(oracle["targets"]["budget"]["mask"])

    def test_equal_outcomes_are_masked_but_raw_supervision_retained(self):
        value = export_labels([label_record(c=(True, True), r5=(True, True))])["samples"][0]
        self.assertFalse(value["targets"]["intervention"]["mask"])
        self.assertEqual(len(value["outcomes"]), 6)
        self.assertEqual(value["targets"]["intervention"]["effect"], 0)
        self.assertFalse(value["targets"]["interval"]["mask"])

    def test_missing_replicate_or_invalid_match_never_becomes_task_failure(self):
        record = label_record(); record["branches"][-1]["valid"] = False
        value = export_labels([record])["samples"][0]
        self.assertFalse(value["targets"]["intervention"]["mask"])
        self.assertEqual(value["targets"]["intervention"]["paired_n"], 1)
        record = label_record(); record["branches"][-1]["matched_state_id"] = "wrong"
        self.assertFalse(export_labels([record])["samples"][0]["targets"]["intervention"]["mask"])

    def test_conflicting_differences_are_masked_and_gt_input_removed(self):
        record = label_record(c=(False, True), r10=(True, False))
        result = export_labels([record])["samples"][0]
        self.assertFalse(result["targets"]["intervention"]["mask"])
        self.assertNotIn("audit_state", result["input"])
        self.assertTrue(result["policy_dependent"])

    def test_nested_privileged_observation_fields_are_removed(self):
        record = label_record()
        record["public_input"]["current_observation"] = {**observation(), "reward": 1, "object_pose": [0]*7}
        record["public_input"]["robot_info"] = {"arm_dim": [6,6], "object_truth": 9}
        value = export_labels([record])["samples"][0]["input"]
        self.assertNotIn("object_pose", value["current_observation"])
        self.assertNotIn("reward", value["current_observation"])
        self.assertNotIn("object_truth", value["robot_info"])

    def test_wrong_reference_version_masks_targets_but_keeps_raw_results(self):
        record = label_record(); record["reference_policy_version"] = "different-policy"
        for row in record["branches"]: row["reference_policy_version"] = "different-policy"
        value = export_labels([record])["samples"][0]
        self.assertFalse(value["targets"]["intervention"]["mask"])
        self.assertEqual(len(value["outcomes"]), 6)


if __name__ == "__main__":
    unittest.main()
