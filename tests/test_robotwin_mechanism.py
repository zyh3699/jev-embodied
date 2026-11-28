import base64
import copy
from dataclasses import asdict
import hashlib
import json
import unittest

import httpx

from embodied_jev.robotwin_mechanism import (
    CONTRASTS, MODE_SPECS, NOISE_SCHEMA, SLOT_OPTIONS, MechanismGateClient,
    decision, initial_due, is_due, next_due, noise_seed, validate_answer,
)


def answer(continue_score=.9, sufficient=.9, check_40=.2, steps_5=.8):
    return {"distributions": {
        "replan": {"continue": continue_score, "replan": 1 - continue_score},
        "interval": {"check_10": 1 - check_40, "check_40": check_40},
        "compute": {"steps_5": steps_5, "steps_10": 1 - steps_5},
        "evidence": {"sufficient": sufficient, "uncertain": 1 - sufficient},
    }}


class MechanismDecisionTests(unittest.TestCase):
    def test_exactly_eight_arms_and_contrasts_reference_known_modes(self):
        self.assertEqual(len(MODE_SPECS), 8)
        self.assertEqual(len({c["id"] for c in CONTRASTS}), len(CONTRASTS))
        for contrast in CONTRASTS:
            self.assertIn(contrast["reference"], MODE_SPECS)
            self.assertIn(contrast["treatment"], MODE_SPECS)
            self.assertNotEqual(contrast["reference"], contrast["treatment"])

    def test_all_mode_masks_use_the_same_four_slot_answer(self):
        expected = {
            "pi05-native": (False, None, 10),
            "replan40-k10": (True, 40, 10),
            "jev-check40-k10": (False, 40, 10),
            "jev-check10-k10": (False, 10, 10),
            "jev-adaptive-check-k10": (False, 10, 10),
            "replan40-k5": (True, 40, 5),
            "jev-budget-check40": (True, 40, 5),
            "jev-joint": (False, 10, 5),
        }
        for mode, spec in MODE_SPECS.items():
            with self.subTest(mode=mode):
                selected = decision(mode, answer() if spec.use_jev else None)
                self.assertEqual((selected.replan, selected.interval, selected.solver_steps), expected[mode])
                self.assertFalse(selected.queue_forced)
                self.assertEqual(selected.gate_replan, False if spec.use_jev else None)
                json.dumps(asdict(selected), allow_nan=False)

    def test_empty_queue_forces_replan_but_preserves_selected_interval_and_budget(self):
        selected = decision("jev-joint", answer(check_40=.9), queue_empty=True)
        self.assertTrue(selected.replan)
        self.assertTrue(selected.queue_forced)
        self.assertFalse(selected.gate_replan)
        self.assertEqual((selected.interval, selected.solver_steps), (40, 5))
        native = decision("pi05-native", queue_empty=True)
        self.assertEqual((native.replan, native.interval, native.solver_steps), (True, None, 10))

    def test_reuse_needs_both_historical_thresholds(self):
        self.assertFalse(decision("jev-check40-k10", answer(.55, .65)).replan)
        self.assertTrue(decision("jev-check40-k10", answer(.549, .9)).replan)
        self.assertTrue(decision("jev-check40-k10", answer(.9, .649)).replan)
        self.assertTrue(decision("jev-check40-k10", answer(.9, .9), continue_threshold=.95).replan)
        self.assertTrue(decision("jev-check40-k10", answer(.9, .9), evidence_threshold=.95).replan)

    def test_budget_only_arm_forces_replan_even_when_gate_prefers_continue(self):
        selected = decision("jev-budget-check40", answer())
        self.assertTrue(selected.replan)
        self.assertFalse(selected.gate_replan)
        self.assertEqual((selected.interval, selected.solver_steps), (40, 5))

    def test_interval_and_compute_ties_are_conservative(self):
        selected = decision("jev-joint", answer(check_40=.5, steps_5=.5))
        self.assertEqual((selected.interval, selected.solver_steps), (10, 10))
        selected = decision("jev-joint", answer(check_40=.9, steps_5=.1))
        self.assertEqual((selected.interval, selected.solver_steps), (40, 10))

    def test_evidence_does_not_silently_change_interval_or_compute_rule(self):
        selected = decision("jev-joint", answer(sufficient=.1, check_40=.9))
        self.assertTrue(selected.replan)
        self.assertEqual((selected.interval, selected.solver_steps), (40, 5))

    def test_baselines_reject_accidental_jev_answers_and_unknown_modes(self):
        for mode in ("pi05-native", "replan40-k10", "replan40-k5"):
            with self.assertRaises(ValueError):
                decision(mode, answer())
        for mode in ("missing", None, []):
            with self.assertRaises(ValueError):
                decision(mode)
        with self.assertRaises(ValueError):
            decision("pi05-native", queue_empty=1)
        for threshold in (True, -.1, 1.1, float("nan"), float("inf"), "0.5"):
            with self.subTest(threshold=threshold), self.assertRaises(ValueError):
                decision("pi05-native", continue_threshold=threshold)


class MechanismValidationTests(unittest.TestCase):
    def test_validation_returns_detached_values_and_allows_response_metadata(self):
        original = answer()
        original["model_seconds"] = .1
        checked = validate_answer(original)
        self.assertEqual(set(checked), set(SLOT_OPTIONS))
        checked["compute"]["steps_5"] = 0
        self.assertEqual(original["distributions"]["compute"]["steps_5"], .8)

    def test_invalid_scores_are_rejected_in_every_slot_even_when_masked(self):
        for slot, options in SLOT_OPTIONS.items():
            for value in (True, -.1, 1.1, float("nan"), float("inf"), "0.5", None):
                invalid = answer()
                invalid["distributions"][slot][options[0]] = value
                with self.subTest(slot=slot, value=value), self.assertRaises(ValueError):
                    decision("jev-check40-k10", invalid)
            invalid = answer()
            invalid["distributions"][slot] = dict.fromkeys(options, .2)
            with self.assertRaises(ValueError):
                validate_answer(invalid)

    def test_missing_or_extra_slots_and_options_are_rejected(self):
        invalids = [None, [], {}, {"distributions": []}]
        for slot, options in SLOT_OPTIONS.items():
            missing_slot = answer()
            del missing_slot["distributions"][slot]
            invalids.append(missing_slot)
            missing_option = answer()
            del missing_option["distributions"][slot][options[0]]
            invalids.append(missing_option)
            extra_option = answer()
            extra_option["distributions"][slot]["extra"] = 0
            invalids.append(extra_option)
        extra_slot = answer()
        extra_slot["distributions"]["extra"] = {"a": .5, "b": .5}
        invalids.append(extra_slot)
        for invalid in invalids:
            with self.subTest(invalid=invalid), self.assertRaises(ValueError):
                validate_answer(invalid)


class MechanismScheduleTests(unittest.TestCase):
    def test_initial_check_includes_zero_even_for_empty_queues(self):
        for mode, spec in MODE_SPECS.items():
            with self.subTest(mode=mode):
                due = initial_due(mode)
                self.assertEqual(due, None if mode == "pi05-native" else 0)
                self.assertEqual(is_due(0, due), mode != "pi05-native")
                if spec.use_jev:
                    with self.assertRaises(ValueError):
                        decision(mode, queue_empty=True)

    def test_fixed_schedule_is_absolute_not_prediction_age_or_opportunity_count(self):
        self.assertEqual([next_due("jev-check40-k10", step) for step in (0, 40, 80)], [40, 80, 120])
        self.assertEqual(next_due("jev-check40-k10", 50), 80)
        self.assertEqual(next_due("jev-check10-k10", 40), 50)
        self.assertIsNone(next_due("pi05-native", 50))
        self.assertFalse(is_due(30, 40))
        self.assertTrue(is_due(40, 40))
        self.assertTrue(is_due(50, 40))

    def test_adaptive_schedule_accepts_only_selected_10_or_40(self):
        selected = decision("jev-joint", answer(check_40=.9))
        self.assertEqual(next_due("jev-joint", 40, selected), 80)
        self.assertEqual(next_due("jev-joint", 40, 10), 50)
        for interval in (None, True, 20, 10., "10"):
            with self.subTest(interval=interval), self.assertRaises(ValueError):
                next_due("jev-joint", 40, interval)

    def test_queue_exhaustion_does_not_require_or_advance_a_check(self):
        # At t=40 the gate reuses the tail and schedules t=80.  At t=50
        # the queue empties; the runner must use cached k=5 without a check.
        selected = decision("jev-joint", answer(check_40=.9))
        due = next_due("jev-joint", 40, selected)
        self.assertFalse(is_due(50, due))
        self.assertEqual(selected.solver_steps, 5)
        self.assertEqual(due, 80)

    def test_bad_control_times_are_rejected(self):
        for step in (True, -1, 10., "10"):
            with self.subTest(step=step), self.assertRaises(ValueError):
                next_due("replan40-k10", step)
        with self.assertRaises(ValueError):
            next_due("replan40-k10", 11)


class MechanismNoiseTests(unittest.TestCase):
    def test_noise_depends_on_case_and_control_time_not_arm_or_solver_budget(self):
        common = noise_seed("click_bell-2000", 40)
        self.assertEqual(common, noise_seed("click_bell-2000", 40))
        self.assertEqual({noise_seed("click_bell-2000", 40) for _ in MODE_SPECS}, {common})
        self.assertNotEqual(common, noise_seed("click_bell-2000", 80))
        self.assertNotEqual(common, noise_seed("click_bell-2001", 40))
        self.assertTrue(0 <= common < 2**32)
        expected = int.from_bytes(hashlib.sha256(
            "\0".join((NOISE_SCHEMA, "click_bell-2000", "40")).encode()).digest()[:4], "big")
        self.assertEqual(common, expected)

    def test_bad_case_and_noise_time_are_rejected(self):
        for identifier in ("", None, 7, "case\0other"):
            with self.subTest(identifier=identifier), self.assertRaises(ValueError):
                noise_seed(identifier, 0)
        for step in (True, -1, 1., "1"):
            with self.subTest(step=step), self.assertRaises(ValueError):
                noise_seed("case", step)


class MechanismClientTests(unittest.TestCase):
    def test_client_posts_four_slot_control_request_and_preserves_metadata(self):
        seen = []

        def handler(request):
            seen.append(request)
            if request.url.path == "/health":
                return httpx.Response(200, json={"ready": True})
            return httpx.Response(200, json={**answer(), "model_seconds": .3})

        state = {"task": "place object", "context_format": "compact-v1"}
        with MechanismGateClient("http://local", transport=httpx.MockTransport(handler)) as client:
            self.assertTrue(client.health()["ready"])
            result = client.choose(state, b"png bytes")
        self.assertEqual(seen[1].url.path, "/decide-control")
        payload = json.loads(seen[1].content)
        self.assertEqual(payload["state"], state)
        self.assertEqual(payload["context_format"], "compact-v1")
        self.assertEqual(base64.b64decode(payload["image_base64"]), b"png bytes")
        self.assertEqual(result["model_seconds"], .3)
        self.assertEqual(len(result["input_sha256"]), 64)
        self.assertEqual(validate_answer(result), answer()["distributions"])

    def test_client_rejects_bad_inputs_responses_and_http_failures(self):
        for invalid in ({}, {"distributions": {}}, copy.deepcopy(answer())):
            if invalid.get("distributions"):
                invalid["distributions"]["compute"]["steps_5"] = True
            with MechanismGateClient("http://local", transport=httpx.MockTransport(
                    lambda request, value=invalid: httpx.Response(200, json=value))) as client:
                with self.assertRaises(ValueError):
                    client.choose({}, b"png")
        with MechanismGateClient("http://local", transport=httpx.MockTransport(
                lambda request: httpx.Response(422, json={"error": "bad input"}))) as client:
            with self.assertRaises(httpx.HTTPStatusError):
                client.choose({}, b"png")
            for state, image in (([], b"png"), ({}, "png"), ({}, b""), ({"x": float("nan")}, b"png")):
                with self.subTest(state=state, image=image), self.assertRaises(ValueError):
                    client.choose(state, image)


if __name__ == "__main__":
    unittest.main()
