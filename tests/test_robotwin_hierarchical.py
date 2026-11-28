import json
import unittest

import httpx

from embodied_jev.robotwin_hierarchical import (
    MODE_SPECS, STAGE_OPTIONS, HierarchicalGateClient, resolve_stage, validate_stage,
    uniform_choice, next_check,
)


def answer(stage, selected):
    return {"stage": stage, "probabilities": {key: float(key == selected) for key in STAGE_OPTIONS[stage]}}


class HierarchicalProtocolTests(unittest.TestCase):
    def test_eight_explicit_modes_and_candidate_spaces(self):
        self.assertEqual(list(MODE_SPECS), ["pi05-native", "replan10-k10", "replan40-k10", "jev-flat",
                         "jev-hier-replan", "jev-hier-replan-schedule", "jev-hier-full", "random-hier-full"])
        self.assertEqual([len(x) for x in STAGE_OPTIONS.values()], [3, 3, 4])

    def test_model_choices_and_explicit_abstention_fallbacks(self):
        for stage, selected in (("I", "replan"), ("B", "steps_5"), ("S", "check_20")):
            choice = resolve_stage(stage, answer(stage, selected))
            self.assertEqual(choice["effective_choice"], selected)
            self.assertFalse(choice["fallback"])
        for stage, fallback in (("I", "continue"), ("B", "steps_10"), ("S", "check_10")):
            choice = resolve_stage(stage, answer(stage, "uncertain"))
            self.assertEqual(choice["model_choice"], "uncertain")
            self.assertEqual(choice["effective_choice"], fallback)
            self.assertEqual(choice["selection_source"], "fixed_fallback")

    def test_score_tie_is_separate_from_model_choice(self):
        choice = resolve_stage("I", {"stage": "I", "probabilities": {
            "continue": .5, "replan": .5, "uncertain": 0.}})
        self.assertIsNone(choice["model_choice"])
        self.assertEqual(choice["fallback_reason"], "score_tie")

    def test_strict_score_and_stage_validation(self):
        for broken in ({}, {"stage": "B", "probabilities": {}},
                       {"stage": "I", "probabilities": {"continue": True, "replan": 0., "uncertain": 0.}},
                       {"stage": "I", "probabilities": {"continue": float("nan"), "replan": 0., "uncertain": 0.}},
                       {"stage": "I", "probabilities": {"continue": .1, "replan": .1, "uncertain": .1}}):
            with self.assertRaises(ValueError):
                validate_stage("I", broken)

    def test_uniform_control_reproducible_and_not_abstention_or_compute_matched(self):
        for stage, options in STAGE_OPTIONS.items():
            choice = uniform_choice("case-3000", 40, stage)
            self.assertEqual(choice, uniform_choice("case-3000", 40, stage))
            self.assertIn(choice["effective_choice"], options[:-1])
            self.assertEqual(set(choice["draw_probabilities"]), set(options[:-1]))
            self.assertEqual(len(set(choice["draw_probabilities"].values())), 1)
            self.assertIsNone(choice["model_choice"])

    def test_checks_follow_control_grid(self):
        self.assertEqual(next_check(40, 40), 80)
        for step, interval in ((5, 10), (0, 5), (True, 10), (0, True)):
            with self.assertRaises(ValueError):
                next_check(step, interval)

    def test_client_posts_stage_and_exact_public_evidence(self):
        requests = []
        def handle(request):
            requests.append(json.loads(request.content))
            return httpx.Response(200, json=answer("S", "check_20"))
        gate = HierarchicalGateClient("http://local", transport=httpx.MockTransport(handle))
        try:
            result = gate.choose_stage("S", {"task": "move", "context_format": "compact-v2"}, b"image")
        finally:
            gate.close()
        self.assertEqual(requests[0]["stage"], "S")
        self.assertEqual(result["probabilities"]["check_20"], 1.)
        self.assertEqual(len(result["input_sha256"]), 64)


if __name__ == "__main__":
    unittest.main()
