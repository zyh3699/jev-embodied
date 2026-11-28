"""Phase-three LIBERO evaluation for the local multimodal JEV-27B-VL model.

The unified route uses one served checkpoint twice: its System 2 chat endpoint
grounds a semantic visual keyframe, and its System 1 ``/v1/decide`` endpoint
reads the current camera frames and ranks exact grounded Hx7 action chunks.
This is deliberately compared with both pi0.5 and a System-2-only ablation.
"""
from __future__ import annotations

from . import phase2_compare


PROTOCOL = "libero-pi05-vs-jev27vl-v1-unified-visual-decision"
MODES = phase2_compare.PHASE3_MODES
POLICY_CONTRACT = {
    "pi05": ("official openpi LIBERO policy; RGB plus proprioception and language directly produce "
             "finite 7D action chunks; JEV-27B-VL is never called"),
    "jev27vl-unified": ("one local JEV-27B-VL checkpoint: System 2 grounds a semantic visual keyframe, "
                        "then System 1 sees current external and wrist images and ranks exact calibrated "
                        "Hx7 action chunks with probabilities"),
    "jev27vl-system2-only": ("JEV-27B-VL System 2 grounds the same semantic visual keyframe; the generic "
                             "executor takes its deterministic nominal grounded Hx7 chunk without the "
                             "System 1 decision head"),
}


def run(args):
    return phase2_compare.run(
        args,
        protocol=PROTOCOL,
        allowed_modes=MODES,
        phase_label="phase3-compare",
        policy_contract=POLICY_CONTRACT,
        extra_source_files=("phase3_compare.py",),
    )


def add_arguments(parser):
    phase2_compare.add_arguments(parser, modes=MODES)
    parser.set_defaults(
        vlm_base_url="http://127.0.0.1:8002/v1",
        vlm_model="autotrust/JEV-27B-VL",
        vlm_revision="unspecified",
        modes=list(MODES),
    )
