"""Task05 consensus model contract for a MONAI Label app.

This file describes the 15-label schema. It does not bundle a trained
checkpoint. Automatic MONAI Label inference stays disabled until the user
installs a checkpoint that matches this schema. Consensus pre-labels are
produced by the orchestrator, not by an untrained network.
"""
from __future__ import annotations

from lib.label_schema import labels_for_monai

MODEL_NAME = "shoulder_task05_consensus"
SCHEMA_ID = "shoulder_task05_consensus_15"


def task_labels() -> dict[str, int]:
    return labels_for_monai(SCHEMA_ID)


def describe() -> dict:
    labels = task_labels()
    return {
        "name": MODEL_NAME,
        "schema_id": SCHEMA_ID,
        "labels": labels,
        "n_labels": len(labels),
        "checkpoint_required": True,
        "pretrained": False,
        "expert_verified": False,
        "note": "Consensus masks are AI pre-labels. Review them before training.",
    }
