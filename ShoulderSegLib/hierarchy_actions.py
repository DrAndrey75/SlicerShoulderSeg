"""Decide which ShoulderSeg context-menu actions apply to a subject-hierarchy item.

The Slicer plugin calls these helpers. Unit tests cover the decisions without Slicer.
"""
from __future__ import annotations

ACTION_SERIES = "ShoulderSeg: Run consensus on this series"
ACTION_STUDY = "ShoulderSeg: Run consensus on all series of this study"
ACTION_PROTOCOL = "ShoulderSeg: Check against protocol v3.1"


def actions_for_item(kind: str, volume_count: int = 0) -> list[str]:
    """kind is scalar_volume, labelmap, segmentation, study, patient, or folder."""
    if kind == "scalar_volume":
        return [ACTION_SERIES]
    if kind == "segmentation":
        return [ACTION_PROTOCOL]
    if kind in {"study", "patient", "folder"} and volume_count >= 1:
        return [ACTION_STUDY]
    return []


def should_harmonise(series_count: int) -> bool:
    return series_count >= 2
