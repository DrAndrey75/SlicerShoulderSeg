"""Shared library for the SlicerShoulderSeg extension.

Pure Python (numpy / nibabel / scipy). No Qt, no Slicer import required,
so the same code runs in unit tests, the CLI orchestrator, and Slicer modules.
"""

from .version import __version__

__all__ = ["__version__"]
