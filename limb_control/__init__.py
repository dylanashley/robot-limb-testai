"""Control app for the v4 soft robot limb (python -m limb_control)."""

# PySide6 bundles its own libexpat. If Qt is loaded before Python's pyexpat,
# importing brain (via prompt_toolkit) fails with "undefined symbol:
# XML_SetAllocTrackerActivationThreshold". Loading pyexpat first avoids it.
import pyexpat  # noqa: F401
