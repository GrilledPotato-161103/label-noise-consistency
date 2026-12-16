"""User-supplied hook plugins and model-decision visualization utilities."""

from .fx_visualizer import FxDepthVisualizer
from .gradcam import GradCAM, GradCAMResult
from .hook import Breakpoint, BreakpointController
from .hook_dag import Breakpoint as DagBreakpoint
from .hook_dag import BreakpointController as DagBreakpointController
from .var import BreakpointContext, BreakpointOutput
from .visualization import cam_bounding_boxes, overlay_heatmaps

__all__ = [
    "Breakpoint",
    "BreakpointContext",
    "BreakpointController",
    "BreakpointOutput",
    "DagBreakpoint",
    "DagBreakpointController",
    "FxDepthVisualizer",
    "GradCAM",
    "GradCAMResult",
    "cam_bounding_boxes",
    "overlay_heatmaps",
]
