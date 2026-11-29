"""Future signals: quantities of the future that a model is trained to predict.

A signal is a loss of type ``feature``, ``pixel``, ``depth`` or ``optical_flow`` in a model spec. It reads the tokens of
one stream, predicts a target computed from later frames, and adds a training loss. It sees
a tower only through those tokens, so the same signal, with the same predictor, attaches to
a video backbone and to a vision-language backbone.
"""

from .predictors import QueryPredictor
from .signal import TARGETS, FutureSignal, build_signals, register_target
from .targets import DepthTarget, OpticalFlowTarget, PixelPatchTarget, VisionFeatureTarget

__all__ = [
    "TARGETS",
    "DepthTarget",
    "FutureSignal",
    "OpticalFlowTarget",
    "PixelPatchTarget",
    "QueryPredictor",
    "VisionFeatureTarget",
    "build_signals",
    "register_target",
]
