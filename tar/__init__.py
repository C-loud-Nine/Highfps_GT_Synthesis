"""Timing-aware resampling (TAR): aligned training pairs from irregularly timed high-frame-rate video."""
from .timing import frame_times, is_uniform
from .pairs import conventional_pair, tar_pair, hold_pattern

__all__ = ["frame_times", "is_uniform", "conventional_pair", "tar_pair", "hold_pattern"]
__version__ = "1.0.0"
