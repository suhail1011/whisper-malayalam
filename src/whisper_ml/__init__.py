"""Malayalam Whisper fine-tuning and evaluation."""

from .metrics import rates, score
from .normalize import normalize_malayalam

__all__ = ["normalize_malayalam", "rates", "score"]
__version__ = "0.1.0"
