"""Makes the csp package importable from the figure scripts."""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from csp import metrics  # noqa: E402

__all__ = ["metrics"]
