"""Generate the Part 3 result images.

Usage (from the repo root or from this folder):

    python scripts/run_demo.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.pipeline import run  # noqa: E402


def main() -> None:
    metrics = run(ROOT)
    print(json.dumps(metrics, indent=2))


if __name__ == "__main__":
    main()
