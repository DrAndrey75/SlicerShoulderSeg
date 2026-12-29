"""Entry point notes for the MONAI Label companion.

Running this file prints the Task05 label contract. It does not start the
upstream MONAI Label server and it does not download weights.

Remote consensus for weak GPUs is `python monailabel/server.py`.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

from lib.configs.task05_consensus import describe  # noqa: E402


def main() -> None:
    print(json.dumps(describe(), indent=2))
    print("See monailabel/README.md for server setup.", file=sys.stderr)


if __name__ == "__main__":
    main()
