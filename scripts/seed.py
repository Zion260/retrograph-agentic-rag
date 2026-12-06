"""Reset/seed the demo shop database.

Usage:
    python scripts/seed.py --reset
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from retrograph.seed import seed_if_empty  # noqa: E402


def main() -> None:
    parser = argparse.ArgumentParser(description="Seed the RetroGraph demo database")
    parser.add_argument("--reset", action="store_true", help="delete and recreate demo data")
    args = parser.parse_args()
    inserted = seed_if_empty(force=args.reset)
    if inserted:
        print("Demo data seeded." if args.reset else "Database was empty; demo data seeded.")
    else:
        print("Database already contains products; use --reset to recreate.")


if __name__ == "__main__":
    main()
