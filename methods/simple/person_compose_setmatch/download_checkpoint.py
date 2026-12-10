#!/usr/bin/env python3
"""Prepare the common detection index and pinned SigLIP 2 encoder."""
import argparse
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))
from cpr_person.adapter import prepare_shared


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", default=str(Path(__file__).with_name("config.yaml")))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare_shared(args.force)


if __name__ == "__main__":
    main()
