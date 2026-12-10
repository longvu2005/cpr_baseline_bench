"""Check the external RCR index and prepare the shared SigLIP 2 snapshot."""
from __future__ import annotations

import argparse
from .rcr_cache import rcr_index_path
from .detection import protocol_config


def prepare(force=False):
    from cpr_baselines.scene_encoder import prepare_scene_encoder
    rcr_index_path(required=True)
    s = protocol_config()["selector"]
    prepare_scene_encoder({"name": s["model"], "revision": s["revision"], "checkpoint": s["checkpoint"]}, force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args.force)


if __name__ == "__main__":
    main()
