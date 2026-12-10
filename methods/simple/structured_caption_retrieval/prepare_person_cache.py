#!/usr/bin/env python3
"""Warm RCR boxes and Subject localization before loading Qwen."""
from pathlib import Path
import argparse
import sys

ROOT = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(ROOT))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    args = parser.parse_args()
    from cpr_baselines.common import load_config, load_jsonl, seed_runtime
    from cpr_baselines.person_cache import require_shared_context
    from cpr_person.adapter import load_person_context, prepare_shared
    from cpr_person.cache import resolve

    cfg = load_config(Path(__file__).with_name("config.yaml"))
    device = str(seed_runtime(cfg["runtime"]))
    try:
        require_shared_context(cfg, device)
        print("[skip] identical verified shared grounding/localization cache is ready", flush=True)
        return
    except (RuntimeError, FileNotFoundError, ImportError):
        pass
    if args.check_only:
        raise SystemExit("Shared grounding cache is missing. Prepare it first or run without --skip-install.")
    prepare_shared()
    gm, qm = (resolve(cfg["data"][key]) for key in ("gallery_manifest", "query_manifest"))
    context = load_person_context(load_jsonl(gm), load_jsonl(qm), gm, qm, device)
    print("Prepared canonical RCR boxes and Subject memberships:", context.metadata(), flush=True)



if __name__ == "__main__":
    main()
