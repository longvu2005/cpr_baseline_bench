"""Check the external RCR index and prepare the shared CLIP selector."""
from __future__ import annotations

import argparse
from .cache import cache_lock, resolve
from .rcr_cache import rcr_index_path
from .detection import protocol_config


def prepare(force=False):
    from .clip_model import prepare_openai_clip
    from .tokenizer_runtime import prepare_tokenizer, validate_tokenizer
    rcr_index_path(required=True)
    s = protocol_config()["selector"]
    prepare_openai_clip(s["model"], s["checkpoint"], force)
    try:
        if not force:
            validate_tokenizer(s)
            return
    except RuntimeError:
        pass
    with cache_lock(resolve(s["tokenizer_runtime_dir"]).with_name(".selector-tokenizer")):
        prepare_tokenizer(s, force)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()
    prepare(args.force)


if __name__ == "__main__":
    main()
