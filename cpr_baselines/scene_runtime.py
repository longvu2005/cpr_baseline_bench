"""One isolated SigLIP 2 runtime for retrieval and public Subject localization."""

import os
from pathlib import Path
import json

from cpr_person.cache import ROOT
from .provenance import probe_runtime


def prepare_runtime(*, skip_install=False):
    from baseline_environment import prepare_method_python

    python, env = prepare_method_python(
        root=ROOT,
        method_id="shared_siglip2",
        requirements_path=Path(__file__).with_name("scene-requirements.txt"),
        skip_install=skip_install,
    )
    os.environ["CPR_SHARED_ENCODER_PYTHON"] = python
    os.environ["CPR_SELECTOR_RUNTIME"] = json.dumps(
        probe_runtime(python, isolated=True), sort_keys=True
    )
    return python, env


def scene_python():
    value = os.environ.get("CPR_SHARED_ENCODER_PYTHON") or str(
        ROOT / ".baseline_venvs/shared_siglip2/bin/python"
    )
    if not Path(value).is_file():
        raise RuntimeError("Missing shared SigLIP 2 runtime; run through run_baseline.py")
    return str(Path(value).absolute())
