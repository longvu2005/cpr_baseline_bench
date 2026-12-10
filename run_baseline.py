#!/usr/bin/env python3
"""Run one benchmark baseline end to end from a single method name.

Default pipeline:
    install method requirements -> checkpoint preparation -> inference
    -> official evaluation -> table rebuilding

Examples:
    python run_baseline.py clip_image
    python run_baseline.py fafa_setmatch --rcr-detection-cache /path/to/rcr/cache/detections
    python run_baseline.py clip_image --skip-install
    python run_baseline.py --list
"""

from __future__ import annotations

import argparse
import json
import os
import shlex
import subprocess
import sys
from time import perf_counter
from dataclasses import dataclass
from pathlib import Path

from benchmark_progress import format_duration
from benchmark_data import (DATA_PROTOCOL, describe_gallery_link, ensure_gallery_layout,
                            manifest_image_digest, split_paths, verify_manifest)
from cpr_person.cache import atomic_json, sha256_file
from cpr_person.protocol import PERSON_METHODS, SHARED_ENCODER_METHODS, RESULT_PROTOCOL, require_aligned_run
from cpr_person.rcr_cache import RCR_DETECTION_ENV, rcr_index_path

ROOT = Path(__file__).resolve().parent
METHOD_ROOTS = (
    ROOT / "methods" / "simple",
    ROOT / "methods" / "published",
)
EXTERNAL_CHECKPOINT_UNAVAILABLE = 42
SCORE_DEPENDENCIES = {
    "reid_set_qwen_edit_proxy": ("groundingdino_clipreid_set", "qwen_image_edit_clip"),
    "retrieve_qwen25vl_rerank": ("groundingdino_clipreid_set_text",),
}


@dataclass(frozen=True)
class MethodSpec:
    method_id: str
    directory: Path

    @property
    def relative_directory(self) -> Path:
        return self.directory.relative_to(ROOT)

    @property
    def config_path(self) -> Path:
        return self.directory / "config.yaml"

    @property
    def requirements_path(self) -> Path:
        return self.directory / "requirements.txt"

    @property
    def run_path(self) -> Path:
        return self.directory / "run.py"

    @property
    def checkpoint_path(self) -> Path:
        return self.directory / "download_checkpoint.py"

    @property
    def aliases(self) -> tuple[str, ...]:
        return tuple(sorted({self.method_id, self.directory.name}))


def read_method_id(config_path: Path) -> str:
    """Read the top-level `method:` value without requiring PyYAML."""
    for raw_line in config_path.read_text(encoding="utf-8").splitlines():
        if not raw_line or raw_line[0].isspace():
            continue
        if not raw_line.startswith("method:"):
            continue

        value = raw_line.split(":", 1)[1].split("#", 1)[0].strip()
        value = value.strip("'\"")
        if not value:
            break
        return value

    raise ValueError(f"Missing top-level `method:` in {config_path.relative_to(ROOT)}")


def discover_methods() -> list[MethodSpec]:
    methods: list[MethodSpec] = []
    seen_ids: dict[str, Path] = {}
    incomplete: list[str] = []

    for method_root in METHOD_ROOTS:
        if not method_root.is_dir():
            continue

        for directory in sorted(path for path in method_root.iterdir() if path.is_dir()):
            config_path = directory / "config.yaml"
            if not config_path.is_file():
                continue

            missing = [
                filename
                for filename in ("requirements.txt", "run.py")
                if not (directory / filename).is_file()
            ]
            if missing:
                incomplete.append(
                    f"{directory.relative_to(ROOT)}: missing {', '.join(missing)}"
                )
                continue

            method_id = read_method_id(config_path)
            previous = seen_ids.get(method_id)
            if previous is not None:
                raise RuntimeError(
                    f"Duplicate method id {method_id!r}: "
                    f"{previous.relative_to(ROOT)} and {directory.relative_to(ROOT)}"
                )

            seen_ids[method_id] = directory
            methods.append(MethodSpec(method_id=method_id, directory=directory))

    if incomplete:
        details = "\n".join(f"  - {item}" for item in incomplete)
        raise RuntimeError(
            "Incomplete benchmark method integration(s) found:\n"
            f"{details}\n"
            "Every configured method must provide requirements.txt and run.py."
        )

    # The two score consumers run after all independent producers.
    return sorted(methods, key=lambda method: method.method_id in SCORE_DEPENDENCIES)


def resolve_method(name: str, methods: list[MethodSpec]) -> MethodSpec:
    exact_matches = [method for method in methods if name in method.aliases]
    if len(exact_matches) == 1:
        return exact_matches[0]
    if len(exact_matches) > 1:
        choices = ", ".join(method.method_id for method in exact_matches)
        raise RuntimeError(f"Ambiguous method name {name!r}: {choices}")

    available = ", ".join(method.method_id for method in methods) or "<none>"
    raise KeyError(f"Unknown method {name!r}. Available methods: {available}")


def format_command(command: list[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def run_step(index: int, total: int, title: str, command: list[str], *,
             child_env: dict[str, str] | None = None) -> None:
    print(flush=True)
    print(f"[{index}/{total}] {title}", flush=True)
    print(f"$ {format_command(command)}", flush=True)
    env = (child_env if child_env is not None else os.environ).copy()
    env["PYTHONUNBUFFERED"] = "1"
    started = perf_counter()
    try:
        subprocess.run(command, cwd=ROOT, check=True, env=env)
    except subprocess.CalledProcessError:
        print(
            f"[{index}/{total}] FAILED after {format_duration(perf_counter() - started)}: {title}",
            flush=True,
        )
        raise
    print(
        f"[{index}/{total}] done in {format_duration(perf_counter() - started)}: {title}",
        flush=True,
    )


def run_checkpoint_step(index: int, total: int, title: str, command: list[str], *,
                        child_env: dict[str, str] | None = None) -> bool:
    """Run checkpoint preparation and distinguish unavailable external artifacts."""
    print(flush=True)
    print(f"[{index}/{total}] {title}", flush=True)
    print(f"$ {format_command(command)}", flush=True)
    env = (child_env if child_env is not None else os.environ).copy()
    env["PYTHONUNBUFFERED"] = "1"
    started = perf_counter()
    completed = subprocess.run(command, cwd=ROOT, check=False, env=env)
    elapsed = format_duration(perf_counter() - started)

    if completed.returncode == 0:
        print(f"[{index}/{total}] done in {elapsed}: {title}", flush=True)
        return True

    if completed.returncode == EXTERNAL_CHECKPOINT_UNAVAILABLE:
        print(f"[{index}/{total}] unavailable after {elapsed}: {title}", flush=True)
        return False

    print(f"[{index}/{total}] FAILED after {elapsed}: {title}", flush=True)
    raise subprocess.CalledProcessError(completed.returncode, command)


def print_skip(index: int, total: int, title: str, message: str) -> None:
    print(flush=True)
    print(f"[{index}/{total}] {title}", flush=True)
    print(f"[skip] {message}", flush=True)


def check_table_builder() -> None:
    """Fail on missing reporting modules before gallery repair or model work."""
    subprocess.run([sys.executable, "-u", str(ROOT / "build_tables.py"), "--check"],
                   cwd=ROOT, check=True)


def run_pipeline(
    method: MethodSpec,
    force_checkpoint: bool,
    skip_install: bool,
) -> bool:
    from baseline_environment import prepare_method_python

    total = 6
    print(f"Method : {method.method_id}", flush=True)
    print(f"Path   : {method.relative_directory}", flush=True)
    run_path = ROOT / "runs" / method.method_id / "run.json"
    run_path.unlink(missing_ok=True)

    if method.method_id in PERSON_METHODS:
        os.environ[RCR_DETECTION_ENV] = str(rcr_index_path(required=True))
    test_info, val_info = (verify_manifest(ROOT, split) for split in ("test", "val"))
    if any("rcr_split_sha256" not in info for info in (test_info, val_info)):
        raise ValueError("Reimport the RCR final export with prepare_data.py to bind the split hashes")
    data_fingerprint = test_info["fingerprint"]
    validation_fingerprint = val_info["fingerprint"]

    from cpr_baselines.preflight import require_readiness
    import yaml
    require_readiness(yaml.safe_load(method.config_path.read_text()), ROOT)
    started = perf_counter()
    print(flush=True)
    print(f"[1/{total}] Validate gallery data", flush=True)
    subprocess.run(
        [sys.executable, "-u", "validate_data.py", "--skip-image-files"],
        cwd=ROOT, check=True,
    )
    gallery_root = ensure_gallery_layout(ROOT, repair=True)
    print(f"Gallery: {describe_gallery_link(ROOT)}", flush=True)
    print(f"Files  : validated canonical gallery at {gallery_root}", flush=True)
    print(f"[1/{total}] done in {format_duration(perf_counter() - started)}: Validate gallery data", flush=True)

    print(flush=True)
    if method.method_id in PERSON_METHODS | SHARED_ENCODER_METHODS:
        from cpr_baselines.scene_runtime import prepare_runtime
        prepare_runtime(skip_install=skip_install)
    print(f"[2/{total}] Prepare isolated method environment", flush=True)
    method_python, method_env = prepare_method_python(
        root=ROOT, method_id=method.method_id,
        requirements_path=method.requirements_path, skip_install=skip_install,
    )
    print(f"[2/{total}] environment ready: {method_python}", flush=True)
    shared_preparer = method.directory / "prepare_person_cache.py"
    if shared_preparer.is_file():
        shared_command = [method_python, "-u", str(shared_preparer)]
        if skip_install:
            shared_command.append("--check-only")
        subprocess.run(shared_command, cwd=ROOT, check=True, env=method_env)

    if method.checkpoint_path.is_file():
        command = [method_python, "-u", str(method.checkpoint_path.relative_to(ROOT))]
        if force_checkpoint:
            command.append("--force")
        if not run_checkpoint_step(3, total, "Prepare checkpoint", command, child_env=method_env):
            print()
            print("Not runnable yet")
            print("----------------")
            print("The selected method requires an external checkpoint that is not available.")
            print("Inference/evaluation were not run, and no fallback scores were produced.")
            return False
    else:
        print_skip(
            3,
            total,
            "Prepare checkpoint",
            "this method has no download_checkpoint.py and declares no automated checkpoint preparation.",
        )

    from cpr_baselines.native_assets import snapshot
    from cpr_baselines.provenance import execution_identity, require_execution_identity
    frozen_config = yaml.safe_load(method.config_path.read_text())
    frozen_config_sha = sha256_file(method.config_path)
    assets_before = snapshot(frozen_config, ROOT)
    implementation_before = execution_identity(method.run_path)["implementation"]
    test_images = manifest_image_digest(ROOT, split_paths(ROOT, "test")[0])
    val_images = manifest_image_digest(ROOT, split_paths(ROOT, "val")[0])
    selector_calibration = None
    if method.method_id in PERSON_METHODS:
        from cpr_person.detection import protocol_config
        from cpr_person.selector_calibration import validate_frozen
        selector_calibration = validate_frozen(protocol_config()["selector"], val_info)
        if selector_calibration is not None and selector_calibration["validation_image_sha256"] != val_images:
            raise RuntimeError("Selector calibration used different VAL image bytes")
        if selector_calibration is not None:
            from cpr_baselines.scene_encoder import scene_identity
            current_encoder = scene_identity()
            calibrated_encoder = selector_calibration["shared_encoder"]
            packages = ("torch", "torchvision", "transformers", "tokenizers", "numpy", "Pillow", "scipy", "huggingface-hub")
            different_versions = any(current_encoder["runtime"]["packages"].get(key) !=
                                     calibrated_encoder["runtime"]["packages"].get(key) for key in packages)
            if different_versions or any(current_encoder[key] != calibrated_encoder[key]
                                         for key in ("protocol", "assets_sha256")):
                raise RuntimeError("Selector calibration used different SigLIP 2 assets/runtime")
            if selector_calibration["detections"]["rcr_cache"]["index_sha256"] != sha256_file(rcr_index_path(required=True)):
                raise RuntimeError("Selector calibration used a different RCR detection index")
    run_step(
        4,
        total,
        "Inference",
        [method_python, "-u", str(method.run_path.relative_to(ROOT))],
        child_env=method_env,
    )
    if verify_manifest(ROOT, "test") != test_info or verify_manifest(ROOT, "val") != val_info:
        raise RuntimeError("RCR manifests changed during inference; rerun this baseline.")
    if (manifest_image_digest(ROOT, split_paths(ROOT, "test")[0]) != test_images
            or manifest_image_digest(ROOT, split_paths(ROOT, "val")[0]) != val_images):
        raise RuntimeError("RCR image bytes changed during inference; rerun this baseline.")
    if sha256_file(method.config_path) != frozen_config_sha or snapshot(frozen_config, ROOT) != assets_before:
        raise RuntimeError("Method config/checkpoints changed during inference")
    if execution_identity(method.run_path)["implementation"] != implementation_before:
        raise RuntimeError("Benchmark implementation changed during inference")
    run = json.loads(run_path.read_text(encoding="utf-8"))
    execution = require_execution_identity(run.get("execution"))
    run.update(config_sha256=frozen_config_sha, config_path=str(method.config_path.relative_to(ROOT)), assets_snapshot=assets_before)
    from cpr_baselines.comparison import comparison
    run["comparison"] = comparison(method.method_id)
    if selector_calibration is not None:
        from cpr_person.selector_calibration import RECEIPT
        run["shared_selector_calibration"] = {
            "selection_split": "val", "artifact": str(RECEIPT.relative_to(ROOT)),
            "artifact_sha256": sha256_file(RECEIPT),
            "objective": selector_calibration["objective"],
            "selected": selector_calibration["selected"],
        }
        run["cpr_supervision"] = "Val only"
        run["validation_fingerprint"] = validation_fingerprint
    if run.get("method") != method.method_id:
        raise ValueError(f"Inference wrote mismatched method metadata: {run_path}")
    require_aligned_run(run, method.method_id)
    if run.get("data_fingerprint") != data_fingerprint:
        raise RuntimeError("Inference used a different test dataset")
    recorded_images = run.get("shared_person_protocol", {}).get("detections_fingerprint", {}).get(
        "gallery_image_content_sha256", run.get("image_provenance", {}).get("gallery_image_content_sha256"))
    if recorded_images != test_images:
        raise RuntimeError("Inference lacks matching gallery image provenance; rerun with the current adapter")
    if run.get("cpr_supervision") == "Val only" and run.get("validation_fingerprint") != validation_fingerprint:
        raise RuntimeError("Tuned inference lacks matching validation provenance")
    from cpr_baselines.evidence import persist_evidence
    run = persist_evidence(run, run_path.parent, ROOT)
    run["execution_receipt"] = {"schema": "native-method-run-v1", "method": method.method_id,
        "entrypoint_sha256": sha256_file(method.run_path), "complete_canonical_test_gallery": True,
        "process_succeeded": True, "environment": execution, "synthetic_model_substitution": False}
    run["split_sha256"] = test_info["rcr_split_sha256"]
    if run.get("validation_fingerprint") is not None:
        run["validation_sha256"] = val_info["rcr_split_sha256"]
        run["validation_image_sha256"] = val_images
    run.update(result_protocol=RESULT_PROTOCOL, implementation=implementation_before, split="test", data_protocol=DATA_PROTOCOL, data_fingerprint=data_fingerprint,
               scores_sha256=sha256_file(run_path.with_name("scores.npy")))
    atomic_json(run_path, run)
    run_step(
        5,
        total,
        "Official evaluation",
        [sys.executable, "-u", "evaluate.py", "--method", method.method_id],
    )
    run_step(
        6,
        total,
        "Build benchmark tables",
        [sys.executable, "-u", "build_tables.py"],
    )

    print()
    print("Done")
    print("----")
    print(f"runs/{method.method_id}/scores.npy")
    print(f"runs/{method.method_id}/run.json")
    print(f"outputs/{method.method_id}/metrics.json")
    print(f"outputs/{method.method_id}/run.json")
    print("tables/table1_main.csv")
    print("tables/table2_cases.csv")
    return True


def print_methods(methods: list[MethodSpec]) -> None:
    if not methods:
        print("No runnable methods found.")
        return

    print("Available methods")
    print("-----------------")
    for method in methods:
        aliases = [alias for alias in method.aliases if alias != method.method_id]
        alias_text = f"  aliases: {', '.join(aliases)}" if aliases else ""
        print(f"{method.method_id:<24} {method.relative_directory}{alias_text}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=(
            "Install the selected method requirements, prepare its checkpoint when "
            "supported, run inference, evaluate it, and rebuild benchmark tables."
        )
    )
    parser.add_argument(
        "method",
        nargs="?",
        help="Method ID or method directory name, e.g. clip_image or fafa_setmatch.",
    )
    modes = parser.add_mutually_exclusive_group()
    modes.add_argument(
        "--list",
        action="store_true",
        help="List discovered runnable methods and exit.",
    )
    parser.add_argument(
        "--rcr-detection-cache", type=Path,
        help="Completed RCR BPJDet-S cache directory or index.pt for person baselines.",
    )
    parser.add_argument("--rcr-scene-cache", type=Path, help="Original RCR cache/scene directory or index.pt for native CLIP global reuse")
    modes.add_argument("--preflight", action="store_true", help="Report native prerequisites without installing or running models")
    modes.add_argument("--all", action="store_true", help="Run all discovered methods in dependency order.")
    modes.add_argument("--tables-only", action="store_true",
                       help="Rebuild tables from evaluated outputs without installing or running methods.")
    parser.add_argument(
        "--skip-install",
        action="store_true",
        help=(
            "Use a previously prepared isolated method environment without "
            "installing dependencies. Fails if missing or stale."
        ),
    )
    parser.add_argument(
        "--force-checkpoint",
        action="store_true",
        help="Pass --force to the method-local checkpoint preparer.",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.rcr_detection_cache is not None:
        os.environ[RCR_DETECTION_ENV] = str(args.rcr_detection_cache.expanduser().absolute())
    if args.rcr_scene_cache is not None:
        os.environ["CPR_RCR_SCENE_CACHE"] = str(args.rcr_scene_cache.expanduser().absolute())
    if args.method and (args.all or args.tables_only):
        raise SystemExit("Choose a method, --all, or --tables-only.")
    if args.tables_only:
        check_table_builder()
        run_step(1, 1, "Build benchmark tables", [sys.executable, "-u", str(ROOT / "build_tables.py")])
        return
    try:
        methods = discover_methods()
    except (RuntimeError, ValueError) as error:
        raise SystemExit(str(error)) from error

    if args.preflight:
        import yaml
        from cpr_baselines.preflight import method_readiness
        selected = [resolve_method(args.method, methods)] if args.method else methods
        results = [method_readiness(yaml.safe_load(method.config_path.read_text()), ROOT) for method in selected]
        path = ROOT / "runs/preflight.json"
        atomic_json(path, results)
        print(json.dumps(results, indent=2))
        if any(not result["prerequisites_passed"] for result in results):
            raise SystemExit(1)
        return
    if args.list:
        print_methods(methods)
        return

    if args.all:
        check_table_builder()
        failures, status = [], {}
        for method in methods:
            blocked = [source for source in SCORE_DEPENDENCIES.get(method.method_id, ())
                       if status.get(source, {}).get("state") != "completed"]
            if blocked:
                (ROOT/'runs'/method.method_id/'run.json').unlink(missing_ok=True)
                status[method.method_id] = {"state": "blocked", "dependencies": blocked}
                failures.append(method.method_id)
            else:
                try:
                    completed = run_pipeline(method, args.force_checkpoint, args.skip_install)
                    status[method.method_id] = {"state": "unavailable" if completed is False else "completed"}
                    if completed is False: failures.append(method.method_id)
                except (subprocess.CalledProcessError, FileNotFoundError, RuntimeError, ValueError) as error:
                    status[method.method_id] = {"state": "failed", "reason": str(error)}
                    failures.append(method.method_id)
            atomic_json(ROOT/"runs/batch_status.json", status)
        if failures: raise SystemExit("Failed methods: " + ", ".join(failures))
        return

    if not args.method:
        raise SystemExit("Missing method name. Use `python run_baseline.py --list` to see options.")

    try:
        method = resolve_method(args.method, methods)
    except (KeyError, RuntimeError) as error:
        raise SystemExit(str(error)) from error

    check_table_builder()
    if run_pipeline(method, args.force_checkpoint, args.skip_install) is False:
        raise SystemExit(EXTERNAL_CHECKPOINT_UNAVAILABLE)


if __name__ == "__main__":
    main()
