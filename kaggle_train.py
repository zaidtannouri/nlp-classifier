import json
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path


INPUT_ROOT = Path("/kaggle/input")
WORK_ROOT = Path("/kaggle/working")

BUILD_ROOT = Path(tempfile.gettempdir()) / "kaggle_build"

DEFAULT_NPROC_PER_NODE = 2
DEFAULT_ARTIFACTS_DIR = "outputs"


def print_section(message):
    print(f"\n{'=' * 60}\n{message}\n{'=' * 60}", flush=True)


# ============================================================
# Source dataset and settings
# ============================================================

def find_source():
    settings_files = [
        *INPUT_ROOT.glob("*/kaggle_train_args.json"),
        *INPUT_ROOT.glob("*/*/kaggle_train_args.json"),
    ]

    sources = sorted({path.parent for path in settings_files})

    if len(sources) != 1:
        raise RuntimeError(
            f"Expected exactly one source dataset, found {len(sources)}: "
            f"{sources}"
        )

    return sources[0]


def load_settings(source):
    settings_path = source / "kaggle_train_args.json"

    with settings_path.open(encoding="utf-8-sig") as file:
        settings = json.load(file)

    if not isinstance(settings, dict):
        raise ValueError(
            "kaggle_train_args.json must contain a JSON object."
        )

    return settings


def validate_settings(settings, project):
    script = settings.get("training_script", "train.py")
    train_args = settings.get("train_args", [])
    nproc_per_node = settings.get(
        "nproc_per_node",
        DEFAULT_NPROC_PER_NODE,
    )
    artifacts_dir = settings.get(
        "artifacts_dir",
        DEFAULT_ARTIFACTS_DIR,
    )

    if not isinstance(script, str) or not script.strip():
        raise ValueError(
            "training_script must be a non-empty string."
        )

    if not isinstance(train_args, list):
        raise ValueError("train_args must be a list.")

    if not all(isinstance(arg, str) for arg in train_args):
        raise ValueError(
            "Every train_args entry must be a string."
        )

    if (
        not isinstance(nproc_per_node, int)
        or isinstance(nproc_per_node, bool)
        or nproc_per_node < 1
    ):
        raise ValueError(
            "nproc_per_node must be a positive integer."
        )

    if (
        not isinstance(artifacts_dir, str)
        or not artifacts_dir.strip()
        or Path(artifacts_dir).is_absolute()
        or ".." in Path(artifacts_dir).parts
    ):
        raise ValueError(
            "artifacts_dir must be a relative path inside the project."
        )

    script_path = project / script

    if not script_path.is_file():
        raise FileNotFoundError(
            f"Training script not found: {script_path}"
        )

    return script, train_args, nproc_per_node, artifacts_dir


# ============================================================
# Project and environment
# ============================================================

def prepare_project(source):
    project = BUILD_ROOT / source.name

    if project.exists():
        shutil.rmtree(project)

    project.parent.mkdir(parents=True, exist_ok=True)

    # copyfile avoids carrying over the read-only permissions of
    # /kaggle/input.
    shutil.copytree(
        source,
        project,
        copy_function=shutil.copyfile,
    )

    return project


def run_setup(command, cwd=None):
    result = subprocess.run(
        command,
        cwd=cwd,
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        raise RuntimeError(
            f"Command failed: {' '.join(command)}\n\n"
            f"STDOUT:\n{result.stdout}\n"
            f"STDERR:\n{result.stderr}"
        )


def prepare_environment(project):
    if not shutil.which("uv"):
        print("Installing uv...", flush=True)

        run_setup(
            [sys.executable, "-m", "pip", "install", "uv"]
        )

    run_setup(
        ["uv", "sync", "--locked", "--no-dev"],
        cwd=project,
    )


# ============================================================
# GPUs
# ============================================================

def count_gpus():
    if not shutil.which("nvidia-smi"):
        return 0

    result = subprocess.run(
        ["nvidia-smi", "-L"],
        capture_output=True,
        text=True,
    )

    if result.returncode != 0:
        return 0

    return sum(
        1
        for line in result.stdout.splitlines()
        if line.startswith("GPU")
    )


# ============================================================
# Training
# ============================================================

def run_training(project, script, train_args, nproc_per_node):
    gpu_count = count_gpus()

    if gpu_count == 0:
        raise RuntimeError("No GPU was detected in this kernel.")

    if nproc_per_node > gpu_count:
        print(
            f"Requested {nproc_per_node} processes but only "
            f"{gpu_count} GPU(s) are available. "
            f"Using {gpu_count}.",
            flush=True,
        )

        nproc_per_node = gpu_count

    command = [
        "uv",
        "run",
        "--no-sync",
        "torchrun",
        "--standalone",
        f"--nproc_per_node={nproc_per_node}",
        script,
        *train_args,
    ]

    print_section("STARTING TRAINING")

    print(f"GPUs      : {gpu_count}")
    print(f"Processes : {nproc_per_node}")
    print(f"Script    : {script}")
    print(f"Arguments : {' '.join(train_args) or 'None'}")
    print(flush=True)

    subprocess.run(
        command,
        cwd=project,
        check=True,
    )


# ============================================================
# Artifacts
# ============================================================

def collect_artifacts(project, artifacts_dir):
    """
    Copy the contents of <project>/<artifacts_dir> to /kaggle/working.

    The resulting kernel output mirrors the local artifacts layout:
      checkpoints/<experiment>/, classifiers/<experiment>/,
      results/<experiment>/, ...
    """

    source = project / artifacts_dir

    if not source.is_dir():
        print(
            f"No artifacts directory found at {source}.",
            flush=True,
        )
        return

    WORK_ROOT.mkdir(parents=True, exist_ok=True)

    for item in source.iterdir():
        target = WORK_ROOT / item.name

        if item.is_dir():
            shutil.copytree(
                item,
                target,
                dirs_exist_ok=True,
            )
        else:
            shutil.copy2(item, target)

    print(f"Artifacts copied to {WORK_ROOT}.", flush=True)


def main():
    print_section("KAGGLE TRAINING LAUNCHER")

    source = find_source()
    settings = load_settings(source)

    print("Source dataset found.")
    print(f"Experiment: {settings.get('experiment_name', 'unknown')}")

    print_section("PREPARING PROJECT")
    project = prepare_project(source)
    print(f"Project ready: {project}")

    script, train_args, nproc_per_node, artifacts_dir = (
        validate_settings(settings, project)
    )

    print_section("PREPARING ENVIRONMENT")
    prepare_environment(project)
    print("Environment ready.")

    try:
        run_training(
            project,
            script,
            train_args,
            nproc_per_node,
        )

    finally:
        # Keep whatever was produced, even if training failed.
        print_section("COLLECTING ARTIFACTS")
        collect_artifacts(project, artifacts_dir)


if __name__ == "__main__":
    main()