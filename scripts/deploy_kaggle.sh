
#!/usr/bin/env bash

set -Eeuo pipefail

# ============================================================
# 0. PARAMETERS
# ============================================================

DEFAULT_CONFIG="configs/kaggle_config.yaml"
EXPERIMENT_CONFIG=""
TRAINING_SCRIPT="train.py"
NPROC_PER_NODE=2
MACHINE_SHAPE="NvidiaTeslaT4"
POLL_INTERVAL_SECONDS=30
TIMEOUT_MINUTES=600
UPLOAD_VERIFICATION_TIMEOUT_MINUTES=10

while [[ $# -gt 0 ]]; do
    case "$1" in
        --default-config)
            DEFAULT_CONFIG="$2"
            shift 2
            ;;
        --experiment-config)
            EXPERIMENT_CONFIG="$2"
            shift 2
            ;;
        --training-script)
            TRAINING_SCRIPT="$2"
            shift 2
            ;;
        --nproc-per-node)
            NPROC_PER_NODE="$2"
            shift 2
            ;;
        --machine-shape)
            MACHINE_SHAPE="$2"
            shift 2
            ;;
        --poll-interval-seconds)
            POLL_INTERVAL_SECONDS="$2"
            shift 2
            ;;
        --timeout-minutes)
            TIMEOUT_MINUTES="$2"
            shift 2
            ;;
        --upload-verification-timeout-minutes)
            UPLOAD_VERIFICATION_TIMEOUT_MINUTES="$2"
            shift 2
            ;;
        -h|--help)
            cat <<'EOF'
Usage:
  ./scripts/deploy_kaggle.sh [options]

Options:
  --default-config PATH
  --experiment-config PATH
  --training-script PATH
  --nproc-per-node INTEGER
  --machine-shape NAME
  --poll-interval-seconds INTEGER
  --timeout-minutes INTEGER
  --upload-verification-timeout-minutes INTEGER
EOF
            exit 0
            ;;
        *)
            echo "Unknown argument: $1" >&2
            exit 1
            ;;
    esac
done

# ============================================================
# GENERAL HELPERS
# ============================================================

die() {
    echo "ERROR: $*" >&2
    exit 1
}

info() {
    echo "$*"
}

warn() {
    echo "WARNING: $*" >&2
}

require_command() {
    command -v "$1" >/dev/null 2>&1 ||
        die "$1 was not found. Install it first."
}

# Convert paths for Windows-native applications.
# On Linux/WSL, preserve the original path.
to_native_path() {
    local path="$1"

    if command -v cygpath >/dev/null 2>&1; then
        cygpath -w "$path"
    else
        printf '%s\n' "$path"
    fi
}

# Remove carriage returns from array elements.
# Git Bash can receive CRLF output from Windows Python.
strip_carriage_returns() {
    local array_name="$1"
    local -n values="$array_name"

    local index

    for index in "${!values[@]}"; do
        values[index]="${values[index]//$'\r'/}"
    done
}

# ============================================================
# 1. PROJECT CONFIGURATION
# ============================================================

SCRIPT_DIR="$(cd -- "$(dirname -- "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(cd -- "$SCRIPT_DIR/.." && pwd)"
PROJECT_NAME="$(basename -- "$PROJECT_ROOT")"

PROJECT_SLUG="$(
    PROJECT_NAME="$PROJECT_NAME" python - <<'PY'
import os
import re

name = os.environ["PROJECT_NAME"].lower()
slug = re.sub(r"[^a-z0-9]+", "-", name).strip("-")

print(slug)
PY
)"

ENV_FILE="$PROJECT_ROOT/.env"

TEMP_ROOT="${TMPDIR:-/tmp}/${PROJECT_SLUG}-kaggle"
DATASET_DIR="$TEMP_ROOT/source"
KERNEL_DIR="$TEMP_ROOT/kernel"

# ============================================================
# 2. VALIDATE PROJECT
# ============================================================

[[ "$POLL_INTERVAL_SECONDS" =~ ^[0-9]+$ ]] ||
    die "PollIntervalSeconds must be an integer."

[[ "$TIMEOUT_MINUTES" =~ ^[0-9]+$ ]] ||
    die "TimeoutMinutes must be an integer."

[[ "$UPLOAD_VERIFICATION_TIMEOUT_MINUTES" =~ ^[0-9]+$ ]] ||
    die "UploadVerificationTimeoutMinutes must be an integer."

[[ "$NPROC_PER_NODE" =~ ^[0-9]+$ ]] ||
    die "NProcPerNode must be an integer."

(( POLL_INTERVAL_SECONDS >= 5 )) ||
    die "PollIntervalSeconds must be at least 5."

(( TIMEOUT_MINUTES >= 1 )) ||
    die "TimeoutMinutes must be greater than zero."

(( UPLOAD_VERIFICATION_TIMEOUT_MINUTES >= 1 )) ||
    die "UploadVerificationTimeoutMinutes must be greater than zero."

(( NPROC_PER_NODE >= 1 )) ||
    die "NProcPerNode must be at least 1."

require_command uv
require_command python

REQUIRED_FILES=(
    ".env"
    "pyproject.toml"
    "uv.lock"
    "$TRAINING_SCRIPT"
    "kaggle_train.py"
    "$DEFAULT_CONFIG"
)

if [[ -n "$EXPERIMENT_CONFIG" ]]; then
    REQUIRED_FILES+=("$EXPERIMENT_CONFIG")
fi

for file in "${REQUIRED_FILES[@]}"; do
    [[ -f "$PROJECT_ROOT/$file" ]] ||
        die "Required file not found: $file"
done

[[ -s "$ENV_FILE" ]] ||
    die ".env is empty."

# ============================================================
# 3. LOAD KAGGLE CREDENTIALS
# ============================================================

import_dotenv_value() {
    local file="$1"
    local variable="$2"

    python - "$file" "$variable" <<'PY'
import sys

path, target = sys.argv[1:3]

with open(path, encoding="utf-8") as file:
    for line in file:
        line = line.strip()

        if not line or line.startswith("#"):
            continue

        if line.startswith("export "):
            line = line[len("export "):].strip()

        if "=" not in line:
            continue

        name, value = line.split("=", 1)

        if name.strip() != target:
            continue

        value = value.strip()

        if (
            len(value) >= 2
            and value[0] == value[-1]
            and value[0] in ("'", '"')
        ):
            value = value[1:-1]

        print(value, end="")
        break
PY
}

if [[ -z "${KAGGLE_API_TOKEN:-}" ]]; then
    KAGGLE_API_TOKEN="$(
        import_dotenv_value "$ENV_FILE" "KAGGLE_API_TOKEN"
    )"
    export KAGGLE_API_TOKEN
fi

[[ -n "${KAGGLE_API_TOKEN:-}" ]] ||
    die "KAGGLE_API_TOKEN was not found."

info "Kaggle credentials loaded."

# ============================================================
# 4. GENERAL KAGGLE HELPERS
# ============================================================

invoke_kaggle() {
    local output
    local exit_code=0

    output="$(
        uv run \
            --project "$PROJECT_ROOT" \
            --no-sync \
            python -m kaggle "$@" 2>&1
    )" || exit_code=$?

    if (( exit_code != 0 )); then
        die "Kaggle command failed (exit code $exit_code):"$'\n'"$output"
    fi

    printf '%s' "$output"
}

get_kaggle_username() {
    if [[ -n "${KAGGLE_USERNAME:-}" ]]; then
        printf '%s' "${KAGGLE_USERNAME//[[:space:]]/}"
        return
    fi

    local from_env_file

    from_env_file="$(
        import_dotenv_value "$ENV_FILE" "KAGGLE_USERNAME"
    )"

    if [[ -n "$from_env_file" ]]; then
        printf '%s' "$from_env_file"
        return
    fi

    local config_view
    config_view="$(invoke_kaggle config view)"

    local username

    username="$(
        printf '%s\n' "$config_view" |
            sed -nE 's/.*username:[[:space:]]*([^[:space:]]+).*/\1/p' |
            tail -n 1
    )"

    [[ -n "$username" ]] ||
        die "Could not determine Kaggle username. Set KAGGLE_USERNAME in .env."

    printf '%s' "$username"
}

# ============================================================
# 5. READ MERGED CONFIGURATION
# ============================================================

mkdir -p "$TEMP_ROOT"

CONFIG_HELPER="$TEMP_ROOT/read_config.py"

cat > "$CONFIG_HELPER" <<'PY'
import json
import sys
from pathlib import Path

from omegaconf import OmegaConf

from nlp_classifier.configs import load_config


default_path = Path(sys.argv[1])
experiment_path = Path(sys.argv[2]) if len(sys.argv) > 2 else None

config = load_config(
    default_path=default_path,
    experiment_path=experiment_path,
)


def select_container(path):
    value = OmegaConf.select(config, path)

    if value is None:
        return None

    return OmegaConf.to_container(value, resolve=True)


def required_string(value, description):
    if value is None or not str(value).strip():
        raise ValueError(f"Missing {description} in configuration.")

    return str(value).strip()


def process_source(source, description, datasets, competitions, local_paths):
    if not isinstance(source, dict):
        raise ValueError(f"{description} must be a configuration mapping.")

    provider = str(source.get("provider", "")).lower().strip()

    if provider == "local":
        path = required_string(
            source.get("path"),
            f"{description}.path",
        )

        local_paths.append(path)
        return

    if provider != "kaggle":
        raise ValueError(
            f"Unsupported provider '{provider}' in {description}. "
            "Supported providers: local, kaggle."
        )

    resource = str(source.get("resource", "")).lower().strip()

    resource_id = required_string(
        source.get("id"),
        f"{description}.id",
    )

    if resource == "dataset":
        datasets.append(resource_id)

    elif resource == "competition":
        competitions.append(resource_id)

    else:
        raise ValueError(
            f"Unsupported resource '{resource}' in {description}. "
            "Supported resources: dataset, competition."
        )


experiment_name = OmegaConf.select(config, "experiment.name")

if not experiment_name:
    model_name = OmegaConf.select(config, "model.name")

    if model_name:
        experiment_name = str(model_name).replace("/", "--")

if not experiment_name:
    experiment_name = "experiment"

artifacts_dir = (
    OmegaConf.select(config, "artifacts.directory") or "outputs"
)

main = select_container("data.main")

if not isinstance(main, dict):
    raise ValueError("data.main must be configured.")

dataset_sources = []
competition_sources = []
local_paths = []

process_source(
    main,
    "data.main",
    dataset_sources,
    competition_sources,
    local_paths,
)

external = select_container("data.external")

if external and external.get("enabled", False):
    sources = external.get("sources") or []

    for index, source in enumerate(sources):
        process_source(
            source,
            f"data.external.sources[{index}]",
            dataset_sources,
            competition_sources,
            local_paths,
        )

dataset_sources = list(dict.fromkeys(dataset_sources))
competition_sources = list(dict.fromkeys(competition_sources))
local_paths = list(dict.fromkeys(local_paths))

print(json.dumps({
    "experiment": str(experiment_name),
    "artifacts": str(artifacts_dir),
    "dataset_sources": dataset_sources,
    "competition_sources": competition_sources,
    "local_paths": local_paths,
}))
PY

CONFIG_ARGS=("$DEFAULT_CONFIG")

if [[ -n "$EXPERIMENT_CONFIG" ]]; then
    CONFIG_ARGS+=("$EXPERIMENT_CONFIG")
fi

DEPLOYMENT_INFO="$(
    cd "$PROJECT_ROOT"

    uv run \
        --project "$PROJECT_ROOT" \
        --no-sync \
        python "$CONFIG_HELPER" "${CONFIG_ARGS[@]}"
)" || die "Could not read deployment configuration."

python -c 'import json,sys; json.load(sys.stdin)' <<< "$DEPLOYMENT_INFO" ||
    die "Could not parse deployment configuration."

EXPERIMENT_NAME="$(
    python -c 'import json,sys; print(json.load(sys.stdin)["experiment"])' \
        <<< "$DEPLOYMENT_INFO"
)"

ARTIFACTS_DIRECTORY="$(
    python -c 'import json,sys; print(json.load(sys.stdin)["artifacts"])' \
        <<< "$DEPLOYMENT_INFO"
)"

mapfile -t DATASET_SOURCES_FROM_CONFIG < <(
    python -c '
import json,sys
for item in json.load(sys.stdin)["dataset_sources"]:
    print(item)
' <<< "$DEPLOYMENT_INFO"
)
strip_carriage_returns DATASET_SOURCES_FROM_CONFIG

mapfile -t COMPETITION_SOURCES < <(
    python -c '
import json,sys
for item in json.load(sys.stdin)["competition_sources"]:
    print(item)
' <<< "$DEPLOYMENT_INFO"
)
strip_carriage_returns COMPETITION_SOURCES

mapfile -t LOCAL_DATA_PATHS < <(
    python -c '
import json,sys
for item in json.load(sys.stdin)["local_paths"]:
    print(item)
' <<< "$DEPLOYMENT_INFO"
)
strip_carriage_returns LOCAL_DATA_PATHS

# ============================================================
# 6. REMOTE DATASET INFORMATION
# ============================================================

get_remote_dataset_info() {
    local dataset_id="$1"
    local csv_output

    csv_output="$(
        invoke_kaggle \
            datasets files "$dataset_id" \
            --csv \
            --page-size 200
    )"

    python -c '
import csv
import io
import json
import sys

rows = csv.DictReader(io.StringIO(sys.stdin.read()))

for row in rows:
    if row.get("name") == "deployment-manifest.json":
        print(json.dumps({
            "size": int(row["size"]),
            "creationDate": row.get("creationDate", "")
        }))
        break
' <<< "$csv_output"
}

# ============================================================
# 7. DERIVED NAMES AND CONFIGURATION
# ============================================================

rm -rf "$TEMP_ROOT"
mkdir -p "$DATASET_DIR" "$KERNEL_DIR"

KAGGLE_USERNAME="$(get_kaggle_username)"

KERNEL_SLUG="${PROJECT_SLUG}-training"
DATASET_SLUG="${PROJECT_SLUG}-source"

KERNEL_ID="${KAGGLE_USERNAME}/${KERNEL_SLUG}"
DATASET_ID="${KAGGLE_USERNAME}/${DATASET_SLUG}"

SAFE_EXPERIMENT_NAME="$(
    EXPERIMENT_NAME="$EXPERIMENT_NAME" python - <<'PY'
import os
import re

name = os.environ["EXPERIMENT_NAME"]
safe = re.sub(r'[<>:"/\\|?*\x00-\x1f]', "_", name)

print(safe)
PY
)"

info ""
info "Deployment configuration:"
info "Kaggle user:       $KAGGLE_USERNAME"
info "Experiment:        $EXPERIMENT_NAME"
info "Kernel:            $KERNEL_ID"
info "Source dataset:    $DATASET_ID"
info "External datasets: ${#DATASET_SOURCES_FROM_CONFIG[@]}"
info "Competitions:      ${#COMPETITION_SOURCES[@]}"
info "Local paths:       ${#LOCAL_DATA_PATHS[@]}"

# ============================================================
# 8. PREPARE SOURCE DATASET
# ============================================================

info ""
info "Preparing source dataset..."

mkdir -p "$DATASET_DIR"

STAGING_HELPER="$TEMP_ROOT/stage_files.py"

cat > "$STAGING_HELPER" <<'PY'
import shutil
import subprocess
import sys
from pathlib import Path


project_root = Path(sys.argv[1]).resolve()
dataset_dir = Path(sys.argv[2]).resolve()
script_path = Path(sys.argv[3]).resolve()
local_paths = sys.argv[4:]


files = []

try:
    result = subprocess.run(
        [
            "git",
            "-C",
            str(project_root),
            "ls-files",
            "--cached",
            "--others",
            "--exclude-standard",
        ],
        capture_output=True,
        text=True,
        check=True,
    )

    files = [
        line.strip()
        for line in result.stdout.splitlines()
        if line.strip()
    ]

except (FileNotFoundError, subprocess.CalledProcessError):
    for path in project_root.rglob("*"):
        if path.is_file():
            files.append(path.relative_to(project_root).as_posix())


excluded_directories = {
    ".git",
    ".venv",
    "outputs",
    "__pycache__",
    ".pytest_cache",
    ".ruff_cache",
    ".mypy_cache",
    "node_modules",
}

try:
    self_relative_path = script_path.relative_to(project_root).as_posix()
except ValueError:
    self_relative_path = None


def should_exclude(relative_path):
    path = Path(relative_path)
    parts = path.parts

    if any(part in excluded_directories for part in parts):
        return True

    if path.name == ".env" or path.name.startswith(".env."):
        return True

    if parts[:2] == ("data", "raw"):
        return True

    if relative_path in {
        "kaggle_train.py",
        "kernel-metadata.json",
    }:
        return True

    if relative_path == self_relative_path:
        return True

    return False


for relative_path in files:
    relative_path = relative_path.replace("\\", "/")

    if should_exclude(relative_path):
        continue

    source = project_root / relative_path

    if not source.is_file():
        continue

    destination = dataset_dir / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    shutil.copy2(source, destination)


print("Project files staged.")


for configured_path in local_paths:
    path = Path(configured_path)

    if not path.is_absolute():
        path = project_root / path

    resolved_path = path.resolve()

    if not resolved_path.exists():
        raise FileNotFoundError(
            f"Configured local data path does not exist: {configured_path}"
        )

    try:
        relative_path = resolved_path.relative_to(project_root)
    except ValueError:
        raise ValueError(
            "Local data path must be inside the project directory: "
            f"{configured_path}"
        )

    destination = dataset_dir / relative_path
    destination.parent.mkdir(parents=True, exist_ok=True)

    if resolved_path.is_dir():
        shutil.copytree(
            resolved_path,
            destination,
            dirs_exist_ok=True,
        )
    else:
        shutil.copy2(resolved_path, destination)

    print(f"Staged local data: {configured_path}")


if (dataset_dir / ".env").exists():
    raise RuntimeError(".env must not be uploaded to Kaggle.")

print("Source dataset prepared.")
print("Local secrets excluded.")
PY

python "$STAGING_HELPER" \
    "$PROJECT_ROOT" \
    "$DATASET_DIR" \
    "${BASH_SOURCE[0]}" \
    "${LOCAL_DATA_PATHS[@]}"

# ============================================================
# 9. TRAINING SETTINGS
# ============================================================

TRAIN_ARGS=(
    "--default"
    "$DEFAULT_CONFIG"
)

if [[ -n "$EXPERIMENT_CONFIG" ]]; then
    TRAIN_ARGS+=(
        "--experiment"
        "$EXPERIMENT_CONFIG"
    )
fi

python - \
    "$DATASET_DIR/kaggle_train_args.json" \
    "$TRAINING_SCRIPT" \
    "$NPROC_PER_NODE" \
    "$ARTIFACTS_DIRECTORY" \
    "$EXPERIMENT_NAME" \
    "${TRAIN_ARGS[@]}" <<'PY'
import json
import sys

output_path = sys.argv[1]
training_script = sys.argv[2]
nproc_per_node = int(sys.argv[3])
artifacts_dir = sys.argv[4]
experiment_name = sys.argv[5]
train_args = sys.argv[6:]

settings = {
    "train_args": train_args,
    "training_script": training_script,
    "nproc_per_node": nproc_per_node,
    "artifacts_dir": artifacts_dir,
    "experiment_name": experiment_name,
}

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(settings, file, indent=4)
PY

# ============================================================
# 10. DEPLOYMENT MANIFEST
# ============================================================

DEPLOYMENT_ID="$(python -c 'import uuid; print(uuid.uuid4())')"

MANIFEST_PATH="$DATASET_DIR/deployment-manifest.json"

PROJECT_SLUG="$PROJECT_SLUG" \
EXPERIMENT_NAME="$EXPERIMENT_NAME" \
DEPLOYMENT_ID="$DEPLOYMENT_ID" \
DEPLOYMENT_INFO="$DEPLOYMENT_INFO" \
MANIFEST_PATH="$MANIFEST_PATH" \
python - <<'PY'
import json
import os
from datetime import datetime, timezone

deployment_info = json.loads(os.environ["DEPLOYMENT_INFO"])

manifest = {
    "project": os.environ["PROJECT_SLUG"],
    "experiment": os.environ["EXPERIMENT_NAME"],
    "deployment_id": os.environ["DEPLOYMENT_ID"],
    "created_at": datetime.now(timezone.utc).isoformat(),
    "dataset_sources": deployment_info["dataset_sources"],
    "competition_sources": deployment_info["competition_sources"],
    "local_data_paths": deployment_info["local_paths"],
}

with open(os.environ["MANIFEST_PATH"], "w", encoding="utf-8") as file:
    json.dump(manifest, file, indent=4)
PY

EXPECTED_MANIFEST_SIZE="$(wc -c < "$MANIFEST_PATH" | tr -d '[:space:]')"

# ============================================================
# 11. DATASET METADATA
# ============================================================

python - \
    "$DATASET_DIR/dataset-metadata.json" \
    "$DATASET_SLUG" \
    "$DATASET_ID" <<'PY'
import json
import sys

output_path, dataset_slug, dataset_id = sys.argv[1:4]

metadata = {
    "title": dataset_slug,
    "id": dataset_id,
    "licenses": [
        {"name": "other"}
    ],
    "description": "Private source files for the Kaggle training kernel.",
}

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)
PY

# ============================================================
# 12. UPLOAD SOURCE DATASET
# ============================================================

# Bash/Python continue using POSIX paths.
# Kaggle CLI receives native Windows paths on Git Bash.

KAGGLE_DATASET_DIR="$(to_native_path "$DATASET_DIR")"

info ""
info "Checking existing Kaggle dataset..."

PREVIOUS_DATASET_INFO=""
DATASET_EXISTS=false

if PREVIOUS_DATASET_INFO="$(get_remote_dataset_info "$DATASET_ID" 2>/dev/null)" &&
   [[ -n "$PREVIOUS_DATASET_INFO" ]]; then
    DATASET_EXISTS=true
fi

if [[ "$DATASET_EXISTS" == true ]]; then
    info "Existing dataset found."
    info "Uploading a new dataset version..."

    UPLOAD_MESSAGE="Source update $(date '+%Y-%m-%d_%H-%M-%S')"

    invoke_kaggle \
        datasets version \
        --path "$KAGGLE_DATASET_DIR" \
        --message "$UPLOAD_MESSAGE" \
        --dir-mode tar \
        --keep-tabular

else
    info "Could not find an existing dataset. It will be created."
    info "Creating private source dataset..."

    invoke_kaggle \
        datasets create \
        --path "$KAGGLE_DATASET_DIR" \
        --dir-mode tar \
        --keep-tabular
fi

# ============================================================
# 13. VERIFY REMOTE DATASET
# ============================================================

info ""
info "Verifying uploaded dataset..."

UPLOAD_DEADLINE=$(( $(date +%s) + UPLOAD_VERIFICATION_TIMEOUT_MINUTES * 60 ))
REMOTE_DATASET_VERIFIED=false

while (( $(date +%s) < UPLOAD_DEADLINE )); do

    REMOTE_DATASET_INFO=""

    if REMOTE_DATASET_INFO="$(get_remote_dataset_info "$DATASET_ID" 2>/dev/null)" &&
       [[ -n "$REMOTE_DATASET_INFO" ]]; then

        CORRECT_SIZE="$(
            python - \
                "$REMOTE_DATASET_INFO" \
                "$EXPECTED_MANIFEST_SIZE" <<'PY'
import json
import sys

remote = json.loads(sys.argv[1])
expected_size = int(sys.argv[2])

print(str(remote["size"] == expected_size).lower())
PY
        )"

        NEW_VERSION="$(
            python - \
                "$REMOTE_DATASET_INFO" \
                "$PREVIOUS_DATASET_INFO" <<'PY'
import json
import sys

current = json.loads(sys.argv[1])
previous_json = sys.argv[2]

if not previous_json:
    print("true")
else:
    previous = json.loads(previous_json)

    print(
        str(
            current.get("creationDate")
            != previous.get("creationDate")
        ).lower()
    )
PY
        )"

        if [[ "$CORRECT_SIZE" == true && "$NEW_VERSION" == true ]]; then
            REMOTE_DATASET_VERIFIED=true
            break
        fi
    fi

    sleep 10
done

[[ "$REMOTE_DATASET_VERIFIED" == true ]] ||
    die "Remote dataset verification failed. Kernel will not be pushed."

info "Remote dataset verification passed."

# ============================================================
# 14. PREPARE KERNEL METADATA
# ============================================================

info ""
info "Preparing Kaggle kernel..."

mkdir -p "$KERNEL_DIR"

cp "$PROJECT_ROOT/kaggle_train.py" "$KERNEL_DIR/"

mapfile -t ATTACHED_DATASET_SOURCES < <(
    python - \
        "$DATASET_ID" \
        "${DATASET_SOURCES_FROM_CONFIG[@]}" <<'PY'
import sys

items = list(dict.fromkeys(sys.argv[1:]))

for item in items:
    print(item)
PY
)
strip_carriage_returns ATTACHED_DATASET_SOURCES

mapfile -t ATTACHED_COMPETITION_SOURCES < <(
    python - \
        "${COMPETITION_SOURCES[@]}" <<'PY'
import sys

items = list(dict.fromkeys(sys.argv[1:]))

for item in items:
    print(item)
PY
)
strip_carriage_returns ATTACHED_COMPETITION_SOURCES

# Validate attachment IDs before generating metadata.
for source_id in "${ATTACHED_DATASET_SOURCES[@]}"; do
    [[ -n "$source_id" ]] ||
        die "An empty dataset source ID was generated."

    [[ "$source_id" != *$'\r'* && "$source_id" != *$'\n'* ]] ||
        die "Invalid newline in dataset source ID: $(printf '%q' "$source_id")"
done

for source_id in "${ATTACHED_COMPETITION_SOURCES[@]}"; do
    [[ -n "$source_id" ]] ||
        die "An empty competition source ID was generated."

    [[ "$source_id" != *$'\r'* && "$source_id" != *$'\n'* ]] ||
        die "Invalid newline in competition source ID: $(printf '%q' "$source_id")"
done

python - \
    "$KERNEL_DIR/kernel-metadata.json" \
    "$KERNEL_ID" \
    "$KERNEL_SLUG" \
    "$MACHINE_SHAPE" \
    "${ATTACHED_DATASET_SOURCES[@]}" \
    -- \
    "${ATTACHED_COMPETITION_SOURCES[@]}" <<'PY'
import json
import sys

args = sys.argv[1:]

output_path = args[0]
kernel_id = args[1]
kernel_slug = args[2]
machine_shape = args[3]

separator = args.index("--")

dataset_sources = args[4:separator]
competition_sources = args[separator + 1:]

metadata = {
    "id": kernel_id,
    "title": kernel_slug,
    "code_file": "kaggle_train.py",
    "language": "python",
    "kernel_type": "script",
    "is_private": True,
    "enable_gpu": True,
    "enable_tpu": False,
    "enable_internet": True,
    "dataset_sources": dataset_sources,
    "competition_sources": competition_sources,
    "kernel_sources": [],
    "model_sources": [],
    "machine_shape": machine_shape,
}

with open(output_path, "w", encoding="utf-8") as file:
    json.dump(metadata, file, indent=4)
PY

# Validate the actual JSON file, not just the Bash arrays.
python - "$KERNEL_DIR/kernel-metadata.json" <<'PY'
import json
import sys

with open(sys.argv[1], encoding="utf-8") as file:
    metadata = json.load(file)

for field in ("dataset_sources", "competition_sources"):
    sources = metadata.get(field, [])

    if not isinstance(sources, list):
        raise TypeError(f"{field} must be a list.")

    for source in sources:
        if not isinstance(source, str) or not source.strip():
            raise ValueError(f"Invalid empty entry in {field}: {source!r}")

        if "\r" in source or "\n" in source:
            raise ValueError(
                f"Invalid newline in {field}: {source!r}"
            )

print("Kernel metadata validation passed.")
print(f"Dataset sources: {len(metadata['dataset_sources'])}")
print(f"Competition sources: {len(metadata['competition_sources'])}")
PY

info ""
info "Kaggle attachments:"
info "Datasets:"

for source_id in "${ATTACHED_DATASET_SOURCES[@]}"; do
    info "  - $source_id"
done

info "Competitions:"

for source_id in "${ATTACHED_COMPETITION_SOURCES[@]}"; do
    info "  - $source_id"
done

# ============================================================
# 15. OUTPUT DIRECTORIES
# ============================================================

EXPERIMENT_DIR="$PROJECT_ROOT/outputs/kaggle/$SAFE_EXPERIMENT_NAME"
LOG_DIR="$EXPERIMENT_DIR/kaggle_run"

mkdir -p "$LOG_DIR"

# ============================================================
# 16. PUSH KERNEL
# ============================================================

KAGGLE_KERNEL_DIR="$(to_native_path "$KERNEL_DIR")"

info ""
info "Pushing Kaggle kernel..."

invoke_kaggle \
    kernels push \
    --path "$KAGGLE_KERNEL_DIR"

# ============================================================
# 17. MONITOR TRAINING
# ============================================================

info ""
info "Waiting for Kaggle training..."

DEADLINE=$(( $(date +%s) + TIMEOUT_MINUTES * 60 ))
SUCCEEDED=false
STATUS=""

while (( $(date +%s) < DEADLINE )); do

    if ! STATUS="$(
        invoke_kaggle kernels status "$KERNEL_ID" 2>&1
    )"; then
        warn "Could not read kernel status: $STATUS"
        sleep "$POLL_INTERVAL_SECONDS"
        continue
    fi

    STATUS="$(printf '%s' "$STATUS" | xargs)"

    info "Status: $STATUS"

    if [[ "$STATUS" =~ COMPLETE ]]; then
        SUCCEEDED=true
        break
    fi

    if [[ "$STATUS" =~ ERROR|CANCEL ]]; then
        break
    fi

    sleep "$POLL_INTERVAL_SECONDS"
done

if [[ "$SUCCEEDED" != true ]] &&
   (( $(date +%s) >= DEADLINE )); then
    STATUS="TIMED OUT: $STATUS"
fi

# ============================================================
# 18. SAVE STATUS, LOGS AND ARTIFACTS
# ============================================================

printf '%s\n' "$STATUS" > "$LOG_DIR/status.txt"

info ""
info "Downloading kernel logs..."

if KERNEL_LOGS="$(
    invoke_kaggle kernels logs "$KERNEL_ID" 2>&1
)"; then
    printf '%s\n' "$KERNEL_LOGS" > "$LOG_DIR/kernel.log"
    info "Kernel logs saved."
else
    warn "Could not download kernel logs: $KERNEL_LOGS"
fi

info ""
info "Downloading kernel artifacts..."

KAGGLE_EXPERIMENT_DIR="$(to_native_path "$EXPERIMENT_DIR")"

if invoke_kaggle \
    kernels output "$KERNEL_ID" \
    --path "$KAGGLE_EXPERIMENT_DIR" \
    --force; then

    info "Kernel artifacts downloaded."
else
    warn "Could not download kernel artifacts."
fi

# ============================================================
# 19. FINAL SUMMARY
# ============================================================

info ""
info "============================================================"
info "KAGGLE DEPLOYMENT SUMMARY"
info "============================================================"

info "Experiment:        $EXPERIMENT_NAME"
info "Kernel:            $KERNEL_ID"
info "Source dataset:    $DATASET_ID"
info "Deployment ID:     $DEPLOYMENT_ID"
info "Datasets attached: ${#ATTACHED_DATASET_SOURCES[@]}"
info "Competitions:      ${#ATTACHED_COMPETITION_SOURCES[@]}"
info "Local paths:       ${#LOCAL_DATA_PATHS[@]}"
info "Status:            $STATUS"
info "Results:           $EXPERIMENT_DIR"
info "Logs:              $LOG_DIR"

info "============================================================"

[[ "$SUCCEEDED" == true ]] ||
    die "Kaggle training did not complete successfully. Check: $LOG_DIR"

info ""
info "Training completed successfully."
