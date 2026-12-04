
import argparse
import json
import subprocess
import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from nlp_classifier.configs import load_config
from nlp_classifier.visualization.vplots import (
    plot_embeddings,
    plot_confusion_matrices,
    plot_training_logs,
)


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path(__file__).resolve().parent

DEFAULT_CONFIG_FILE = (
    PROJECT_ROOT / "configs" / "default_config.yaml"
)

TRAINING_SCRIPT = PROJECT_ROOT / "train.py"


# ============================================================
# ARGUMENTS
# ============================================================

def parse_args():
    parser = argparse.ArgumentParser(
        description="Generate NLP classifier visualizations."
    )

    parser.add_argument(
        "--default",
        type=Path,
        default=DEFAULT_CONFIG_FILE,
        help="Path to the default YAML configuration file.",
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Path to an optional experiment YAML configuration file.",
    )

    parser.add_argument(
        "--show",
        action="store_true",
        help="Display generated plots.",
    )

    parser.add_argument(
        "--dpi",
        type=int,
        default=300,
        help="Resolution of saved visualizations.",
    )

    parser.add_argument(
        "--normalize-confusion",
        choices=("true", "pred", "all", "none"),
        default="true",
        help="Confusion matrix normalization method.",
    )

    parser.add_argument(
        "--confusion-label-rotation",
        type=float,
        default=45,
        help="Rotation angle for confusion matrix x-axis labels.",
    )

    return parser.parse_args()


# ============================================================
# CONFIGURATION
# ============================================================

def resolve_config_path(path):
    path = Path(path)

    if not path.is_absolute():
        path = PROJECT_ROOT / path

    path = path.resolve()

    if not path.is_file():
        raise FileNotFoundError(
            f"Configuration file not found: {path}"
        )

    return path


def load_visualization_config(args):
    default_path = resolve_config_path(args.default)

    experiment_path = None

    if args.experiment is not None:
        experiment_path = resolve_config_path(args.experiment)

    config = load_config(
        default_path=default_path,
        experiment_path=experiment_path,
    )

    if not config.artifacts.results.enabled:
        raise ValueError(
            "Visualization requires "
            "artifacts.results.enabled=true."
        )

    experiment_name = config.experiment.name

    artifacts_directory = Path(
        config.artifacts.directory
    )

    if not artifacts_directory.is_absolute():
        artifacts_directory = PROJECT_ROOT / artifacts_directory

    artifacts_directory = artifacts_directory.resolve()

    return (
        config,
        default_path,
        experiment_path,
        str(experiment_name),
        artifacts_directory,
    )


# ============================================================
# ARTIFACT PATHS
# ============================================================

def get_artifact_paths(artifacts_directory, experiment_name):
    logs_dir = (
        artifacts_directory
        / "logs"
        / experiment_name
    )

    results_dir = (
        artifacts_directory
        / "results"
        / experiment_name
    )

    return {
        "logs_dir": logs_dir,
        "runs_csv": logs_dir / f"{experiment_name}_runs.csv",
        "metrics_csv": logs_dir / f"{experiment_name}_metrics.csv",
        "results_dir": results_dir,
        "label2id": results_dir / "label2id.json",
        "visualization_dir": results_dir / "visualization",
    }


def get_checkpoint_names(config):
    checkpoints = list(
        config.artifacts.results.checkpoints
    )

    if not checkpoints:
        raise ValueError(
            "No checkpoints configured in "
            "artifacts.results.checkpoints."
        )

    if len(checkpoints) != len(set(checkpoints)):
        raise ValueError(
            "Duplicate checkpoint names found in "
            "artifacts.results.checkpoints."
        )

    return checkpoints


def get_checkpoint_paths(results_dir, checkpoint_name):
    checkpoint_dir = results_dir / checkpoint_name

    embeddings_dir = checkpoint_dir / "embeddings"
    labels_dir = checkpoint_dir / "labels"
    predictions_dir = checkpoint_dir / "predictions"

    return {
        "train_embeddings": (
            embeddings_dir / "train_embeddings_proj.npy"
        ),
        "val_embeddings": (
            embeddings_dir / "val_embeddings_proj.npy"
        ),
        "class_embeddings": (
            embeddings_dir / "class_embeddings_proj.npy"
        ),
        "train_labels": (
            labels_dir / "train_labels.npy"
        ),
        "val_labels": (
            labels_dir / "val_labels.npy"
        ),
        "train_predictions": (
            predictions_dir / "train_predictions.npy"
        ),
        "val_predictions": (
            predictions_dir / "val_predictions.npy"
        ),
    }


# ============================================================
# ARTIFACT VALIDATION
# ============================================================

def collect_missing_artifacts(paths, checkpoint_names):
    missing = []

    for key in ("runs_csv", "metrics_csv", "label2id"):
        if not paths[key].is_file():
            missing.append(paths[key])

    for checkpoint_name in checkpoint_names:
        checkpoint_paths = get_checkpoint_paths(
            paths["results_dir"],
            checkpoint_name,
        )

        required_keys = (
            "train_embeddings",
            "val_embeddings",
            "train_labels",
            "val_labels",
            "train_predictions",
            "val_predictions",
        )

        for key in required_keys:
            artifact_path = checkpoint_paths[key]

            if not artifact_path.is_file():
                missing.append(artifact_path)

    return missing


def validate_artifacts(paths, checkpoint_names):
    missing = collect_missing_artifacts(
        paths,
        checkpoint_names,
    )

    if missing:
        details = "\n".join(
            f"  - {path}"
            for path in missing
        )

        raise FileNotFoundError(
            "Required artifacts are still missing after training:\n"
            f"{details}"
        )


# ============================================================
# TRAINING EXECUTION
# ============================================================

def run_training(default_path, experiment_path):
    if not TRAINING_SCRIPT.is_file():
        raise FileNotFoundError(
            f"Training script not found: {TRAINING_SCRIPT}"
        )

    command = [
        sys.executable,
        str(TRAINING_SCRIPT),
        "--default",
        str(default_path),
    ]

    if experiment_path is not None:
        command.extend([
            "--experiment",
            str(experiment_path),
        ])

    print("\n" + "=" * 65)
    print("REQUIRED ARTIFACTS ARE MISSING")
    print("STARTING TRAINING")
    print("=" * 65)

    print(
        "Command:",
        " ".join(f'"{part}"' for part in command),
    )

    subprocess.run(
        command,
        cwd=PROJECT_ROOT,
        check=True,
    )

    print("\nTraining process completed.")


# ============================================================
# LABEL MAPPING
# ============================================================

def load_label_mapping(path):
    if not path.is_file():
        raise FileNotFoundError(
            f"Label mapping not found: {path}"
        )

    try:
        with path.open("r", encoding="utf-8") as file:
            label2id = json.load(file)

    except json.JSONDecodeError as error:
        raise ValueError(
            f"Invalid JSON in label mapping: {path}"
        ) from error

    if not isinstance(label2id, dict) or not label2id:
        raise ValueError(
            f"Invalid label mapping: {path}"
        )

    try:
        label2id = {
            str(label): int(idx)
            for label, idx in label2id.items()
        }

    except (TypeError, ValueError) as error:
        raise ValueError(
            "Label mapping must contain integer class IDs."
        ) from error

    if len(set(label2id.values())) != len(label2id):
        raise ValueError(
            "label2id.json contains duplicate class IDs."
        )

    if sorted(label2id.values()) != list(range(len(label2id))):
        raise ValueError(
            "Class IDs must be contiguous integers starting at zero."
        )

    return label2id


# ============================================================
# NUMPY ARTIFACT LOADING
# ============================================================

def load_array(path, name):
    if not path.is_file():
        raise FileNotFoundError(
            f"{name} not found: {path}"
        )

    try:
        array = np.load(
            path,
            allow_pickle=False,
        )

    except Exception as error:
        raise RuntimeError(
            f"Could not load {name} from {path}: {error}"
        ) from error

    if array.size == 0:
        raise ValueError(
            f"{name} is empty: {path}"
        )

    return array


# ============================================================
# TRAINING LOGS
# ============================================================

def load_latest_training_run(paths):
    runs_path = paths["runs_csv"]
    metrics_path = paths["metrics_csv"]

    runs = pd.read_csv(runs_path)
    metrics = pd.read_csv(metrics_path)

    if runs.empty:
        raise ValueError(
            f"Runs CSV contains no training runs: {runs_path}"
        )

    if metrics.empty:
        raise ValueError(
            f"Metrics CSV contains no training metrics: {metrics_path}"
        )

    for dataframe, path in (
        (runs, runs_path),
        (metrics, metrics_path),
    ):
        if "run_id" not in dataframe.columns:
            raise ValueError(
                f"Missing 'run_id' column in {path}"
            )

    runs["run_id"] = pd.to_numeric(
        runs["run_id"],
        errors="coerce",
    )

    metrics["run_id"] = pd.to_numeric(
        metrics["run_id"],
        errors="coerce",
    )

    valid_run_ids = runs["run_id"].dropna()

    if valid_run_ids.empty:
        raise ValueError(
            "No valid run IDs found in the runs CSV."
        )

    latest_run_id = int(valid_run_ids.max())

    latest_metrics = metrics.loc[
        metrics["run_id"] == latest_run_id
    ].copy()

    if latest_metrics.empty:
        raise ValueError(
            f"No metrics found for latest run_id={latest_run_id}."
        )

    latest_metrics = latest_metrics.sort_values("epoch")

    print("\n" + "-" * 65)
    print("TRAINING LOGS")
    print("-" * 65)
    print(f"Latest run ID : {latest_run_id}")
    print(f"Epochs logged : {len(latest_metrics)}")

    if "run_name" in latest_metrics.columns:
        run_names = latest_metrics["run_name"].dropna().unique()

        if len(run_names):
            print(f"Run name      : {run_names[0]}")

    return latest_metrics, latest_run_id


# ============================================================
# CHECKPOINT VISUALIZATION
# ============================================================

def visualize_checkpoint(
    checkpoint_name,
    results_dir,
    visualization_dir,
    label2id,
    normalize_confusion,
    label_rotation,
    show,
    dpi,
):
    paths = get_checkpoint_paths(
        results_dir,
        checkpoint_name,
    )

    output_dir = visualization_dir / checkpoint_name
    output_dir.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 65)
    print(f"VISUALIZING CHECKPOINT: {checkpoint_name}")
    print("=" * 65)

    train_embeddings = load_array(
        paths["train_embeddings"],
        "Training embedding projections",
    )

    val_embeddings = load_array(
        paths["val_embeddings"],
        "Validation embedding projections",
    )

    train_labels = load_array(
        paths["train_labels"],
        "Training labels",
    ).reshape(-1)

    val_labels = load_array(
        paths["val_labels"],
        "Validation labels",
    ).reshape(-1)

    class_embeddings = None

    if paths["class_embeddings"].is_file():
        class_embeddings = load_array(
            paths["class_embeddings"],
            "Class embedding projections",
        )
    else:
        print(
            "Class embedding projections not found. "
            "Class anchors will be omitted."
        )

    # Embeddings
    plot_embeddings(
        train_embeddings=train_embeddings,
        train_labels=train_labels,
        val_embeddings=val_embeddings,
        val_labels=val_labels,
        class_embeddings=class_embeddings,
        label2id=label2id,
        save_path=output_dir / "embeddings.png",
        show=show,
        dpi=dpi,
    )

    plt.close("all")

    # Predictions
    train_predictions = load_array(
        paths["train_predictions"],
        "Training predictions",
    ).reshape(-1)

    val_predictions = load_array(
        paths["val_predictions"],
        "Validation predictions",
    ).reshape(-1)

    # Confusion matrices
    plot_confusion_matrices(
        train_predictions=train_predictions,
        train_labels=train_labels,
        val_predictions=val_predictions,
        val_labels=val_labels,
        label2id=label2id,
        save_path=output_dir / "confusion_matrix.png",
        normalize=normalize_confusion,
        label_rotation=label_rotation,
        show=show,
        dpi=dpi,
    )

    plt.close("all")

    print(f"Saved checkpoint plots to: {output_dir.resolve()}")


# ============================================================
# MAIN
# ============================================================

def main():
    args = parse_args()

    if args.dpi < 1:
        raise ValueError("--dpi must be greater than zero.")

    (
        config,
        default_path,
        experiment_path,
        experiment_name,
        artifacts_directory,
    ) = load_visualization_config(args)

    paths = get_artifact_paths(
        artifacts_directory,
        experiment_name,
    )

    checkpoint_names = get_checkpoint_names(config)

    print("\n" + "=" * 65)
    print("NLP CLASSIFIER VISUALIZATION")
    print("=" * 65)

    print(f"Experiment    : {experiment_name}")
    print(f"Artifacts     : {artifacts_directory}")
    print(f"Results       : {paths['results_dir']}")
    print(f"Visualization : {paths['visualization_dir']}")
    print(f"Checkpoints   : {checkpoint_names}")

    # Check required artifacts
    missing = collect_missing_artifacts(
        paths,
        checkpoint_names,
    )

    if missing:
        print("\nMissing artifacts:")

        for path in missing:
            print(f"  - {path}")

        run_training(
            default_path=default_path,
            experiment_path=experiment_path,
        )

        validate_artifacts(
            paths,
            checkpoint_names,
        )

    else:
        print("\nAll required artifacts are available.")
        print("Skipping training.")

    # Load label mapping
    label2id = load_label_mapping(
        paths["label2id"]
    )

    print(f"\nLoaded {len(label2id)} classes from label2id.json.")

    # Prepare output directory
    visualization_dir = paths["visualization_dir"]
    visualization_dir.mkdir(parents=True, exist_ok=True)

    # Load latest training run
    latest_metrics, latest_run_id = load_latest_training_run(
        paths
    )

    metric_columns = list(
        config.evaluation.metrics
    )

    # Individual plots + combined dashboard
    plot_training_logs(
        metrics=latest_metrics,
        save_dir=visualization_dir / "training_logs",
        metric_columns=metric_columns,
        show=args.show,
        dpi=args.dpi,
    )

    plt.close("all")

    normalize_confusion = (
        None
        if args.normalize_confusion == "none"
        else args.normalize_confusion
    )

    # Checkpoint plots
    for checkpoint_name in checkpoint_names:
        visualize_checkpoint(
            checkpoint_name=checkpoint_name,
            results_dir=paths["results_dir"],
            visualization_dir=visualization_dir,
            label2id=label2id,
            normalize_confusion=normalize_confusion,
            label_rotation=args.confusion_label_rotation,
            show=args.show,
            dpi=args.dpi,
        )

    print("\n" + "=" * 65)
    print("VISUALIZATION COMPLETED")
    print("=" * 65)

    print(f"Experiment : {experiment_name}")
    print(f"Run ID     : {latest_run_id}")
    print(f"Saved to   : {visualization_dir.resolve()}")

    plt.close("all")


if __name__ == "__main__":
    main()
