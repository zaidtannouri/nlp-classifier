import argparse
import json
import logging
import multiprocessing as mp
import queue
import shutil
import tempfile
import time

from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

import joblib
import numpy as np

from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    f1_score,
    precision_score,
    recall_score,
)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import MinMaxScaler, normalize

from nlp_classifier.configs import load_config
from nlp_classifier.evaluation.classifier_factory import (
    ANCHOR_CLASSIFIER_NAME,
    CLASSIFIERS,
    AnchorFeatureTransformer,
    build_classifier,
)


# ============================================================
# Logging
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s",
    datefmt="%H:%M:%S",
)

logger = logging.getLogger("classifier_search")


# ============================================================
# Feature modes
# ============================================================

# mode -> transformer mode (None = no transformer)
FEATURE_MODES = {
    "embeddings": None,
    "anchors_sim": "similarity",
    "concat": "concat",
    "anchor_baseline": None,
}

ANCHOR_MODES = ("anchors_sim", "concat", "anchor_baseline")

MODE_DESCRIPTIONS = {
    "embeddings": "L2-normalized embeddings",
    "anchors_sim": "cosine similarity to class embeddings",
    "concat": "embeddings + similarity to class embeddings",
    "anchor_baseline": "argmax similarity to class embeddings (no training)",
}


# ============================================================
# Metrics
# ============================================================

METRIC_ALIASES = {
    "balanced_accuracy_score": "balanced_accuracy",
    "f1_score": "macro_f1",
    "precision_score": "macro_precision",
    "recall_score": "macro_recall",
    "accuracy_score": "accuracy",
}

METRIC_FUNCTIONS = {
    "accuracy": accuracy_score,
    "balanced_accuracy": balanced_accuracy_score,
    "macro_f1": lambda y_true, y_pred: f1_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    ),
    "macro_precision": lambda y_true, y_pred: precision_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    ),
    "macro_recall": lambda y_true, y_pred: recall_score(
        y_true,
        y_pred,
        average="macro",
        zero_division=0,
    ),
}


def normalize_metric_name(name):
    return METRIC_ALIASES.get(name, name)


def calculate_metrics(y_true, y_pred, metrics):
    return {
        name: float(METRIC_FUNCTIONS[name](y_true, y_pred))
        for name in metrics
    }


# ============================================================
# Generic helpers
# ============================================================

def get_value(config, key, default=None):
    if config is None:
        return default

    if isinstance(config, Mapping):
        return config.get(key, default)

    return getattr(config, key, default)


def to_dict(value):
    if value is None:
        return {}

    if isinstance(value, Mapping):
        return {
            key: to_dict(item) if isinstance(item, Mapping) else item
            for key, item in value.items()
        }

    try:
        return dict(value)
    except (TypeError, ValueError):
        return {}


def to_list(value):
    if value is None:
        return []

    if isinstance(value, str):
        return [value]

    return list(value)


def format_duration(seconds):
    if seconds is None:
        return "—"

    if seconds < 60:
        return f"{seconds:.2f}s"

    minutes, remainder = divmod(seconds, 60)

    if minutes < 60:
        return f"{int(minutes)}m {remainder:.1f}s"

    hours, minutes = divmod(int(minutes), 60)

    return f"{hours}h {minutes}m {remainder:.1f}s"


def format_seconds(seconds):
    if seconds is None:
        return "—"

    return f"{seconds:.2f}s"


def json_safe(value):
    """Convert numpy types and non-finite floats so JSON never breaks."""

    if isinstance(value, dict):
        return {key: json_safe(item) for key, item in value.items()}

    if isinstance(value, (list, tuple)):
        return [json_safe(item) for item in value]

    if isinstance(value, (float, np.floating)):
        value = float(value)
        return value if np.isfinite(value) else None

    if isinstance(value, np.integer):
        return int(value)

    if isinstance(value, Path):
        return str(value)

    return value


# ============================================================
# Artifact paths
# ============================================================

def get_artifact_paths(config, checkpoint):
    """
    Trainer.save_results exports, per checkpoint:

      outputs/results/<experiment>/<checkpoint>/embeddings/...
      outputs/results/<experiment>/<checkpoint>/labels/...
    """

    root_dir = Path(config.artifacts.directory)
    experiment_name = config.experiment.name

    results_dir = root_dir / "results" / experiment_name
    checkpoint_dir = results_dir / checkpoint
    classifier_root = root_dir / "classifiers" / experiment_name

    return {
        "results_dir": results_dir,
        "search_dir": results_dir / "classifier_search",
        "classifier_root": classifier_root,
        "classifier_dir": classifier_root / checkpoint,

        "embeddings": {
            "train": checkpoint_dir / "embeddings" / "train_embeddings.npy",
            "val": checkpoint_dir / "embeddings" / "val_embeddings.npy",
        },

        "labels": {
            "train": checkpoint_dir / "labels" / "train_labels.npy",
            "val": checkpoint_dir / "labels" / "val_labels.npy",
        },

        "class_embeddings": (
            checkpoint_dir / "embeddings" / "class_embeddings.npy"
        ),
    }


def missing_artifacts(paths):
    missing = []

    for category in ("embeddings", "labels"):
        for name, path in paths[category].items():
            if not path.is_file():
                missing.append(f"{category}.{name}: {path}")

    return missing


# ============================================================
# Data loading and validation
# ============================================================

def load_data(paths):
    X_train = np.load(paths["embeddings"]["train"])
    X_val = np.load(paths["embeddings"]["val"])

    y_train = np.asarray(
        np.load(paths["labels"]["train"])
    ).reshape(-1)

    y_val = np.asarray(
        np.load(paths["labels"]["val"])
    ).reshape(-1)

    validate_data(X_train, X_val, y_train, y_val)

    anchors = None

    if paths["class_embeddings"].is_file():
        anchors = np.load(paths["class_embeddings"]).astype(np.float32)

    return X_train, X_val, y_train, y_val, anchors


def validate_data(X_train, X_val, y_train, y_val):
    if X_train.ndim != 2 or X_val.ndim != 2:
        raise ValueError(
            "Embeddings must be 2-dimensional. "
            f"Train={X_train.shape}, validation={X_val.shape}."
        )

    if len(X_train) != len(y_train):
        raise ValueError(
            "Training embeddings and labels have different lengths."
        )

    if len(X_val) != len(y_val):
        raise ValueError(
            "Validation embeddings and labels have different lengths."
        )

    if X_train.shape[1] != X_val.shape[1]:
        raise ValueError(
            "Training and validation embedding dimensions differ."
        )

    if len(X_train) == 0 or len(X_val) == 0:
        raise ValueError("Datasets cannot be empty.")

    if not np.isfinite(X_train).all():
        raise ValueError("Training embeddings contain NaN or infinity.")

    if not np.isfinite(X_val).all():
        raise ValueError("Validation embeddings contain NaN or infinity.")

    if len(np.unique(y_train)) < 2:
        raise ValueError(
            "Training data must contain at least two classes."
        )

    unknown_labels = np.setdiff1d(
        np.unique(y_val),
        np.unique(y_train),
    )

    if len(unknown_labels):
        raise ValueError(
            "Validation contains classes absent from training: "
            f"{unknown_labels.tolist()}"
        )

    missing_validation_classes = np.setdiff1d(
        np.unique(y_train),
        np.unique(y_val),
    )

    if len(missing_validation_classes):
        logger.warning(
            "Validation does not contain all training classes: %s",
            missing_validation_classes.tolist(),
        )


def check_anchor_support(anchors, X_train, y_train):
    """
    Returns (usable_for_features, usable_for_baseline, reason).

    Features only need matching dimensions. The baseline also needs
    labels to be integer indices of the class embedding rows.
    """

    if anchors is None:
        return False, False, "class_embeddings.npy was not found"

    if anchors.ndim != 2 or anchors.shape[1] != X_train.shape[1]:
        return False, False, (
            f"class embeddings {anchors.shape} do not match "
            f"embedding dimension {X_train.shape[1]}"
        )

    if not np.isfinite(anchors).all():
        return False, False, "class embeddings contain NaN or infinity"

    aligned = (
        np.issubdtype(y_train.dtype, np.integer)
        and y_train.min() >= 0
        and y_train.max() < len(anchors)
    )

    if not aligned:
        return True, False, (
            "labels are not integer indices of the class embeddings"
        )

    return True, True, None


# ============================================================
# Embedding preprocessing
# ============================================================

def preprocess_embeddings(X_train, X_val, config):
    classifier_config = config.evaluation.classifier

    should_normalize = get_value(
        classifier_config,
        "normalize_embeddings",
        False,
    )

    if not should_normalize:
        return X_train, X_val

    return (
        normalize(X_train, norm="l2"),
        normalize(X_val, norm="l2"),
    )


# ============================================================
# Metric configuration
# ============================================================

def get_metrics(config):
    configured_metrics = get_value(
        config.evaluation,
        "metrics",
        None,
    )

    if not configured_metrics:
        raise ValueError(
            "No metrics configured. Set evaluation.metrics."
        )

    metrics = []

    for name in configured_metrics:
        normalized_name = normalize_metric_name(name)

        if normalized_name not in METRIC_FUNCTIONS:
            raise ValueError(
                f"Unsupported metric: {name!r}. "
                f"Available: {list(METRIC_FUNCTIONS)}"
            )

        if normalized_name not in metrics:
            metrics.append(normalized_name)

    monitor = normalize_metric_name(
        config.artifacts.checkpoint.monitor
    )

    if monitor not in metrics:
        raise ValueError(
            f"Monitor {monitor!r} is not included in evaluation.metrics."
        )

    mode = config.artifacts.checkpoint.mode

    if mode not in ("min", "max"):
        raise ValueError("Monitor mode must be 'min' or 'max'.")

    return metrics, monitor, mode


# ============================================================
# Search configuration
# ============================================================

def get_search_config(config):
    return get_value(config.evaluation, "search", None)


def get_classifier_args(search_config, classifier_name):
    all_args = to_dict(
        get_value(search_config, "classifier_args", {})
    )

    return to_dict(all_args.get(classifier_name, {}))


def select_classifiers(search_config, cli_include, cli_exclude):
    include = to_list(cli_include) or to_list(
        get_value(search_config, "include", None)
    )

    exclude = set(to_list(cli_exclude)) | set(
        to_list(get_value(search_config, "exclude", None))
    )

    names = include if include else list(CLASSIFIERS)

    unknown = [name for name in names + sorted(exclude) if name not in CLASSIFIERS]

    if unknown:
        raise ValueError(
            f"Unknown classifier(s): {unknown}. "
            f"Available: {list(CLASSIFIERS)}"
        )

    return [name for name in names if name not in exclude]


def select_checkpoints(search_config, cli_checkpoints):
    checkpoints = to_list(cli_checkpoints) or to_list(
        get_value(search_config, "checkpoints", ["best"])
    )

    return list(dict.fromkeys(checkpoints))


def select_modes(search_config, cli_modes):
    modes = to_list(cli_modes) or to_list(
        get_value(
            search_config,
            "feature_modes",
            ["embeddings"],
        )
    )

    unknown = [mode for mode in modes if mode not in FEATURE_MODES]

    if unknown:
        raise ValueError(
            f"Unknown feature mode(s): {unknown}. "
            f"Available: {list(FEATURE_MODES)}"
        )

    return list(dict.fromkeys(modes))


def classifiers_for_mode(mode, classifier_names):
    if mode == "anchor_baseline":
        return [ANCHOR_CLASSIFIER_NAME]

    return list(classifier_names)


def get_classifier_timeout(
    classifier_name,
    search_config,
    cli_timeout_minutes,
):
    """
    CLI timeout overrides all configured timeouts.

    Otherwise, a per-classifier timeout overrides the global
    timeout_minutes setting.

    Zero or None means no timeout.
    """

    if cli_timeout_minutes is not None:
        timeout = cli_timeout_minutes

    else:
        timeout = get_value(
            search_config,
            "timeouts_minutes",
            {},
        )

        timeout = to_dict(timeout).get(
            classifier_name,
            get_value(search_config, "timeout_minutes", 5),
        )

    if timeout is None:
        return None

    timeout = float(timeout)

    if timeout < 0:
        raise ValueError(
            f"Timeout for {classifier_name} cannot be negative."
        )

    return None if timeout == 0 else timeout * 60


def should_skip_classifier(
    classifier_name,
    num_samples,
    classifier_args,
    max_quadratic_samples,
):
    if max_quadratic_samples <= 0:
        return False, None

    if classifier_name not in ("SVC", "NuSVC"):
        return False, None

    kernel = classifier_args.get("kernel", "rbf")

    if kernel == "linear":
        return False, None

    if num_samples > max_quadratic_samples:
        return True, (
            f"{classifier_name} with kernel={kernel!r} was skipped: "
            f"{num_samples:,} training samples exceed the configured "
            f"limit of {max_quadratic_samples:,}."
        )

    return False, None


# ============================================================
# Estimator construction
# ============================================================

def configure_classifier(classifier, seed):
    """
    Set random states and seeds where available.

    Explicitly configured values are preserved.
    """

    params = classifier.get_params(deep=True)
    updates = {}

    for name, value in params.items():
        if (
            name.endswith("random_state")
            or name.endswith("random_seed")
        ) and value is None:
            updates[name] = seed

    if updates:
        classifier.set_params(**updates)

    return classifier


def prepare_classifier(classifier_name, classifier, classifier_args):
    """
    Apply preprocessing only when the estimator requires it.

    MultinomialNB and ComplementNB require non-negative features.
    """

    if classifier_name in ("MultinomialNB", "ComplementNB"):
        return Pipeline(
            steps=[
                ("non_negative", MinMaxScaler(clip=True)),
                ("classifier", classifier),
            ]
        )

    if classifier_name == "RadiusNeighborsClassifier":
        if "outlier_label" not in classifier_args:
            classifier.set_params(outlier_label="most_frequent")

    return classifier


def build_estimator(classifier_name, classifier_args, mode, anchors, seed):
    """
    Build the full estimator for one (classifier, feature mode).

    Anchor-based features are computed INSIDE the pipeline, so the saved
    model takes plain (L2-normalized) embeddings at inference time.
    """

    if classifier_name == ANCHOR_CLASSIFIER_NAME:
        return build_classifier(
            classifier_name,
            args={"anchors": anchors},
        )

    classifier = build_classifier(
        classifier_name,
        args=classifier_args,
    )

    classifier = prepare_classifier(
        classifier_name,
        classifier,
        classifier_args,
    )

    classifier = configure_classifier(classifier, seed)

    transformer_mode = FEATURE_MODES[mode]

    if transformer_mode is None:
        return classifier

    return Pipeline(
        steps=[
            (
                "anchor_features",
                AnchorFeatureTransformer(
                    anchors=anchors,
                    mode=transformer_mode,
                ),
            ),
            ("classifier", classifier),
        ]
    )


# ============================================================
# Results
# ============================================================

def make_result(
    classifier_name,
    checkpoint,
    mode,
    status="failed",
    error=None,
    total_time=None,
):
    return {
        "name": classifier_name,
        "checkpoint": checkpoint,
        "features": mode,
        "status": status,
        "metrics": {},
        "fit_time_seconds": None,
        "predict_time_seconds": None,
        "total_time_seconds": total_time,
        "model_path": None,
        "error": error,
    }


# ============================================================
# Benchmark one classifier (runs inside the worker process)
# ============================================================

def benchmark_classifier(job, X_train, y_train, X_val, y_val, anchors):
    classifier_name = job["name"]

    result = make_result(
        classifier_name,
        job["checkpoint"],
        job["mode"],
    )

    start_time = time.perf_counter()

    try:
        estimator = build_estimator(
            classifier_name,
            job["classifier_args"],
            job["mode"],
            anchors,
            job["seed"],
        )

        fit_start = time.perf_counter()
        estimator.fit(X_train, y_train)

        result["fit_time_seconds"] = round(
            time.perf_counter() - fit_start,
            4,
        )

        predict_start = time.perf_counter()
        predictions = estimator.predict(X_val)

        result["predict_time_seconds"] = round(
            time.perf_counter() - predict_start,
            4,
        )

        result["metrics"] = calculate_metrics(
            y_val,
            predictions,
            job["metrics"],
        )

        model_path = (
            Path(job["candidates_dir"]) / f"{classifier_name}.joblib"
        )

        joblib.dump(estimator, model_path)

        result["model_path"] = str(model_path)
        result["status"] = "success"

    except Exception as error:
        result["error"] = {
            "type": type(error).__name__,
            "message": str(error),
        }

        if job["verbose_errors"]:
            logger.exception("%s failed.", classifier_name)

    finally:
        result["total_time_seconds"] = round(
            time.perf_counter() - start_time,
            4,
        )

    return result


def _classifier_worker(job, result_queue):
    """
    Run one classifier in a child process.

    Arrays are opened as read-only memory maps so the datasets are
    not copied through multiprocessing.
    """

    try:
        X_train = np.load(job["X_train_path"], mmap_mode="r")
        y_train = np.load(job["y_train_path"], mmap_mode="r")
        X_val = np.load(job["X_val_path"], mmap_mode="r")
        y_val = np.load(job["y_val_path"], mmap_mode="r")

        anchors = (
            np.load(job["anchors_path"])
            if job["anchors_path"] is not None
            else None
        )

        result = benchmark_classifier(
            job,
            X_train,
            y_train,
            X_val,
            y_val,
            anchors,
        )

    except Exception as error:
        result = make_result(
            job["name"],
            job["checkpoint"],
            job["mode"],
            error={
                "type": type(error).__name__,
                "message": str(error),
            },
        )

    result_queue.put(result)


def run_classifier_process(job, timeout_seconds):
    """
    Execute a classifier in an isolated process.

    The process is terminated if its time limit is exceeded.
    """

    context = mp.get_context("spawn")
    result_queue = context.Queue()

    process = context.Process(
        target=_classifier_worker,
        args=(job, result_queue),
        name=f"classifier-{job['name']}",
    )

    start_time = time.perf_counter()

    try:
        process.start()
        process.join(timeout=timeout_seconds)

        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

            if process.is_alive() and hasattr(process, "kill"):
                process.kill()
                process.join()

            return make_result(
                job["name"],
                job["checkpoint"],
                job["mode"],
                status="timeout",
                total_time=round(time.perf_counter() - start_time, 4),
                error={
                    "type": "Timeout",
                    "message": (
                        f"Exceeded the time limit of "
                        f"{timeout_seconds / 60:.2f} minutes."
                    ),
                },
            )

        try:
            return result_queue.get(timeout=3)

        except queue.Empty:
            return make_result(
                job["name"],
                job["checkpoint"],
                job["mode"],
                total_time=round(time.perf_counter() - start_time, 4),
                error={
                    "type": "WorkerProcessError",
                    "message": (
                        "The worker process exited without returning "
                        f"a result. Exit code: {process.exitcode}"
                    ),
                },
            )

    finally:
        if process.is_alive():
            process.terminate()
            process.join(timeout=5)

        result_queue.close()
        result_queue.join_thread()


# ============================================================
# Monitoring and table formatting
# ============================================================

def short_error(result, limit=110):
    error = result.get("error") or {}
    message = " ".join(str(error.get("message", "")).split())

    if len(message) > limit:
        message = message[: limit - 3] + "..."

    return f"{error.get('type', 'Error')}: {message}"


def get_table_widths(classifier_names, metrics):
    name_width = max(
        28,
        max((len(name) for name in classifier_names), default=0),
    )

    metric_widths = {
        metric: max(10, len(metric.upper()))
        for metric in metrics
    }

    return name_width, metric_widths


def build_table_header(name_width, metrics, metric_widths):
    columns = [
        f"{'#':>3}",
        f"{'CLASSIFIER':<{name_width}}",
        f"{'STATUS':<9}",
    ]

    columns.extend(
        f"{metric.upper():>{metric_widths[metric]}}"
        for metric in metrics
    )

    columns.extend([
        f"{'FIT':>9}",
        f"{'PREDICT':>9}",
        f"{'TOTAL':>9}",
    ])

    return "  ".join(columns)


def build_table_row(index, result, metrics, name_width, metric_widths):
    scores = result.get("metrics", {})

    columns = [
        f"{index:>3}",
        f"{result['name']:<{name_width}}",
        f"{result['status'].upper():<9}",
    ]

    for metric in metrics:
        score = scores.get(metric)
        value = "—" if score is None else f"{score:.4f}"

        columns.append(f"{value:>{metric_widths[metric]}}")

    columns.extend([
        f"{format_seconds(result['fit_time_seconds']):>9}",
        f"{format_seconds(result['predict_time_seconds']):>9}",
        f"{format_seconds(result['total_time_seconds']):>9}",
    ])

    return "  ".join(columns)


def log_combo_header(
    checkpoint,
    mode,
    classifier_names,
    metrics,
    monitor,
    shapes,
):
    name_width, metric_widths = get_table_widths(
        classifier_names,
        metrics,
    )

    header = build_table_header(name_width, metrics, metric_widths)
    separator = "-" * len(header)
    banner = "=" * max(len(header), 72)

    logger.info("")
    logger.info("%s", banner)
    logger.info("CHECKPOINT : %s", checkpoint)
    logger.info(
        "FEATURES   : %s (%s)",
        mode,
        MODE_DESCRIPTIONS[mode],
    )
    logger.info("DATA       : %s", shapes)
    logger.info("CLASSIFIERS: %d", len(classifier_names))
    logger.info("RANKING    : %s", monitor)
    logger.info("%s", banner)
    logger.info("%s", header)
    logger.info("%s", separator)

    return name_width, metric_widths, separator


class Progress:
    """Global job counter shared by every checkpoint / feature mode."""

    def __init__(self, total):
        self.total = total
        self.done = 0
        self.start = time.perf_counter()

    def elapsed(self):
        return format_duration(time.perf_counter() - self.start)

    def next(self):
        self.done += 1
        return self.done


# ============================================================
# Run one (checkpoint, feature mode) combination
# ============================================================

def run_combo(
    config,
    checkpoint,
    mode,
    data,
    paths,
    classifier_names,
    metrics,
    monitor,
    search_config,
    temp_paths,
    progress,
    timeout_minutes,
    verbose_errors,
):
    X_train, X_val, y_train, y_val = data

    seed = get_value(config.experiment, "seed", 42)

    max_quadratic_samples = get_value(
        search_config,
        "max_quadratic_samples",
        50_000,
    )

    candidates_dir = paths["classifier_dir"] / mode / "candidates"
    candidates_dir.mkdir(parents=True, exist_ok=True)

    names = classifiers_for_mode(mode, classifier_names)

    shapes = (
        f"train {X_train.shape[0]:,} x {X_train.shape[1]} | "
        f"val {X_val.shape[0]:,} | "
        f"{len(np.unique(y_train))} classes"
    )

    name_width, metric_widths, separator = log_combo_header(
        checkpoint,
        mode,
        names,
        metrics,
        monitor,
        shapes,
    )

    results = []
    combo_start = time.perf_counter()

    for index, classifier_name in enumerate(names, start=1):
        classifier_args = get_classifier_args(
            search_config,
            classifier_name,
        )

        skip, reason = should_skip_classifier(
            classifier_name,
            len(X_train),
            classifier_args,
            max_quadratic_samples,
        )

        job_number = progress.next()

        if skip:
            result = make_result(
                classifier_name,
                checkpoint,
                mode,
                status="skipped",
                total_time=0.0,
                error={"type": "Skipped", "message": reason},
            )

        else:
            timeout_seconds = get_classifier_timeout(
                classifier_name,
                search_config,
                timeout_minutes,
            )

            timeout_label = (
                "no limit"
                if timeout_seconds is None
                else f"{timeout_seconds / 60:.1f} min limit"
            )

            logger.info(
                "[job %d/%d | elapsed %s] %s | %s | %s | %s",
                job_number,
                progress.total,
                progress.elapsed(),
                checkpoint,
                mode,
                classifier_name,
                timeout_label,
            )

            job = {
                "name": classifier_name,
                "checkpoint": checkpoint,
                "mode": mode,
                "X_train_path": str(temp_paths["X_train"]),
                "y_train_path": str(temp_paths["y_train"]),
                "X_val_path": str(temp_paths["X_val"]),
                "y_val_path": str(temp_paths["y_val"]),
                "anchors_path": (
                    str(temp_paths["anchors"])
                    if temp_paths["anchors"] is not None
                    else None
                ),
                "metrics": metrics,
                "candidates_dir": str(candidates_dir),
                "seed": seed,
                "classifier_args": classifier_args,
                "verbose_errors": verbose_errors,
            }

            result = run_classifier_process(job, timeout_seconds)

        results.append(result)

        logger.info(
            "%s",
            build_table_row(
                index,
                result,
                metrics,
                name_width,
                metric_widths,
            ),
        )

        if result["status"] != "success":
            logger.info("      -> %s", short_error(result))

    logger.info("%s", separator)
    logger.info(
        "%s | %s finished in %s.",
        checkpoint,
        mode,
        format_duration(time.perf_counter() - combo_start),
    )

    return results


# ============================================================
# Leaderboards
# ============================================================

def rank_results(results, monitor, mode):
    successful = [
        result
        for result in results
        if (
            result["status"] == "success"
            and monitor in result["metrics"]
            and np.isfinite(result["metrics"][monitor])
        )
    ]

    successful.sort(
        key=lambda result: result["metrics"][monitor],
        reverse=(mode == "max"),
    )

    for rank, result in enumerate(successful, start=1):
        result["rank"] = rank

    return successful


def print_combo_leaderboard(
    successful,
    checkpoint,
    feature_mode,
    metrics,
    monitor,
    mode,
    limit=10,
):
    if not successful:
        logger.warning(
            "No successful classifiers for %s | %s.",
            checkpoint,
            feature_mode,
        )
        return

    name_width, metric_widths = get_table_widths(
        [result["name"] for result in successful],
        metrics,
    )

    columns = [f"{'RANK':>4}", f"{'CLASSIFIER':<{name_width}}"]

    columns.extend(
        f"{metric.upper():>{metric_widths[metric]}}"
        for metric in metrics
    )

    columns.extend([f"{'FIT':>9}", f"{'TOTAL':>9}"])

    header = "  ".join(columns)
    separator = "-" * len(header)

    logger.info("")
    logger.info(
        "TOP %d | %s | %s | sorted by %s (%s)",
        min(limit, len(successful)),
        checkpoint,
        feature_mode,
        monitor,
        mode,
    )
    logger.info("%s", header)
    logger.info("%s", separator)

    for result in successful[:limit]:
        row = [
            f"{result['rank']:>4}",
            f"{result['name']:<{name_width}}",
        ]

        for metric in metrics:
            score = result["metrics"].get(metric)
            value = "—" if score is None else f"{score:.4f}"
            row.append(f"{value:>{metric_widths[metric]}}")

        row.extend([
            f"{format_seconds(result['fit_time_seconds']):>9}",
            f"{format_seconds(result['total_time_seconds']):>9}",
        ])

        logger.info("%s", "  ".join(row))

    logger.info("%s", separator)


def save_combo_report(
    config,
    paths,
    checkpoint,
    feature_mode,
    results,
    successful,
    metrics,
    monitor,
    mode,
    data,
):
    X_train, X_val, y_train, y_val = data

    report = {
        "experiment": config.experiment.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "checkpoint": checkpoint,
        "features": feature_mode,
        "monitor": monitor,
        "mode": mode,
        "configured_metrics": metrics,

        "data": {
            "train_samples": int(len(X_train)),
            "validation_samples": int(len(X_val)),
            "embedding_dimensions": int(X_train.shape[1]),
            "num_classes": int(len(np.unique(y_train))),
        },

        "summary": {
            status: sum(r["status"] == status for r in results)
            for status in ("success", "failed", "timeout", "skipped")
        },

        "best_classifier": (
            successful[0]["name"] if successful else None
        ),
        "leaderboard": successful,
        "all_results": results,
    }

    paths["search_dir"].mkdir(parents=True, exist_ok=True)

    report_path = (
        paths["search_dir"] / f"{checkpoint}__{feature_mode}.json"
    )

    with report_path.open("w", encoding="utf-8") as file:
        json.dump(json_safe(report), file, indent=4, allow_nan=False)

    logger.info("Report saved: %s", report_path)


# ============================================================
# Cross-combination summary
# ============================================================

def print_overall_summary(combo_bests, metrics, monitor, mode):
    if not combo_bests:
        logger.warning("No successful combination to summarize.")
        return

    combo_bests = sorted(
        combo_bests,
        key=lambda best: best["metrics"][monitor],
        reverse=(mode == "max"),
    )

    checkpoint_width = max(10, max(len(b["checkpoint"]) for b in combo_bests))
    features_width = max(16, max(len(b["features"]) for b in combo_bests))
    name_width = max(28, max(len(b["name"]) for b in combo_bests))
    metric_widths = {
        metric: max(10, len(metric.upper()))
        for metric in metrics
    }

    columns = [
        f"{'':<2}",
        f"{'CHECKPOINT':<{checkpoint_width}}",
        f"{'FEATURES':<{features_width}}",
        f"{'BEST CLASSIFIER':<{name_width}}",
    ]

    columns.extend(
        f"{metric.upper():>{metric_widths[metric]}}"
        for metric in metrics
    )

    header = "  ".join(columns)
    banner = "=" * len(header)

    logger.info("")
    logger.info("%s", banner)
    logger.info("OVERALL COMPARISON (best classifier per combination)")
    logger.info("Sorted by %s (%s)   * = best overall", monitor, mode)
    logger.info("%s", banner)
    logger.info("%s", header)
    logger.info("%s", "-" * len(header))

    for position, best in enumerate(combo_bests):
        row = [
            f"{'*' if position == 0 else '':<2}",
            f"{best['checkpoint']:<{checkpoint_width}}",
            f"{best['features']:<{features_width}}",
            f"{best['name']:<{name_width}}",
        ]

        for metric in metrics:
            score = best["metrics"].get(metric)
            value = "—" if score is None else f"{score:.4f}"
            row.append(f"{value:>{metric_widths[metric]}}")

        logger.info("%s", "  ".join(row))

    logger.info("%s", banner)


def save_overall_summary(config, paths, combo_bests, monitor, mode, total_time):
    ordered = sorted(
        combo_bests,
        key=lambda best: best["metrics"][monitor],
        reverse=(mode == "max"),
    )

    summary = {
        "experiment": config.experiment.name,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "monitor": monitor,
        "mode": mode,
        "total_runtime_seconds": round(total_time, 2),
        "best_overall": ordered[0] if ordered else None,
        "combinations": ordered,
    }

    paths["search_dir"].mkdir(parents=True, exist_ok=True)

    summary_path = paths["search_dir"] / "summary.json"

    with summary_path.open("w", encoding="utf-8") as file:
        json.dump(json_safe(summary), file, indent=4, allow_nan=False)

    logger.info("Summary saved: %s", summary_path)


def save_best_overall(config, paths, combo_bests, monitor, mode):
    """
    Save the best (checkpoint, features, classifier) across everything.

    Written to classifiers/<experiment>/search_best/ so the classifier
    the Trainer saved (classifier.joblib) is NOT overwritten.
    """

    if not combo_bests:
        logger.error("No classifier succeeded. Nothing was saved.")
        return

    best = sorted(
        combo_bests,
        key=lambda item: item["metrics"][monitor],
        reverse=(mode == "max"),
    )[0]

    output_dir = paths["classifier_root"] / "search_best"
    output_dir.mkdir(parents=True, exist_ok=True)

    model_path = output_dir / "classifier.joblib"
    meta_path = output_dir / "classifier_meta.json"

    shutil.copy2(best["model_path"], model_path)

    meta = {
        "experiment": config.experiment.name,
        "checkpoint": best["checkpoint"],
        "features": best["features"],
        "classifier": best["name"],
        "metrics": best["metrics"],
        "monitor": monitor,
        "note": (
            "Input must be L2-normalized embeddings produced by the "
            f"'{best['checkpoint']}' checkpoint. Anchor-based features "
            "are computed inside the saved pipeline."
        ),
    }

    with meta_path.open("w", encoding="utf-8") as file:
        json.dump(json_safe(meta), file, indent=4, allow_nan=False)

    logger.info("")
    logger.info("=" * 72)
    logger.info("BEST OVERALL")
    logger.info("=" * 72)
    logger.info("Checkpoint : %s", best["checkpoint"])
    logger.info("Features   : %s", best["features"])
    logger.info("Classifier : %s", best["name"])
    logger.info("Metrics    : %s", best["metrics"])
    logger.info("Model      : %s", model_path)
    logger.info("=" * 72)


def log_final_stats(all_results, total_time):
    counts = {
        status: sum(r["status"] == status for r in all_results)
        for status in ("success", "failed", "timeout", "skipped")
    }

    logger.info("")
    logger.info("Jobs      : %d", len(all_results))
    logger.info("Successful: %d", counts["success"])
    logger.info("Failed    : %d", counts["failed"])
    logger.info("Timed out : %d", counts["timeout"])
    logger.info("Skipped   : %d", counts["skipped"])
    logger.info("Runtime   : %s", format_duration(total_time))

    attention = [
        r for r in all_results
        if r["status"] in ("failed", "timeout")
    ]

    if attention:
        logger.info("")
        logger.info("FAILED / TIMED OUT")
        logger.info("-" * 72)

        for result in attention:
            logger.info(
                "%-8s | %-15s | %-28s | %-7s | %s",
                result["checkpoint"],
                result["features"],
                result["name"],
                result["status"].upper(),
                short_error(result, limit=80),
            )


# ============================================================
# Planning
# ============================================================

def plan_jobs(config, checkpoints, modes, classifier_names):
    """
    Cheap pre-scan (no data loading) used for the job counter.
    """

    total = 0

    for checkpoint in checkpoints:
        paths = get_artifact_paths(config, checkpoint)

        if missing_artifacts(paths):
            continue

        has_anchors = paths["class_embeddings"].is_file()

        for mode in modes:
            if mode in ANCHOR_MODES and not has_anchors:
                continue

            total += len(classifiers_for_mode(mode, classifier_names))

    return total


# ============================================================
# CLI
# ============================================================

def build_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Benchmark classifiers on saved embeddings for one or more "
            "checkpoints, with and without class embedding features."
        )
    )

    parser.add_argument(
        "--default",
        type=Path,
        default=Path("configs/default_config.yaml"),
        help="Path to the default YAML configuration.",
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Optional experiment YAML configuration.",
    )

    parser.add_argument(
        "--checkpoints",
        nargs="+",
        default=None,
        help="Override evaluation.search.checkpoints (e.g. best best_loss).",
    )

    parser.add_argument(
        "--modes",
        nargs="+",
        choices=list(FEATURE_MODES),
        default=None,
        help="Override evaluation.search.feature_modes.",
    )

    parser.add_argument(
        "--classifiers",
        nargs="+",
        default=None,
        help="Only run these classifiers (overrides include).",
    )

    parser.add_argument(
        "--exclude",
        nargs="+",
        default=None,
        help="Additional classifiers to skip.",
    )

    parser.add_argument(
        "--timeout-minutes",
        type=float,
        default=None,
        help=(
            "Maximum runtime per classifier in minutes. "
            "Overrides YAML timeouts. Use 0 to disable."
        ),
    )

    parser.add_argument(
        "--verbose-errors",
        action="store_true",
        help="Print full tracebacks for classifier failures.",
    )

    parser.add_argument(
        "--list-classifiers",
        action="store_true",
        help="List registered classifiers and exit.",
    )

    return parser


def main():
    parser = build_parser()
    args = parser.parse_args()

    if args.timeout_minutes is not None and args.timeout_minutes < 0:
        parser.error("--timeout-minutes cannot be negative.")

    if args.list_classifiers:
        print("Available classifiers:")

        for name in CLASSIFIERS:
            print(f"  {name}")

        print(f"\nBaseline (anchor_baseline mode only): {ANCHOR_CLASSIFIER_NAME}")

        return

    config = load_config(
        default_path=args.default,
        experiment_path=args.experiment,
    )

    logger.info("Experiment: %s", config.experiment.name)

    search_config = get_search_config(config)

    metrics, monitor, mode = get_metrics(config)

    checkpoints = select_checkpoints(search_config, args.checkpoints)
    modes = select_modes(search_config, args.modes)
    classifier_names = select_classifiers(
        search_config,
        args.classifiers,
        args.exclude,
    )

    logger.info("Checkpoints   : %s", ", ".join(checkpoints))
    logger.info("Feature modes : %s", ", ".join(modes))
    logger.info(
        "Classifiers   : %d (%s)",
        len(classifier_names),
        ", ".join(classifier_names),
    )
    logger.info("Metrics       : %s", ", ".join(metrics))
    logger.info("Ranking       : %s (%s)", monitor, mode)
    logger.info("Device        : CPU")

    total_jobs = plan_jobs(config, checkpoints, modes, classifier_names)

    if total_jobs == 0:
        raise FileNotFoundError(
            "Nothing to run. Train first and make sure the exported results "
            "exist for the selected checkpoints "
            "(outputs/results/<experiment>/<checkpoint>/...)."
        )

    progress = Progress(total_jobs)
    start_time = time.perf_counter()

    all_results = []
    combo_bests = []

    for checkpoint in checkpoints:
        paths = get_artifact_paths(config, checkpoint)
        missing = missing_artifacts(paths)

        if missing:
            logger.warning(
                "Skipping checkpoint %r - missing files:\n%s",
                checkpoint,
                "\n".join(f"  - {item}" for item in missing),
            )
            continue

        logger.info("")
        logger.info("Loading data for checkpoint %r...", checkpoint)

        X_train, X_val, y_train, y_val, anchors = load_data(paths)

        X_train, X_val = preprocess_embeddings(X_train, X_val, config)

        features_ok, baseline_ok, anchor_reason = check_anchor_support(
            anchors,
            X_train,
            y_train,
        )

        if anchor_reason:
            logger.warning(
                "Class embeddings (%s): %s", checkpoint, anchor_reason
            )

        data = (X_train, X_val, y_train, y_val)

        with tempfile.TemporaryDirectory(
            prefix=f"nlp_classifier_{checkpoint}_"
        ) as temp_dir:
            temp_dir = Path(temp_dir)

            temp_paths = {
                "X_train": temp_dir / "X_train.npy",
                "y_train": temp_dir / "y_train.npy",
                "X_val": temp_dir / "X_val.npy",
                "y_val": temp_dir / "y_val.npy",
                "anchors": None,
            }

            np.save(temp_paths["X_train"], X_train)
            np.save(temp_paths["y_train"], y_train)
            np.save(temp_paths["X_val"], X_val)
            np.save(temp_paths["y_val"], y_val)

            if anchors is not None and features_ok:
                temp_paths["anchors"] = temp_dir / "anchors.npy"
                np.save(temp_paths["anchors"], anchors)

            for feature_mode in modes:
                if feature_mode in ("anchors_sim", "concat") and not features_ok:
                    logger.warning(
                        "Skipping %s | %s: %s",
                        checkpoint,
                        feature_mode,
                        anchor_reason,
                    )
                    continue

                if feature_mode == "anchor_baseline" and not baseline_ok:
                    logger.warning(
                        "Skipping %s | %s: %s",
                        checkpoint,
                        feature_mode,
                        anchor_reason,
                    )
                    continue

                results = run_combo(
                    config=config,
                    checkpoint=checkpoint,
                    mode=feature_mode,
                    data=data,
                    paths=paths,
                    classifier_names=classifier_names,
                    metrics=metrics,
                    monitor=monitor,
                    search_config=search_config,
                    temp_paths=temp_paths,
                    progress=progress,
                    timeout_minutes=args.timeout_minutes,
                    verbose_errors=args.verbose_errors,
                )

                all_results.extend(results)

                successful = rank_results(results, monitor, mode)

                print_combo_leaderboard(
                    successful,
                    checkpoint,
                    feature_mode,
                    metrics,
                    monitor,
                    mode,
                )

                save_combo_report(
                    config,
                    paths,
                    checkpoint,
                    feature_mode,
                    results,
                    successful,
                    metrics,
                    monitor,
                    mode,
                    data,
                )

                if successful:
                    combo_bests.append(successful[0])

            # Candidate models are already on disk, so the temp arrays
            # can go as soon as this checkpoint is finished.

    total_time = time.perf_counter() - start_time

    print_overall_summary(combo_bests, metrics, monitor, mode)

    if combo_bests:
        save_overall_summary(
            config,
            get_artifact_paths(config, checkpoints[0]),
            combo_bests,
            monitor,
            mode,
            total_time,
        )

        save_best_overall(
            config,
            get_artifact_paths(config, checkpoints[0]),
            combo_bests,
            monitor,
            mode,
        )

    log_final_stats(all_results, total_time)


if __name__ == "__main__":
    mp.freeze_support()
    main()