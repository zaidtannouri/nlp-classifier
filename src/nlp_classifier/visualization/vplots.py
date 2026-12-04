
from pathlib import Path

import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

from matplotlib.lines import Line2D
from sklearn.metrics import confusion_matrix


# ============================================================
# SHARED UTILITIES
# ============================================================

def _save_figure(fig, save_path, dpi=300):
    if save_path is None:
        return

    save_path = Path(save_path)
    save_path.parent.mkdir(parents=True, exist_ok=True)

    fig.savefig(
        save_path,
        dpi=dpi,
        bbox_inches="tight",
        facecolor="white",
    )

    print(f"Figure saved to: {save_path.resolve()}")


def _prepare_class_mapping(label2id):
    if not label2id:
        raise ValueError("label2id cannot be empty.")

    label2id = {
        str(label): int(idx)
        for label, idx in label2id.items()
    }

    if len(set(label2id.values())) != len(label2id):
        raise ValueError("label2id contains duplicate class IDs.")

    id2label = {
        idx: label
        for label, idx in label2id.items()
    }

    class_ids = sorted(id2label)

    if class_ids != list(range(len(class_ids))):
        raise ValueError(
            "Class IDs must be contiguous integers starting at zero."
        )

    class_names = [id2label[idx] for idx in class_ids]

    return class_ids, class_names, id2label


def _draw_series(
    ax,
    metrics,
    columns,
    labels=None,
    divide_by=None,
):
    plotted = False

    for column in columns:
        if column not in metrics.columns:
            continue

        values = pd.to_numeric(
            metrics[column],
            errors="coerce",
        )

        if divide_by is not None:
            values = values / divide_by

        if not values.notna().any():
            continue

        label = (
            labels.get(column, column)
            if labels is not None
            else column.replace("_", " ").title()
        )

        ax.plot(
            metrics["epoch"],
            values,
            marker="o",
            markersize=3,
            linewidth=1.8,
            label=label,
        )

        plotted = True

    if plotted:
        ax.legend(fontsize=8, frameon=True)
        ax.grid(
            True,
            linestyle="--",
            linewidth=0.6,
            alpha=0.4,
        )

    return plotted


# ============================================================
# EMBEDDINGS
# ============================================================

def plot_embeddings(
    train_embeddings,
    train_labels,
    val_embeddings,
    val_labels,
    class_embeddings=None,
    label2id=None,
    save_path=None,
    show=True,
    dpi=300,
):
    train_embeddings = np.asarray(train_embeddings)
    val_embeddings = np.asarray(val_embeddings)

    train_labels = np.asarray(train_labels).reshape(-1)
    val_labels = np.asarray(val_labels).reshape(-1)

    if train_embeddings.ndim != 2 or train_embeddings.shape[1] != 2:
        raise ValueError("train_embeddings must have shape (N, 2).")

    if val_embeddings.ndim != 2 or val_embeddings.shape[1] != 2:
        raise ValueError("val_embeddings must have shape (N, 2).")

    if len(train_embeddings) != len(train_labels):
        raise ValueError(
            "Train embeddings and labels have different lengths."
        )

    if len(val_embeddings) != len(val_labels):
        raise ValueError(
            "Validation embeddings and labels have different lengths."
        )

    if not np.isfinite(train_embeddings).all():
        raise ValueError("Train embeddings contain non-finite values.")

    if not np.isfinite(val_embeddings).all():
        raise ValueError("Validation embeddings contain non-finite values.")

    class_ids, class_names, id2label = _prepare_class_mapping(label2id)

    if class_embeddings is not None:
        class_embeddings = np.asarray(class_embeddings)

        if class_embeddings.shape != (len(class_ids), 2):
            raise ValueError(
                f"class_embeddings must have shape "
                f"({len(class_ids)}, 2), got {class_embeddings.shape}."
            )

    try:
        train_names = [id2label[int(idx)] for idx in train_labels]
        val_names = [id2label[int(idx)] for idx in val_labels]

    except KeyError as error:
        raise ValueError(
            f"Unknown class ID encountered: {error.args[0]}"
        ) from error

    train_df = pd.DataFrame({
        "x": train_embeddings[:, 0],
        "y": train_embeddings[:, 1],
        "class": train_names,
    })

    val_df = pd.DataFrame({
        "x": val_embeddings[:, 0],
        "y": val_embeddings[:, 1],
        "class": val_names,
    })

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=1.0,
    )

    colors = sns.color_palette("tab20", n_colors=len(class_names))
    palette = dict(zip(class_names, colors))

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(17, 8),
    )

    fig.suptitle(
        "Embedding Space Visualization",
        fontsize=19,
        fontweight="bold",
        y=0.97,
    )

    datasets = [
        (train_df, "Training Embeddings"),
        (val_df, "Validation Embeddings"),
    ]

    for ax, (df, title) in zip(axes, datasets):
        sns.scatterplot(
            data=df,
            x="x",
            y="y",
            hue="class",
            hue_order=class_names,
            palette=palette,
            s=38,
            alpha=0.70,
            edgecolor="none",
            legend=False,
            ax=ax,
        )

        if class_embeddings is not None:
            for idx, class_name in enumerate(class_names):
                ax.scatter(
                    class_embeddings[idx, 0],
                    class_embeddings[idx, 1],
                    color=palette[class_name],
                    marker="*",
                    s=280,
                    edgecolors="black",
                    linewidths=0.9,
                    zorder=10,
                )

        ax.set_title(
            title,
            fontsize=14,
            fontweight="bold",
            pad=15,
        )

        ax.set_xlabel("Dimension 1", fontsize=11)
        ax.set_ylabel("Dimension 2", fontsize=11)

        ax.grid(
            True,
            linestyle="--",
            linewidth=0.6,
            alpha=0.35,
        )

        sns.despine(ax=ax)

    legend_handles = [
        Line2D(
            [0],
            [0],
            marker="o",
            linestyle="none",
            markerfacecolor=palette[name],
            markeredgecolor="none",
            markersize=8,
            label=name,
        )
        for name in class_names
    ]

    if class_embeddings is not None:
        legend_handles.append(
            Line2D(
                [0],
                [0],
                marker="*",
                linestyle="none",
                markerfacecolor="white",
                markeredgecolor="black",
                markersize=13,
                label="Class anchors",
            )
        )

    fig.legend(
        handles=legend_handles,
        loc="center left",
        bbox_to_anchor=(0.81, 0.5),
        title="Classes",
        title_fontsize=11,
        fontsize=9,
        frameon=True,
        fancybox=True,
        shadow=False,
        ncol=1,
    )

    fig.tight_layout(rect=[0, 0, 0.80, 0.93])

    _save_figure(fig, save_path, dpi)

    if show:
        plt.show()

    return fig, axes


# ============================================================
# CONFUSION MATRICES
# ============================================================

def plot_confusion_matrices(
    train_predictions,
    train_labels,
    val_predictions,
    val_labels,
    label2id,
    save_path=None,
    normalize="true",
    label_rotation=45,
    show=True,
    dpi=300,
):
    train_predictions = np.asarray(train_predictions).reshape(-1)
    train_labels = np.asarray(train_labels).reshape(-1)

    val_predictions = np.asarray(val_predictions).reshape(-1)
    val_labels = np.asarray(val_labels).reshape(-1)

    if len(train_predictions) != len(train_labels):
        raise ValueError(
            "Train predictions and labels have different lengths."
        )

    if len(val_predictions) != len(val_labels):
        raise ValueError(
            "Validation predictions and labels have different lengths."
        )

    if len(train_labels) == 0 or len(val_labels) == 0:
        raise ValueError("Predictions and labels cannot be empty.")

    if normalize not in (None, "true", "pred", "all"):
        raise ValueError(
            "normalize must be None, 'true', 'pred', or 'all'."
        )

    class_ids, class_names, _ = _prepare_class_mapping(label2id)

    train_cm = confusion_matrix(
        train_labels,
        train_predictions,
        labels=class_ids,
        normalize=normalize,
    )

    val_cm = confusion_matrix(
        val_labels,
        val_predictions,
        labels=class_ids,
        normalize=normalize,
    )

    sns.set_theme(
        style="white",
        context="notebook",
        font_scale=0.85,
    )

    fig, axes = plt.subplots(
        nrows=1,
        ncols=2,
        figsize=(19, 8),
    )

    fig.suptitle(
        "Confusion Matrices",
        fontsize=19,
        fontweight="bold",
        y=0.98,
    )

    datasets = [
        (train_cm, "Training Confusion Matrix"),
        (val_cm, "Validation Confusion Matrix"),
    ]

    for ax, (cm, title) in zip(axes, datasets):
        sns.heatmap(
            cm,
            annot=True,
            fmt=".2f" if normalize else "d",
            cmap="Blues",
            xticklabels=class_names,
            yticklabels=class_names,
            square=True,
            linewidths=0.5,
            linecolor="white",
            cbar=True,
            ax=ax,
        )

        ax.set_title(
            title,
            fontsize=13,
            fontweight="bold",
            pad=15,
        )

        ax.set_xlabel("Predicted Label", fontsize=11)
        ax.set_ylabel("True Label", fontsize=11)

        ax.tick_params(
            axis="x",
            rotation=label_rotation,
            labelsize=8,
        )

        ax.tick_params(
            axis="y",
            rotation=0,
            labelsize=8,
        )

        plt.setp(
            ax.get_xticklabels(),
            ha="right",
            rotation_mode="anchor",
        )

    fig.tight_layout(rect=[0, 0, 1, 0.94])

    _save_figure(fig, save_path, dpi)

    if show:
        plt.show()

    return fig, axes


# ============================================================
# TRAINING LOGS
# ============================================================

def plot_training_logs(
    metrics,
    save_dir,
    metric_columns=None,
    show=False,
    dpi=300,
):
    if not isinstance(metrics, pd.DataFrame):
        raise TypeError("metrics must be a pandas DataFrame.")

    if metrics.empty:
        raise ValueError("The metrics DataFrame is empty.")

    if "epoch" not in metrics.columns:
        raise ValueError("Metrics DataFrame must contain 'epoch'.")

    metrics = metrics.copy()

    metrics["epoch"] = pd.to_numeric(
        metrics["epoch"],
        errors="coerce",
    )

    metrics = (
        metrics.dropna(subset=["epoch"])
        .sort_values("epoch")
    )

    if metrics.empty:
        raise ValueError("No valid epoch values were found.")

    save_dir = Path(save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)

    sns.set_theme(
        style="whitegrid",
        context="notebook",
        font_scale=0.9,
    )

    # --------------------------------------------------------
    # Metric groups
    # --------------------------------------------------------

    if metric_columns is None:
        excluded_columns = {
            "run_name",
            "run_id",
            "epoch",
            "epoch_time",
            "epoch_time_seconds",
            "train_loss",
            "val_loss",
            "grad_norm",
            "muon_lr",
            "adamw_lr",
            "gpu_memory_allocated",
            "gpu_memory_reserved",
            "gpu_memory_peak",
        }

        metric_columns = [
            column
            for column in metrics.columns
            if column not in excluded_columns
        ]

    metric_columns = [
        column
        for column in metric_columns
        if column in metrics.columns
    ]

    memory_columns = [
        column
        for column in (
            "gpu_memory_allocated",
            "gpu_memory_reserved",
            "gpu_memory_peak",
        )
        if column in metrics.columns
    ]

    specs = [
        {
            "columns": ["train_loss", "val_loss"],
            "title": "Training and Validation Loss",
            "ylabel": "Loss",
            "filename": "loss.png",
            "labels": {
                "train_loss": "Training Loss",
                "val_loss": "Validation Loss",
            },
            "divide_by": None,
        },
        {
            "columns": metric_columns,
            "title": "Evaluation Metrics",
            "ylabel": "Score",
            "filename": "evaluation_metrics.png",
            "labels": None,
            "divide_by": None,
        },
        {
            "columns": ["muon_lr", "adamw_lr"],
            "title": "Learning Rates",
            "ylabel": "Learning Rate",
            "filename": "learning_rates.png",
            "labels": {
                "muon_lr": "Muon",
                "adamw_lr": "AdamW",
            },
            "divide_by": None,
        },
        {
            "columns": ["grad_norm"],
            "title": "Gradient Norm",
            "ylabel": "Gradient Norm",
            "filename": "gradient_norm.png",
            "labels": None,
            "divide_by": None,
        },
        {
            "columns": memory_columns,
            "title": "GPU Memory Usage",
            "ylabel": "Memory (GiB)",
            "filename": "gpu_memory.png",
            "labels": {
                "gpu_memory_allocated": "Allocated",
                "gpu_memory_reserved": "Reserved",
                "gpu_memory_peak": "Peak Allocated",
            },
            "divide_by": 1024 ** 3,
        },
        {
            "columns": ["epoch_time_seconds"],
            "title": "Epoch Duration",
            "ylabel": "Duration (seconds)",
            "filename": "epoch_duration.png",
            "labels": None,
            "divide_by": None,
        },
    ]

    # --------------------------------------------------------
    # Individual figures
    # --------------------------------------------------------

    for spec in specs:
        fig, ax = plt.subplots(figsize=(11, 6))

        plotted = _draw_series(
            ax=ax,
            metrics=metrics,
            columns=spec["columns"],
            labels=spec["labels"],
            divide_by=spec["divide_by"],
        )

        if not plotted:
            plt.close(fig)
            continue

        ax.set_title(
            spec["title"],
            fontsize=15,
            fontweight="bold",
            pad=15,
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(spec["ylabel"])

        sns.despine(ax=ax)
        fig.tight_layout()

        _save_figure(
            fig,
            save_dir / spec["filename"],
            dpi,
        )

        if show:
            plt.show()

        plt.close(fig)

    # --------------------------------------------------------
    # Combined dashboard: all metrics in one image
    # --------------------------------------------------------

    fig, axes = plt.subplots(
        nrows=3,
        ncols=2,
        figsize=(18, 15),
    )

    fig.suptitle(
        "Training Overview",
        fontsize=20,
        fontweight="bold",
        y=0.995,
    )

    dashboard_specs = [
        specs[0],
        specs[1],
        specs[2],
        specs[3],
        specs[4],
        specs[5],
    ]

    for ax, spec in zip(axes.flat, dashboard_specs):
        plotted = _draw_series(
            ax=ax,
            metrics=metrics,
            columns=spec["columns"],
            labels=spec["labels"],
            divide_by=spec["divide_by"],
        )

        ax.set_title(
            spec["title"],
            fontsize=12,
            fontweight="bold",
            pad=10,
        )

        ax.set_xlabel("Epoch")
        ax.set_ylabel(spec["ylabel"])

        if not plotted:
            ax.text(
                0.5,
                0.5,
                "No data available",
                ha="center",
                va="center",
                transform=ax.transAxes,
                fontsize=10,
            )

        sns.despine(ax=ax)

    fig.tight_layout(rect=[0, 0, 1, 0.98])

    _save_figure(
        fig,
        save_dir / "all_metrics.png",
        dpi,
    )

    if show:
        plt.show()

    plt.close(fig)

    print(
        f"Training log visualizations saved to: {save_dir.resolve()}"
    )
