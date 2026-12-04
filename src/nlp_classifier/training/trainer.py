from pathlib import Path
from time import perf_counter
import json
import joblib

import numpy as np
import torch
import torch.distributed as dist

from torch.nn.parallel import DistributedDataParallel as DDP
from torch.nn.utils import clip_grad_norm_
from torch.utils.data.distributed import DistributedSampler

from sklearn.base import clone
from sklearn.metrics import (
    f1_score,
    precision_score,
    recall_score,
    balanced_accuracy_score,
    accuracy_score,
)
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import normalize

from tqdm import tqdm

from ..tracking.logger import CSVLogger
from ..configs import save_config
from .checkpoint import save_checkpoint, load_checkpoint


class Trainer:
    def __init__(
        self,
        model,
        criterion,
        optimizer,
        scheduler,
        device,
        config,
        classifier,
    ):
        self.model = model
        self.criterion = criterion
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.classifier = classifier

        if self.config.objective.task != "single_label":
            raise NotImplementedError(
                "Trainer currently supports only single_label classification."
            )

        # --------------------------------------------------------
        # ARTIFACT PATHS
        # --------------------------------------------------------
        self.root_dir = Path(config.artifacts.directory)
        self.experiment_name = config.experiment.name

        self.checkpoint_dir = (
            self.root_dir / "checkpoints" / self.experiment_name
        )
        self.classifier_dir = (
            self.root_dir / "classifiers" / self.experiment_name
        )
        self.results_dir = (
            self.root_dir / "results" / self.experiment_name
        )

        self.checkpoints = {
            name: self.checkpoint_dir / f"{name}.pt"
            for name in ("best", "last", "best_loss")
        }

        self.classifier_path = (
            self.classifier_dir / "classifier.joblib"
        )

        # --------------------------------------------------------
        # METRICS
        # --------------------------------------------------------
        metric_functions = {
            "balanced_accuracy": balanced_accuracy_score,
            "balanced_accuracy_score": balanced_accuracy_score,

            "macro_f1": lambda y, p: f1_score(
                y, p, average="macro", zero_division=0
            ),
            "f1_score": lambda y, p: f1_score(
                y, p, average="macro", zero_division=0
            ),

            "macro_precision": lambda y, p: precision_score(
                y, p, average="macro", zero_division=0
            ),
            "precision_score": lambda y, p: precision_score(
                y, p, average="macro", zero_division=0
            ),

            "macro_recall": lambda y, p: recall_score(
                y, p, average="macro", zero_division=0
            ),
            "recall_score": lambda y, p: recall_score(
                y, p, average="macro", zero_division=0
            ),

            "accuracy": accuracy_score,
            "accuracy_score": accuracy_score,
        }

        self.eval_metrics = {}

        for name in self.config.evaluation.metrics:
            if name not in metric_functions:
                raise ValueError(
                    f"Unsupported evaluation metric: {name}"
                )

            self.eval_metrics[name] = metric_functions[name]

        # Normalize monitor aliases.
        monitor_aliases = {
            "balanced_accuracy_score": "balanced_accuracy",
            "f1_score": "macro_f1",
            "precision_score": "macro_precision",
            "recall_score": "macro_recall",
            "accuracy_score": "accuracy",
        }

        configured_monitor = self.config.artifacts.checkpoint.monitor

        self.monitor = monitor_aliases.get(
            configured_monitor,
            configured_monitor,
        )

        if self.monitor not in self.eval_metrics:
            raise ValueError(
                f"Checkpoint monitor '{configured_monitor}' "
                f"resolves to '{self.monitor}', but it is not included "
                f"in evaluation.metrics: {list(self.eval_metrics)}"
            )

        self.checkpoint_mode = self.config.artifacts.checkpoint.mode

        if self.checkpoint_mode not in ("min", "max"):
            raise ValueError(
                "artifacts.checkpoint.mode must be either 'min' or 'max'."
            )

        # --------------------------------------------------------
        # PRECISION
        # --------------------------------------------------------
        self.mixed_precision_dtype = getattr(
            torch,
            self.config.runtime.precision.mixed_precision,
        )

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                self.device.type == "cuda"
                and self.mixed_precision_dtype == torch.float16
            ),
        )

        # --------------------------------------------------------
        # DISTRIBUTED TRAINING
        # --------------------------------------------------------
        self.is_distributed = (
            dist.is_available() and dist.is_initialized()
        )

        self.rank = dist.get_rank() if self.is_distributed else 0
        self.is_main_process = self.rank == 0

    # ============================================================
    # UTILITIES
    # ============================================================
    def _autocast(self):
        return torch.autocast(
            device_type=self.device.type,
            dtype=self.mixed_precision_dtype,
            enabled=self.device.type == "cuda",
        )

    def _unwrap(self, module):
        return module.module if isinstance(module, DDP) else module

    @staticmethod
    def _format_duration(seconds):
        seconds = int(seconds)

        hours, remainder = divmod(seconds, 3600)
        minutes, seconds = divmod(remainder, 60)

        return f"{hours:02d}:{minutes:02d}:{seconds:02d}"

    def _synchronize_device(self):
        if self.device.type == "cuda":
            torch.cuda.synchronize(self.device)

    def _prepare_artifact_dirs(self):
        if self.is_main_process:
            self.checkpoint_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            self.classifier_dir.mkdir(
                parents=True,
                exist_ok=True,
            )

            if self.config.artifacts.results.enabled:
                self.results_dir.mkdir(
                    parents=True,
                    exist_ok=True,
                )

        if self.is_distributed:
            dist.barrier()

    def _get_lr(self, optimizer_name):
        optimizer = getattr(self.optimizer, optimizer_name, None)

        if optimizer is None or not optimizer.param_groups:
            return None

        return optimizer.param_groups[0]["lr"]

    def _save_checkpoint(
        self,
        path,
        epoch,
        best_score,
        best_loss,
    ):
        save_checkpoint(
            path,
            self.model,
            self.criterion,
            self.optimizer,
            self.scheduler,
            self.scaler,
            epoch,
            best_score,
            best_loss,
        )

    def _log_parameter_counts(self):
        if not self.config.optimization.log_parameter_counts:
            return

        if not self.is_main_process:
            return

        model = self._unwrap(self.model)

        total = sum(
            parameter.numel()
            for parameter in model.parameters()
        )

        trainable = sum(
            parameter.numel()
            for parameter in model.parameters()
            if parameter.requires_grad
        )

        percentage = trainable / total if total else 0.0

        print(
            f"Parameters: {trainable:,} trainable / "
            f"{total:,} total ({percentage:.2%})"
        )

        allocated = set()

        for name in ("muon", "adamw"):
            optimizer = getattr(self.optimizer, name, None)

            if optimizer is None:
                continue

            parameters = {
                id(parameter)
                for group in optimizer.param_groups
                for parameter in group["params"]
            }

            overlap = allocated & parameters
            allocated.update(parameters)

            print(
                f"{name.upper()} parameters: "
                f"{len(parameters) - len(overlap):,}"
            )

            if overlap:
                print(
                    f"Warning: {len(overlap):,} parameters are also "
                    f"assigned to another optimizer."
                )

    # ============================================================
    # TRAINING
    # ============================================================
    def train(self, train_loader, val_loader):
        self._prepare_artifact_dirs()
        self._log_parameter_counts()

        if len(train_loader) == 0:
            raise ValueError("Training DataLoader is empty.")

        if len(val_loader) == 0:
            raise ValueError("Validation DataLoader is empty.")

        # --------------------------------------------------------
        # CSV LOGGER
        # --------------------------------------------------------
        csv_logger = None

        if (
            self.config.artifacts.logging.enabled
            and self.is_main_process
        ):
            fieldnames = [
                "run_name",
                "epoch",
                "epoch_time_seconds",
                "epoch_time",
                "train_loss",
                "val_loss",
                "grad_norm",
                "muon_lr",
                "adamw_lr",
                *self.eval_metrics.keys(),
                "gpu_memory_allocated",
                "gpu_memory_reserved",
                "gpu_memory_peak",
            ]

            csv_logger = CSVLogger(
                fieldnames=fieldnames,
                config=self.config,
            )

        # --------------------------------------------------------
        # INITIAL STATE
        # --------------------------------------------------------
        start_epoch = 0
        patience_counter = 0

        best_score = (
            float("-inf")
            if self.checkpoint_mode == "max"
            else float("inf")
        )

        best_loss = float("inf")

        # --------------------------------------------------------
        # RESUME
        # --------------------------------------------------------
        if self.config.training.resume.enabled:
            checkpoint_path = self.config.training.resume.checkpoint

            if not checkpoint_path:
                raise ValueError(
                    "training.resume.checkpoint must be provided "
                    "when resume is enabled."
                )

            (
                start_epoch,
                best_score,
                best_loss,
            ) = load_checkpoint(
                checkpoint_path,
                self.model,
                self.criterion,
                self.optimizer,
                self.scheduler,
                self.scaler,
                self.device,
            )

        # --------------------------------------------------------
        # EPOCH LOOP
        # --------------------------------------------------------
        for epoch in range(
            start_epoch,
            self.config.training.epochs,
        ):
            should_stop = False

            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            # Synchronize before starting the timer so pending GPU
            # operations from the previous epoch are excluded.
            self._synchronize_device()
            epoch_start = perf_counter()

            # ----------------------------------------------------
            # TRAIN
            # ----------------------------------------------------
            train_loss, grad_norm = self.train_epoch(train_loader)

            # ----------------------------------------------------
            # VALIDATE LOSS
            # ----------------------------------------------------
            val_loss = self.eval_epoch(val_loader)

            # ----------------------------------------------------
            # FIT CLASSIFIER
            # ----------------------------------------------------
            local_train_results = self.predict(train_loader)

            train_results = self._gather_results(
                local_train_results
            )

            if self.is_main_process:
                train_embeddings = train_results["embeddings"]

                if self.config.evaluation.classifier.normalize_embeddings:
                    train_embeddings = normalize(
                        train_embeddings,
                        norm="l2",
                    )

                self.classifier.fit(
                    train_embeddings,
                    train_results["labels"],
                )

            # Broadcast the fitted classifier to all processes.
            if self.is_distributed:
                objects = [
                    self.classifier if self.is_main_process else None
                ]

                dist.broadcast_object_list(
                    objects,
                    src=0,
                )

                self.classifier = objects[0]

            # ----------------------------------------------------
            # VALIDATION PREDICTIONS
            # ----------------------------------------------------
            local_val_results = self.predict(val_loader)

            val_results = self._gather_results(
                local_val_results
            )

            # Include GPU synchronization in the measured epoch time.
            self._synchronize_device()

            epoch_time_seconds = perf_counter() - epoch_start
            epoch_time = self._format_duration(epoch_time_seconds)

            # ----------------------------------------------------
            # MAIN PROCESS
            # ----------------------------------------------------
            if self.is_main_process:
                score = val_results["scores"][self.monitor]

                if not np.isfinite(score):
                    raise ValueError(
                        f"Checkpoint monitor '{self.monitor}' "
                        f"produced a non-finite score: {score}"
                    )

                muon_lr = self._get_lr("muon")
                adamw_lr = self._get_lr("adamw")

                gpu_allocated = None
                gpu_reserved = None
                gpu_peak_bytes = None

                if self.device.type == "cuda":
                    gpu_allocated = torch.cuda.memory_allocated(
                        self.device
                    )

                    gpu_reserved = torch.cuda.memory_reserved(
                        self.device
                    )

                    gpu_peak_bytes = torch.cuda.max_memory_allocated(
                        self.device
                    )

                # ------------------------------------------------
                # LOG METRICS
                # ------------------------------------------------
                if csv_logger is not None:
                    metrics = {
                        "run_name": self.experiment_name,
                        "epoch": epoch + 1,
                        "epoch_time_seconds": epoch_time_seconds,
                        "epoch_time": epoch_time,
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "grad_norm": grad_norm,
                        "muon_lr": muon_lr,
                        "adamw_lr": adamw_lr,
                        "gpu_memory_allocated": gpu_allocated,
                        "gpu_memory_reserved": gpu_reserved,
                        "gpu_memory_peak": gpu_peak_bytes,
                        **val_results["scores"],
                    }

                    csv_logger.log_metrics(metrics)

                # ------------------------------------------------
                # CHECKPOINT MONITORING
                # ------------------------------------------------
                is_best = (
                    score > best_score
                    if self.checkpoint_mode == "max"
                    else score < best_score
                )

                is_best_loss = val_loss < best_loss

                if is_best:
                    best_score = score
                    patience_counter = 0
                else:
                    patience_counter += 1

                if is_best_loss:
                    best_loss = val_loss

                # Save last checkpoint AFTER updating best values.
                self._save_checkpoint(
                    self.checkpoints["last"],
                    epoch,
                    best_score,
                    best_loss,
                )

                if is_best:
                    self._save_checkpoint(
                        self.checkpoints["best"],
                        epoch,
                        best_score,
                        best_loss,
                    )

                    joblib.dump(
                        self.classifier,
                        self.classifier_path,
                    )

                if is_best_loss:
                    self._save_checkpoint(
                        self.checkpoints["best_loss"],
                        epoch,
                        best_score,
                        best_loss,
                    )

                # ------------------------------------------------
                # EARLY STOPPING
                # ------------------------------------------------
                should_stop = (
                    patience_counter >= self.config.training.patience
                )

                # ------------------------------------------------
                # EPOCH SUMMARY
                # ------------------------------------------------
                gpu_peak = (
                    gpu_peak_bytes / 1024**3
                    if gpu_peak_bytes is not None
                    else None
                )

                gpu_text = (
                    f"{gpu_peak:.2f} GiB"
                    if gpu_peak is not None
                    else "N/A"
                )

                grad_text = (
                    f"{grad_norm:.4f}"
                    if grad_norm is not None
                    else "N/A"
                )

                print(
                    f"Epoch {epoch + 1}/{self.config.training.epochs} | "
                    f"Epoch Time: {epoch_time} | "
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"{self.monitor}: {score:.4f} | "
                    f"Grad Norm: {grad_text} | "
                    f"GPU Peak: {gpu_text}",
                    end="",
                )

                if is_best:
                    print("  [BEST CHECKPOINT SAVED]")
                else:
                    print()

                if should_stop:
                    print(
                        f"Early stopping: patience "
                        f"({self.config.training.patience}) reached. "
                        f"Stopping after epoch {epoch + 1}."
                    )

            # ----------------------------------------------------
            # DISTRIBUTED EARLY STOPPING
            # ----------------------------------------------------
            stop_signal = torch.tensor(
                int(should_stop),
                dtype=torch.int32,
                device=self.device,
            )

            if self.is_distributed:
                dist.broadcast(
                    stop_signal,
                    src=0,
                )

            if stop_signal.item():
                break

        # --------------------------------------------------------
        # SAVE FINAL RESULTS
        # --------------------------------------------------------
        if self.config.artifacts.results.enabled:
            self.save_results(
                train_loader,
                val_loader,
            )

            if self.is_main_process:
                print("Results saved!")

    # ============================================================
    # TRAIN EPOCH
    # ============================================================
    def train_epoch(self, train_loader):
        self.model.train()
        self.criterion.train()

        accumulation_steps = (
            self.config.optimization.gradient_accumulation_steps
        )

        if accumulation_steps < 1:
            raise ValueError(
                "gradient_accumulation_steps must be at least 1."
            )

        total_loss = 0.0
        total_samples = 0

        total_grad_norm = 0.0
        num_valid_grad_norms = 0

        num_batches = len(train_loader)

        progress_bar = tqdm(
            train_loader,
            total=num_batches,
            desc="[Training]",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=not self.is_main_process,
        )

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(progress_bar):
            inputs, masks, labels = (
                batch[key]
                for key in (
                    "input_ids",
                    "attention_mask",
                    "labels",
                )
            )

            inputs = inputs.to(
                self.device,
                non_blocking=True,
            )

            masks = masks.to(
                self.device,
                non_blocking=True,
            )

            labels = labels.to(
                self.device,
                non_blocking=True,
            )

            group_start = (
                batch_idx // accumulation_steps
            ) * accumulation_steps

            group_size = min(
                accumulation_steps,
                num_batches - group_start,
            )

            with self._autocast():
                embeddings = self.model(
                    input_ids=inputs,
                    attention_mask=masks,
                )

                loss = self.criterion(
                    embeddings,
                    labels,
                )

            total_loss += loss.detach().item() * labels.size(0)
            total_samples += labels.size(0)

            self.scaler.scale(
                loss / group_size
            ).backward()

            should_update = (
                (batch_idx + 1) % accumulation_steps == 0
                or batch_idx + 1 == num_batches
            )

            grad_norm = None

            if should_update:
                self.scaler.unscale_(self.optimizer)

                if self.config.training.gradient_clipping.enabled:
                    grad_norm = clip_grad_norm_(
                        (
                            parameter
                            for group in self.optimizer.param_groups
                            for parameter in group["params"]
                        ),
                        max_norm=(
                            self.config.training.gradient_clipping.max_norm
                        ),
                    )

                old_scale = self.scaler.get_scale()

                self.scaler.step(self.optimizer)
                self.scaler.update()

                # If GradScaler skipped the optimizer update, do not
                # advance the scheduler.
                if self.scaler.get_scale() >= old_scale:
                    if self.scheduler is not None:
                        self.scheduler.step()

                self.optimizer.zero_grad(set_to_none=True)

                if (
                    grad_norm is not None
                    and torch.isfinite(grad_norm).item()
                ):
                    total_grad_norm += grad_norm.item()
                    num_valid_grad_norms += 1

            postfix = {
                "loss": f"{loss.item():.4f}"
            }

            if grad_norm is not None:
                postfix["grad_norm"] = (
                    f"{grad_norm.item():.4f}"
                )

            progress_bar.set_postfix(postfix)

        avg_loss = self._reduce_epoch_stats(
            total_loss,
            total_samples,
        )

        avg_grad_norm = (
            total_grad_norm / num_valid_grad_norms
            if num_valid_grad_norms
            else None
        )

        return avg_loss, avg_grad_norm

    # ============================================================
    # VALIDATION EPOCH
    # ============================================================
    def eval_epoch(self, val_loader):
        self.model.eval()
        self.criterion.eval()

        total_loss = 0.0
        total_samples = 0

        progress_bar = tqdm(
            val_loader,
            total=len(val_loader),
            desc="[Validation]",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=not self.is_main_process,
        )

        with torch.inference_mode():
            for batch in progress_bar:
                inputs, masks, labels = (
                    batch[key]
                    for key in (
                        "input_ids",
                        "attention_mask",
                        "labels",
                    )
                )

                inputs = inputs.to(
                    self.device,
                    non_blocking=True,
                )

                masks = masks.to(
                    self.device,
                    non_blocking=True,
                )

                labels = labels.to(
                    self.device,
                    non_blocking=True,
                )

                with self._autocast():
                    embeddings = self.model(
                        input_ids=inputs,
                        attention_mask=masks,
                    )

                    loss = self.criterion(
                        embeddings,
                        labels,
                    )

                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}"
                )

        return self._reduce_epoch_stats(
            total_loss,
            total_samples,
        )

    # ============================================================
    # PREDICTION
    # ============================================================
    def predict(self, loader):
        self.model.eval()
        self.criterion.eval()

        all_embeddings = []
        all_labels = []

        progress_bar = tqdm(
            loader,
            total=len(loader),
            desc="[Predicting]",
            unit="batch",
            dynamic_ncols=True,
            leave=False,
            disable=not self.is_main_process,
        )

        with torch.inference_mode():
            for batch in progress_bar:
                inputs, masks, labels = (
                    batch[key]
                    for key in (
                        "input_ids",
                        "attention_mask",
                        "labels",
                    )
                )

                inputs = inputs.to(
                    self.device,
                    non_blocking=True,
                )

                masks = masks.to(
                    self.device,
                    non_blocking=True,
                )

                labels = labels.to(
                    self.device,
                    non_blocking=True,
                )

                with self._autocast():
                    embeddings = self.model(
                        input_ids=inputs,
                        attention_mask=masks,
                    )

                all_embeddings.append(
                    embeddings.detach().float().cpu()
                )

                all_labels.append(labels.cpu())

        if not all_embeddings:
            raise ValueError(
                "Cannot predict on an empty DataLoader."
            )

        embeddings = torch.cat(
            all_embeddings,
            dim=0,
        ).numpy()

        labels = torch.cat(
            all_labels,
            dim=0,
        ).numpy()

        results = {
            "embeddings": embeddings,
            "labels": labels,
        }

        if self._is_fitted():
            classifier_embeddings = embeddings

            if self.config.evaluation.classifier.normalize_embeddings:
                classifier_embeddings = normalize(
                    classifier_embeddings,
                    norm="l2",
                )

            results["predictions"] = self.classifier.predict(
                classifier_embeddings
            )

        return results

    # ============================================================
    # SAVE RESULTS (every configured checkpoint)
    # ============================================================
    def save_results(self, train_loader, val_loader):
        tags = list(
            getattr(
                self.config.artifacts.results,
                "checkpoints",
                None,
            )
            or ["best", "best_loss"]
        )

        for tag in tags:
            if tag not in self.checkpoints:
                raise ValueError(
                    f"Unknown checkpoint {tag!r}. "
                    f"Available: {list(self.checkpoints)}"
                )

            self._save_results_for_checkpoint(
                tag,
                train_loader,
                val_loader,
            )

        if self.is_main_process:
            save_config(
                self.config,
                self.results_dir / "config.yaml",
            )

    def _classifier_inputs(self, embeddings):
        if self.config.evaluation.classifier.normalize_embeddings:
            return normalize(embeddings, norm="l2")

        return embeddings

    def _save_results_for_checkpoint(
        self,
        tag,
        train_loader,
        val_loader,
    ):
        checkpoint_path = self.checkpoints[tag]

        if not checkpoint_path.is_file():
            if self.is_main_process:
                print(
                    f"Checkpoint '{tag}' not found, skipping: "
                    f"{checkpoint_path}"
                )

            return

        # --------------------------------------------------------
        # LOAD CHECKPOINT ON MAIN PROCESS, BROADCAST TO THE REST
        # --------------------------------------------------------
        if self.is_main_process:
            load_checkpoint(
                checkpoint_path,
                self.model,
                self.criterion,
                self.optimizer,
                self.scheduler,
                self.scaler,
                self.device,
            )

        if self.is_distributed:
            for module in (self.model, self.criterion):
                module = self._unwrap(module)

                for parameter in module.parameters():
                    dist.broadcast(parameter.data, src=0)

                for buffer in module.buffers():
                    dist.broadcast(buffer.data, src=0)

        # --------------------------------------------------------
        # EMBEDDINGS (unfitted classifier -> predict() returns
        # embeddings and labels only)
        # --------------------------------------------------------
        self.classifier = clone(self.classifier)

        train_results = self._gather_results(
            self.predict(train_loader)
        )

        val_results = self._gather_results(
            self.predict(val_loader)
        )

        if not self.is_main_process:
            return

        # --------------------------------------------------------
        # CLASSIFIER: saved one for "best", freshly fitted otherwise
        # --------------------------------------------------------
        if tag == "best" and self.classifier_path.is_file():
            self.classifier = joblib.load(self.classifier_path)

        else:
            self.classifier.fit(
                self._classifier_inputs(train_results["embeddings"]),
                train_results["labels"],
            )

            joblib.dump(
                self.classifier,
                self.classifier_dir / f"classifier_{tag}.joblib",
            )

        for results in (train_results, val_results):
            results["predictions"] = self.classifier.predict(
                self._classifier_inputs(results["embeddings"])
            )

            results["scores"] = self._calculate_metrics(
                results["labels"],
                results["predictions"],
            )

        # --------------------------------------------------------
        # DIRECTORIES
        # --------------------------------------------------------
        tag_dir = self.results_dir / tag

        embeddings_path = tag_dir / "embeddings"
        predictions_path = tag_dir / "predictions"
        labels_path = tag_dir / "labels"

        for path in (embeddings_path, predictions_path, labels_path):
            path.mkdir(parents=True, exist_ok=True)

        # --------------------------------------------------------
        # SUMMARY
        # --------------------------------------------------------
        summary = {
            "experiment": self.experiment_name,
            "checkpoint": tag,
            "train_scores": train_results["scores"],
            "val_scores": val_results["scores"],
            "checkpoint_monitor": self.monitor,
            "checkpoint_mode": self.checkpoint_mode,
        }

        with (tag_dir / "summary.json").open(
            "w",
            encoding="utf-8",
        ) as file:
            json.dump(summary, file, indent=4)

        # --------------------------------------------------------
        # EMBEDDINGS
        # --------------------------------------------------------
        np.save(
            embeddings_path / "train_embeddings.npy",
            train_results["embeddings"],
        )

        np.save(
            embeddings_path / "val_embeddings.npy",
            val_results["embeddings"],
        )

        # --------------------------------------------------------
        # CLASS EMBEDDINGS + PCA PROJECTION
        # --------------------------------------------------------
        criterion = self._unwrap(self.criterion)

        class_weights = getattr(criterion, "weight", None)

        if class_weights is not None:
            class_embeddings = (
                class_weights.detach().float().cpu().numpy()
            )

            np.save(
                embeddings_path / "class_embeddings.npy",
                class_embeddings,
            )

            dimensions = (
                self.config.artifacts.results.projection.dimensions
            )

            train_embeddings = train_results["embeddings"]

            if dimensions < 1:
                raise ValueError("PCA dimensions must be at least 1.")

            if dimensions > min(train_embeddings.shape):
                raise ValueError(
                    f"PCA dimensions ({dimensions}) exceed the "
                    f"maximum possible value "
                    f"({min(train_embeddings.shape)})."
                )

            if class_embeddings.shape[1] != train_embeddings.shape[1]:
                raise ValueError(
                    "Class embedding dimensions do not match "
                    "the training embedding dimensions."
                )

            pca = PCA(n_components=dimensions)

            np.save(
                embeddings_path / "train_embeddings_proj.npy",
                pca.fit_transform(train_embeddings),
            )

            np.save(
                embeddings_path / "val_embeddings_proj.npy",
                pca.transform(val_results["embeddings"]),
            )

            np.save(
                embeddings_path / "class_embeddings_proj.npy",
                pca.transform(class_embeddings),
            )

        # --------------------------------------------------------
        # LABELS
        # --------------------------------------------------------
        np.save(
            labels_path / "train_labels.npy",
            train_results["labels"],
        )

        np.save(
            labels_path / "val_labels.npy",
            val_results["labels"],
        )

        # --------------------------------------------------------
        # PREDICTIONS
        # --------------------------------------------------------
        np.save(
            predictions_path / "train_predictions.npy",
            train_results["predictions"],
        )

        np.save(
            predictions_path / "val_predictions.npy",
            val_results["predictions"],
        )

        print(
            f"Results saved for checkpoint '{tag}' "
            f"({self.monitor}: {val_results['scores'][self.monitor]:.4f})"
        )

    # ============================================================
    # DISTRIBUTED RESULT GATHERING
    # ============================================================
    def _gather_results(self, local_results):
        if self.is_distributed:
            gathered_results = [
                None
            ] * dist.get_world_size()

            dist.all_gather_object(
                gathered_results,
                local_results,
            )

            if not self.is_main_process:
                return None

            results = {
                "embeddings": np.concatenate(
                    [
                        result["embeddings"]
                        for result in gathered_results
                    ],
                    axis=0,
                ),
                "labels": np.concatenate(
                    [
                        result["labels"]
                        for result in gathered_results
                    ],
                    axis=0,
                ),
            }

            if "predictions" in gathered_results[0]:
                results["predictions"] = np.concatenate(
                    [
                        result["predictions"]
                        for result in gathered_results
                    ],
                    axis=0,
                )

        else:
            results = local_results

        if "predictions" in results:
            results["scores"] = self._calculate_metrics(
                results["labels"],
                results["predictions"],
            )

        return results

    # ============================================================
    # DISTRIBUTED EPOCH STATISTICS
    # ============================================================
    def _reduce_epoch_stats(
        self,
        total_loss,
        total_samples,
    ):
        stats = torch.tensor(
            [total_loss, total_samples],
            dtype=torch.float64,
            device=self.device,
        )

        if self.is_distributed:
            dist.all_reduce(
                stats,
                op=dist.ReduceOp.SUM,
            )

        if stats[1].item() == 0:
            raise ValueError(
                "Cannot calculate statistics for an empty DataLoader."
            )

        return (stats[0] / stats[1]).item()

    # ============================================================
    # METRICS
    # ============================================================
    def _calculate_metrics(self, y_true, y_pred):
        return {
            name: metric(y_true, y_pred)
            for name, metric in self.eval_metrics.items()
        }

    # ============================================================
    # CLASSIFIER STATE
    # ============================================================
    def _is_fitted(self):
        try:
            check_is_fitted(self.classifier)
            return True

        except NotFittedError:
            return False