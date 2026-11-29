from ..tracking.logger import CSVLogger
from ..configs import save_config
from .checkpoint import save_checkpoint, load_checkpoint
from .timer import timer

import torch
import torch.distributed as dist
from torch.utils.data.distributed import DistributedSampler
from torch.nn.utils import clip_grad_norm_

from torch.nn.parallel import DistributedDataParallel as DDP

import numpy as np

from sklearn.metrics import f1_score, precision_score, recall_score, balanced_accuracy_score, accuracy_score
from sklearn.decomposition import PCA
from sklearn.exceptions import NotFittedError
from sklearn.utils.validation import check_is_fitted
from sklearn.preprocessing import normalize

from  pathlib import Path
import joblib
import json

from tqdm import tqdm



class Trainer:
    def __init__(
            self,
            model,
            criterion,
            optimizer,
            scheduler,
            device,
            config,
            classifier
    ):
        self.model = model
        self.criterion = criterion


        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.config = config
        self.classifier = classifier

        self.eval_metrics = {
            "f1_score": lambda y_true, y_pred: f1_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "precision_score": lambda y_true, y_pred: precision_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "recall_score": lambda y_true, y_pred: recall_score(
                y_true, y_pred, average="macro", zero_division=0
            ),
            "balanced_accuracy_score": balanced_accuracy_score,
            "accuracy_score": accuracy_score,
        }

        self.scaler = torch.amp.GradScaler(
            "cuda",
            enabled=(
                    self.device.type == "cuda"
                    and getattr(torch, self.config.precision.mixed_precision) == torch.float16
            )
        )

        self.is_distributed = dist.is_available() and dist.is_initialized()
        self.rank = dist.get_rank() if self.is_distributed else 0
        self.is_main_process = self.rank == 0


    def train(self, train_loader, val_loader):
        if self.config.logging.enabled:
            csv_logger = CSVLogger(
                config=self.config,
                fieldnames=[
                    "run_name",
                    "epoch",
                    "epoch_time",
                    "train_loss",
                    "val_loss",
                    "grad_norm",
                    "muon_lr",
                    "adamw_lr",
                    "f1_score",
                    "precision_score",
                    "recall_score",
                    "balanced_accuracy_score",
                    "accuracy_score",
                    "gpu_memory_allocated",
                    "gpu_memory_reserved",
                    "gpu_memory_peak",
                ]
            )

        start_epoch = 0
        patience_counter = 0
        best_score = float("-inf")
        best_loss = float("inf")

        if self.config.training.resume:
            start_epoch, best_score, best_loss = load_checkpoint(
                self.config.training.checkpoint_path,
                self.model,
                self.criterion,
                self.optimizer,
                self.scheduler,
                self.scaler,
                self.device,
            )


        for epoch in range(start_epoch, self.config.training.epochs):
            if isinstance(train_loader.sampler, DistributedSampler):
                train_loader.sampler.set_epoch(epoch)

            if self.device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(self.device)

            with timer(self.device) as t:
                train_loss, grad_norm = self.train_epoch(train_loader)

                val_loss = self.eval_epoch(val_loader)

                local_train_results = self.predict(train_loader)
                train_results = self._gather_results(local_train_results)

                if self.is_main_process:
                    train_embeddings = train_results["embeddings"]
                    if self.config.evaluation.classifier.normalize_embeddings:
                        train_embeddings = normalize(train_embeddings, norm="l2")

                    self.classifier.fit(
                        train_embeddings,
                        train_results["labels"]
                    )

                if self.is_distributed:
                    objects = [self.classifier if self.is_main_process else None]
                    dist.broadcast_object_list(objects, src=0)
                    self.classifier = objects[0]

                val_local_results = self.predict(val_loader)
                val_results = self._gather_results(val_local_results)

            if self.is_main_process:
                if self.config.logging.enabled:
                    muon_lr = self.optimizer.muon.param_groups[0]["lr"] if self.optimizer.muon else None
                    adamw_lr = self.optimizer.adamw.param_groups[0]["lr"] if self.optimizer.adamw else None

                    metrics = {
                        "run_name": self.config.run.name,
                        "epoch": epoch + 1,
                        "epoch_time": t["elapsed_seconds"],
                        "train_loss": train_loss,
                        "val_loss": val_loss,
                        "grad_norm": grad_norm,
                        "muon_lr": muon_lr,
                        "adamw_lr": adamw_lr,
                        "gpu_memory_allocated": torch.cuda.memory_allocated() if self.device.type == "cuda" else None,
                        "gpu_memory_reserved": torch.cuda.memory_reserved() if self.device.type == "cuda" else None,
                        "gpu_memory_peak": torch.cuda.max_memory_allocated() if self.device.type == "cuda" else None,
                        **val_results["scores"],
                    }

                    csv_logger.log_metrics(metrics)


                save_checkpoint(
                    self.config.checkpoint.last_path,
                    self.model,
                    self.criterion,
                    self.optimizer,
                    self.scheduler,
                    self.scaler,
                    epoch,
                    best_score,
                    best_loss
                )

                score = val_results["scores"][self.config.checkpoint.monitor]

                gpu_peak = (
                    torch.cuda.max_memory_allocated(self.device) / 1024 ** 3
                    if self.device.type == "cuda"
                    else None
                )

                gpu_text = f"{gpu_peak:.2f} GiB" if gpu_peak is not None else "N/A"

                grad_text = (
                    f"{grad_norm:.4f}"
                    if grad_norm is not None
                    else "N/A"
                )

                print(
                    f"Epoch {epoch + 1}/{self.config.training.epochs} | "
                    f"Epoch Time: {t['elapsed_time']} |"
                    f"Train Loss: {train_loss:.4f} | "
                    f"Val Loss: {val_loss:.4f} | "
                    f"Val Score: {score:.4f} | "
                    f"Grad Norm: {grad_text} | "
                    f"GPU Peak: {gpu_text}",
                    end=""
                )

                is_best = (
                    score > best_score
                    if self.config.checkpoint.mode == "max"
                    else score < best_score
                )

                if is_best:
                    best_score = score
                    patience_counter = 0

                    save_checkpoint(
                        self.config.checkpoint.best_path,
                        self.model,
                        self.criterion,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        epoch,
                        best_score,
                        best_loss
                    )

                    joblib.dump(self.classifier, self.config.checkpoint.classifier_path)

                    print("  [BEST CHECKPOINT SAVED]")
                else:
                    print()

                if val_loss <= best_loss:
                    best_loss = val_loss
                    save_checkpoint(
                        self.config.checkpoint.best_loss_path,
                        self.model,
                        self.criterion,
                        self.optimizer,
                        self.scheduler,
                        self.scaler,
                        epoch,
                        best_score,
                        best_loss
                    )


                patience_counter += 1
                if patience_counter > self.config.training.patience:
                    print("Early stopping: patience exceeded.")
                    break

        self.save_results(train_loader, val_loader)

        if self.is_main_process:
            print("Results saved!")



    def train_epoch(self, train_loader):
        self.model.train()
        self.criterion.train()

        accumulation_steps = self.config.training.gradient_accumulation_steps

        total_loss = 0.0
        total_samples = 0
        total_grad_norm = 0.0
        num_valid_grad_norms = 0

        num_batches = len(train_loader)

        progress_bar = tqdm(train_loader, total=num_batches, desc="[Training]", unit="batch",
                            dynamic_ncols=True, leave=False, disable=not self.is_main_process,)

        self.optimizer.zero_grad(set_to_none=True)

        for batch_idx, batch in enumerate(progress_bar):
            inputs, masks, labels = (batch[k] for k in ["input_ids", "attention_mask", "labels"])

            inputs = inputs.to(self.device, non_blocking=True)
            masks = masks.to(self.device, non_blocking=True)
            labels = labels.to(self.device, non_blocking=True)

            group_start = (batch_idx // accumulation_steps) * accumulation_steps
            group_size = min(accumulation_steps, num_batches - group_start)

            with torch.autocast(
                    device_type=self.device.type,
                    dtype=getattr(torch, self.config.precision.mixed_precision),
                    enabled=self.device.type == "cuda"
            ):
                embeddings = self.model(
                    input_ids=inputs,
                    attention_mask=masks,
                )
                loss = self.criterion(embeddings, labels)

            total_loss += loss.detach().item() * labels.size(0)
            total_samples += labels.size(0)

            self.scaler.scale(loss / group_size).backward()

            should_update = (batch_idx + 1) % accumulation_steps == 0 or batch_idx + 1 == num_batches

            grad_norm = None

            if should_update:
                self.scaler.unscale_(self.optimizer)

                if self.config.training.gradient_clipping.enabled:
                    grad_norm = clip_grad_norm_(
                        (p for group in self.optimizer.param_groups for p in group["params"]),
                        max_norm=self.config.training.gradient_clipping.max_norm,
                    )

                old_scale = self.scaler.get_scale()

                self.scaler.step(self.optimizer)
                self.scaler.update()

                if self.scaler.get_scale() >= old_scale:
                    self.scheduler.step()

                self.optimizer.zero_grad(set_to_none=True)

                if grad_norm is not None and torch.isfinite(grad_norm):
                    total_grad_norm += grad_norm.item()
                    num_valid_grad_norms += 1

            postfix = {"loss": f"{loss.item():.4f}"}

            if grad_norm is not None:
                postfix["grad_norm"] = f"{grad_norm:.4f}"

            progress_bar.set_postfix(postfix)

        avg_loss = self._reduce_epoch_stats(total_loss, total_samples)
        avg_grad_norm = (
            total_grad_norm / num_valid_grad_norms
            if num_valid_grad_norms > 0
            else None
        )

        return avg_loss, avg_grad_norm



    def eval_epoch(self, val_loader):
        self.model.eval()
        self.criterion.eval()

        total_loss = 0.0
        total_samples = 0

        num_batches = len(val_loader)
        progress_bar = tqdm(val_loader, total=num_batches, desc="[Validation]", unit="batch",
                            dynamic_ncols=True, leave=False, disable=not self.is_main_process,)

        with torch.inference_mode():
            for batch in progress_bar:
                inputs, masks, labels = (batch[k] for k in ["input_ids", "attention_mask", "labels"])

                inputs = inputs.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with torch.autocast(
                        device_type=self.device.type,
                        dtype=getattr(torch, self.config.precision.mixed_precision),
                        enabled=self.device.type == "cuda"
                ):
                    embeddings = self.model(
                        input_ids=inputs,
                        attention_mask=masks,
                    )
                    loss = self.criterion(embeddings, labels)

                total_loss += loss.item() * labels.size(0)
                total_samples += labels.size(0)

                progress_bar.set_postfix(
                    loss=f"{loss.item():.4f}",
                )

        avg_loss = self._reduce_epoch_stats(total_loss, total_samples)

        return avg_loss



    def predict(self, loader):
        self.model.eval()
        self.criterion.eval()

        all_embeddings, all_labels = [], []

        num_batches = len(loader)

        progress_bar = tqdm(loader, total=num_batches, desc="[Predicting]", unit="batch",
                            dynamic_ncols=True, leave=False, disable=not self.is_main_process,)

        with torch.inference_mode():
            for batch in progress_bar:
                inputs, masks, labels = (batch[k] for k in ["input_ids", "attention_mask", "labels"])

                inputs = inputs.to(self.device, non_blocking=True)
                masks = masks.to(self.device, non_blocking=True)
                labels = labels.to(self.device, non_blocking=True)

                with torch.autocast(
                        device_type=self.device.type,
                        dtype=getattr(torch, self.config.precision.mixed_precision),
                        enabled=self.device.type == "cuda"
                ):
                    embeddings = self.model(
                        input_ids=inputs,
                        attention_mask=masks,
                    )

                all_embeddings.append(embeddings.detach().float().cpu())
                all_labels.append(labels.cpu())

        embeddings = torch.cat(all_embeddings, dim=0).numpy()
        labels = torch.cat(all_labels, dim=0).numpy()

        results = {
            "embeddings": embeddings,
            "labels": labels,
        }

        if self._is_fitted():
            if self.config.evaluation.classifier.normalize_embeddings:
                embeddings = normalize(embeddings, norm="l2")

            results["predictions"] = self.classifier.predict(embeddings)


        return results


    def save_results(self, train_loader, val_loader):
        _, best_score, best_loss = load_checkpoint(
            self.config.checkpoint.best_path,
            self.model,
            self.criterion,
            self.optimizer,
            self.scheduler,
            self.scaler,
            self.device,
        )

        self.classifier = joblib.load(self.config.checkpoint.classifier_path)

        local_train_results = self.predict(train_loader)
        local_val_results = self.predict(val_loader)

        train_results = self._gather_results(local_train_results)
        val_results = self._gather_results(local_val_results)

        if not self.is_main_process:
            return

        save_path = Path(self.config.output.results.save_path)
        summary_path = save_path / "summary.json"
        config_path = save_path / "config.yaml"

        embeddings_path = save_path / "embeddings"
        predictions_path = save_path / "predictions"
        labels_path = save_path / "labels"

        paths = [embeddings_path, labels_path, predictions_path]

        for path in paths:
            path.mkdir(parents=True, exist_ok=True)

        summary = {}

        if summary_path.exists() and summary_path.stat().st_size > 0:
            with summary_path.open("r", encoding="utf-8") as f:
                summary = json.load(f)

        summary["train_scores"] = train_results["scores"]
        summary["val_scores"] = val_results["scores"]

        with open(summary_path, "w") as f:
            json.dump(summary, f, indent=4)

        save_config(self.config, config_path)

        criterion = (
            self.criterion.module
            if isinstance(self.criterion, DDP)
            else self.criterion
        )

        class_embeddings = criterion.weight.detach().cpu().numpy()

        pca = PCA(n_components=self.config.output.results.projection.proj_dim)

        train_embeddings_proj = pca.fit_transform(train_results["embeddings"])
        val_embeddings_proj = pca.transform(val_results["embeddings"])
        class_embeddings_proj = pca.transform(class_embeddings)


        np.save(embeddings_path / "train_embeddings.npy", train_results["embeddings"])
        np.save(embeddings_path / "val_embeddings.npy", val_results["embeddings"])
        np.save(embeddings_path / "class_embeddings.npy", class_embeddings)

        np.save(embeddings_path / "train_embeddings_proj.npy", train_embeddings_proj)
        np.save(embeddings_path / "val_embeddings_proj.npy", val_embeddings_proj)
        np.save(embeddings_path / "class_embeddings_proj.npy", class_embeddings_proj)

        np.save(labels_path / "train_labels.npy", train_results["labels"])
        np.save(labels_path / "val_labels.npy", val_results["labels"])

        np.save(predictions_path / "train_predictions.npy", train_results["predictions"])
        np.save(predictions_path / "val_predictions.npy", val_results["predictions"])





    def _gather_results(self, local_results):
        if self.is_distributed:
            gathered_results = [None] * dist.get_world_size()
            dist.all_gather_object(gathered_results, local_results)

            if not self.is_main_process:
                return None

            results = {}

            results["embeddings"] = np.concatenate(
                [result["embeddings"] for result in gathered_results],
                axis=0
            )

            results["labels"] = np.concatenate(
                [result["labels"] for result in gathered_results],
                axis=0
            )

            if "predictions" in local_results:
                results["predictions"] = np.concatenate(
                    [result["predictions"] for result in gathered_results],
                    axis=0
                )

        else:
            results = local_results

        if "predictions" in results:
            results["scores"] = self._calculate_metrics(
                results["labels"],
                results["predictions"]
            )

        return results


    def _reduce_epoch_stats(self, total_loss, total_samples):
        stats = torch.tensor(
            [total_loss, total_samples],
            dtype=torch.float64,
            device=self.device,
        )

        if self.is_distributed:
            dist.all_reduce(stats, op=dist.ReduceOp.SUM)

        return (stats[0] / stats[1]).item()


    def _calculate_metrics(self, y_true, y_pred):
        return {
            name: metric(y_true, y_pred)
            for name, metric in self.eval_metrics.items()
        }


    def _is_fitted(self):
        try:
            check_is_fitted(self.classifier)
            return True
        except NotFittedError:
            return False
