from pathlib import Path
import joblib

import torch
from torch.nn.parallel import DistributedDataParallel as DDP


def save_checkpoint(
        filepath,
        model,
        criterion,
        optimizer,
        scheduler,
        scaler,
        epoch,
        best_score,
        best_loss
):
    filepath = Path(filepath)
    filepath.parent.mkdir(parents=True, exist_ok=True)

    model = model.module if isinstance(model, DDP) else model
    criterion = criterion.module if isinstance(criterion, DDP) else criterion

    checkpoint = {
        "epoch": epoch,
        "best_score": best_score,
        "best_loss": best_loss,
        "model_state_dict": model.state_dict(),
        "criterion_state_dict": criterion.state_dict(),
        "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(),
        "scaler_state_dict": scaler.state_dict(),
    }

    torch.save(checkpoint, filepath)


def load_checkpoint(
        filepath,
        model,
        criterion,
        optimizer,
        scheduler,
        scaler,
        device,
):
    model = model.module if isinstance(model, DDP) else model
    criterion = criterion.module if isinstance(criterion, DDP) else criterion

    checkpoint = torch.load(
        filepath,
        map_location=device,
        weights_only=True,
    )

    model.load_state_dict(checkpoint["model_state_dict"])
    criterion.load_state_dict(checkpoint["criterion_state_dict"])
    optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
    scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
    scaler.load_state_dict(checkpoint["scaler_state_dict"])

    epoch = checkpoint["epoch"] + 1
    best_score = checkpoint["best_score"]
    best_loss = checkpoint["best_loss"]

    return epoch, best_score, best_loss

