import math

from transformers import get_scheduler

from .scheduler import SchedulerGroup


SCHEDULERS = {
    "linear": "linear",
    "cosine": "cosine",
    "cosine_restarts": "cosine_with_restarts",
    "polynomial": "polynomial",
    "constant": "constant_with_warmup",
    "inverse_sqrt": "inverse_sqrt",
    "cosine_min_lr": "cosine_with_min_lr",
    "warmup_stable_decay": "warmup_stable_decay",
}


def build_scheduler(
    optimizer,
    training_steps,
    warmup_steps,
    name="linear",
):
    if name not in SCHEDULERS:
        raise ValueError(
            f"Unknown scheduler: {name}. "
            f"Available schedulers: {list(SCHEDULERS)}"
        )

    schedulers = [
        get_scheduler(
            name=SCHEDULERS[name],
            optimizer=opt,
            num_warmup_steps=warmup_steps,
            num_training_steps=training_steps,
        )
        for opt in (optimizer.muon, optimizer.adamw)
        if opt is not None
    ]

    if not schedulers:
        raise ValueError("No optimizer available for scheduler creation.")

    return SchedulerGroup(schedulers)


def get_num_steps(len_loader, config):
    accumulation_steps = config.optimization.gradient_accumulation_steps

    num_training_steps = (
        math.ceil(len_loader / accumulation_steps)
        * config.training.epochs
    )

    num_warmup_steps = int(
        config.optimization.scheduler.warmup_ratio * num_training_steps
    )

    return num_training_steps, num_warmup_steps
