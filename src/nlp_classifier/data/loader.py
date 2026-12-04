from .collator import TextClassificationCollator
from .dataset import TextClassificationDataset

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from transformers import AutoTokenizer

from pathlib import Path
import json


def _make_loader(dataset, collator, shuffle, config, sampler=None):
    num_workers = config.data.loader.num_workers

    return DataLoader(
        dataset=dataset,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        collate_fn=collator,
        batch_size=config.data.loader.batch_size,
        num_workers=num_workers,
        prefetch_factor=(
            config.data.loader.prefetch_factor
            if num_workers > 0 else None
        ),
        pin_memory=config.data.loader.pin_memory,
        persistent_workers=(
            config.data.loader.persistent_workers
            if num_workers > 0 else False
        ),
        drop_last=config.data.loader.drop_last,
    )

def _make_sampler(dataset, shuffle):
    if not dist.is_available() or not dist.is_initialized():
        return None

    return DistributedSampler(dataset, shuffle=shuffle)

def make_loader(train_df, val_df, config):
    labels = sorted(
        set(train_df["label"].dropna()) |
        set(val_df["label"].dropna())
    )
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(config.model.name, trust_remote_code=config.model.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = TextClassificationCollator(tokenizer=tokenizer)

    save_path = Path(f"{config.artifacts.directory}/results/{config.experiment.name}")
    save_path.mkdir(parents=True, exist_ok=True)
    save_path = save_path / "label2id.json"

    is_main_process = (
            not dist.is_available()
            or not dist.is_initialized()
            or dist.get_rank() == 0
    )

    if is_main_process:
        with open(save_path, "w") as f:
            json.dump(label2id, f, indent=4)

    train_dataset = TextClassificationDataset(
        df=train_df,
        tokenizer=tokenizer,
        label2id=label2id,
        max_length=config.data.preprocessing.max_length,
        mask_ratio=config.data.preprocessing.mask_ratio,
        task_instruction=config.model.instruction,
        is_training=True,
    )

    val_dataset = TextClassificationDataset(
        df=val_df,
        tokenizer=tokenizer,
        label2id=label2id,
        max_length=config.data.preprocessing.max_length,
        mask_ratio=config.data.preprocessing.mask_ratio,
        task_instruction=config.model.instruction,
        is_training=False,
    )

    train_sampler = _make_sampler(train_dataset, shuffle=True)
    val_sampler = _make_sampler(val_dataset, shuffle=False)

    train_loader = _make_loader(train_dataset, collator, shuffle=True, config=config, sampler=train_sampler)
    val_loader = _make_loader(val_dataset, collator, shuffle=False, config=config, sampler=val_sampler)

    return train_loader, val_loader, len(label2id)
