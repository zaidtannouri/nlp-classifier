from .collator import TextClassificationCollator
from .dataset import TextClassificationDataset

from torch.utils.data import DataLoader
from torch.utils.data.distributed import DistributedSampler
import torch.distributed as dist

from transformers import AutoTokenizer

from pathlib import Path
import json


def _make_loader(dataset, collator, shuffle, config, sampler=None):
    return DataLoader(
        dataset=dataset,
        sampler=sampler,
        shuffle=shuffle if sampler is None else False,
        collate_fn=collator,
        batch_size=config.dataloader.batch_size,
        num_workers=config.dataloader.num_workers,
        prefetch_factor=config.dataloader.prefetch_factor,
        pin_memory=config.dataloader.pin_memory,
        persistent_workers=config.dataloader.persistent_workers,
        drop_last=config.dataloader.drop_last,
    )

def _make_sampler(dataset, shuffle):
    if not dist.is_available() or not dist.is_initialized():
        return None

    return DistributedSampler(
        dataset,
        num_replicas=dist.get_world_size(),
        rank=dist.get_rank(),
        shuffle=shuffle,
    )

def make_loader(train_df, val_df, config):
    labels = sorted(
        set(train_df[config.data.columns.label].dropna()) |
        set(val_df[config.data.columns.label].dropna())
    )
    label2id = {label: i for i, label in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(config.model.name, trust_remote_code=config.model.trust_remote_code)
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    collator = TextClassificationCollator(tokenizer=tokenizer)

    save_path = Path(config.output.results.save_path)
    save_path.mkdir(parents=True, exist_ok=True)
    save_path = save_path / "label2id.json"


    with open(save_path, "w") as f:
        json.dump(label2id, f, indent=4)

    train_dataset = TextClassificationDataset(
        df=train_df,
        tokenizer=tokenizer,
        label2id=label2id,
        config=config,
        is_training=True,
    )

    val_dataset = TextClassificationDataset(
        df=val_df,
        tokenizer=tokenizer,
        label2id=label2id,
        config=config,
        is_training=False,
    )

    if config.distributed.strategy == "ddp":
        train_sampler = _make_sampler(train_dataset, shuffle=True)
        val_sampler = _make_sampler(val_dataset, shuffle=False)
    elif config.distributed.strategy == "none":
        train_sampler = None
        val_sampler = None
    else:
        raise ValueError("Unsupported distributed strategy: {}".format(config.distributed.strategy))

    train_loader = _make_loader(train_dataset, collator, shuffle=True, config=config, sampler=train_sampler)
    val_loader = _make_loader(val_dataset, collator, shuffle=False, config=config, sampler=val_sampler)

    return train_loader, val_loader, len(label2id)
