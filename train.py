import os
os.environ["TOKENIZERS_PARALLELISM"] = "false"

import argparse
from pathlib import Path
from time import perf_counter

from dotenv import load_dotenv

import torch
import torch.distributed as dist

from nlp_classifier.configs import load_config
from nlp_classifier.distributed import (
    initialize_distributed,
    cleanup_distributed,
    wrap_ddp,
)
from nlp_classifier.data import prepare_data
from nlp_classifier.models import TextClassifier, get_params
from nlp_classifier.losses import ArcFaceLoss
from nlp_classifier.optimizers import HybridOptimizer
from nlp_classifier.scheduler import build_scheduler, get_num_steps
from nlp_classifier.evaluation import build_classifier
from nlp_classifier.training import Trainer, set_seed


PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "default_config.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the NLP classifier"
    )

    parser.add_argument(
        "--default",
        type=Path,
        default=DEFAULT_CONFIG_FILE,
        help="Path to the default YAML configuration file",
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Path to an optional experiment YAML configuration file",
    )

    return parser.parse_args()


def is_main_process():
    return not dist.is_initialized() or dist.get_rank() == 0


def print_startup(config, context, train_loader, val_loader, num_classes):
    if not is_main_process():
        return

    world_size = dist.get_world_size() if dist.is_initialized() else 1
    backend = dist.get_backend() if dist.is_initialized() else "None"

    print("\n" + "=" * 56)
    print("             NLP CLASSIFIER TRAINING")
    print("=" * 56)

    print(f"Experiment     : {config.experiment.name}")
    print(f"Epochs         : {config.training.epochs}")

    print("-" * 56)

    print(f"Train samples  : {len(train_loader.dataset):,}")
    print(f"Validation     : {len(val_loader.dataset):,}")
    print(f"Classes        : {num_classes:,}")

    print("-" * 56)

    print(f"Distributed    : {'Enabled' if world_size > 1 else 'Disabled'}")
    print(f"World size     : {world_size}")
    print(f"Backend        : {backend}")
    print(f"Device         : {context.device}")

    if context.device.type == "cuda":
        print(f"GPU            : {torch.cuda.get_device_name(context.device)}")

    print("=" * 56 + "\n", flush=True)


def main():
    context = initialize_distributed()

    try:
        load_dotenv(PROJECT_ROOT / ".env")

        args = parse_args()

        config = load_config(
            default_path=args.default,
            experiment_path=args.experiment,
        )

        set_seed(config.experiment.seed)

        config.data.loader.pin_memory = (
            config.data.loader.pin_memory
            and context.device.type == "cuda"
        )

        train_loader, val_loader, num_classes = prepare_data(config)

        model = TextClassifier(config)

        criterion = ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=model.embedding_size,
            margin=config.objective.margin,
            scale=config.objective.scale,
            task_type=config.objective.task,
        )

        model.prepare()

        model = wrap_ddp(model, context)
        criterion = wrap_ddp(criterion, context)

        print_startup(
            config=config,
            context=context,
            train_loader=train_loader,
            val_loader=val_loader,
            num_classes=num_classes,
        )

        params = get_params(model, criterion)

        optimizer = HybridOptimizer(
            params,
            config,
        )

        training_steps, warmup_steps = get_num_steps(
            len(train_loader),
            config,
        )

        scheduler = build_scheduler(
            optimizer=optimizer,
            training_steps=training_steps,
            warmup_steps=warmup_steps,
            name=config.optimization.scheduler.name,
        )

        classifier = build_classifier(
            config.evaluation.classifier.name,
            config.evaluation.classifier.args,
        )

        trainer = Trainer(
            model=model,
            criterion=criterion,
            optimizer=optimizer,
            scheduler=scheduler,
            device=context.device,
            config=config,
            classifier=classifier,
        )

        start_time = perf_counter()

        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
        )

        elapsed = perf_counter() - start_time

        if is_main_process():
            print("\n" + "=" * 56)
            print("TRAINING COMPLETED")
            print(f"Total time: {elapsed / 60:.2f} minutes")
            print("=" * 56, flush=True)

    finally:
        cleanup_distributed(context)


if __name__ == "__main__":
    main()