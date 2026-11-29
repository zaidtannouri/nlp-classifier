import argparse
from pathlib import Path
from dotenv import load_dotenv

from nlp_classifier.configs import load_config
from nlp_classifier.distributed import initialize_distributed, cleanup_distributed, wrap_ddp
from nlp_classifier.data import prepare_data
from nlp_classifier.models import TextClassifier, get_params
from nlp_classifier.losses import ArcFaceLoss
from nlp_classifier.optimizers import HybridOptimizer
from nlp_classifier.scheduler import build_scheduler, get_num_steps
from nlp_classifier.evaluation import build_classifier
from nlp_classifier.training import Trainer, set_seed



PROJECT_ROOT = Path(__file__).resolve().parent
DEFAULT_CONFIG_FILE = PROJECT_ROOT / "configs" / "default.yaml"


def parse_args():
    parser = argparse.ArgumentParser(
        description="Train the NLP classifier"
    )

    parser.add_argument(
        "--default",
        type=Path,
        default=DEFAULT_CONFIG_FILE,
        help="Path to the default YAML configuration file"
    )

    parser.add_argument(
        "--experiment",
        type=Path,
        default=None,
        help="Path to an optional experiment YAML configuration file"
    )

    return parser.parse_args()


def main():
    context = initialize_distributed()

    try:
        load_dotenv(PROJECT_ROOT / ".env")

        args = parse_args()

        config = load_config(
            default_path=args.default,
            experiment_path=args.experiment
        )

        set_seed(config.run.seed)

        config.dataloader.pin_memory &= context.device.type == "cuda"
        train_loader, val_loader, num_classes = prepare_data(config)

        print(f"Train samples: {len(train_loader.dataset):,}")
        print(f"Validation samples: {len(val_loader.dataset):,}")

        print("DEVICE:", context.device)

        model = TextClassifier(config)
        criterion = ArcFaceLoss(
            num_classes=num_classes,
            embedding_size=model.embedding_size,
            margin=config.loss.margin,
            scale=config.loss.scale,
        )

        model.prepare()

        model = wrap_ddp(model, context)
        criterion = wrap_ddp(criterion, context)

        params = get_params(model, criterion)

        optimizer = HybridOptimizer(params, config)

        training_steps, warmup_steps = get_num_steps(len(train_loader), config)
        scheduler = build_scheduler(
            optimizer,
            training_steps,
            warmup_steps,
            config.scheduler.name
        )

        classifier = build_classifier(
            config.evaluation.classifier.name,
            config.evaluation.classifier.args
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

        trainer.train(
            train_loader=train_loader,
            val_loader=val_loader,
        )

        pass

    finally:
        cleanup_distributed(context)




if __name__ == "__main__":
    main()



