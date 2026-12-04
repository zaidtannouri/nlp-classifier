import re
from pathlib import Path

from omegaconf import OmegaConf, DictConfig


def load_yaml(path: str | Path) -> DictConfig:
    return OmegaConf.load(Path(path))


def sanitize_name(name: str) -> str:
    name = re.sub(r"[\\/]+", "--", str(name).strip())
    name = re.sub(r'[<>:"|?*\s]+', "_", name)

    return name


def set_experiment_name(config: DictConfig) -> DictConfig:
    name = OmegaConf.select(config, "experiment.name")

    if not name:
        name = OmegaConf.select(config, "model.name")

    if not name:
        raise ValueError(
            "Set experiment.name or model.name in the configuration."
        )

    OmegaConf.update(
        config,
        "experiment.name",
        sanitize_name(name),
        merge=True,
    )

    return config


def resolve_config(
    default: DictConfig,
    experiment: DictConfig
) -> DictConfig:
    config = OmegaConf.merge(default, experiment)
    OmegaConf.resolve(config)
    return set_experiment_name(config)


def load_config(
    default_path: str | Path,
    experiment_path: str | Path | None = None,
) -> DictConfig:

    default = load_yaml(default_path)

    if experiment_path is not None:
        experiment = load_yaml(experiment_path)
        return resolve_config(default, experiment)

    OmegaConf.resolve(default)
    return set_experiment_name(default)


def save_config(config: DictConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path)