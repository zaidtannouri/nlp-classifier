from pathlib import Path
from omegaconf import OmegaConf, DictConfig


def load_yaml(path: str | Path) -> DictConfig:
    return OmegaConf.load(Path(path))


def resolve_config(
    default: DictConfig,
    experiment: DictConfig
) -> DictConfig:
    config = OmegaConf.merge(default, experiment)
    OmegaConf.resolve(config)
    return config


def load_config(
    default_path: str | Path,
    experiment_path: str | Path | None = None,
) -> DictConfig:

    default = load_yaml(default_path)

    if experiment_path is not None:
        experiment = load_yaml(experiment_path)
        return resolve_config(default, experiment)

    OmegaConf.resolve(default)
    return default

def save_config(config: DictConfig, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    OmegaConf.save(config, path)
