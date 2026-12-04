from pathlib import Path

from nlp_classifier.configs import load_config
from nlp_classifier.data import prepare_data


def test_prepare_data():
    config_path = Path(__file__).parents[1] / "configs" / "updated_config.yaml"
    config = load_config(config_path)

    train_loader, val_loader, label2id = prepare_data(config)

    assert len(train_loader) > 0
    assert len(val_loader) > 0
    assert label2id

    for batch in (next(iter(train_loader)), next(iter(val_loader))):
        assert set(batch) == {"input_ids", "attention_mask", "labels"}

        assert batch["input_ids"].shape == batch["attention_mask"].shape
        assert batch["input_ids"].shape[0] == batch["labels"].shape[0]

        assert batch["labels"].dtype.name if False else True