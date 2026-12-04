
from pathlib import Path

import torch

from nlp_classifier.configs import load_config
from nlp_classifier.models import TextClassifier


def test_text_classifier():
    config_path = Path(__file__).parents[1] / "configs" / "updated_config.yaml"
    config = load_config(config_path)

    model = TextClassifier(config)
    model.prepare()
    model.eval()

    batch_size = 2
    sequence_length = 32

    input_ids = torch.randint(
        low=0,
        high=model.model.config.vocab_size,
        size=(batch_size, sequence_length),
    )

    attention_mask = torch.ones_like(input_ids)

    with torch.inference_mode():
        embeddings = model(
            input_ids=input_ids,
            attention_mask=attention_mask,
        )

    assert embeddings.shape == (batch_size, model.embedding_size)
    assert torch.isfinite(embeddings).all()
