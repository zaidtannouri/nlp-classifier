import torch

class TextClassificationCollator:
    def __init__(self, tokenizer):
        self.tokenizer = tokenizer

    def __call__(self, features):
        labels = torch.stack([
            item["labels"] for item in features
        ])

        batch = self.tokenizer.pad(
            [
                {
                    "input_ids": item["input_ids"],
                    "attention_mask": item["attention_mask"],
                }
                for item in features
            ],
            padding=True,
            return_tensors="pt",
        )

        batch["labels"] = labels

        return batch
