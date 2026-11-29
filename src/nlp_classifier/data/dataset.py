import torch
from torch.utils.data import Dataset

import random as rd


class TextClassificationDataset(Dataset):
    def __init__(self, df, tokenizer, label2id, config, is_training=False):
        super().__init__()

        self.df = df.reset_index(drop=True)
        self.tokenizer = tokenizer
        self.label2id = label2id
        self.config = config
        self.is_training = is_training

        self.end_token_id = tokenizer.eos_token_id if tokenizer.eos_token_id is not None else tokenizer.cls_token_id

        if self.end_token_id is None:
            raise ValueError("Tokenizer needs an appropriate ending token.")

    def __len__(self):
        return len(self.df)


    def __getitem__(self, index):
        sample = self.df.iloc[index]
        text = str(sample[self.config.data.columns.text])

        text = self._mask_words(text) + "\n"

        instruction = ""

        if self.config.model.task_instruction:
            instruction = (
                f"Instruct: {self.config.model.task_instruction}\n"
                f"Query: "
            )

        response = "Response: "

        instruction_ids = self.tokenizer(instruction, add_special_tokens=False)["input_ids"]
        response_ids = self.tokenizer(response, add_special_tokens=False)["input_ids"]
        text_ids = self.tokenizer(text, add_special_tokens=False)["input_ids"]

        max_content_length = (
            self.config.data.preprocessing.max_length
            - len(instruction_ids)
            - len(response_ids)
            - 1
        )

        if max_content_length < 0:
            raise ValueError("Prompt template exceeds maximum sequence length.")

        if len(text_ids) > max_content_length:
            if self.is_training:
                start = rd.randint(0, len(text_ids) - max_content_length)
            else:
                start = 0

            text_ids = text_ids[start : start + max_content_length]

        input_ids = (
            instruction_ids
            + text_ids
            + response_ids
            + [self.end_token_id]
        )

        input_ids = torch.tensor(input_ids, dtype=torch.long)
        attention_mask = torch.ones_like(input_ids)

        return {
            "input_ids": input_ids,
            "attention_mask": attention_mask,
            "labels": torch.tensor(
                self.label2id[sample[self.config.data.columns.label]],
                dtype=torch.long,
            ),
        }


    def _mask_words(self, text):
        if not self.is_training:
            return text

        words = text.split()
        for i in range(len(words)):
            if rd.random() < self.config.data.preprocessing.mask_ratio:
                words[i] = "[MASK]"

        return " ".join(words)
