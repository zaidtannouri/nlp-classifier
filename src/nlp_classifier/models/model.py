import torch
from torch import nn
from peft import LoraConfig, get_peft_model, TaskType
from transformers import AutoModel


class TextClassifier(nn.Module):
    def __init__(self, config):
        super().__init__()

        self.config = config

        self.model = self._build_model()

        object.__setattr__(self, "_compiled_model", None)

    def _build_model(self):
        model = AutoModel.from_pretrained(
            self.config.model.name,
            trust_remote_code=self.config.model.trust_remote_code,
            attn_implementation=self.config.precision.attention_implementation)

        model.config.use_cache = False

        if hasattr(model.config, "text_config"):
            model.config.text_config.use_cache = False

        if self.config.precision.gradient_checkpointing:
            model.activation_checkpointing_enable()
            model.enable_input_require_grads()

        if self.config.model.lora.enabled:
            model = get_peft_model(model, self._build_lora_config())
        return model

    def _build_lora_config(self):
        return LoraConfig(
            r=self.config.model.lora.rank,
            lora_alpha=self.config.model.lora.alpha,
            lora_dropout=self.config.model.lora.dropout,
            target_modules=self.config.model.lora.target_modules,
            task_type=TaskType.FEATURE_EXTRACTION
        )

    def prepare(self):
        self.to(dtype=getattr(torch, self.config.precision.base_model_dtype))
        if self.config.precision.compile.enabled:
            object.__setattr__(
                self,
                "_compiled_model",
                torch.compile(
                    self.model,
                    backend=self.config.precision.compile.backend,
                    mode=self.config.precision.compile.mode,
                )
            )

    def forward(self, **inputs):
        if self._compiled_model is not None and self.config.precision.compile.enabled:
            return self._pooling(self._compiled_model(**inputs))
        return self._pooling(self.model(**inputs))


    def _pooling(self, outputs):
        pooling_positions = {
            "last_token": -1,
            "before_last_token": -2,
        }

        pooling_position = pooling_positions.get(
            self.config.model.pooling_position
        )

        if pooling_position is None:
            raise ValueError(
                f"Unknown pooling position: {self.config.model.pooling_position}"
            )

        return outputs.last_hidden_state[:, pooling_position, :]

    @property
    def embedding_size(self):
        config = self.model.config
        text_config = getattr(config, "text_config", config)

        return text_config.hidden_size


