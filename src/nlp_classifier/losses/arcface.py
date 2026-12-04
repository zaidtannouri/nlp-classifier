import math
import torch
import torch.nn as nn
import torch.nn.functional as F


class ArcFaceLoss(nn.Module):
    def __init__(
        self,
        embedding_size,
        num_classes,
        margin=0.5,
        scale=64,
        task_type="single_label",
        weight_dtype="float32",
    ):
        super().__init__()

        self.weight = nn.Parameter(
            torch.empty(num_classes, embedding_size)
        )

        nn.init.normal_(self.weight)

        self.margin = margin
        self.scale = scale

        self.cos_m = math.cos(margin)
        self.sin_m = math.sin(margin)

        self.threshold = math.cos(math.pi - margin)
        self.mm = math.sin(math.pi - margin) * margin

        losses = {
            "single_label": nn.CrossEntropyLoss(),
            "multi_label": nn.BCEWithLogitsLoss(),
        }

        self.loss_fn = losses.get(task_type)

        if self.loss_fn is None:
            raise ValueError(f"Unsupported task type: {task_type}")

        self.to(dtype=getattr(torch, weight_dtype))



    def forward(self, embeddings, labels):

        # ArcFace classification
        x = F.normalize(embeddings.float(), p=2, dim=1)
        W = F.normalize(self.weight.float(), p=2, dim=1)

        cosine = F.linear(x, W)
        cosine = cosine.clamp(-1.0 + 1e-7, 1.0 - 1e-7)

        sine = torch.sqrt(1.0 - cosine.pow(2))

        phi = cosine * self.cos_m - sine * self.sin_m

        phi = torch.where(
            cosine > self.threshold,
            phi,
            cosine - self.mm
        )

        one_hot = F.one_hot(
            labels,
            num_classes=cosine.size(1)
        ).to(dtype=cosine.dtype)

        logits = one_hot * phi + (1.0 - one_hot) * cosine

        logits = logits * self.scale

        arcface_loss = self.loss_fn(logits, labels)

        return arcface_loss
