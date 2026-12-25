"""PyTorch models. Imported only when a PyTorch recipe is used."""

from __future__ import annotations

from typing import Any

import numpy as np
import torch
from torch import nn

from empirica.types import FloatArray, IntArray


class TabularMLP:
    """Binary classifier with an sklearn-style interface. CPU only and deterministic."""

    def __init__(self, hidden: int, layers: int, epochs: int, learning_rate: float,
                 weight_decay: float, batch_size: int) -> None:
        self.hidden, self.layers, self.epochs = hidden, layers, epochs
        self.learning_rate, self.weight_decay = learning_rate, weight_decay
        self.batch_size = batch_size

    def fit(self, x: FloatArray, y: IntArray) -> TabularMLP:
        self._mean, self._scale = x.mean(axis=0), x.std(axis=0) + 1e-9
        generator = torch.Generator().manual_seed(0)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(0)
            stack: list[nn.Module] = []
            width = x.shape[1]
            for _ in range(self.layers):
                stack += [nn.Linear(width, self.hidden), nn.ReLU()]
                width = self.hidden
            self._net = nn.Sequential(*stack, nn.Linear(width, 1))
        inputs, target = self._tensor(x), torch.tensor(y, dtype=torch.float32)
        optimiser = torch.optim.AdamW(self._net.parameters(), lr=self.learning_rate,
                                      weight_decay=self.weight_decay)
        loss = nn.BCEWithLogitsLoss()
        self._net.train()
        for _ in range(self.epochs):
            for rows in torch.randperm(len(x), generator=generator).split(self.batch_size):
                optimiser.zero_grad(set_to_none=True)
                loss(self._net(inputs[rows]).squeeze(1), target[rows]).backward()
                optimiser.step()
        self._net.eval()
        return self

    def _tensor(self, x: FloatArray) -> Any:
        return torch.tensor((x - self._mean) / self._scale, dtype=torch.float32)

    def predict_proba(self, x: FloatArray) -> FloatArray:
        with torch.no_grad():
            p = torch.sigmoid(self._net(self._tensor(x)).squeeze(1)).numpy().astype(np.float64)
        return np.column_stack([1 - p, p])
