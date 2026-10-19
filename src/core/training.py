"""Generic training loop for autoregressive and diffusion language models."""

from __future__ import annotations

import logging
import math
from collections.abc import Mapping
from typing import Callable

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    if not isinstance(batch, Mapping) or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in batch.items()
    ):
        raise TypeError("batch must be Mapping[str, torch.Tensor]")
    return {key: value.to(device) for key, value in batch.items()}


def _extract_loss(outputs: torch.Tensor | tuple) -> torch.Tensor:
    """Return a scalar loss from ``loss`` or ``(..., loss)``."""
    loss = outputs[-1] if isinstance(outputs, tuple) else outputs
    if not torch.is_tensor(loss) or loss.ndim != 0:
        raise TypeError("model must return a scalar loss or (..., loss)")
    return loss

class ModelSaver:
    """
    Callable for saving model during training.
    """
    def __init__(self, p: str):
        """
        Initialization of saver with target path.

        :param p: path to directory where the model will be saved
        """
        self.path = p

    def __call__(self, model: torch.nn.Module):
        torch.save(model.state_dict(), self.path)


class Trainer:
    """
    Shared trainer for autoregressive and diffusion LMs.

    Models own the training objective: ``forward`` (with labels) must return a
    scalar loss or ``(..., loss)``.
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: LRScheduler | None,
        device: torch.device,
    ):
        """
        :param optimizer: optimizer used for parameter updates
        :param scheduler: optional LR scheduler stepped once per batch
        :param device: device used for training and validation
        """
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.epoch = 0
        self.best_val_loss = float("inf")

    def __call__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        val_data: DataLoader,
        epochs: int,
        model_save: Callable[[torch.nn.Module], None] | None = None,
    ) -> float:
        """
        Train ``model`` and validate after each epoch.

        :param model: AR or diffusion model (must compute its own loss)
        :param train_data: training dataloader
        :param val_data: validation dataloader
        :param epochs: number of epochs
        :param model_save: called when validation loss improves
        :return: best validation loss
        """
        self.best_val_loss = float("inf")

        model.to(self.device)
        for epoch in range(epochs):
            self.epoch = epoch + 1
            train_loss = self.train_epoch(model, train_data)
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
            val_loss = self.validate(model, val_data)

            if val_loss < self.best_val_loss:
                self.best_val_loss = val_loss
                if model_save is not None:
                    model_save(model)

            logging.info("epoch\t%s", self.epoch)
            logging.info("\ttrain loss\t%s", train_loss)
            logging.info("\ttrain perplexity\t%s", math.exp(train_loss))
            logging.info("\tval loss\t%s", val_loss)
            logging.info("\tval perplexity\t%s", math.exp(val_loss))

        return self.best_val_loss

    def prepare_batch(self, batch: dict[str, torch.Tensor]) -> dict[str, torch.Tensor]:
        """Move a batch to device and default ``labels`` to ``input_ids`` when missing."""
        batch = to_device(batch, self.device)
        if "labels" not in batch and "input_ids" in batch:
            batch = {**batch, "labels": batch["input_ids"]}
        return batch

    def compute_loss(self, model: torch.nn.Module, batch: dict[str, torch.Tensor]) -> torch.Tensor:
        """Run the model and extract its training loss."""
        outputs = model(**batch)
        return _extract_loss(outputs)

    def train_epoch(self, model: torch.nn.Module, data: DataLoader) -> float:
        """Run a single training epoch; return mean batch loss."""
        model.train()
        epoch_loss = 0.0

        for batch in (p_bar := tqdm(data, f"Train epoch {self.epoch} | last loss NaN")):
            batch = self.prepare_batch(batch)
            self.optimizer.zero_grad(set_to_none=True)

            loss = self.compute_loss(model, batch)
            loss.backward()
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            epoch_loss += loss.item()
            p_bar.set_description(f"Train epoch {self.epoch} | last loss {loss.item():.4f}")

        return epoch_loss / max(len(data), 1)

    @torch.no_grad()
    def validate(self, model: torch.nn.Module, data: DataLoader) -> float:
        """Validate on ``data``; return mean loss."""
        model.eval()
        total_loss = 0.0

        for batch in (p_bar := tqdm(data, "Validation | last loss NaN")):
            batch = self.prepare_batch(batch)
            loss = self.compute_loss(model, batch)
            total_loss += loss.item()
            p_bar.set_description(f"Validation | last loss {loss.item():.4f}")

        return total_loss / max(len(data), 1)
