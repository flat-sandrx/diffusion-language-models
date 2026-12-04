"""Generic training loop for autoregressive and diffusion language models."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable, Mapping
from contextlib import nullcontext
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import torch
from torch.optim.lr_scheduler import LRScheduler
from torch.utils.data import DataLoader
from tqdm import tqdm
from transformers import PreTrainedTokenizerBase


def to_device(batch: Mapping[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    if not isinstance(batch, Mapping) or not all(
        isinstance(k, str) and torch.is_tensor(v) for k, v in batch.items()
    ):
        raise TypeError("batch must be Mapping[str, torch.Tensor]")
    return {key: value.to(device) for key, value in batch.items()}


def _batch_token_count(batch: Mapping[str, torch.Tensor]) -> int:
    """Count non-pad tokens in a batch (via attention_mask when present)."""
    if "attention_mask" in batch:
        return int(batch["attention_mask"].sum().item())
    return int(batch["input_ids"].numel())


@dataclass
class PadCollate:
    """DataLoader collate_fn that pads input_ids via tokenizer.pad.

    A top-level callable, not a closure: Python 3.14 starts DataLoader workers
    with the ``forkserver`` method, which pickles every worker argument.
    """

    tokenizer: PreTrainedTokenizerBase
    pad_to_multiple_of: int | None = None
    max_length: int | None = None

    def __call__(self, batch: list[Mapping[str, Any]]) -> dict[str, torch.Tensor]:
        kwargs: dict[str, Any] = {
            "return_tensors": "pt",
            "pad_to_multiple_of": self.pad_to_multiple_of,
        }
        if self.max_length is not None:
            kwargs["padding"] = "max_length"
            kwargs["max_length"] = self.max_length
        return self.tokenizer.pad(
            {"input_ids": [example["input_ids"] for example in batch]},
            **kwargs,
        )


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
        logging.info("saved checkpoint\t%s", self.path)


class Trainer:
    """
    Shared trainer for autoregressive and diffusion LMs.

    Models own the objective (compute_loss) and perplexity
    (perplexity_from_loss).
    """

    def __init__(
        self,
        optimizer: torch.optim.Optimizer,
        scheduler: LRScheduler | None,
        device: torch.device,
        max_grad_norm: float | None = None,
        autocast_dtype: torch.dtype | None = None,
        patience: int | None = 5,
        min_delta: float = 1e-3,
    ):
        """
        :param optimizer: optimizer used for parameter updates
        :param scheduler: optional LR scheduler stepped once per batch
        :param device: device used for training and validation
        :param max_grad_norm: if set, clip the gradient norm to this value before each step
        :param autocast_dtype: if set, run the forward under autocast in this dtype
            (weights stay fp32). Use torch.bfloat16 for bf16 mixed precision.
        :param patience: stop after this many epochs without a val-loss improvement;
            ``None`` disables early stopping
        :param min_delta: minimum decrease in val loss to count as an improvement
        """
        if patience is not None and patience < 1:
            raise ValueError(f"patience must be >= 1 or None, got {patience}")
        if min_delta < 0:
            raise ValueError(f"min_delta must be >= 0, got {min_delta}")
        self.optimizer = optimizer
        self.scheduler = scheduler
        self.device = device
        self.max_grad_norm = max_grad_norm
        self.autocast_dtype = autocast_dtype
        self.patience = patience
        self.min_delta = min_delta
        self.epoch = 0
        self.best_val_loss = float("inf")
        self.history: list[dict[str, float | int]] = []

    def _autocast(self):
        if self.autocast_dtype is None:
            return nullcontext()
        return torch.autocast(device_type=self.device.type, dtype=self.autocast_dtype)

    def __call__(
        self,
        model: torch.nn.Module,
        train_data: DataLoader,
        val_data: DataLoader,
        epochs: int,
        model_save: Callable[[torch.nn.Module], None] | None = None,
        metrics_path: str | Path | None = None,
        **model_kwargs: Any,
    ) -> float:
        """
        Train model and validate after each epoch.

        :param model: AR or diffusion model (must compute its own loss)
        :param train_data: training dataloader
        :param val_data: validation dataloader
        :param epochs: number of epochs
        :param model_save: called when validation loss improves
        :param metrics_path: if set, rewrite epoch metrics JSON after each epoch
        :param model_kwargs: forwarded to model.compute_loss / model forward
        :return: best validation loss
        """
        self.best_val_loss = float("inf")
        self.history = []
        epochs_without_improvement = 0
        num_params = sum(p.numel() for p in model.parameters())
        cum_train_tokens = 0
        cum_train_flops = 0
        cum_time_sec = 0.0
        on_cuda = self.device.type == "cuda" and torch.cuda.is_available()

        model.to(self.device)
        for epoch in range(epochs):
            self.epoch = epoch + 1
            if on_cuda:
                torch.cuda.reset_peak_memory_stats(self.device)
            t0 = time.perf_counter()
            train_loss, train_tokens = self.train_epoch(
                model, train_data, model_kwargs
            )
            val_loss = self.validate(model, val_data, model_kwargs)
            epoch_time_sec = time.perf_counter() - t0

            # 6ND: Chinchilla fwd+bwd proxy (not cycle-accurate for dual-stream BD).
            train_flops = 6 * num_params * train_tokens
            tokens_per_sec = (
                train_tokens / epoch_time_sec if epoch_time_sec > 0 else 0.0
            )
            cum_train_tokens += train_tokens
            cum_train_flops += train_flops
            cum_time_sec += epoch_time_sec
            peak_mem_bytes = (
                torch.cuda.max_memory_allocated(self.device) if on_cuda else None
            )

            if val_loss < self.best_val_loss - self.min_delta:
                self.best_val_loss = val_loss
                epochs_without_improvement = 0
                if model_save is not None:
                    model_save(model)
            else:
                epochs_without_improvement += 1

            train_ppl = model.perplexity_from_loss(train_loss)
            val_ppl = model.perplexity_from_loss(val_loss)
            entry: dict[str, float | int] = {
                "epoch": self.epoch,
                "train_loss": train_loss,
                "train_perplexity": train_ppl,
                "val_loss": val_loss,
                "val_perplexity": val_ppl,
                "epoch_time_sec": epoch_time_sec,
                "num_params": num_params,
                "train_tokens": train_tokens,
                "train_flops": train_flops,
                "tokens_per_sec": tokens_per_sec,
                "cum_train_tokens": cum_train_tokens,
                "cum_train_flops": cum_train_flops,
                "cum_time_sec": cum_time_sec,
            }
            if peak_mem_bytes is not None:
                entry["peak_mem_bytes"] = peak_mem_bytes
            self.history.append(entry)
            if metrics_path is not None:
                path = Path(metrics_path)
                path.parent.mkdir(parents=True, exist_ok=True)
                path.write_text(json.dumps(self.history, indent=2))

            logging.info("epoch\t%s", self.epoch)
            logging.info("\ttrain loss\t%s", train_loss)
            logging.info("\ttrain perplexity\t%s", train_ppl)
            logging.info("\tval loss\t%s", val_loss)
            logging.info("\tval perplexity\t%s", val_ppl)
            logging.info("\tepoch time (s)\t%s", epoch_time_sec)
            logging.info("\tnum params\t%s", num_params)
            logging.info("\ttrain tokens\t%s", train_tokens)
            logging.info("\ttrain flops (6ND)\t%s", train_flops)
            logging.info("\ttokens/sec\t%s", tokens_per_sec)
            logging.info("\tcum train tokens\t%s", cum_train_tokens)
            logging.info("\tcum train flops\t%s", cum_train_flops)
            logging.info("\tcum time (s)\t%s", cum_time_sec)
            if peak_mem_bytes is not None:
                logging.info("\tpeak mem (bytes)\t%s", peak_mem_bytes)

            if (
                self.patience is not None
                and epochs_without_improvement >= self.patience
            ):
                logging.info(
                    "early stopping after epoch %s (no val improvement for %s epochs)",
                    self.epoch,
                    self.patience,
                )
                break

        return self.best_val_loss

    def compute_loss(
        self,
        model: torch.nn.Module,
        batch: Mapping[str, torch.Tensor],
        model_kwargs: dict[str, Any] | None = None,
    ) -> torch.Tensor:
        """Move batch to device and delegate the training objective to the model."""
        batch = to_device(batch, self.device)
        with self._autocast():
            return model.compute_loss(batch, model_kwargs or {})

    def train_epoch(
        self,
        model: torch.nn.Module,
        data: DataLoader,
        model_kwargs: dict[str, Any] | None = None,
    ) -> tuple[float, int]:
        """Run a single training epoch; return (mean batch loss, non-pad token count)."""
        model.train()
        model_kwargs = model_kwargs or {}
        total_loss = torch.zeros((), device=self.device)
        n_batches = 0
        train_tokens = 0

        for batch in (p_bar := tqdm(data, f"Train epoch {self.epoch} | last loss NaN")):
            train_tokens += _batch_token_count(batch)
            self.optimizer.zero_grad(set_to_none=True)

            loss = self.compute_loss(model, batch, model_kwargs)
            loss.backward()
            if self.max_grad_norm is not None:
                torch.nn.utils.clip_grad_norm_(model.parameters(), self.max_grad_norm)
            self.optimizer.step()
            if self.scheduler is not None:
                self.scheduler.step()

            total_loss += loss.detach()
            n_batches += 1
            if n_batches % 20 == 0:
                p_bar.set_description(
                    f"Train epoch {self.epoch} | last loss {loss.item():.4f}"
                )

        return (total_loss / max(n_batches, 1)).item(), train_tokens

    @torch.no_grad()
    def validate(
        self,
        model: torch.nn.Module,
        data: DataLoader,
        model_kwargs: dict[str, Any] | None = None,
    ) -> float:
        """Validate on data; return mean loss."""
        model.eval()
        model_kwargs = model_kwargs or {}
        total_loss = torch.zeros((), device=self.device)
        n_batches = 0

        for batch in (p_bar := tqdm(data, "Validation | last loss NaN")):
            loss = self.compute_loss(model, batch, model_kwargs)
            total_loss += loss.detach()
            n_batches += 1
            if n_batches % 20 == 0:
                p_bar.set_description(f"Validation | last loss {loss.item():.4f}")

        return (total_loss / max(n_batches, 1)).item()
