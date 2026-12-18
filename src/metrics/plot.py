"""Plot epoch metrics written by ``train.trainer.Trainer``.

Each metrics file is a JSON list of per-epoch records: loss, perplexity,
token and FLOP counts, throughput, and optional peak memory. ``plot_metrics``
draws loss, perplexity, validation loss against cumulative tokens, and throughput.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.figure import Figure
from matplotlib.ticker import FuncFormatter, MaxNLocator

History = list[dict[str, float | int]]

_REQUIRED = (
    "epoch",
    "train_loss",
    "train_perplexity",
    "val_loss",
    "val_perplexity",
    "tokens_per_sec",
    "cum_train_tokens",
    "cum_train_flops",
    "cum_time_sec",
    "num_params",
)

_COLORS = ("#0072B2", "#D55E00", "#009E73", "#CC79A7", "#E69F00", "#56B4E9")

_STYLE = {
    "axes.axisbelow": True,
    "axes.grid": True,
    "axes.labelsize": 10,
    "axes.spines.right": False,
    "axes.spines.top": False,
    "axes.titlesize": 11,
    "figure.dpi": 120,
    "figure.facecolor": "white",
    "font.size": 10,
    "grid.alpha": 0.28,
    "legend.fontsize": 8,
    "savefig.facecolor": "white",
}


@dataclass(frozen=True, slots=True)
class RunSummary:
    """Aggregate numbers for one training history."""

    name: str
    epochs: int
    num_params: int
    best_epoch: int
    best_val_loss: float
    best_val_perplexity: float
    final_train_loss: float
    final_val_loss: float
    final_train_perplexity: float
    final_val_perplexity: float
    cum_train_tokens: int
    cum_train_flops: int
    cum_time_sec: float
    overall_tokens_per_sec: float
    peak_mem_bytes: int | None


def load_history(path: str | Path) -> History:
    """Load a Trainer metrics JSON file.

    A directory is read as ``<directory>/metrics.json``.
    """
    path = Path(path)
    if path.is_dir():
        path = path / "metrics.json"
    if not path.is_file():
        raise FileNotFoundError(path)
    try:
        data = json.loads(path.read_text())
    except json.JSONDecodeError as exc:
        raise ValueError(f"{path} is not valid JSON") from exc
    if not isinstance(data, list) or len(data) == 0:
        raise ValueError(f"{path} must contain a non-empty JSON list of epoch records")

    history: History = []
    for index, row in enumerate(data, start=1):
        if not isinstance(row, dict):
            raise ValueError(f"{path}: record {index} is not an object")
        parsed: dict[str, float | int] = {}
        for key, value in row.items():
            if isinstance(value, bool) or not isinstance(value, (int, float)):
                raise ValueError(f"{path}: record {index} field {key!r} is not a number")
            parsed[str(key)] = value
        missing = [key for key in _REQUIRED if key not in parsed]
        if missing:
            raise ValueError(f"{path}: record {index} is missing {', '.join(missing)}")
        history.append(parsed)
    return history


def summarize(history: History, name: str = "") -> RunSummary:
    """Reduce one history to best-epoch quality and total training cost."""
    if not history:
        raise ValueError("history is empty")
    best = min(history, key=lambda row: (float(row["val_loss"]), int(row["epoch"])))
    last = history[-1]
    tokens = int(last["cum_train_tokens"])
    elapsed = float(last["cum_time_sec"])
    peaks = [int(row["peak_mem_bytes"]) for row in history if "peak_mem_bytes" in row]
    return RunSummary(
        name=name,
        epochs=len(history),
        num_params=int(last["num_params"]),
        best_epoch=int(best["epoch"]),
        best_val_loss=float(best["val_loss"]),
        best_val_perplexity=float(best["val_perplexity"]),
        final_train_loss=float(last["train_loss"]),
        final_val_loss=float(last["val_loss"]),
        final_train_perplexity=float(last["train_perplexity"]),
        final_val_perplexity=float(last["val_perplexity"]),
        cum_train_tokens=tokens,
        cum_train_flops=int(last["cum_train_flops"]),
        cum_time_sec=elapsed,
        overall_tokens_per_sec=tokens / elapsed if elapsed > 0 else 0.0,
        peak_mem_bytes=max(peaks) if peaks else None,
    )


def format_summary(summary: RunSummary) -> str:
    """Format :class:`RunSummary` as a short multiline report."""
    counts = []
    for n in (summary.num_params, summary.cum_train_tokens, summary.cum_train_flops):
        text = f"{n:.0f}"
        for scale, suffix in ((1e15, "P"), (1e12, "T"), (1e9, "B"), (1e6, "M"), (1e3, "k")):
            if abs(n) >= scale:
                text = f"{n / scale:.2f}{suffix}"
                break
        counts.append(text)
    params, tokens, flops = counts

    whole = int(round(summary.cum_time_sec))
    hours, remainder = divmod(whole, 3600)
    minutes, secs = divmod(remainder, 60)
    if hours:
        elapsed = f"{hours}h {minutes}m"
    elif minutes:
        elapsed = f"{minutes}m {secs}s"
    else:
        elapsed = f"{secs}s"

    if summary.peak_mem_bytes is None:
        mem = "n/a"
    elif summary.peak_mem_bytes >= 1024**3:
        mem = f"{summary.peak_mem_bytes / 1024**3:.2f} GiB"
    else:
        mem = f"{summary.peak_mem_bytes / 1024**2:.1f} MiB"

    title = summary.name or "run"
    return "\n".join(
        (
            f"{title}: {summary.epochs} epochs, {params} params",
            (
                f"  best val loss {summary.best_val_loss:.4f} "
                f"(ppl {summary.best_val_perplexity:.3f}) at epoch {summary.best_epoch}"
            ),
            (
                f"  final train loss {summary.final_train_loss:.4f} "
                f"(ppl {summary.final_train_perplexity:.3f}), "
                f"val loss {summary.final_val_loss:.4f} "
                f"(ppl {summary.final_val_perplexity:.3f})"
            ),
            (
                f"  {tokens} tokens, {flops} FLOPs, {elapsed}, "
                f"{summary.overall_tokens_per_sec:,.0f} tok/s, peak mem {mem}"
            ),
        )
    )


def plot_metrics(
    metrics: str | Path | Mapping[str, str | Path] | Sequence[str | Path],
    *,
    out: str | Path | None = None,
    title: str | None = None,
) -> Figure:
    """Plot one or more Trainer metrics files.

    A single path, a sequence of paths, or a name-to-path mapping are accepted.
    Run labels default to the checkpoint directory name (``checkpoints/ar/metrics.json``
    becomes ``ar``) or the file stem without a ``_metrics`` suffix.

    :param metrics: metrics JSON path or paths
    :param out: image path to write (``.png``, ``.pdf``, ...)
    :param title: figure title; defaults to the run name, or ``Training metrics``
    :return: the matplotlib figure
    """
    if isinstance(metrics, (str, Path)):
        labeled: list[tuple[str | None, Path]] = [(None, Path(metrics))]
    elif isinstance(metrics, Mapping):
        if not metrics:
            raise ValueError("no metrics files to plot")
        labeled = [(str(name), Path(path)) for name, path in metrics.items()]
    else:
        labeled = [(None, Path(path)) for path in metrics]
        if not labeled:
            raise ValueError("no metrics files to plot")

    runs: list[tuple[str, History]] = []
    for name, path in labeled:
        if name is None:
            if path.is_dir() or path.name in {"metrics.json", "metrics"}:
                name = path.name if path.is_dir() else path.parent.name
            else:
                name = path.stem.removesuffix("_metrics")
        runs.append((name, load_history(path)))

    single = len(runs) == 1
    with plt.rc_context(_STYLE):
        fig, axes = plt.subplots(2, 2, figsize=(10.8, 7.4), layout="constrained")
        loss_ax, ppl_ax, data_ax, speed_ax = axes.ravel()
        for index, (name, history) in enumerate(runs):
            color = _COLORS[index % len(_COLORS)]
            epoch = [row["epoch"] for row in history]
            train_label = "train" if single else f"{name} train"
            val_label = "val" if single else f"{name} val"
            loss_ax.plot(
                epoch, [row["train_loss"] for row in history],
                color=color, ls="--", lw=1.2, label=train_label,
            )
            loss_ax.plot(
                epoch, [row["val_loss"] for row in history],
                color=color, ls="-", lw=1.8, label=val_label,
            )
            ppl_ax.plot(
                epoch, [row["train_perplexity"] for row in history],
                color=color, ls="--", lw=1.2, label=train_label,
            )
            ppl_ax.plot(
                epoch, [row["val_perplexity"] for row in history],
                color=color, ls="-", lw=1.8, label=val_label,
            )
            data_ax.plot(
                [row["cum_train_tokens"] / 1e6 for row in history],
                [row["val_loss"] for row in history],
                color=color, lw=1.8, label="val" if single else name,
            )
            peaks = [row["peak_mem_bytes"] for row in history if "peak_mem_bytes" in row]
            if single or not peaks:
                speed_label = "tokens/s" if single else name
            elif max(peaks) >= 1024**3:
                speed_label = f"{name} ({max(peaks) / 1024**3:.2f} GiB)"
            else:
                speed_label = f"{name} ({max(peaks) / 1024**2:.1f} MiB)"
            speed_ax.plot(
                epoch, [row["tokens_per_sec"] for row in history],
                color=color, lw=1.8, label=speed_label,
            )

        for ax, ax_title, ylabel in (
            (loss_ax, "Loss", "loss"),
            (ppl_ax, "Perplexity", "perplexity"),
        ):
            ax.set_title(ax_title)
            ax.set_xlabel("epoch")
            ax.set_ylabel(ylabel)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        ppl_ax.set_yscale("log")

        data_ax.set_title("Validation loss vs tokens")
        data_ax.set_xlabel("cumulative train tokens (M)")
        data_ax.set_ylabel("val loss")

        speed_title = "Throughput"
        if single:
            peaks = [row["peak_mem_bytes"] for row in runs[0][1] if "peak_mem_bytes" in row]
            if peaks and max(peaks) >= 1024**3:
                speed_title = f"Throughput · peak {max(peaks) / 1024**3:.2f} GiB"
            elif peaks:
                speed_title = f"Throughput · peak {max(peaks) / 1024**2:.1f} MiB"
        speed_ax.set_title(speed_title)
        speed_ax.set_xlabel("epoch")
        speed_ax.set_ylabel("tokens / s")
        speed_ax.xaxis.set_major_locator(MaxNLocator(integer=True))
        speed_ax.yaxis.set_major_formatter(
            FuncFormatter(lambda value, _pos: f"{value / 1000:.0f}k" if abs(value) >= 1000 else f"{value:.0f}")
        )

        for ax, loc in (
            (loss_ax, "upper right"),
            (ppl_ax, "upper right"),
            (data_ax, "upper right"),
            (speed_ax, "lower right"),
        ):
            ax.legend(loc=loc, frameon=False)

        if title is None:
            title = runs[0][0] if single else "Training metrics"
        fig.suptitle(title)
        if out is not None:
            destination = Path(out)
            destination.parent.mkdir(parents=True, exist_ok=True)
            fig.savefig(destination, dpi=160, bbox_inches="tight")
        return fig


def main(argv: list[str] | None = None) -> None:
    """CLI entry point. Run from ``src`` so the ``metrics`` package imports."""
    parser = argparse.ArgumentParser(
        description="Plot epoch metrics written by train.trainer.Trainer.",
    )
    parser.add_argument(
        "metrics",
        nargs="+",
        type=Path,
        help="metrics JSON file or checkpoint directory (uses metrics.json)",
    )
    parser.add_argument("-o", "--out", type=Path, help="write the figure to this path")
    parser.add_argument("--title", help="figure title")
    parser.add_argument("--show", action="store_true", help="display the figure")
    args = parser.parse_args(argv)

    fig = plot_metrics(args.metrics, out=args.out, title=args.title)
    for path in args.metrics:
        if path.is_dir() or path.name in {"metrics.json", "metrics"}:
            name = path.name if path.is_dir() else path.parent.name
        else:
            name = path.stem.removesuffix("_metrics")
        print(format_summary(summarize(load_history(path), name)))
        print()
    if args.show or args.out is None:
        plt.show()
    plt.close(fig)


if __name__ == "__main__":
    main()
