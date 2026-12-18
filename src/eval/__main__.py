"""Sample and score generation and infilling.

    python -m eval run --task both --language en \\
        --checkpoints ar=checkpoints/ar,block=checkpoints/block,set=checkpoints/set \\
        --out eval/en
    python -m eval summarize eval/en
"""

from __future__ import annotations

import argparse
import gc
import json
import logging
from pathlib import Path

import torch

from core.model_loader import load_checkpoint, read_config
from eval.data import Documents
from eval.metrics import PRESETS, Metrics
from eval.sample import Sampler

log = logging.getLogger(__name__)


class Evaluation:
    """CLI for sampling a checkpoint, scoring the samples, or both."""

    def __init__(self, args: argparse.Namespace):
        self.args = args

    @staticmethod
    def parser() -> argparse.ArgumentParser:
        common = argparse.ArgumentParser(add_help=False)
        common.add_argument("--language", choices=sorted(PRESETS), required=True)
        common.add_argument("--dataset", default=None, help="Hub id; overrides the language preset and the checkpoint")
        common.add_argument("--val-split", default="validation")
        common.add_argument("--n", type=int, default=256, help="held-out documents")
        common.add_argument("--tokens", type=int, default=128, help="new tokens, and the human reference length")
        common.add_argument("--prompt-tokens", type=int, default=32)
        common.add_argument("--span-frac", type=float, default=0.2)
        common.add_argument("--temperature", type=float, default=1.0)
        common.add_argument("--top-k", type=int, default=None)
        common.add_argument("--top-p", type=float, default=None)
        common.add_argument(
            "--num-steps",
            type=int,
            default=10,
            help="block diffusion first-hitting steps per block; each step unmasks one token",
        )
        common.add_argument(
            "--block-size", type=int, default=None,
            help="block diffusion tokens denoised together; default is the trained size. 1 is next-token generation",
        )
        common.add_argument(
            "--window", type=int, default=None,
            help="set diffusion positions predicted together; default is the trained lookahead. 1 with --parallel 1 is next-token generation",
        )
        common.add_argument(
            "--parallel", type=int, default=None,
            help="set diffusion tokens kept per step; default is the trained S",
        )
        common.add_argument("--seed", type=int, default=0)
        common.add_argument("--batch-size", type=int, default=8, help="continuation batch; prompts are grouped by length")
        common.add_argument("--scorer", default=None, help="causal LM for perplexity; overrides the language preset")
        common.add_argument("--mauve-model", default=None, help="MAUVE featurizer; overrides the language preset")

        ap = argparse.ArgumentParser(description=__doc__)
        sub = ap.add_subparsers(dest="command", required=True)
        Evaluation.add_model_args(sub.add_parser("sample", parents=[common], help="write samples.jsonl"))
        score = sub.add_parser("score", parents=[common], help="score samples.jsonl into metrics.json")
        score.add_argument("--out", required=True, help="a samples directory, or a parent of several")
        Evaluation.add_model_args(sub.add_parser("run", parents=[common], help="sample, free the trained model, then score"))
        summary = sub.add_parser("summarize", help="print metrics.json files under a directory")
        summary.add_argument("directory")
        return ap

    @staticmethod
    def add_model_args(parser: argparse.ArgumentParser) -> None:
        parser.add_argument("--model", choices=["ar", "block", "set"])
        parser.add_argument("--checkpoint", help="directory with model.pt and config.json")
        parser.add_argument("--checkpoints", help="ar=path,block=path,set=path")
        parser.add_argument("--task", choices=["generate", "infill", "both"], default="generate")
        parser.add_argument("--out", required=True)

    def run(self) -> None:
        if self.args.command == "summarize":
            self.summarize(Path(self.args.directory))
            return
        if self.args.command == "score":
            self.score_tree(Path(self.args.out))
            return

        checkpoints = self.checkpoints()
        dataset = self.dataset(checkpoints)
        preset = self.preset()
        log.info(
            "language=%s dataset=%s scorer=%s mauve=%s",
            self.args.language, dataset, preset["scorer"], preset["mauve_model"],
        )
        texts = Documents(dataset, self.args.val_split, self.args.n).load()
        self.several_models = len(checkpoints) > 1
        self.several_tasks = self.args.task == "both"
        self.out = Path(self.args.out)
        for name, checkpoint in checkpoints:
            self.sample_one(name, checkpoint, texts)
        if self.args.command == "run":
            self.score_tree(self.out)

    def checkpoints(self) -> list[tuple[str, Path]]:
        if self.args.checkpoints:
            found = []
            for part in self.args.checkpoints.split(","):
                if "=" not in part:
                    raise ValueError(f"expected name=path in --checkpoints, got {part!r}")
                name, path = part.split("=", 1)
                name, path = name.strip(), path.strip()
                if name not in ("ar", "block", "set"):
                    raise ValueError(f"unknown model {name!r} in --checkpoints")
                found.append((name, Path(path)))
            if not found:
                raise ValueError("--checkpoints is empty")
            return found
        if not self.args.model or not self.args.checkpoint:
            raise ValueError("pass --model and --checkpoint, or --checkpoints")
        return [(self.args.model, Path(self.args.checkpoint))]

    def tasks(self) -> list[str]:
        return ["generate", "infill"] if self.args.task == "both" else [self.args.task]

    def dataset(self, checkpoints: list[tuple[str, Path]]) -> str:
        if self.args.dataset:
            return self.args.dataset
        named = []
        for _, path in checkpoints:
            value = read_config(path).get("dataset")
            if value:
                named.append(value)
        unique = set(named)
        if len(unique) > 1:
            raise ValueError(f"checkpoints disagree on dataset {sorted(unique)}; pass --dataset")
        if len(unique) == 1:
            return unique.pop()
        return PRESETS[self.args.language]["dataset"]

    def preset(self) -> dict:
        preset = dict(PRESETS[self.args.language])
        if self.args.scorer:
            preset["scorer"] = self.args.scorer
        if self.args.mauve_model:
            preset["mauve_model"] = self.args.mauve_model
        return preset

    def dest(self, model: str, task: str) -> Path:
        path = self.out
        if self.several_models:
            path = path / model
        if self.several_tasks or self.several_models:
            path = path / task
        return path

    def sample_one(self, name: str, checkpoint: Path, texts: list[str]) -> None:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        torch.manual_seed(self.args.seed)
        model, tok, cfg = load_checkpoint(checkpoint, name, device)
        try:
            sampler = Sampler(
                model, name, tok, device,
                temperature=self.args.temperature,
                top_k=self.args.top_k,
                top_p=self.args.top_p,
                num_steps=self.args.num_steps,
                block_size=self.args.block_size,
                window=self.args.window,
                parallel=self.args.parallel,
            )
            for task in self.tasks():
                if task == "generate":
                    rows = sampler.generate(
                        texts,
                        tokens=self.args.tokens,
                        prompt_tokens=self.args.prompt_tokens,
                        batch_size=self.args.batch_size,
                    )
                else:
                    rows = sampler.infill(texts, seq_len=int(cfg["seq_len"]), span_frac=self.args.span_frac)
                self.write_samples(self.dest(name, task) / "samples.jsonl", rows)
        finally:
            self.release(model)

    def score_tree(self, out: Path) -> None:
        direct = out / "samples.jsonl"
        files = [direct] if direct.is_file() else sorted(out.rglob("samples.jsonl"))
        if not files:
            raise FileNotFoundError(f"no samples.jsonl under {out}")
        scorer = Metrics.from_preset(self.preset())
        for path in files:
            self.score_file(path, scorer)

    def score_file(self, path: Path, scorer: Metrics) -> None:
        rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
        if not rows:
            raise ValueError(f"{path} is empty")
        task = rows[0]["task"]
        if task == "generate":
            metrics = scorer.score_generate(rows)
        elif task == "infill":
            metrics = scorer.score_infill(rows)
        else:
            raise ValueError(f"unknown task {task!r} in {path}")
        metrics["model"] = rows[0].get("model")
        dest = path.parent / "metrics.json"
        dest.write_text(json.dumps(metrics, indent=2) + "\n")
        log.info("wrote %s", dest)

    def summarize(self, root: Path) -> None:
        files = sorted(root.rglob("metrics.json"))
        if not files:
            raise FileNotFoundError(f"no metrics.json under {root}")
        for path in files:
            row = json.loads(path.read_text())
            rel = path.parent.relative_to(root)
            speed = row.get("tokens_per_sec")
            rate = f"\ttokens_per_sec={speed:.1f}" if speed is not None else ""
            if row["task"] == "generate":
                print(
                    f"{rel}\tgen_perplexity={row['gen_perplexity']:.3f}\t"
                    f"unigram_entropy={row['unigram_entropy']:.3f}\t"
                    f"distinct_2={row['distinct_2']:.3f}\tmauve={row['mauve']:.3f}"
                    f"{rate}\tn={row['n']}"
                )
            else:
                print(
                    f"{rel}\tchrf={row['chrf']:.3f}\tbertscore_f1={row['bertscore_f1']:.3f}\t"
                    f"doc_perplexity={row['doc_perplexity']:.3f}\t"
                    f"n_restricted={row.get('n_restricted', 0)}{rate}\tn={row['n']}"
                )

    @staticmethod
    def write_samples(path: Path, rows: list[dict]) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text("".join(json.dumps(row) + "\n" for row in rows))
        log.info("wrote %s (%d)", path, len(rows))

    @staticmethod
    def release(model) -> None:
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def main(argv: list[str] | None = None) -> None:
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    Evaluation(Evaluation.parser().parse_args(argv)).run()


if __name__ == "__main__":
    main()
