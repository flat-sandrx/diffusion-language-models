"""Evaluate trained AR / block diffusion / set diffusion checkpoints on the same held-out stories.

Tasks (each writes <out>/<task>.json; "all" runs them in order):

  ppl     held-out loss and perplexity (a bound for the diffusion models, see README of results)
  gen     prompted generation: ROUGE vs the true continuation, MAUVE vs held-out stories,
          distinct-n, external-LM perplexity, for several sampler settings per model
  infill  fill a gap of g tokens given the prefix and the following tokens (suffix):
          token accuracy, ROUGE-L, and how well the suffix follows (external LM)
  speed   latency, throughput, peak memory and encoder calls of the samplers
  report  merge <results>/*/*.json into markdown tables

    python src/evaluate.py all --checkpoint checkpoints_full/set --out eval_results/set
    python src/evaluate.py report --results eval_results

The external LM (default gpt2-large) scores text and provides the MAUVE features.
MAUVE and ROUGE need the "eval" extra: uv sync --extra eval
"""

from __future__ import annotations

import argparse
import json
import logging
import math
import random
import re
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch

from core.tokenizer import tokenize_with_eos
from core.training import PadCollate
from train import build_model, load_tokenizer

log = logging.getLogger("evaluate")


# ----------------------------------------------------------------------------- helpers


def sync(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)


def mean_ci(values) -> dict[str, float]:
    """Mean with a normal 95% half-width over per-item values."""
    v = np.asarray(values, dtype=np.float64)
    if v.size == 0:
        return {"mean": float("nan"), "ci95": float("nan"), "n": 0}
    half = 1.96 * v.std(ddof=1) / math.sqrt(v.size) if v.size > 1 else float("nan")
    return {"mean": float(v.mean()), "ci95": float(half), "n": int(v.size)}


def cut_at_eos(ids: list[int], eos: int) -> list[int]:
    return ids[: ids.index(eos)] if eos in ids else ids


def gpu_name(device: torch.device) -> str:
    return torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"


class WordTokenizer:
    """ROUGE tokenizer that keeps non-ASCII letters (the default one drops them, e.g. Czech)."""

    def tokenize(self, text: str) -> list[str]:
        return re.findall(r"\w+", text.lower())


class Rouge:
    def __init__(self):
        from rouge_score import rouge_scorer

        self.scorer = rouge_scorer.RougeScorer(["rouge1", "rouge2", "rougeL"], tokenizer=WordTokenizer())

    def __call__(self, refs: list[str], hyps: list[str]) -> dict[str, list[float]]:
        out: dict[str, list[float]] = {"rouge1": [], "rouge2": [], "rougeL": []}
        for r, h in zip(refs, hyps):
            s = self.scorer.score(r, h)
            for k in out:
                out[k].append(s[k].fmeasure)
        return out


def distinct_n(seqs: list[list[int]], n: int) -> float:
    grams = [tuple(s[i:i + n]) for s in seqs for i in range(len(s) - n + 1)]
    return len(set(grams)) / len(grams) if grams else float("nan")


def repeat_rate(seqs: list[list[int]], n: int = 4) -> float:
    """Mean over samples of the fraction of n-grams that already occurred earlier in the sample."""
    rates = []
    for s in seqs:
        grams = [tuple(s[i:i + n]) for i in range(len(s) - n + 1)]
        if grams:
            rates.append(1 - len(set(grams)) / len(grams))
    return float(np.mean(rates)) if rates else float("nan")


# ----------------------------------------------------------------------------- external LM


class ExtLM:
    """Frozen causal LM that scores text spans and gives last-token features (MAUVE)."""

    def __init__(self, name: str, device: torch.device, batch: int = 8, max_len: int = 512):
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.device, self.batch, self.max_len = device, batch, max_len
        self.tok = AutoTokenizer.from_pretrained(name)
        dtype = torch.float16 if device.type == "cuda" else torch.float32
        self.model = AutoModelForCausalLM.from_pretrained(name, dtype=dtype).to(device).eval()
        self.bos = self.tok.bos_token_id if self.tok.bos_token_id is not None else self.tok.eos_token_id

    @torch.no_grad()
    def score(self, texts: list[str], spans: list[list[tuple[int, float]]]):
        """Per text and span (lo, hi): summed NLL and count of tokens that start in [lo, hi) characters.

        Returns (nll[j][s], count[j][s], features[j]) where features is the last-token hidden state.
        """
        nll, cnt, feats = [], [], []
        for i in range(0, len(texts), self.batch):
            chunk = texts[i:i + self.batch]
            enc = self.tok(chunk, add_special_tokens=False, return_offsets_mapping=True,
                           truncation=True, max_length=self.max_len)
            seqs = [[self.bos] + ids for ids in enc["input_ids"]]
            T = max(len(s) for s in seqs)
            ids = torch.full((len(seqs), T), self.bos, dtype=torch.long)
            att = torch.zeros(len(seqs), T, dtype=torch.long)
            for j, s in enumerate(seqs):
                ids[j, :len(s)] = torch.tensor(s)
                att[j, :len(s)] = 1
            out = self.model(input_ids=ids.to(self.device), attention_mask=att.to(self.device),
                             output_hidden_states=True)
            logits = out.logits[:, :-1].float()
            tok_nll = (logits.logsumexp(-1) - logits.gather(-1, ids[:, 1:].to(self.device)[..., None])[..., 0]).cpu()
            for j, s in enumerate(seqs):
                offs = enc["offset_mapping"][j]
                starts = np.array([o[0] for o in offs])
                row = tok_nll[j, :len(s) - 1].numpy()
                sj, cj = [], []
                for lo, hi in spans[i + j]:
                    m = (starts >= lo) & (starts < hi)
                    sj.append(float(row[m].sum()))
                    cj.append(int(m.sum()))
                nll.append(sj)
                cnt.append(cj)
                feats.append(out.hidden_states[-1][j, len(s) - 1].float().cpu().numpy())
        return nll, cnt, np.stack(feats) if feats else np.zeros((0, 1))


def mauve_score(p_feats: np.ndarray, q_feats: np.ndarray, seeds: int) -> dict[str, float]:
    import mauve

    vals = []
    for s in range(seeds):
        vals.append(float(mauve.compute_mauve(p_features=p_feats, q_features=q_feats, device_id=-1,
                                              verbose=False, seed=25 + s).mauve))
    return {"mean": float(np.mean(vals)), "std": float(np.std(vals)), "seeds": vals}


# ----------------------------------------------------------------------------- context


class Ctx:
    """Everything a task needs: model, tokenizer, held-out stories, lazily loaded external LM."""

    def __init__(self, a: argparse.Namespace):
        self.a = a
        self.device = torch.device(a.device or ("cuda" if torch.cuda.is_available() else "cpu"))
        ckpt = Path(a.checkpoint)
        self.ckpt = ckpt
        cfg = json.loads((ckpt / "config.json").read_text())
        cfg.setdefault("weight_tying", False)  # checkpoints from before weight tying
        self.cfg = cfg
        self.kind = a.model or cfg["model"]
        self.tok = load_tokenizer(cfg.get("tokenizer", "gpt2"))
        self.eos = self.tok.eos_token_id
        model, self.kwargs = build_model(argparse.Namespace(**{**cfg, "model": self.kind}), self.tok)
        model.load_state_dict(torch.load(ckpt / "model.pt", map_location=self.device, weights_only=True))
        self.model = model.to(self.device).eval()
        self.out = Path(a.out or f"eval_results/{self.kind}")
        self.out.mkdir(parents=True, exist_ok=True)
        self._pool: list[list[int]] | None = None
        self._ext: ExtLM | None = None
        self._rouge: Rouge | None = None

    @property
    def ext(self) -> ExtLM:
        if self._ext is None:
            self._ext = ExtLM(self.a.ext_lm, self.device)
        return self._ext

    @property
    def rouge(self) -> Rouge:
        if self._rouge is None:
            self._rouge = Rouge()
        return self._rouge

    @property
    def pool(self) -> list[list[int]]:
        """Held-out stories as ids (EOS appended), in a seeded order shared by all models."""
        if self._pool is None:
            from datasets import load_dataset

            src = self.a.stories
            if src.endswith(".parquet"):
                ds = load_dataset("parquet", data_files=src, split="train")
            else:
                ds = load_dataset(src, split=self.a.split)
            texts = ds["text"]
            order = np.random.default_rng(self.a.seed).permutation(len(texts))[: self.a.pool]
            enc = tokenize_with_eos(self.tok, {"text": [texts[i] for i in order]}, self.cfg["seq_len"])
            self._pool = enc["input_ids"]
            log.info("held-out pool: %d stories", len(self._pool))
        return self._pool

    def decode(self, ids) -> str:
        return self.tok.decode(list(ids), skip_special_tokens=True)

    def save(self, task: str, results: dict[str, Any]) -> None:
        payload = {"task": task, "model": self.kind, "checkpoint": str(self.ckpt),
                   "gpu": gpu_name(self.device), "params": self.cfg.get("params"),
                   "args": {k: v for k, v in vars(self.a).items()}, "results": results}
        path = self.out / f"{task}.json"
        path.write_text(json.dumps(payload, indent=2, default=float))
        log.info("wrote %s", path)


# ----------------------------------------------------------------------------- samplers


def sampler_configs(kind: str) -> dict[str, dict[str, Any]]:
    """Sampler settings compared per model (the parallelism knobs)."""
    if kind == "ar":
        return {"ar": {}}
    if kind == "block":
        return {f"block-s{s}": {"num_steps": s} for s in (1, 2, 4, 8, 32)}
    return {"set-seq": {}, **{f"set-p{p}": {"parallel": p, "window": 16} for p in (1, 2, 4, 8)}}


@torch.no_grad()
def sample(ctx: Ctx, cfg: dict[str, Any], prompt: torch.Tensor, new: int) -> torch.Tensor:
    """(B, t) prompt -> (B, new) sampled tokens (never stopped at EOS; cut afterwards)."""
    a, m, t = ctx.a, ctx.model, prompt.size(1)
    kw = dict(max_new_tokens=new, temperature=a.temperature, top_k=a.top_k)
    if ctx.kind == "ar":
        out = m.generate(prompt, **kw)
    elif ctx.kind == "block":
        out = m.generate(prompt, num_steps=cfg["num_steps"], **kw)
    elif "parallel" in cfg:
        out = torch.cat([m.generate_window(prompt[i:i + 1], window=cfg["window"], parallel=cfg["parallel"], **kw)
                         for i in range(prompt.size(0))])
    else:
        out = m.generate(prompt, **kw)
    out = out[:, t:t + new]
    if out.size(1) != new:
        raise RuntimeError(f"sampler returned {out.size(1)} new tokens, wanted {new}")
    return out


def sample_batched(ctx: Ctx, cfg: dict[str, Any], prompts: list[list[int]], new: int, batch: int) -> list[list[int]]:
    """Sample for prompts of any lengths; equal-length prompts share a batch."""
    groups: dict[int, list[int]] = {}
    for i, p in enumerate(prompts):
        groups.setdefault(len(p), []).append(i)
    res: list[list[int]] = [[] for _ in prompts]
    for idx in groups.values():
        for s in range(0, len(idx), batch):
            part = idx[s:s + batch]
            x = torch.tensor([prompts[i] for i in part], device=ctx.device)
            for i, row in zip(part, sample(ctx, cfg, x, new).tolist()):
                res[i] = row
    return res


# ----------------------------------------------------------------------------- ppl


@torch.no_grad()
def task_ppl(ctx: Ctx) -> dict[str, Any]:
    """Held-out loss per token.

    AR is exact. Block diffusion is trained with a clipped mask-rate range (0.3-0.8), which is
    not a likelihood bound, so it is also evaluated with the full range (beta=0, omega=1): that
    is the NELBO. Set diffusion averages the AR loss over random orderings (a bound).
    """
    a, cfg = ctx.a, ctx.cfg
    stories = ctx.pool[: a.n_ppl]
    collate = PadCollate(ctx.tok, pad_to_multiple_of=cfg["block_size"],
                         max_length=cfg["seq_len"] if ctx.kind == "set" else None)
    batches = [collate([{"input_ids": s} for s in stories[i:i + a.ppl_batch]])
               for i in range(0, len(stories), a.ppl_batch)]

    def run(repeats: int) -> tuple[list[float], int]:
        losses, n = [], 0
        for r in range(repeats):
            torch.manual_seed(a.seed + r)
            tot, n = 0.0, 0
            for b in batches:
                b = {k: v.to(ctx.device) for k, v in b.items()}
                tok_n = int(b["attention_mask"].sum())
                tot += float(ctx.model.compute_loss(b, ctx.kwargs)) * tok_n
                n += tok_n
            losses.append(tot / n)
        return losses, n

    repeats = 1 if ctx.kind == "ar" else a.ppl_repeats  # AR is exact; the diffusion losses sample noise
    losses, n = run(repeats)
    loss = float(np.mean(losses))
    res: dict[str, Any] = {"loss": loss, "loss_std": float(np.std(losses)), "perplexity": math.exp(loss),
                           "repeats": repeats, "n_stories": len(stories), "n_tokens": n,
                           "is_bound": ctx.kind != "ar"}
    if ctx.kind == "ar":
        # The first token of a story has no context. Add its cost under a smoothed unigram model of
        # story openings (from stories outside the evaluated set) to compare with the diffusion losses.
        counts = np.bincount([s[0] for s in ctx.pool[a.n_ppl:]], minlength=len(ctx.tok)) + 0.5
        first_nll = float(-np.log(counts[[s[0] for s in stories]] / counts.sum()).mean())
        n_pred = n - len(stories)  # AR predicts every token but the first
        total = loss * n_pred + first_nll * len(stories)
        res["loss_with_first_token"] = total / n
        res["perplexity_with_first_token"] = math.exp(total / n)
    if ctx.kind == "block":
        beta, omega = ctx.model.noise_beta, ctx.model.noise_omega
        ctx.model.noise_beta, ctx.model.noise_omega = 0.0, 1.0
        try:
            elbo, _ = run(a.elbo_repeats)
        finally:
            ctx.model.noise_beta, ctx.model.noise_omega = beta, omega
        res["elbo_loss"] = float(np.mean(elbo))
        res["elbo_loss_std"] = float(np.std(elbo))
        res["elbo_perplexity"] = math.exp(res["elbo_loss"])
    metrics = ctx.ckpt / "metrics.json"
    if metrics.is_file():
        hist = json.loads(metrics.read_text())
        best = min(hist, key=lambda e: e["val_loss"])
        res["training"] = {"best_val_loss": best["val_loss"], "best_val_perplexity": best["val_perplexity"],
                           "epochs": len(hist), "cum_time_sec": hist[-1]["cum_time_sec"],
                           "tokens_per_sec": hist[-1]["tokens_per_sec"],
                           "peak_mem_bytes": hist[-1].get("peak_mem_bytes"),
                           "cum_train_tokens": hist[-1]["cum_train_tokens"],
                           "cum_train_flops": hist[-1]["cum_train_flops"]}
    log.info("ppl: %s", {k: v for k, v in res.items() if k != "training"})
    return res


# ----------------------------------------------------------------------------- gen


def ext_texts_stats(ctx: Ctx, prompts: list[list[int]], conts: list[list[int]]):
    """Texts prompt+continuation, external NLL of the continuation, and last-token features."""
    texts, spans = [], []
    for p, c in zip(prompts, conts):
        texts.append(ctx.decode(p + c))
        spans.append([(len(ctx.decode(p)), float("inf"))])
    nll, cnt, feats = ctx.ext.score(texts, spans)
    tot = sum(x[0] for x in nll)
    n = sum(x[0] for x in cnt)
    per_item = [x[0] / c[0] for x, c in zip(nll, cnt) if c[0] > 0]
    return texts, feats, {"ext_ppl": math.exp(tot / n) if n else float("nan"),
                          "ext_nll_item": mean_ci(per_item)}


def task_gen(ctx: Ctx) -> dict[str, Any]:
    a = ctx.a
    L, N, n = a.prompt_len, a.new_tokens, a.n_gen
    eligible = [s[:-1] for s in ctx.pool if len(s) - 1 >= L + N]  # drop EOS; full-length windows only
    if len(eligible) < 2 * n:
        raise ValueError(f"only {len(eligible)} stories have {L + N} tokens, need {2 * n}; raise --pool")
    src, refpool = eligible[:n], eligible[n:2 * n]
    prompts = [s[:L] for s in src]
    ref_conts = [s[L:L + N] for s in src]
    ref_texts = [ctx.decode(s[:L + N]) for s in src]

    # human reference: the true continuations, and a disjoint human pool to compare MAUVE against
    pool_prompts = [s[:L] for s in refpool]
    pool_conts = [s[L:L + N] for s in refpool]
    _, pool_feats, _ = ext_texts_stats(ctx, pool_prompts, pool_conts)
    _, src_feats, human = ext_texts_stats(ctx, prompts, ref_conts)
    human["mauve"] = mauve_score(pool_feats, src_feats, a.mauve_seeds)
    human["distinct"] = {f"d{k}": distinct_n(ref_conts, k) for k in (1, 2, 3)}
    human["repeat4"] = repeat_rate(ref_conts)
    results: dict[str, Any] = {"n": n, "prompt_len": L, "new_tokens": N, "human": human, "configs": {}}
    log.info("gen human: ext_ppl %.2f mauve %.3f", human["ext_ppl"], human["mauve"]["mean"])

    samples_path = ctx.out / "gen_samples.jsonl"
    with samples_path.open("w") as sf:
        for name, cfg in sampler_configs(ctx.kind).items():
            torch.manual_seed(a.seed)
            sync(ctx.device)
            t0 = time.perf_counter()
            outs = []
            for i in range(0, n, a.gen_batch):
                x = torch.tensor(prompts[i:i + a.gen_batch], device=ctx.device)
                outs += sample(ctx, cfg, x, N).tolist()
            sync(ctx.device)
            secs = time.perf_counter() - t0
            conts = [cut_at_eos(o, ctx.eos) for o in outs]
            hyp_texts = [ctx.decode(c) for c in conts]
            ref_cont_texts = [ctx.decode(c) for c in ref_conts]
            rouge = ctx.rouge(ref_cont_texts, hyp_texts)
            _, feats, ext = ext_texts_stats(ctx, prompts, conts)
            res = {
                "sec_per_sample": secs / n,
                "mean_len": float(np.mean([len(c) for c in conts])),
                "frac_eos_early": float(np.mean([len(c) < N for c in conts])),
                "rouge": {k: mean_ci(v) for k, v in rouge.items()},
                "distinct": {f"d{k}": distinct_n(conts, k) for k in (1, 2, 3)},
                "repeat4": repeat_rate(conts),
                "mauve": mauve_score(pool_feats, feats, a.mauve_seeds),
                **ext,
            }
            results["configs"][name] = res
            for p, c, r, h in zip(prompts, conts, ref_texts, hyp_texts):
                sf.write(json.dumps({"config": name, "prompt": ctx.decode(p), "generated": h,
                                     "reference": r}) + "\n")
            log.info("gen %s: mauve %.3f rougeL %.3f ext_ppl %.2f d2 %.3f %.2fs/sample", name,
                     res["mauve"]["mean"], res["rouge"]["rougeL"]["mean"], res["ext_ppl"],
                     res["distinct"]["d2"], res["sec_per_sample"])
    return results


# ----------------------------------------------------------------------------- infill


def make_infill_items(ctx: Ctx, g: int) -> list[dict[str, list[int]]]:
    """Gaps of g tokens at block-aligned random places; same items for every model."""
    a = ctx.a
    rng = random.Random(a.seed * 1000 + g)
    items = []
    for s in ctx.pool:
        s = s[:-1]
        room = len(s) - g - a.suffix_len
        if room < 16:
            continue
        p = 4 * rng.randint(4, room // 4)
        items.append({"prefix": s[:p], "mid": s[p:p + g], "suffix": s[p + g:p + g + a.suffix_len]})
        if len(items) == a.n_infill:
            break
    return items


@torch.no_grad()
def ar_rerank(ctx: Ctx, prefix: list[int], suffix: list[int], g: int, k: int) -> list[int]:
    """Best of k continuations by AR log p(suffix | prefix, candidate): importance-style conditioning."""
    p = torch.tensor([prefix] * k, device=ctx.device)
    out = ctx.model.generate(p, max_new_tokens=g, temperature=ctx.a.temperature, top_k=ctx.a.top_k)
    suf = torch.tensor([suffix] * k, device=ctx.device)
    full = torch.cat([out[:, :len(prefix) + g], suf], dim=1)
    logp = ctx.model(src=full)[:, len(prefix) + g - 1:-1].float().log_softmax(-1)
    score = logp.gather(-1, suf[..., None])[..., 0].sum(-1)
    return out[int(score.argmax()), len(prefix):len(prefix) + g].tolist()


def infill_methods(ctx: Ctx) -> dict[str, Any]:
    """name -> fn(items, g) -> list of generated middles."""
    a = ctx.a

    def batched(cfg):
        return lambda items, g: sample_batched(ctx, cfg, [it["prefix"] for it in items], g, a.gen_batch)

    def set_window(parallel: int, use_suffix: bool, lookahead: int | None = None):
        def run(items, g):
            res = []
            for it in items:
                suf = torch.tensor([it["suffix"]], device=ctx.device) if use_suffix else None
                out = ctx.model.generate_window(torch.tensor([it["prefix"]], device=ctx.device), max_new_tokens=g,
                                                window=16, parallel=parallel, temperature=a.temperature,
                                                top_k=a.top_k, suffix=suf, suffix_lookahead=lookahead)
                res.append(out[0, len(it["prefix"]):len(it["prefix"]) + g].tolist())
            return res
        return run

    if ctx.kind == "ar":
        return {"ar-prefix": batched({}),
                f"ar-rerank{a.rerank_k}": lambda items, g: [ar_rerank(ctx, it["prefix"], it["suffix"], g, a.rerank_k)
                                                          for it in items]}
    if ctx.kind == "block":
        return {"block-prefix-s4": batched({"num_steps": 4})}
    return {"set-prefix-p1": set_window(1, False), "set-prefix-p4": set_window(4, False),
            "set-infill-p1": set_window(1, True), "set-infill-p4": set_window(4, True),
            "set-infill-look-p1": set_window(1, True, a.suffix_lookahead),
            "set-infill-look-p4": set_window(4, True, a.suffix_lookahead)}


def score_infill(ctx: Ctx, items, mids: list[list[int]]) -> dict[str, Any]:
    """Accuracy/ROUGE against the original gap, plus external-LM fluency and suffix bridging."""
    ref_texts = [ctx.decode(it["mid"]) for it in items]
    hyp_texts = [ctx.decode(m) for m in mids]
    rouge = ctx.rouge(ref_texts, hyp_texts)
    acc = [float(np.mean([x == y for x, y in zip(m, it["mid"])])) for m, it in zip(mids, items)]
    exact = [float(m == it["mid"]) for m, it in zip(mids, items)]
    texts, spans = [], []
    for it, m in zip(items, mids):
        pre, mid, suf = ctx.decode(it["prefix"]), ctx.decode(m), ctx.decode(it["suffix"])
        texts.append(pre + mid + suf)
        spans.append([(len(pre), len(pre) + len(mid)), (len(pre) + len(mid), float("inf"))])
    nll, cnt, _ = ctx.ext.score(texts, spans)
    fluency = [x[0] / c[0] for x, c in zip(nll, cnt) if c[0] > 0]
    bridge = [x[1] / c[1] for x, c in zip(nll, cnt) if c[1] > 0]
    return {"token_acc": mean_ci(acc), "exact": mean_ci(exact),
            "rougeL": mean_ci(rouge["rougeL"]), "rouge1": mean_ci(rouge["rouge1"]),
            "mid_nll": mean_ci(fluency), "suffix_nll": mean_ci(bridge),
            "suffix_nll_per_item": bridge}


def task_infill(ctx: Ctx) -> dict[str, Any]:
    a = ctx.a
    results: dict[str, Any] = {"suffix_len": a.suffix_len, "gaps": {}}
    for g in a.gaps:
        items = make_infill_items(ctx, g)
        gap_res: dict[str, Any] = {"n": len(items), "methods": {}}
        # reference: the original gap, for the NLL levels the methods are judged against
        ref = score_infill(ctx, items, [it["mid"] for it in items])
        gap_res["methods"]["reference"] = ref
        for name, fn in infill_methods(ctx).items():
            torch.manual_seed(a.seed)
            sync(ctx.device)
            t0 = time.perf_counter()
            mids = fn(items, g)
            sync(ctx.device)
            secs = time.perf_counter() - t0
            res = score_infill(ctx, items, mids)
            res["sec_per_item"] = secs / max(len(items), 1)
            res["examples"] = [{"prefix": ctx.decode(it["prefix"]), "original": ctx.decode(it["mid"]),
                                "generated": ctx.decode(m), "suffix": ctx.decode(it["suffix"])}
                               for it, m in zip(items[:8], mids[:8])]
            # how much worse (positive) the suffix is explained than with the true gap, per item
            res["suffix_nll_delta"] = mean_ci([x - y for x, y in zip(res["suffix_nll_per_item"],
                                                                      ref["suffix_nll_per_item"])])
            gap_res["methods"][name] = res
            log.info("infill g=%d %s: acc %.3f rougeL %.3f suffix_nll %.3f", g, name,
                     res["token_acc"]["mean"], res["rougeL"]["mean"], res["suffix_nll"]["mean"])
        for r in gap_res["methods"].values():
            r.pop("suffix_nll_per_item", None)
        results["gaps"][str(g)] = gap_res
    return results


# ----------------------------------------------------------------------------- speed


@torch.no_grad()
def task_speed(ctx: Ctx) -> dict[str, Any]:
    a = ctx.a
    L, N = a.prompt_len, a.new_tokens
    base = [s[:L] for s in ctx.pool if len(s) > L][:max(a.speed_batches)]
    calls = [0]
    hook = ctx.model.encoder.register_forward_pre_hook(lambda m, args: calls.__setitem__(0, calls[0] + 1))
    results: dict[str, Any] = {"prompt_len": L, "new_tokens": N, "configs": {}}
    try:
        for name, cfg in sampler_configs(ctx.kind).items():
            results["configs"][name] = {}
            for B in a.speed_batches:
                if "parallel" in cfg and B > 1:
                    continue  # the windowed sampler takes one prompt
                x = torch.tensor(base[:B], device=ctx.device)
                times = []
                for r in range(a.speed_reps + 1):  # first run is warmup
                    torch.manual_seed(a.seed + r)
                    if ctx.device.type == "cuda":
                        torch.cuda.reset_peak_memory_stats(ctx.device)
                    calls[0] = 0
                    sync(ctx.device)
                    t0 = time.perf_counter()
                    sample(ctx, cfg, x, N)
                    sync(ctx.device)
                    if r:
                        times.append(time.perf_counter() - t0)
                med = float(np.median(times))
                results["configs"][name][str(B)] = {
                    "latency_s": med, "tokens_per_sec": B * N / med,
                    "encoder_calls": calls[0],
                    "peak_mem_mb": torch.cuda.max_memory_allocated(ctx.device) / 2**20 if ctx.device.type == "cuda" else None,
                    "times": times}
                log.info("speed %s B=%d: %.3fs  %.0f tok/s  %d encoder calls", name, B, med, B * N / med, calls[0])
    finally:
        hook.remove()
    return results


# ----------------------------------------------------------------------------- report


def fmt(x: Any, p: int = 3) -> str:
    return "-" if x is None or (isinstance(x, float) and math.isnan(x)) else f"{x:.{p}f}"


def pm(d: dict, p: int = 3) -> str:
    return f"{fmt(d['mean'], p)} ± {fmt(d['ci95'], p)}"


def table(header: list[str], rows: list[list[str]]) -> str:
    lines = ["| " + " | ".join(header) + " |", "|" + "|".join("---" for _ in header) + "|"]
    lines += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(lines)


def report(results_dir: Path) -> str:
    data: dict[str, dict[str, dict]] = {}
    for f in sorted(results_dir.glob("*/*.json")):
        d = json.loads(f.read_text())
        data.setdefault(d["task"], {})[d["model"]] = d
    order = [m for m in ("ar", "block", "set")]
    out = []
    gpus = {d["gpu"] for t in data.values() for d in t.values()}
    out.append(f"GPUs: {', '.join(sorted(gpus))}" + ("  **(differ: compare speed with care)**" if len(gpus) > 1 else ""))

    if "ppl" in data:
        rows = []
        for m in order:
            if m in data["ppl"]:
                r = data["ppl"][m]["results"]
                t = r.get("training", {})
                # the comparable per-token number: AR with its first token, block NELBO (unclipped), set bound
                comp = r.get("loss_with_first_token", r.get("elbo_loss", r["loss"]))
                rows.append([m, fmt(r["loss"], 4), fmt(comp, 4), fmt(math.exp(comp), 3),
                             "exact" if not r["is_bound"] else "bound",
                             fmt(t.get("cum_time_sec", float("nan")) / 3600, 2),
                             fmt(t.get("tokens_per_sec", float("nan")), 0),
                             fmt((t.get("peak_mem_bytes") or float("nan")) / 2**30, 1)])
        out += ["\n### Held-out likelihood",
                table(["model", "training-objective loss", "comparable loss (nats/tok)", "comparable perplexity",
                       "kind", "train h", "train tok/s", "train peak GiB"], rows),
                "\nComparable loss: AR adds the cost of each story's first token (unigram estimate); block uses the "
                "unclipped mask-rate range (the clipped training objective is not a bound); set is its random-order bound."]

    if "gen" in data:
        rows = []
        for m in order:
            if m not in data["gen"]:
                continue
            r = data["gen"][m]["results"]
            if not rows:
                h = r["human"]
                rows.append(["human", "-", "-", "-", fmt(h["mauve"]["mean"]), fmt(h["distinct"]["d2"]), fmt(h["repeat4"]),
                             fmt(h["ext_ppl"], 2), "-", "-"])
            for name, c in r["configs"].items():
                rows.append([name, pm(c["rouge"]["rouge1"]), pm(c["rouge"]["rouge2"]), pm(c["rouge"]["rougeL"]),
                             f"{fmt(c['mauve']['mean'])} ± {fmt(c['mauve']['std'])}", fmt(c["distinct"]["d2"]),
                             fmt(c["repeat4"]), fmt(c["ext_ppl"], 2), fmt(c["mean_len"], 1), fmt(c["sec_per_sample"], 3)])
        out += ["\n### Prompted generation (ROUGE vs the true continuation; MAUVE vs held-out stories)",
                table(["sampler", "ROUGE-1", "ROUGE-2", "ROUGE-L", "MAUVE", "distinct-2", "repeat-4", "ext PPL",
                       "len", "s/sample"], rows)]

    if "infill" in data:
        gaps = sorted({int(g) for d in data["infill"].values() for g in d["results"]["gaps"]})
        for g in gaps:
            rows = []
            for m in order:
                if m not in data["infill"] or str(g) not in data["infill"][m]["results"]["gaps"]:
                    continue
                meths = data["infill"][m]["results"]["gaps"][str(g)]["methods"]
                if not rows and "reference" in meths:
                    r = meths["reference"]
                    rows.append(["reference", "1.000", "1.000", fmt(r["mid_nll"]["mean"]), fmt(r["suffix_nll"]["mean"]), "0", "-"])
                for name, r in meths.items():
                    if name == "reference":
                        continue
                    rows.append([name, pm(r["token_acc"]), pm(r["rougeL"]), fmt(r["mid_nll"]["mean"]),
                                 fmt(r["suffix_nll"]["mean"]), pm(r["suffix_nll_delta"]), fmt(r["sec_per_item"], 3)])
            out += [f"\n### Infilling, gap {g} tokens", table(["method", "token acc", "ROUGE-L", "gap NLL", "suffix NLL",
                                                              "suffix NLL vs true gap", "s/item"], rows)]
        out.append("\nNLL is per token under the external LM; lower suffix NLL means the text after the gap follows better.")

    if "speed" in data:
        rows = []
        for m in order:
            if m not in data["speed"]:
                continue
            for name, byb in data["speed"][m]["results"]["configs"].items():
                for B, r in byb.items():
                    rows.append([name, B, fmt(r["latency_s"], 3), fmt(r["tokens_per_sec"], 0), str(r["encoder_calls"]),
                                 fmt(r["peak_mem_mb"], 0)])
        out += ["\n### Generation speed", table(["sampler", "batch", "latency s", "tokens/s", "encoder calls", "peak MiB"], rows)]
    return "\n".join(out)


# ----------------------------------------------------------------------------- main

TASKS = {"ppl": task_ppl, "gen": task_gen, "infill": task_infill, "speed": task_speed}


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("task", choices=[*TASKS, "all", "report"])
    ap.add_argument("--checkpoint", help="directory with model.pt and config.json")
    ap.add_argument("--model", choices=["ar", "block", "set"], default=None, help="default: from config.json")
    ap.add_argument("--out", default=None, help="results directory (default eval_results/<model>)")
    ap.add_argument("--results", default="eval_results", help="report: directory holding <model>/<task>.json")
    ap.add_argument("--stories", default="roneneldan/TinyStories", help="HF dataset id or a .parquet file with a text column")
    ap.add_argument("--split", default="validation")
    ap.add_argument("--pool", type=int, default=6000, help="held-out stories drawn (seeded) for all tasks")
    ap.add_argument("--ext-lm", default="gpt2-large", help="external LM for perplexity and MAUVE features")
    ap.add_argument("--device", default=None)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--temperature", type=float, default=1.0)
    ap.add_argument("--top-k", type=int, default=None)
    ap.add_argument("--n-ppl", type=int, default=2000)
    ap.add_argument("--ppl-batch", type=int, default=64)
    ap.add_argument("--ppl-repeats", type=int, default=5, help="noise draws for the diffusion losses")
    ap.add_argument("--elbo-repeats", type=int, default=20, help="noise draws for the block diffusion NELBO")
    ap.add_argument("--suffix-lookahead", type=int, default=16,
                    help="set infill-look: suffix tokens appear once this close to the first open position")
    ap.add_argument("--tasks", nargs="+", choices=list(TASKS), default=None, help="with 'all': only these tasks")
    ap.add_argument("--n-gen", type=int, default=1000)
    ap.add_argument("--prompt-len", type=int, default=16, help="multiple of the block size")
    ap.add_argument("--new-tokens", type=int, default=128, help="multiple of the block size")
    ap.add_argument("--gen-batch", type=int, default=50)
    ap.add_argument("--mauve-seeds", type=int, default=3)
    ap.add_argument("--n-infill", type=int, default=500)
    ap.add_argument("--gaps", type=int, nargs="+", default=[4, 8, 16, 32, 64], help="multiples of 4")
    ap.add_argument("--suffix-len", type=int, default=32)
    ap.add_argument("--rerank-k", type=int, default=16)
    ap.add_argument("--speed-batches", type=int, nargs="+", default=[1, 16])
    ap.add_argument("--speed-reps", type=int, default=5)
    a = ap.parse_args(argv)

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    if a.task == "report":
        text = report(Path(a.results))
        Path(a.results).mkdir(parents=True, exist_ok=True)
        Path(a.results, "report.md").write_text(text + "\n")
        print(text)
        return
    if not a.checkpoint:
        ap.error("--checkpoint is required")
    torch.set_float32_matmul_precision("high")
    ctx = Ctx(a)
    for task in ((a.tasks or list(TASKS)) if a.task == "all" else [a.task]):
        log.info("== %s (%s) on %s", task, ctx.kind, gpu_name(ctx.device))
        ctx.save(task, TASKS[task](ctx))


if __name__ == "__main__":
    main()
