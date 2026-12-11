#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: looped_language_models

"""Pruning and LoopCD for Ouro-1.4B, Ouro-2.6B, training-free looped Qwen3-4B/8B and their dense Qwen3 controls.

Models (--model), one run directory per model:
    ouro-1.4b, ouro-2.6b        trained loop: the whole 24 / 48-layer stack runs 4 times.
    qwen3-4b-loop, qwen3-8b-loop
                                retrofit loop on frozen Qwen3-Base (36 layers): layers 1-15 once, layers 16-19 as g
                                for 8 damped substeps u <- (1 - 1/8) u + (1/8) g(u), then layers 20-36, norm, head.
                                Reduced depth stops after fewer substeps and keeps damping 1/8.
    qwen3-4b-dense, qwen3-8b-dense
                                plain stack; BI pruning only, removing as many applications as each looped budget.
Pruning stays inside the recurrent block (whole stack for Ouro, the window for looped Qwen, all layers for dense).
Layers are numbered from 1 within the block, loops from 1. "Apps" counts recurrent applications; for looped Qwen
the total including the fixed prefix and tail is shown in brackets.

Schedules (B block layers, R loops):
    baseline; loops{3R/4, R/2, 1};
    v1_odd / v1_even  odd / even layers, every loop;
    v2                middle half of layers removed in the middle half of loops (25% removed);
    v3                centred quarter of layers removed in every loop; v3a / v3b when it cannot be centred (B=4);
    v4_pruned         bottom half of layers, every loop; v5_pruned top quarter, every loop;
    v3_loop{k}        Ouro only: v3 removal in loop k only; v3_loops1 Ouro only: v3 removal in a single loop;
    sim{10,25,50}     lowest-BI (layer, loop) pairs removed, rounded to the nearest pair.
    ppl{10,25,50}     Shortened LLaMA PPL criterion: pairs whose single removal raises calibration PPL least.
    taylor{10,25,50}  Shortened LLaMA Taylor+: lowest per-pair Taylor score |sum dL/dy * y|; model layers 1-4 and
                      the last two layers are never candidates, in every loop.
    Dense controls keep sim{p} (as many runs removed as the looped twin's p% budget) and add bi{p}, ppl{p} and
    taylor{p}, which remove the same share of all layer runs as the looped twin's p% budget (2, 5, 9 of 36).
Every schedule with two or more loops also runs fixed (0.5) and adaptive (cap 1.0) LoopCD-Logits, Table A4.
The reference is the schedule's own first completed loop (looped Qwen: first substep, passed through the tail).

Phases: score computes once, on --cal-size x --cal-len WikiText-2 train tokens, per (layer, loop) pair:
    BI = 1 - mean cosine(layer input, layer output), the pruning criterion;
    PPL criterion = calibration perplexity with only that pair removed (Shortened LLaMA);
    Taylor, per layer: sum |dL/dW * W| over the layer's shared weights, gradients summed over sequences first;
    Taylor, per pair: |sum dL/dy * y| on the pair's output, and sum dL/dy * (x - y), the first-order loss change of
    skipping the pair. Shortened LLaMA's Taylor+ rule (keep the first and last blocks) is not applied.
eval scores the seven benchmarks (likelihood, Table A2 shots) and WikiText-2 / PTB token perplexity.

Checks: gated full schedule == native model bitwise (looped Qwen: one substep at rate 1 == native Qwen3); every
schedule's readout is its last completed loop; zero-strength LoopCD == native readout bitwise; each forward runs every
gated layer once per loop and the scheduled number of applications. Resume rescoring: one stored record per unit must
reproduce exactly. --import-units copies matching Ouro-1.4B unit records from runs/suite-full after the same checks.
"""

import argparse
import csv
import hashlib
import json
import math
import os
import random
import shutil
import sys
import time
import traceback
from collections import defaultdict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from importlib.metadata import distributions
from pathlib import Path

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import numpy as np
import torch
import torch.nn.functional as F
from accelerate import PartialState
from datasets import load_dataset
from huggingface_hub import HfApi, snapshot_download
from lm_eval.models.huggingface import HFLM
from lm_eval.tasks import get_task_dict
from tqdm.auto import tqdm
from transformers import AutoConfig, set_seed


CHUNK = 256
METRICS = ("acc", "acc_norm")
PINS = {
    "torch": "2.14.1",
    "transformers": "4.55.4",
    "accelerate": "1.15.0",
    "lm-eval": "0.4.13",
    "datasets": "5.0.1",
    "huggingface-hub": "0.34.4",
}
OURO_REV = "fcfcfbc429c7b10ee73dfc718033351d8936d2a8"
OURO_2_6B_REV = "1ed04250da1a9936042725d302e81c8fa2ab5abd"
# revision None resolves "main" to a commit on the first run; resume reuses the recorded commit.
MODELS = {
    "ouro-1.4b": {"kind": "ouro", "repo": "ByteDance/Ouro-1.4B", "revision": OURO_REV, "loops": 4},
    "ouro-2.6b": {"kind": "ouro", "repo": "ByteDance/Ouro-2.6B", "revision": OURO_2_6B_REV, "loops": 4},
    "qwen3-4b-loop": {"kind": "retro", "repo": "Qwen/Qwen3-4B-Base", "revision": None, "loops": 8,
                      "window": [16, 19], "damping": 8},
    "qwen3-8b-loop": {"kind": "retro", "repo": "Qwen/Qwen3-8B-Base", "revision": None, "loops": 8,
                      "window": [16, 19], "damping": 8},
    "qwen3-4b-dense": {"kind": "dense", "repo": "Qwen/Qwen3-4B-Base", "revision": None, "loops": 1,
                       "twin": "qwen3-4b-loop"},
    "qwen3-8b-dense": {"kind": "dense", "repo": "Qwen/Qwen3-8B-Base", "revision": None, "loops": 1,
                       "twin": "qwen3-8b-loop"},
}
OMEGA = {"fixed": 0.5, "adaptive": 1.0}
# benchmark: (label, Ouro shots, Qwen shots, main metric). Table A2. Metrics are those ouro_suite.py chose on
# Ouro-1.4B (closest unguided score to the paper): SciQ uses acc_norm there (94.70 = paper), not acc (95.90).
TASKS = {
    "arc_challenge": ("ARC-C", 25, 25, "acc_norm"), "arc_easy": ("ARC-E", 8, 0, "acc_norm"),
    "sciq": ("SciQ", 0, 0, "acc_norm"), "mmlu": ("MMLU", 5, 5, "acc"),
    "hellaswag": ("HellaSwag", 10, 0, "acc_norm"),
    "winogrande": ("WinoGrande", 5, 0, "acc"), "piqa": ("PIQA", 0, 0, "acc_norm"),
}
# perplexity set: (label, repo, config, revision, text field, join). Test splits; joins follow LLM-Pruner.
PPLS = {
    "wikitext2": ("WikiText-2", "Salesforce/wikitext", "wikitext-2-raw-v1", None, "text", "\n\n"),
    "ptb": ("PTB", "parquet", None, None, "sentence", " "),
}
# PTB has only a loading script, which Datasets 4.x cannot run; read the Hub's parquet conversion directly.
PPL_FILES = {"ptb": "hf://datasets/ptb-text-only/ptb_text_only@refs%2Fconvert%2Fparquet/penn_treebank/test/*.parquet"}
CALIB = ("Salesforce/wikitext", "wikitext-2-raw-v1", "train", "text", "\n\n")
# Paper ARC-C (unguided, fixed, adaptive). Looped-Qwen3's Base/Instruct choice is not stated in the paper.
PAPER_ARC = {"ouro-1.4b": (60.41, 62.29, 61.69), "ouro-2.6b": (66.21, 68.60, 69.71),
             "qwen3-4b-loop": (62.12, 62.54, 64.08)}
OLD_APPS = {"baseline": 96, "v1_odd": 48, "v1_even": 48, "v2": 72, "v3": 72, "v4_pruned": 48, "v5_pruned": 24,
            "loops1": 24, "loops2": 48, "loops3": 72}
IDENTITY = ("model", "repo", "revision", "kind", "loops", "window", "damping", "omega", "seed", "dtype", "attention",
            "batch_size", "add_bos_token", "pins", "calib")
TASK_IDENTITY = ("task", "shots", "subset", "leaves", "n_items", "items_sha256")
PPL_IDENTITY = ("task", "source", "length", "subset", "n_items", "items_sha256", "tokens_sha256")
GROUPS = {
    "base": lambda s: s == "baseline",
    "loops": lambda s: s.startswith("loops"),
    "hand": lambda s: s[:2] in ("v1", "v2", "v3", "v4", "v5") and "_loop" not in s,
    "control": lambda s: "_loop" in s,
    "sim": lambda s: s.startswith("sim"),
    "bi": lambda s: s.startswith("bi") and s[2:].isdigit(),
    "ppl": lambda s: s.startswith("ppl"),
    "taylor": lambda s: s.startswith("taylor"),
    "all": lambda s: True,
}
COLUMNS = ("Task", "Schedule", "Apps", "Baseline", "Pruning Δ", "LoopCD fixed", "LoopCD fixed Δ", "LoopCD adaptive",
           "LoopCD adaptive Δ")


def check_pins():
    found = {dist.metadata["Name"].lower().replace("_", "-"): dist.version for dist in distributions()}
    bad = {name: found.get(name, "missing") for name in PINS}
    bad = {name: ver for name, ver in bad.items() if ver.split("+")[0] != PINS[name]}
    if bad:
        raise RuntimeError(f"Package versions differ from PINS: {bad}; expected {PINS}")


def set_attr(obj, name, value):
    if not hasattr(obj, name):
        raise AttributeError(f"{type(obj).__name__} has no {name!r}; check the model code at the pinned revision")
    setattr(obj, name, value)


def write_json(path, value):
    temp = path.with_suffix(path.suffix + ".tmp")
    temp.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    temp.replace(path)


def plain(value):
    return json.loads(json.dumps(value))


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def broadcast(value):
    if torch.distributed.is_initialized():
        box = [value]
        torch.distributed.broadcast_object_list(box, src=0)
        return box[0]
    return value


def reduce(tensor):
    if torch.distributed.is_initialized():
        torch.distributed.all_reduce(tensor)
    return tensor


def rank0(state, fn):
    """Run fn on rank zero only; every rank raises together on failure, so no rank waits at a barrier."""
    error = None
    if state.is_main_process:
        try:
            fn()
        except Exception:
            error = traceback.format_exc()
    error = broadcast(error)
    if error:
        raise RuntimeError(f"Rank zero failed:\n{error}")


def span(a, b):
    return set(range(a, b + 1))


def first(out):
    return out[0] if isinstance(out, tuple) else out


def centred(n, w):
    # A centred run of w items out of n, numbered from 1; two candidate runs when n - w is odd.
    a = (n - w) // 2 + 1
    return [span(a, a + w - 1)] if (n - w) % 2 == 0 else [span(a, a + w - 1), span(a + 1, a + w)]


def schedules(cfg, B, picks):
    """One set of kept block layers per loop; the loop count is the number of sets."""
    R, full = cfg["loops"], span(1, B)
    out = {"baseline": [full] * R}
    if cfg["kind"] != "dense":
        for n in (3 * R // 4, R // 2, 1):
            out[f"loops{n}"] = [full] * n
        out["v1_odd"] = [set(range(1, B + 1, 2))] * R
        out["v1_even"] = [set(range(2, B + 1, 2))] * R
        (rows,), (cols,) = centred(R, R // 2), centred(B, B // 2)
        out["v2"] = [full - cols if k in rows else full for k in range(1, R + 1)]
        cuts = centred(B, B // 4)
        for tag, cut in zip(("",) if len(cuts) == 1 else ("a", "b"), cuts):
            out[f"v3{tag}"] = [full - cut] * R
        out["v4_pruned"] = [span(1, B // 2)] * R
        out["v5_pruned"] = [span(B - B // 4 + 1, B)] * R
        if cfg["kind"] == "ouro":
            (cut,) = cuts
            for k in range(1, R + 1):
                out[f"v3_loop{k}"] = [full - cut if i == k else full for i in range(1, R + 1)]
            out["v3_loops1"] = [full - cut]
    # picks: schedule prefix -> (pairs in removal order, {budget label: pairs removed}).
    for prefix, (ranking, budget) in (picks or {}).items():
        for pct, n in budget.items():
            if n > len(ranking):
                raise ValueError(f"{prefix}{pct}: budget {n} exceeds {len(ranking)} candidate pairs")
            gone = ranking[:n]
            out[f"{prefix}{pct}"] = [full - {l for l, k in gone if k == i} for i in range(1, R + 1)]
    return out


def rnd(x):
    return math.floor(x + 0.5)


def choices(scores, cfg, B, n_layers):
    """Removal orders and budgets per pruning criterion, from the saved calibration scores."""
    R, pairs = cfg["loops"], scores["pairs"]
    offset = cfg["window"][0] - 1 if cfg["kind"] == "retro" else 0

    def order(rows, field):
        return [(p["layer"], p["loop"]) for p in sorted(rows, key=lambda p: p[field])]

    # Taylor+ (Shortened LLaMA): model layers 1-4 and the last two are never candidates, in every loop.
    # For looped Qwen the window (16-19) lies inside that range, so nothing is excluded there.
    free = [p for p in pairs if 4 < p["layer"] + offset <= n_layers - 2]
    bi = [tuple(p) for p in scores["ranking"]]
    ppl, taylor = order(pairs, "ppl_rank"), order(free, "taylor_act_rank")
    twin = MODELS.get(cfg.get("twin"))
    if twin is None:
        budget = {pct: rnd(pct * B * R / 100) for pct in (10, 25, 50)}
        return {"sim": (bi, budget), "ppl": (ppl, budget), "taylor": (taylor, budget)}
    # Dense control: sim keeps the earlier rule (same number of runs as the twin); the others remove the same
    # share of all layer runs as the twin, whose total is its fixed layers plus window x loops.
    w = twin["window"][1] - twin["window"][0] + 1
    count = {pct: rnd(pct * w * twin["loops"] / 100) for pct in (10, 25, 50)}
    share = {pct: rnd(c * B / (B - w + w * twin["loops"])) for pct, c in count.items()}
    return {"sim": (bi, count), "bi": (bi, share), "ppl": (ppl, share), "taylor": (taylor, share)}


def unit_name(schedule, method):
    if method is None:
        return schedule
    # Full-depth names predate the pruning extension; keeping them reuses the existing records.
    return f"loopcd_{method}" if schedule == "baseline" else f"{schedule}+{method}"


def show(schedule, dense=False):
    for prefix, name in (("sim", "BI"), ("bi", "BI"), ("ppl", "PPL"), ("taylor", "Taylor+")):
        pct = schedule[len(prefix):]
        if schedule.startswith(prefix) and pct.isdigit():
            if not dense:
                return f"{name} {pct}%"
            rule = "same runs" if prefix == "sim" else "same share"
            return f"{name}, {rule} as looped {pct}%"
    return schedule


class Plan:
    """Schedules, layer applications and units (schedule, method, strength) of one model."""

    def __init__(self, cfg, B, picks=None):
        self.sched = schedules(cfg, B, picks)
        self.apps = {name: sum(map(len, keeps)) for name, keeps in self.sched.items()}
        if cfg["kind"] == "ouro" and B == 24:
            for name, apps in OLD_APPS.items():
                assert self.apps[name] == apps, name
        self.units = {name: (name, None, 0.0) for name in self.sched}
        if cfg["kind"] != "dense":
            for name, keeps in self.sched.items():
                if len(keeps) > 1:
                    for method, omega in OMEGA.items():
                        self.units[unit_name(name, method)] = (name, method, omega)
        self.ctl = {self.apps[name]: name for name in self.sched if name.startswith("loops")}

    def control(self, unit):
        # Full-stack loops at equal applications under the same method; one loop has no guided unit (z_1 = z_R).
        schedule, method, _ = self.units[unit]
        ctl = None if schedule == "baseline" or schedule.startswith("loops") else self.ctl.get(self.apps[schedule])
        if ctl is None:
            return None
        guided = unit_name(ctl, method)
        return guided if guided in self.units else ctl

    def spec(self, unit):
        schedule, method, omega = self.units[unit]
        return {"schedule": schedule, "keep": [sorted(k) for k in self.sched[schedule]], "method": method,
                "omega": omega}


class Gate(torch.nn.Module):
    """One block layer. The k-th call within a forward is loop k; a skipped call never reaches the layer.
    An optional probe receives each executed call's input and output (score phase only)."""

    def __init__(self, layer, idx):
        super().__init__()
        self.layer, self.idx = layer, idx
        self.keep, self.calls, self.ran, self.probe = (), 0, 0, None
        # Output structure of the real layer (0: tensor, n: n-tuple), learned from a full forward before skipping.
        self.form = None

    def __getattr__(self, name):
        # Native loops read layer attributes such as attention_type; forward them to the wrapped layer.
        try:
            return super().__getattr__(name)
        except AttributeError:
            if name == "layer":
                raise
            return getattr(self.layer, name)

    def forward(self, *args, **kwargs):
        loop = self.calls
        self.calls += 1
        if loop >= len(self.keep):
            raise RuntimeError(f"Layer called in loop {loop + 1}; the schedule has {len(self.keep)} loops")
        hidden = args[0] if args else kwargs["hidden_states"]
        if self.keep[loop]:
            self.ran += 1
            out = self.layer(*args, **kwargs)
            if isinstance(out, tuple):
                if any(item is not None for item in out[1:]):
                    raise RuntimeError("Layer returned extra outputs that a skipped layer cannot reproduce")
                self.form = len(out)
            else:
                self.form = 0
            if self.probe is not None:
                self.probe(self.idx, loop + 1, hidden, first(out))
            return out
        if self.form is None:
            raise RuntimeError("Layer output form unknown; run a full schedule before skipping layers")
        return hidden if self.form == 0 else (hidden,) + (None,) * (self.form - 1)


class Loop(torch.nn.Module):
    """Retrofit recurrence in place of the window layers: substeps u <- lerp(u, g(u), 1/K), g = gated window."""

    def __init__(self, gates, damping):
        super().__init__()
        self.gates, self.rate, self.steps = gates, 1.0 / damping, 0
        kinds = {getattr(gate.layer, "attention_type", None) for gate in gates}
        if len(kinds) != 1:
            raise RuntimeError(f"Window layers mix attention types {kinds}")
        # Qwen3Model selects each layer's mask by attention_type.
        self.attention_type = kinds.pop()
        self.states = self.kwargs = None

    def forward(self, hidden, **kwargs):
        u, states = hidden, []
        for _ in range(self.steps):
            h = u
            for gate in self.gates:
                h = first(gate(h, **kwargs))
            # (1 - 1/K) u + (1/K) g(u); lerp at weight 1 returns g(u) exactly, used by the native check.
            u = torch.lerp(u, h, self.rate)
            states.append(u)
        # Completed substeps and layer arguments, kept for the reference pass through the tail.
        self.states, self.kwargs = states, kwargs
        form = self.gates[0].form
        return u if not form else (u,) + (None,) * (form - 1)


class Recurrence:
    """Gates on the recurrent block; schedule switching; final and reference states; per-forward checks."""

    def __init__(self, model, cfg):
        self.model, self.kind = model, cfg["kind"]
        self.native = model.model.layers
        n = len(self.native)
        if n != model.config.num_hidden_layers:
            raise RuntimeError(f"{n} layers, config says {model.config.num_hidden_layers}")
        if self.kind == "retro":
            a, b = cfg["window"]
            self.gates = torch.nn.ModuleList(Gate(self.native[i - 1], i - a + 1) for i in range(a, b + 1))
            self.loop = Loop(self.gates, cfg["damping"])
            self.layers = torch.nn.ModuleList([*self.native[:a - 1], self.loop, *self.native[b:]])
            self.tail = list(self.native[b:])
        else:
            self.gates = torch.nn.ModuleList(Gate(layer, i) for i, layer in enumerate(self.native, 1))
            self.layers = self.gates
        # Applications outside the recurrent block, each run once per forward.
        self.fixed = n - len(self.gates)
        self.apps = None
        model.model.layers = self.layers
        model.model.register_forward_pre_hook(self._reset)
        model.model.register_forward_hook(self._check)

    def _reset(self, module, args):
        for gate in self.gates:
            gate.calls = gate.ran = 0

    def _check(self, module, args, output):
        if module.layers is not self.layers:
            return
        for gate in self.gates:
            if gate.calls != len(gate.keep) or gate.ran != sum(gate.keep):
                raise RuntimeError(f"Layer {gate.idx}: {gate.calls} calls, {gate.ran} runs; schedule {gate.keep}")
        ran = sum(gate.ran for gate in self.gates)
        if ran != self.apps:
            raise RuntimeError(f"{ran} layer applications; expected {self.apps}")

    def set(self, keeps, apps):
        loops, model = len(keeps), self.model
        if self.kind == "ouro":
            set_attr(model.config, "total_ut_steps", loops)
            set_attr(model.model, "total_ut_steps", loops)
            # Zero-based readout of the last completed loop; threshold selection disabled.
            for obj in (model.config, model):
                set_attr(obj, "early_exit_step", loops - 1)
                set_attr(obj, "early_exit_threshold", None)
        elif self.kind == "retro":
            self.loop.steps = loops
        elif loops != 1:
            raise ValueError("A dense stack runs once")
        for gate in self.gates:
            gate.keep = tuple(gate.idx in keep for keep in keeps)
        self.apps = apps

    def hidden(self, inp, loops):
        """Normalized final state and the normalized first-loop reference of one recurrent execution."""
        if self.kind == "ouro":
            # Completed loop states already include Ouro's per-loop norm.
            _, states, _ = self.model.model(input_ids=inp, use_cache=False)
            final, ref = states[-1], states[0]
        elif self.kind == "retro":
            final = self.model.model(input_ids=inp, use_cache=False).last_hidden_state
            states, h = self.loop.states, self.loop.states[0]
            # The reference continues from the first substep through the unchanged tail and the final norm.
            for layer in self.tail:
                h = first(layer(h, **self.loop.kwargs))
            ref = self.model.model.norm(h)
        else:
            raise ValueError("A dense stack has no loop reference")
        if len(states) != loops:
            raise RuntimeError(f"Expected {loops} completed loop states, received {len(states)}")
        return final, ref

    @contextmanager
    def unwrapped(self):
        self.model.model.layers = self.native
        try:
            yield
        finally:
            self.model.model.layers = self.layers


class SuiteLM(HFLM):
    """Unguided units keep HFLM's own call. Guided units contrast loops R and 1 of one recurrent execution."""

    def __init__(self, *args, **kwargs):
        self.guide = self.rec = None
        super().__init__(*args, **kwargs)

    @torch.no_grad()
    def _model_call(self, inps, attn_mask=None, labels=None):
        if self.guide is None:
            return super()._model_call(inps, attn_mask=attn_mask, labels=labels)
        if attn_mask is not None or labels is not None:
            raise ValueError("Guidance supports causal likelihood scoring only")
        method, omega, loops = self.guide
        final, ref = self.rec.hidden(inps, loops)
        head = self.model.lm_head
        logits = head(final).float()
        # Reference head in chunks; projections in BF16, contrast in FP32. Normalization happens later.
        for start in range(0, inps.shape[1], CHUNK):
            r = head(ref[:, start:start + CHUNK]).float()
            chunk = logits[:, start:start + CHUNK]
            if method == "fixed":
                # Same operations as ouro_suite.py, so imported Ouro-1.4B records reproduce bitwise.
                chunk.mul_(1.0 + omega).add_(r, alpha=-omega)
            else:
                # Margin of the unguided final prediction at each position; a small margin gives strong guidance.
                top = torch.softmax(chunk, dim=-1).topk(2, dim=-1).values
                chunk.addcmul_(chunk - r, omega * (1.0 - (top[..., :1] - top[..., 1:])))
        return logits


def use(lm, plan, unit):
    schedule, method, omega = plan.units[unit]
    keeps = plan.sched[schedule]
    lm.rec.set(keeps, plan.apps[schedule])
    lm.guide = None if method is None else (method, omega, len(keeps))


def load_lm(cfg, revision, device):
    kw = {}
    if cfg["kind"] == "ouro":
        config = AutoConfig.from_pretrained(cfg["repo"], revision=revision, trust_remote_code=True)
        # Optional field read at construction; defined so the strict attribute checks can set it.
        config.early_exit_step = cfg["loops"] - 1
        kw["config"] = config
    lm = SuiteLM(
        pretrained=cfg["repo"], revision=revision, trust_remote_code=cfg["kind"] == "ouro", backend="causal",
        device=str(device), batch_size=1, dtype="bfloat16", attn_implementation="sdpa", parallelize=False,
        add_bos_token=False, **kw,
    )
    set_attr(lm.model.config, "use_cache", False)
    lm.model.eval().requires_grad_(False)
    lm.rec = Recurrence(lm.model, cfg)
    return lm


@torch.no_grad()
def verify(lm, plan, inp):
    rec, model = lm.rec, lm.model
    use(lm, plan, "baseline")
    if rec.kind == "retro":
        # One substep at rate 1 is the unmodified model: the window runs once and lerp returns g(u) exactly.
        rate, rec.loop.rate = rec.loop.rate, 1.0
        rec.set([span(1, len(rec.gates))], len(rec.gates))
        try:
            gated = model(input_ids=inp).logits
        finally:
            rec.loop.rate = rate
    else:
        gated = model(input_ids=inp).logits
    with rec.unwrapped():
        native = model(input_ids=inp).logits
    if not torch.equal(gated, native):
        raise RuntimeError(f"Gated full schedule differs from native: {(gated - native).abs().max().item()}")
    for name, keeps in plan.sched.items():
        use(lm, plan, name)
        logits = model(input_ids=inp).logits
        if not torch.isfinite(logits).all():
            raise FloatingPointError(f"{name}: non-finite logits")
        if rec.kind != "dense":
            final, _ = rec.hidden(inp, len(keeps))
            if not torch.equal(logits.float(), model.lm_head(final).float()):
                raise RuntimeError(f"{name}: native readout is not the last completed loop")
    for unit, (schedule, method, _) in plan.units.items():
        if method is None:
            continue
        # At zero strength the guided path must return the native readout: same states, chunks and final head.
        use(lm, plan, unit)
        native = model(input_ids=inp).logits.float()
        lm.guide = (method, 0.0, len(plan.sched[schedule]))
        if not torch.equal(lm._model_call(inp), native):
            raise RuntimeError(f"{unit}: guided path at zero strength differs from the native readout")
        use(lm, plan, unit)
        if not torch.isfinite(lm._model_call(inp)).all():
            raise FloatingPointError(f"{unit}: non-finite guided logits")


def tokenize(tok, repo, conf, rev, split, field, sep, files=None):
    # Direct files are mapped to the requested split name; the parquet builder would otherwise call them train.
    data = load_dataset(repo, conf, split=split, revision=rev, data_files=None if files is None else {split: files})
    # No added special tokens, matching add_bos_token=False in scoring.
    ids = torch.tensor(tok(sep.join(data[field]), add_special_tokens=False).input_ids, dtype=torch.long)
    source = {"repo": repo, "config": conf, "revision": rev, "files": files, "split": split, "field": field,
              "join": sep}
    return ids, source, getattr(data, "_fingerprint", None)


def calibration(tok, args):
    repo, conf, split, field, sep = CALIB
    ids, source, fp = tokenize(tok, repo, conf, None, split, field, sep)
    if len(ids) < args.cal_len:
        raise ValueError("Calibration text shorter than one sequence")
    # Random windows of the concatenated training split; offsets are recorded with the scores.
    rnd = random.Random(args.seed)
    offs = [rnd.randrange(len(ids) - args.cal_len + 1) for _ in range(args.cal_size)]
    meta = {**source, "fingerprint": fp, "tokens": len(ids), "tokens_sha256": hashlib.sha256(ids.numpy().tobytes())
            .hexdigest(), "size": args.cal_size, "length": args.cal_len, "seed": args.seed, "offsets": offs}
    return ids, offs, meta


def grad_scores(lm, seq, n, B, R, args):
    """One full-schedule pass with gradients: BI and both Taylor forms. Scores use the unguided readout."""
    rec, dev = lm.rec, lm.device
    store = dev if args.taylor_device == "cuda" else torch.device("cpu")
    owned = [(gate.idx, p) for gate in rec.gates for p in gate.layer.parameters()]
    acc = [torch.zeros(p.shape, dtype=torch.float32, device=store) for _, p in owned]
    # [1 - cos sum, token count, sum g.y, sum g.(x - y)] per (layer, loop).
    sums = torch.zeros(4, B, R, dtype=torch.float64, device=dev)

    def probe(l, k, x, y):
        with torch.no_grad():
            sums[0, l - 1, k - 1] += (1.0 - F.cosine_similarity(x.float(), y.float(), dim=-1)).sum().double()
            sums[1, l - 1, k - 1] += x.shape[0] * x.shape[1]
        if y.requires_grad:
            yd, dd = y.detach(), (x - y).detach()

            def hook(g):
                with torch.no_grad():
                    g = g.float()
                    sums[2, l - 1, k - 1] += (g * yd.float()).sum().double()
                    sums[3, l - 1, k - 1] += (g * dd.float()).sum().double()

            y.register_hook(hook)

    for gate in rec.gates:
        gate.probe = probe
    for _, p in owned:
        p.requires_grad_(True)
    try:
        for i in tqdm(range(lm.rank, n, lm.world_size), desc="BI and Taylor", disable=lm.rank != 0):
            inp = seq(i)
            with torch.enable_grad():
                logits = lm.model(input_ids=inp, use_cache=False).logits
                F.cross_entropy(logits[0, :-1].float(), inp[0, 1:]).backward()
            del logits
            for a, (_, p) in zip(acc, owned):
                if p.grad is not None:
                    a += p.grad.to(store, torch.float32)
                    p.grad = None
    finally:
        for gate in rec.gates:
            gate.probe = None
        for _, p in owned:
            p.requires_grad_(False)
    # Gradients are summed over all sequences and ranks before |g * w|, as in LLM-Pruner / Shortened LLaMA.
    layer = torch.zeros(B, dtype=torch.float64, device=dev)
    for a, (l, p) in zip(acc, owned):
        a = reduce(a.to(dev))
        layer[l - 1] += (a * p.float()).abs().sum().double()
        del a
    reduce(sums)
    return {"sums": sums.tolist(), "layer": layer.tolist(), "sequences": n}


def drop_scores(lm, plan, seq, n, B, R, L, path, state):
    """Calibration NLL of the full schedule and of every single-pair removal; appended per rank, resumable."""
    done = set()
    for file in path.glob("drop_rank*.jsonl"):
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            done.add((tuple(row["pair"]) if row["pair"] else None, row["seq"]))
    state.wait_for_everyone()
    full, apps = plan.sched["baseline"], plan.apps["baseline"]
    targets = [None] + [(l, k) for k in range(1, R + 1) for l in range(1, B + 1)]
    lm.guide = None
    with (path / f"drop_rank{lm.rank}.jsonl").open("a", encoding="utf-8") as handle, torch.no_grad():
        for t in tqdm(targets, desc="PPL criterion", disable=lm.rank != 0):
            keeps = [set(keep) for keep in full]
            if t:
                keeps[t[1] - 1].discard(t[0])
            lm.rec.set(keeps, apps - (t is not None))
            todo = [i for i in range(n) if (t, i) not in done]
            for i in todo[lm.rank::lm.world_size]:
                inp = seq(i)
                logits = lm.model(input_ids=inp, use_cache=False).logits
                nll = F.cross_entropy(logits[0, :-1].float(), inp[0, 1:], reduction="sum").item()
                handle.write(json.dumps({"pair": t, "seq": i, "nll": nll, "n": L - 1}, allow_nan=False) + "\n")
                handle.flush()
    state.wait_for_everyone()


def build_scores(path, grad, meta, n, B, R, budget, ref_pairs):
    nll, cnt, seen = defaultdict(float), defaultdict(int), defaultdict(set)
    for file in sorted(path.glob("drop_rank*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = tuple(row["pair"]) if row["pair"] else None
            if row["seq"] in seen[key]:
                raise RuntimeError(f"Duplicate calibration record {key}, {row['seq']}")
            seen[key].add(row["seq"])
            nll[key] += row["nll"]
            cnt[key] += row["n"]
    pairs = [(l, k) for k in range(1, R + 1) for l in range(1, B + 1)]
    if any(len(seen[key]) != n for key in [None, *pairs]):
        raise RuntimeError("PPL criterion incomplete; rerun --phase score with --resume")
    ppl = {key: math.exp(nll[key] / cnt[key]) for key in [None, *pairs]}
    s = grad["sums"]
    rows = [{
        "layer": l, "loop": k, "bi": s[0][l - 1][k - 1] / s[1][l - 1][k - 1], "ppl": ppl[(l, k)],
        "ppl_delta": ppl[(l, k)] - ppl[None], "taylor_act": abs(s[2][l - 1][k - 1]),
        "taylor_skip": s[3][l - 1][k - 1], "taylor_layer": grad["layer"][l - 1],
    } for l, k in pairs]
    # Rank 1 = least important under that criterion (removed first). Ties: earlier loop, then lower layer.
    for field, fn in (("bi", float), ("ppl", float), ("taylor_act", float), ("taylor_skip", abs)):
        order = sorted(range(len(rows)), key=lambda i: (fn(rows[i][field]), rows[i]["loop"], rows[i]["layer"]))
        for r, i in enumerate(order, 1):
            rows[i][f"{field}_rank"] = r
    ranking = [[rows[i]["layer"], rows[i]["loop"]] for i in sorted(range(len(rows)), key=lambda i: rows[i]["bi_rank"])]
    bi = {(row["layer"], row["loop"]): row["bi"] for row in rows}
    layer_order = sorted(range(B), key=lambda i: (grad["layer"][i], i))
    budgets = {}
    for pct, m in budget.items():
        budgets[str(pct)] = {
            "pairs_removed": m, "reference_pairs": ref_pairs, "fraction_of_reference": m / ref_pairs,
            "recurrent_apps": B * R - m, "removed_in_order": ranking[:m],
            "bi_last_removed": bi[tuple(ranking[m - 1])] if m else None,
            "bi_first_kept": bi[tuple(ranking[m])] if m < len(ranking) else None,
        }
    return {
        "criterion": "BI = 1 - mean cosine(layer input, layer output) per (layer, loop), lowest removed first",
        "notes": [
            "Scores from one-shot calibration on the full schedule; budgets share one BI ranking.",
            "Taylor+ heuristic of Shortened LLaMA (keep first and last blocks) is not applied; scores only.",
            "taylor_layer sums |dL/dW * W| over shared weights, so it is one value per layer for every loop.",
            "taylor_skip = sum dL/dy * (x - y): first-order loss change if the pair is skipped; ranked by abs.",
        ],
        "calibration": meta, "full_ppl": ppl[None], "pairs": rows, "ranking": ranking,
        "taylor_layer_rank": {str(i + 1): r for r, i in enumerate(layer_order, 1)}, "budgets": budgets,
    }


def run_scores(args, lm, plan, cal, budget, ref_pairs, state):
    path = args.out / "scores"
    if (path / "scores.json").is_file():
        return json.loads((path / "scores.json").read_text(encoding="utf-8"))
    ids, offs, meta = cal
    B, R, L = len(lm.rec.gates), len(plan.sched["baseline"]), args.cal_len

    def seq(i):
        return ids[offs[i]:offs[i] + L][None].to(lm.device)

    def prepare():
        path.mkdir(parents=True, exist_ok=True)
        repair(path.glob("drop_rank*.jsonl"))

    rank0(state, prepare)
    use(lm, plan, "baseline")
    if not (path / "grad.json").is_file():
        grad = grad_scores(lm, seq, len(offs), B, R, args)
        rank0(state, lambda: write_json(path / "grad.json", grad))
    drop_scores(lm, plan, seq, len(offs), B, R, L, path, state)
    grad = json.loads((path / "grad.json").read_text(encoding="utf-8"))
    rank0(state, lambda: write_json(path / "scores.json",
                                    build_scores(path, grad, meta, len(offs), B, R, budget, ref_pairs)))
    return json.loads((path / "scores.json").read_text(encoding="utf-8"))


def leaves(tree):
    """Leaf tasks of a benchmark; MMLU is a nested group of subject tasks."""
    if isinstance(tree, dict):
        for item in tree.values():
            yield from leaves(item)
    elif isinstance(tree, (list, tuple)):
        for item in tree:
            yield from leaves(item)
    elif hasattr(tree, "construct_requests") and hasattr(tree, "process_results"):
        yield tree


def load_bench(name, seed, shots):
    # Same seeding order as simple_evaluate, then each leaf's full split exactly as a single rank builds it.
    tasks = {task.config.task: task for task in leaves(get_task_dict([name]))}
    if not tasks:
        raise RuntimeError(f"No leaf tasks loaded for {name}")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    docs = {}
    for leaf, task in sorted(tasks.items()):
        task.set_config("num_fewshot", shots)
        task.set_fewshot_seed(seed)
        task.build_all_requests(limit=None, rank=0, world_size=1)
        grouped = defaultdict(list)
        for inst in task.instances:
            if inst.request_type != "loglikelihood":
                raise ValueError(f"{leaf}: expected likelihood requests, got {inst.request_type}")
            grouped[inst.doc_id].append(inst)
        for doc_id, insts in sorted(grouped.items()):
            docs[(leaf, doc_id)] = sorted(insts, key=lambda inst: inst.idx)
    return tasks, docs


def score_doc(lm, task, insts):
    start = time.perf_counter()
    resps = [(float(ll), bool(greedy)) for ll, greedy in lm.loglikelihood(insts, disable_tqdm=True)]
    res = task.process_results(insts[0].doc, resps)
    return {
        "leaf": task.config.task, "doc_id": insts[0].doc_id, **{m: float(res[m]) for m in METRICS if m in res},
        "ll": [ll for ll, _ in resps], "greedy": [greedy for _, greedy in resps],
        "seconds": time.perf_counter() - start,
    }


def score_win(lm, name, tokens, win, L):
    # Non-overlapping window; L - 1 next-token predictions inside it, logits in FP32.
    start = time.perf_counter()
    inp = tokens[win * L:(win + 1) * L][None].to(lm.device)
    logits = lm._model_call(inp).float()
    nll = F.cross_entropy(logits[0, :-1], inp[0, 1:], reduction="sum").item()
    return {"leaf": name, "doc_id": win, "nll": nll, "n": L - 1, "seconds": time.perf_counter() - start}


def read_done(path, bench):
    # Records from ouro_pruning_loopcd.py have no leaf field; their leaf is the benchmark itself.
    rows = {}
    for file in sorted(path.glob("rank*.jsonl")):
        for line in file.read_text(encoding="utf-8").splitlines():
            row = json.loads(line)
            key = (row.get("leaf", bench), row["doc_id"])
            if key in rows:
                raise RuntimeError(f"Duplicate record {key} in {path}")
            rows[key] = row
    return rows


def repair(files):
    # An interrupted append can leave only a partial final line; keep complete lines.
    for file in files:
        text = file.read_text(encoding="utf-8")
        keep = text[: text.rfind("\n") + 1]
        if keep != text:
            temp = file.with_suffix(".tmp")
            temp.write_text(keep, encoding="utf-8")
            temp.replace(file)


def check_specs(bdir, plan, units):
    for unit in units:
        path = bdir / "variants" / unit
        path.mkdir(parents=True, exist_ok=True)
        if not (path / "spec.json").is_file():
            write_json(path / "spec.json", plan.spec(unit))
    for path in sorted((bdir / "variants").iterdir()):
        if path.name not in plan.units:
            raise ValueError(f"Unknown unit directory {path}")
        if json.loads((path / "spec.json").read_text(encoding="utf-8")) != plain(plan.spec(path.name)):
            raise ValueError(f"{path}: spec.json differs from this run's unit definition")


def reproduce(lm, plan, bdir, items, bench, scorer):
    # Guards stored records against code drift: one record per finished unit must rescore exactly.
    allowed, bad = set(items), []
    for path in sorted((bdir / "variants").iterdir()):
        done = read_done(path, bench)
        outside = [key for key in done if key not in allowed]
        if outside:
            raise ValueError(f"{path}: {len(outside)} records outside this run's items, e.g. {outside[:3]}")
        if not done:
            continue
        key = min(done)
        use(lm, plan, path.name)
        row, old = scorer(key), done[key]
        if any(row[f] != old.get(f) for f in ("ll", "nll", *METRICS) if f in row):
            bad.append(path.name)
    if bad:
        raise RuntimeError(f"{bench}: stored records no longer reproduce for {bad}; use a new --out directory")


def import_units(src, bdir, tconf, ident, plan):
    old = json.loads((src / "config.json").read_text(encoding="utf-8"))
    diff = [key for key in ident if old.get(key) != tconf[key]]
    if diff:
        raise ValueError(f"--import-units {src}: benchmark settings differ in {diff}")
    # Only units this run defines identically are copied; dropped schedules such as v4_once stay behind.
    for path in sorted((src / "variants").iterdir()):
        spec = path / "spec.json"
        if path.name in plan.units and spec.is_file() and json.loads(spec.read_text()) == plain(plan.spec(path.name)):
            shutil.copytree(path, bdir / "variants" / path.name)


def setup_bench(args, lm, plan, units, bench, bdir, tconf, ident, items, scorer):
    if (bdir / "config.json").is_file():
        saved = json.loads((bdir / "config.json").read_text(encoding="utf-8"))
        diff = [key for key in ident if saved.get(key) != tconf[key]]
        if diff:
            raise ValueError(f"{bench}: resume refused; settings differ in {diff}")
    else:
        if bdir.exists():
            raise FileExistsError(f"{bdir} exists without config.json, from an interrupted setup; remove it")
        bdir.mkdir(parents=True)
        src = None if args.import_units is None else args.import_units / "tasks" / bench
        if src is not None and (src / "config.json").is_file():
            import_units(src, bdir, tconf, ident, plan)
        write_json(bdir / "config.json", tconf)
    repair(bdir.glob("variants/*/rank*.jsonl"))
    check_specs(bdir, plan, units)
    reproduce(lm, plan, bdir, items, bench, scorer)


def mcnemar(gain, loss):
    # Exact two-sided binomial test on the questions that changed.
    n = gain + loss
    if n == 0:
        return 1.0
    return min(1.0, 2 * sum(math.comb(n, k) for k in range(min(gain, loss) + 1)) / 2**n)


def holm(ps):
    order, out, run = sorted(range(len(ps)), key=ps.__getitem__), [None] * len(ps), 0.0
    for i, j in enumerate(order):
        run = max(run, min(1.0, (len(ps) - i) * ps[j]))
        out[j] = run
    return out


def ranges(keep):
    parts = []
    for layer in sorted(keep):
        if parts and layer == parts[-1][1] + 1:
            parts[-1][1] = layer
        else:
            parts.append([layer, layer])
    return ",".join(f"{a}-{b}" if a < b else str(a) for a, b in parts)


def bench_report(bench, bdir, items, plan):
    """Per-unit scores for complete units. MC: McNemar p raw and Holm per family (vs base / own / control),
    main metric only. Perplexity: no p-values."""
    keys, n, ppl = set(items), len(items), bench in PPLS
    rows = {u: read_done(bdir / "variants" / u, bench) for u in plan.units if (bdir / "variants" / u).is_dir()}
    rows = {u: done for u, done in rows.items() if set(done) == keys}
    if "baseline" not in rows:
        return None
    if ppl:
        vals = {u: math.exp(sum(d[k]["nll"] for k in items) / sum(d[k]["n"] for k in items)) for u, d in rows.items()}
        metrics = []
    else:
        metrics = [m for m in METRICS if all(m in row for row in rows["baseline"].values())]
        vals = {u: {m: np.array([d[k][m] for k in items]) for m in metrics} for u, d in rows.items()}
    table = {}
    for unit, done in rows.items():
        schedule, method, omega = plan.units[unit]
        keeps = plan.sched[schedule]
        refs = {"base": "baseline", "own": schedule if method else None, "control": plan.control(unit)}
        refs = {tag: ref if ref != unit and ref in vals else None for tag, ref in refs.items()}
        item = {"unit": unit, "schedule": schedule, "method": method or "unguided", "omega": omega,
                "loops": len(keeps), "apps": plan.apps[schedule], "own": refs["own"], "control": refs["control"],
                "layers": " | ".join(f"L{i}:{ranges(k)}" for i, k in enumerate(keeps, 1)), "n": n}
        if ppl:
            item["ppl"] = vals[unit]
            for tag, ref in refs.items():
                item[f"ppl_vs_{tag}"] = vals[unit] - vals[ref] if ref else None
        for m in metrics:
            v = vals[unit][m]
            item[m] = 100.0 * v.mean()
            item[f"{m}_se"] = 100.0 * v.std(ddof=1) / math.sqrt(n) if n > 1 else 0.0
            item[f"{m}_correct"] = int(v.sum())
            for tag, ref in refs.items():
                r = vals[ref][m] if ref else None
                gain = int(((r == 0) & (v == 1)).sum()) if ref else None
                loss = int(((r == 1) & (v == 0)).sum()) if ref else None
                item[f"{m}_vs_{tag}_pp"] = 100.0 * (v - r).mean() if ref else None
                item[f"{m}_vs_{tag}_corrected"] = gain
                item[f"{m}_vs_{tag}_lost"] = loss
                item[f"{m}_vs_{tag}_p"] = mcnemar(gain, loss) if ref else None
        # Summed per-item scoring time across ranks and sessions; not a measured speedup.
        item["scoring_gpu_seconds"] = sum(done[k]["seconds"] for k in items)
        table[unit] = item
    if not ppl:
        m = TASKS[bench][3]
        for tag in ("base", "own", "control"):
            family = [u for u in table if table[u].get(f"{m}_vs_{tag}_p") is not None]
            for u, p in zip(family, holm([table[u][f"{m}_vs_{tag}_p"] for u in family])):
                table[u][f"{m}_vs_{tag}_p_holm"] = p
    write_json(bdir / "report.json", {"task": bench, "n": n, "metrics": metrics, "units": list(table.values())})
    fields = list(dict.fromkeys(key for item in table.values() for key in item))
    with (bdir / "report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fields, restval="")
        writer.writeheader()
        writer.writerows(table.values())
    return table


def suite_report(args, plan, rec, benches):
    res = {}
    for bench in benches:
        bdir = args.out / "tasks" / bench
        if (bdir / "config.json").is_file():
            items = [tuple(k) for k in json.loads((bdir / "config.json").read_text(encoding="utf-8"))["items"]]
            table = bench_report(bench, bdir, items, plan)
            if table:
                res[bench] = table

    def apps(s):
        return str(plan.apps[s]) if not rec.fixed else f"{plan.apps[s]} ({plan.apps[s] + rec.fixed})"

    rows, means = [], defaultdict(list)
    for bench, table in res.items():
        ppl = bench in PPLS

        def val(unit):
            if unit not in table:
                return None
            item = table[unit]
            # MC scores from exact correct counts, so every delta is an exact count difference.
            return item["ppl"] if ppl else 100.0 * item[f"{TASKS[bench][3]}_correct"] / item["n"]

        label = f"{PPLS[bench][0]} PPL (lower is better)" if ppl else TASKS[bench][0]
        for s in plan.sched:
            if s == "baseline":
                continue
            cells = []
            for ref, unit in (("baseline", s), ("loopcd_fixed", unit_name(s, "fixed")),
                              ("loopcd_adaptive", unit_name(s, "adaptive"))):
                b, a = val(ref), val(unit)
                cells += [b, a - b if a is not None and b is not None else None]
            rows.append([label, show(s, rec.kind == "dense"), apps(s), *cells])
            if not ppl:
                means[s].append(cells)
    for s, cells in means.items():
        if len(cells) == len(TASKS):
            cols = [None if any(c[i] is None for c in cells) else float(np.mean([c[i] for c in cells]))
                    for i in range(6)]
            rows.append([f"Mean ({len(TASKS)} tasks)", show(s, rec.kind == "dense"), apps(s), *cols])

    def fmt(v, i):
        return "-" if v is None else (f"{v:+.2f}" if i % 2 else f"{v:.2f}")

    text = [[*r[:3], *(fmt(v, i) for i, v in enumerate(r[3:]))] for r in rows]
    with (args.out / "report.csv").open("w", encoding="utf-8", newline="") as handle:
        writer = csv.writer(handle)
        writer.writerow(COLUMNS)
        writer.writerows(text)
    md = ["| " + " | ".join(COLUMNS) + " |", "|---|---|" + "---:|" * 7, *("| " + " | ".join(r) + " |" for r in text)]
    (args.out / "report.md").write_text("\n".join(md) + "\n", encoding="utf-8")
    write_json(args.out / "report.json", {"columns": COLUMNS, "rows": rows, "benchmarks": list(res),
                                          "full_suite": set(TASKS) <= set(res) and args.subset is None})
    print("\n".join(md))
    # The paper comparison is meaningful only on the full test split.
    if args.model in PAPER_ARC and "arc_challenge" in res and args.subset is None:
        table = res["arc_challenge"]
        ours = [f"{table[u]['acc_norm']:.2f}" if u in table else "-" for u in ("baseline", "loopcd_fixed",
                                                                                "loopcd_adaptive")]
        print(f"ARC-C acc_norm (unguided, fixed, adaptive): ours {', '.join(ours)}; paper {PAPER_ARC[args.model]}")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--model", required=True, choices=tuple(MODELS))
    parser.add_argument("--revision", help="Checkpoint commit; default: pinned for Ouro models, else main resolved")
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true", help="Continue or extend a run in --out")
    parser.add_argument("--phase", choices=("all", "score", "eval"), default="all")
    parser.add_argument("--tasks", nargs="+", choices=(*TASKS, *PPLS), default=[*TASKS, *PPLS])
    parser.add_argument("--units", nargs="+", default=["all"], help=f"Unit names or groups {tuple(GROUPS)}")
    parser.add_argument("--subset", type=int, help="Seeded random items per benchmark; prompts match full runs")
    parser.add_argument("--import-units", type=Path, help="Ouro-1.4B run of ouro_suite.py to copy units from")
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--cal-size", type=int, default=128)
    parser.add_argument("--cal-len", type=int, default=2048)
    parser.add_argument("--ppl-len", type=int, default=128, help="Perplexity window; part of each set's identity")
    parser.add_argument("--taylor-device", choices=("cuda", "cpu"), default="cuda",
                        help="Where FP32 gradient sums live; cpu for the 8B dense model if GPU memory is short")
    args = parser.parse_args()
    if args.subset is not None and args.subset < 1:
        parser.error("--subset must be positive")
    if min(args.cal_size, args.cal_len, args.ppl_len) < 2:
        parser.error("Calibration and perplexity sizes must be at least 2")
    if args.import_units is not None and args.model != "ouro-1.4b":
        parser.error("--import-units applies to ouro-1.4b only")
    args.tasks = [t for t in (*TASKS, *PPLS) if t in args.tasks]
    return args


def main():
    args = parse_args()
    check_pins()
    cfg = MODELS[args.model]
    # Checked on every rank before the process group forms, so rank zero cannot create --out first.
    if args.out.exists() and not args.resume:
        raise FileExistsError(f"{args.out} exists; use --resume or a new directory")
    if args.resume and not (args.out / "config.json").is_file():
        raise FileNotFoundError(f"No config.json in {args.out} to resume")
    state = PartialState(timeout=timedelta(hours=6))
    rank, world = state.process_index, state.num_processes
    device = torch.device("cuda", state.local_process_index)
    torch.cuda.set_device(device)
    set_seed(args.seed)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False

    saved = json.loads((args.out / "config.json").read_text(encoding="utf-8")) if args.resume else None
    if saved is not None:
        revision = saved["revision"]
    else:
        revision = None
        if rank == 0:
            revision = HfApi().model_info(cfg["repo"], revision=args.revision or cfg["revision"] or "main").sha
        revision = broadcast(revision)
    config = plain({
        "model": args.model, "repo": cfg["repo"], "revision": revision, "kind": cfg["kind"], "loops": cfg["loops"],
        "window": cfg.get("window"), "damping": cfg.get("damping"), "omega": OMEGA, "seed": args.seed,
        "dtype": "bfloat16", "attention": "sdpa", "batch_size": 1, "add_bos_token": False, "pins": PINS,
        "calib": {"source": CALIB, "size": args.cal_size, "length": args.cal_len, "seed": args.seed},
    })
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if saved is not None:
        diff = [key for key in IDENTITY if config.get(key) != saved.get(key)]
        if diff:
            raise ValueError(f"Resume refused; run settings differ in {diff}")
    elif rank == 0:
        args.out.mkdir(parents=True)
        write_json(args.out / "config.json", {**config, "script_sha256": sha})
    if args.import_units is not None:
        old = json.loads((args.import_units / "config.json").read_text(encoding="utf-8"))
        expect = {"model": cfg["repo"], "revision": revision, "seed": args.seed, "dtype": "bfloat16",
                  "attention": "sdpa", "batch_size": 1, "add_bos_token": False, "pins": PINS}
        diff = [key for key, value in expect.items() if old.get(key) != value]
        if diff:
            raise ValueError(f"--import-units {args.import_units} differs in {diff}")
    state.wait_for_everyone()

    with state.main_process_first():
        snapshot_download(cfg["repo"], revision=revision)
    lm = load_lm(cfg, revision, device)
    if lm.rank != rank or lm.world_size != world:
        raise RuntimeError("The harness did not initialize distributed evaluation correctly")
    if lm.max_length < max(args.cal_len, args.ppl_len):
        raise ValueError(f"Context {lm.max_length} is shorter than the calibration or perplexity window")
    rec = lm.rec
    B, R = len(rec.gates), cfg["loops"]
    twin = MODELS.get(cfg.get("twin"))
    # Dense controls remove as many applications as the looped twin's budgets.
    ref_pairs = (twin["window"][1] - twin["window"][0] + 1) * twin["loops"] if twin else B * R
    budget = {pct: math.floor(pct * ref_pairs / 100 + 0.5) for pct in (10, 25, 50)}
    if rank == 0:
        gpu = torch.cuda.get_device_properties(device)
        session = args.out / "sessions" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        session.parent.mkdir(exist_ok=True)
        write_json(session, {
            "command": sys.argv, "world_size": world, "gpu": gpu.name, "cuda": torch.version.cuda,
            "script_sha256": sha, "phase": args.phase, "tasks": args.tasks, "units": args.units,
            "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
        })

    with state.main_process_first():
        cal = calibration(lm.tokenizer, args)
    probe = cal[0][:512][None].to(device)
    plan = Plan(cfg, B)
    verify(lm, plan, probe)
    scores = None
    if args.phase in ("all", "score"):
        scores = run_scores(args, lm, plan, cal, budget, ref_pairs, state)
    elif (args.out / "scores" / "scores.json").is_file():
        scores = json.loads((args.out / "scores" / "scores.json").read_text(encoding="utf-8"))
    if args.phase == "score":
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        return
    if scores is not None:
        plan = Plan(cfg, B, choices(scores, cfg, B, len(rec.native)))
        verify(lm, plan, probe)
        # Removed (layer, loop) pairs of every score-based schedule, for reference next to scores.json.
        removed = {name: [[l, k] for k, keep in enumerate(keeps, 1) for l in range(1, B + 1) if l not in keep]
                   for name, keeps in plan.sched.items() if name[:1] in "sbpt" and name[-1].isdigit()}
        rank0(state, lambda: write_json(args.out / "scores" / "selections.json", removed))

    chosen = set()
    for name in args.units:
        if name in GROUPS:
            chosen |= {u for u, (s, _, _) in plan.units.items() if GROUPS[name](s)}
        elif name in plan.units:
            chosen.add(name)
        else:
            raise ValueError(f"Unknown unit or group {name!r}; similarity units need --phase score first")
    # The unguided baseline is required: every delta uses it.
    units = [u for u in plan.units if u in chosen | {"baseline"}]

    for bench in args.tasks:
        if bench in TASKS:
            shots = TASKS[bench][1] if cfg["kind"] == "ouro" else TASKS[bench][2]
            with state.main_process_first():
                tasks, docs = load_bench(bench, args.seed, shots)
            items = list(docs)

            def scorer(key):
                return score_doc(lm, tasks[key[0]], docs[key])

            ident = TASK_IDENTITY
            extra = {"shots": shots, "leaves": sorted(tasks), "fingerprints": {
                leaf: {split: getattr(data, "_fingerprint", None) for split, data in task.dataset.items()}
                for leaf, task in sorted(tasks.items())}}
        else:
            label, repo, conf, rev, field, sep = PPLS[bench]
            with state.main_process_first():
                tokens, source, fp = tokenize(lm.tokenizer, repo, conf, rev, "test", field, sep, PPL_FILES.get(bench))
            items = [(bench, i) for i in range(len(tokens) // args.ppl_len)]

            def scorer(key):
                return score_win(lm, bench, tokens, key[1], args.ppl_len)

            ident = PPL_IDENTITY
            extra = {"source": source, "length": args.ppl_len, "fingerprint": fp,
                     "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}
        if args.subset is not None:
            if args.subset > len(items):
                raise ValueError(f"--subset exceeds the {len(items)} items of {bench}")
            # Drawn after the full prompt set is built, so few-shot contexts equal those of the full run.
            items = sorted(random.Random(args.seed).sample(items, args.subset))
        bdir = args.out / "tasks" / bench
        tconf = plain({"task": bench, "subset": args.subset, "n_items": len(items),
                       "items_sha256": digest([list(key) for key in items]), "items": [list(key) for key in items],
                       **extra})
        rank0(state, lambda: setup_bench(args, lm, plan, units, bench, bdir, tconf, ident, items, scorer))
        state.wait_for_everyone()

        for unit in units:
            path = bdir / "variants" / unit
            done = read_done(path, bench)
            todo = [key for key in items if key not in done]
            mine = todo[rank::world]
            # Every rank must read the stored records before any rank appends new ones; otherwise a rank
            # that reads late sees a shorter todo list, its share shifts, and items are scored twice or never.
            state.wait_for_everyone()
            use(lm, plan, unit)
            if mine:
                with (path / f"rank{rank}.jsonl").open("a", encoding="utf-8") as handle:
                    label = TASKS[bench][0] if bench in TASKS else PPLS[bench][0]
                    for key in tqdm(mine, desc=f"{label} {unit} ({len(todo)} left)", disable=rank != 0):
                        handle.write(json.dumps(scorer(key), allow_nan=False) + "\n")
                        handle.flush()
            state.wait_for_everyone()
        if rank == 0:
            bench_report(bench, bdir, items, plan)
        if bench in TASKS:
            del tasks, docs

    state.wait_for_everyone()
    if rank == 0:
        suite_report(args, plan, rec, args.tasks)
        print(f"Saved: {args.out.resolve()}", flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
