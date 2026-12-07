#!/usr/bin/env python3
# SPDX-FileCopyrightText: 2026 CoreWeave, Inc.
# SPDX-License-Identifier: Apache-2.0
# SPDX-PackageName: looped_language_models

"""Pruning and LoopCD for Huginn-0125 (tomg-group-umd/huginn-0125). Reuses looped_suite.py from the same directory.

Model: 2-layer prelude, 4-layer core run R = 32 times, 2-layer coda. Loop k: s_k = core(adapter([s_{k-1}, e])), with
e the prelude output and s_0 truncated-normal noise. Readout: ln_f, coda, ln_f, head (ln_f is used twice, as in the
original forward). Pruning stays inside the core; prelude, adapter and coda never change. Removing a loop removes its
adapter step; cutting a layer keeps it. "Apps" counts core layer runs; brackets add the 4 prelude and coda layers.

Noise: s_0 is drawn on CPU in 128-row chunks, each chunk from its own seed, so a longer sequence extends a shorter one
position by position. Seed: the benchmark document (every candidate of a question shares it), else the input tokens
(calibration, perplexity windows, checks). Same truncation and scale as RavenForCausalLM.initialize_state.

Schedules: those of looped_suite.py (loops24, loops16, loops1, v1-v5, v3a/v3b, sim/ppl/taylor{10,25,50}), plus loops8
and v3a_q{1..4} (v3a removal in loops 8q-7..8q only). loops16 and its LoopCD units are the paper's R = 16 setting.
LoopCD: fixed 0.5, adaptive cap 0.5 (Table A4); reference = state after the first update, through the readout.
Taylor+: pairs (layer 1, loop 1) and (layer 2, loop 1) are never candidates: model layers 3-4 in execution order;
layers 1-2 are the prelude and the last two the coda, which are never pruned.
Shots: zero for all seven benchmarks (Table A2). Calibration and perplexity windows never get BOS; --bos sets it for
benchmark prompts only.

Checks: gated full schedule == original forward with the same s_0 bitwise; every schedule's readout is its last loop;
zero-strength LoopCD == unguided readout bitwise; each forward runs the scheduled calls and applications.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import OrderedDict
from contextlib import contextmanager
from datetime import datetime, timedelta, timezone
from importlib.metadata import distributions
from pathlib import Path
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import looped_suite as ls  # noqa: E402

import torch  # noqa: E402
from accelerate import PartialState  # noqa: E402
from torch.utils.checkpoint import checkpoint  # noqa: E402
from huggingface_hub import HfApi, snapshot_download  # noqa: E402
from transformers import set_seed  # noqa: E402


REPO, REV, MAXLEN = "tomg-group-umd/huginn-0125", "bb6621b65e90b6a4b9b29ef88dc83866d450470c", 4096
CFG = {"kind": "huginn", "repo": REPO, "revision": REV, "loops": 32}
OMEGA = {"fixed": 0.5, "adaptive": 0.5}
ROWS, CACHE = 128, 64  # noise chunk rows; initial states kept per rank
PROTECT = {(1, 1), (2, 1)}
# Paper ARC-C acc_norm: R = 32 unguided, fixed, adaptive; R = 16 (= loops16 here) the same.
PAPER = {"baseline": 37.63, "loopcd_fixed": 39.51, "loopcd_adaptive": 39.42,
         "loops16": 37.63, "loops16+fixed": 39.76, "loops16+adaptive": 39.33}
IDENTITY = (*ls.IDENTITY, "noise", "protect", "smoke")
# --smoke: items per benchmark, calibration sequences and length. Calibration enters the identity, so a smoke run
# can never be resumed as a full run or the reverse.
SMOKE = {"subset": 8, "cal_size": 8, "cal_len": 256}
GROUPS = {**ls.GROUPS, "hand": lambda s: s[:2] in ("v1", "v2", "v3", "v4", "v5") and "_q" not in s,
          "control": lambda s: "_q" in s}
ls.OMEGA = OMEGA
ls.MODELS["huginn"] = CFG
_schedules = ls.schedules


def schedules(cfg, B, picks):
    out = _schedules(cfg, B, picks)
    if cfg["kind"] == "huginn":
        R, full = cfg["loops"], ls.span(1, B)
        out["loops8"] = [full] * (R // 4)
        cut, n = full - out["v3a"][0], R // 4
        for q in range(1, 5):
            out[f"v3a_q{q}"] = [full - cut if n * (q - 1) < k <= n * q else full for k in range(1, R + 1)]
    return out


ls.schedules = schedules


def seed_of(text):
    return int(hashlib.sha256(text.encode() if isinstance(text, str) else text).hexdigest()[:15], 16)


class Huginn(torch.nn.Module):
    """Gated recurrence of RavenForCausalLM with seeded initial states; native=True runs the original forward."""

    def __init__(self, raven):
        super().__init__()
        self.raven, self.lm_head, self.config = raven, raven.lm_head, raven.config
        self.gates = torch.nn.ModuleList(ls.Gate(b, i) for i, b in enumerate(raven.transformer.core_block, 1))
        self.std, self.scale = raven.config.init_values["std"], raven.emb_scale
        self.loops, self.apps, self.native, self.seed, self.cache = 0, None, False, None, OrderedDict()
        self.seen = set()

    def chunk(self, seed, c):
        g = torch.Generator().manual_seed(seed_of(f"{seed}:{c}"))
        t = torch.empty(ROWS, self.config.n_embd, dtype=torch.float32)
        return torch.nn.init.trunc_normal_(t, mean=0.0, std=self.std, a=-3 * self.std, b=3 * self.std, generator=g)

    def state(self, ids):
        if ids.shape[0] != 1:
            raise ValueError("Initial states are seeded per sequence; batch size must be 1")
        S = ids.shape[1]
        seed = self.seed if self.seed is not None else seed_of(ids.cpu().numpy().tobytes())
        s = self.cache.get(seed)
        if s is None or s.shape[0] < S:
            s = torch.cat([self.chunk(seed, c) for c in range(-(-S // ROWS))]) * self.scale
            self.cache[seed] = s = s.to(ids.device, self.lm_head.weight.dtype)
        self.cache.move_to_end(seed)
        while len(self.cache) > CACHE:
            self.cache.popitem(last=False)
        return s[None, :S]

    def loop(self, s, e, f, k):
        """Loop k (from 0) through the gated core. The backward recomputation of a checkpointed loop calls this again;
        that second call must not count calls or feed probes, so only the first call per forward does."""
        first = k not in self.seen
        self.seen.add(k)
        x = self.raven.transformer.adapter(torch.cat([s, e], dim=-1))
        for g in self.gates:
            if first:
                g.calls += 1
            if not g.keep[k]:
                continue
            y = g.layer(x, f, 0)
            if first:
                g.ran += 1
                if g.probe is not None:
                    g.probe(g.idx, k + 1, x, y)
            x = y
        return x

    def run(self, ids):
        """Completed loop states s_1..s_R."""
        r, t = self.raven, self.raven.transformer
        f = r.freqs_cis[:, :ids.shape[1]]
        e = t.wte(ids) * r.emb_scale
        for b in t.prelude:
            e = b(e, f, 0)
        s, states, self.seen = self.state(ids), [], set()
        for g in self.gates:
            g.calls = g.ran = 0
        # With gradients (Taylor pass only), each loop is checkpointed: 128 stored layer activations at 2,048 tokens
        # do not fit in GPU memory. Values are the same; the backward pass recomputes one loop at a time.
        ckpt = torch.is_grad_enabled() and any(p.requires_grad for g in self.gates for p in g.layer.parameters())
        for k in range(self.loops):
            s = checkpoint(self.loop, s, e, f, k, use_reentrant=False) if ckpt else self.loop(s, e, f, k)
            states.append(s)
        for g in self.gates:
            if g.calls != len(g.keep) or g.ran != sum(g.keep):
                raise RuntimeError(f"Layer {g.idx}: {g.calls} calls, {g.ran} runs; schedule {g.keep}")
        if sum(g.ran for g in self.gates) != self.apps:
            raise RuntimeError(f"{sum(g.ran for g in self.gates)} layer applications; expected {self.apps}")
        return states, f

    def readout(self, s, f):
        t = self.raven.transformer
        x = t.ln_f(s)
        for b in t.coda:
            x = b(x, f, 0)
        return t.ln_f(x)

    def ends(self, ids):
        states, f = self.run(ids)
        return states, self.readout(states[-1], f), self.readout(states[0], f)

    def forward(self, input_ids, **_):
        if self.native:
            return self.raven(input_ids, input_states=self.state(input_ids), num_steps=self.loops)
        states, f = self.run(input_ids)
        return SimpleNamespace(logits=self.lm_head(self.readout(states[-1], f)).float())


class Rec:
    """The interface looped_suite.py expects from Recurrence."""

    kind = "huginn"

    def __init__(self, model):
        c = model.config
        self.model, self.gates = model, model.gates
        if len(self.gates) != c.n_layers_in_recurrent_block:
            raise RuntimeError(f"{len(self.gates)} core layers, config says {c.n_layers_in_recurrent_block}")
        self.fixed = c.n_layers_in_prelude + c.n_layers_in_coda

    def set(self, keeps, apps):
        self.model.loops, self.model.apps = len(keeps), apps
        for g in self.gates:
            g.keep = tuple(g.idx in keep for keep in keeps)

    def hidden(self, inp, loops):
        states, final, ref = self.model.ends(inp)
        if len(states) != loops:
            raise RuntimeError(f"Expected {loops} completed loop states, received {len(states)}")
        return final, ref

    @contextmanager
    def unwrapped(self):
        self.model.native = True
        try:
            yield
        finally:
            self.model.native = False


def load_lm(args, revision, device):
    lm = ls.SuiteLM(
        pretrained=REPO, revision=revision, trust_remote_code=True, backend="causal", device=str(device),
        batch_size=1, dtype="bfloat16", parallelize=False, add_bos_token=args.bos == "on", max_length=MAXLEN,
    )
    raven = lm.model
    if raven.config.block_size != MAXLEN or raven.config.test_time_noise != 0:
        raise RuntimeError("Unexpected block size or test-time noise in the checkpoint config")
    # RavenConfig has no use_cache; Raven's forward defaults to use_cache=False and this script never passes it.
    raven.eval().requires_grad_(False)
    ls.set_attr(lm, "_model", Huginn(raven).eval())
    lm.rec = Rec(lm.model)
    return lm


def score_doc(lm, task, insts):
    lm.model.seed = seed_of(f"{task.config.task}:{insts[0].doc_id}")
    try:
        return ls.score_doc(lm, task, insts)
    finally:
        lm.model.seed = None


def choices(scores, B, R):
    pairs, budget = scores["pairs"], {pct: ls.rnd(pct * B * R / 100) for pct in (10, 25, 50)}

    def order(rows, field):
        return [(p["layer"], p["loop"]) for p in sorted(rows, key=lambda p: p[field])]

    free = [p for p in pairs if (p["layer"], p["loop"]) not in PROTECT]
    return {"sim": ([tuple(p) for p in scores["ranking"]], budget), "ppl": (order(pairs, "ppl_rank"), budget),
            "taylor": (order(free, "taylor_act_rank"), budget)}


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--bos", choices=("on", "off"), required=True, help="Prepend <|begin_text|> to benchmark prompts")
    p.add_argument("--revision", default=REV)
    p.add_argument("--resume", action="store_true", help="Continue or extend a run in --out")
    p.add_argument("--phase", choices=("all", "score", "eval"), default="all")
    p.add_argument("--tasks", nargs="+", choices=(*ls.TASKS, *ls.PPLS), default=[*ls.TASKS, *ls.PPLS])
    p.add_argument("--units", nargs="+", default=["all"], help=f"Unit names or groups {tuple(GROUPS)}")
    p.add_argument("--subset", type=int, help="Seeded random items per benchmark; prompts match full runs")
    p.add_argument("--seed", type=int, default=1234)
    p.add_argument("--cal-size", type=int, default=128)
    p.add_argument("--cal-len", type=int, default=2048)
    p.add_argument("--ppl-len", type=int, default=128, help="Perplexity window; part of each set's identity")
    p.add_argument("--taylor-device", choices=("cuda", "cpu"), default="cuda")
    p.add_argument("--smoke", action="store_true", help=f"Quick end-to-end test with {SMOKE}; use its own --out")
    args = p.parse_args()
    if args.smoke:
        args.subset = SMOKE["subset"] if args.subset is None else min(args.subset, SMOKE["subset"])
        args.cal_size, args.cal_len = SMOKE["cal_size"], SMOKE["cal_len"]
    if args.subset is not None and args.subset < 1:
        p.error("--subset must be positive")
    if min(args.cal_size, args.cal_len, args.ppl_len) < 2:
        p.error("Calibration and perplexity sizes must be at least 2")
    args.tasks = [t for t in (*ls.TASKS, *ls.PPLS) if t in args.tasks]
    args.model, args.import_units = "huginn", None
    return args


def main():
    args = parse_args()
    ls.check_pins()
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
    revision = saved["revision"] if saved else ls.broadcast(
        HfApi().model_info(REPO, revision=args.revision).sha if rank == 0 else None)
    config = ls.plain({
        "model": args.model, "repo": REPO, "revision": revision, "kind": CFG["kind"], "loops": CFG["loops"],
        "window": None, "damping": None, "omega": OMEGA, "seed": args.seed, "dtype": "bfloat16", "attention": "sdpa",
        "batch_size": 1, "add_bos_token": args.bos == "on", "pins": ls.PINS,
        "calib": {"source": ls.CALIB, "size": args.cal_size, "length": args.cal_len, "seed": args.seed},
        "noise": {"rows": ROWS, "law": "trunc normal, init_values std, cut at 3 std, times emb_scale, FP32 on CPU",
                  "seed": "sha256 of 'leaf:doc_id' for benchmarks, of the input token bytes otherwise"},
        "protect": sorted(PROTECT), "smoke": args.smoke,
    })
    sha = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()
    if saved is not None:
        diff = [key for key in IDENTITY if config.get(key) != saved.get(key)]
        if diff:
            raise ValueError(f"Resume refused; run settings differ in {diff}")
    elif rank == 0:
        args.out.mkdir(parents=True)
        ls.write_json(args.out / "config.json", {**config, "script_sha256": sha,
                                                  "suite_sha256": hashlib.sha256(Path(ls.__file__).read_bytes())
                                                  .hexdigest()})
    state.wait_for_everyone()

    with state.main_process_first():
        snapshot_download(REPO, revision=revision)
    lm = load_lm(args, revision, device)
    if lm.rank != rank or lm.world_size != world:
        raise RuntimeError("The harness did not initialize distributed evaluation correctly")
    if lm.max_length < max(args.cal_len, args.ppl_len):
        raise ValueError(f"Context {lm.max_length} is shorter than the calibration or perplexity window")
    rec = lm.rec
    B, R = len(rec.gates), CFG["loops"]
    if rank == 0:
        gpu = torch.cuda.get_device_properties(device)
        session = args.out / "sessions" / f"{datetime.now(timezone.utc).strftime('%Y%m%dT%H%M%SZ')}.json"
        session.parent.mkdir(exist_ok=True)
        ls.write_json(session, {
            "command": sys.argv, "world_size": world, "gpu": gpu.name, "cuda": torch.version.cuda,
            "script_sha256": sha, "phase": args.phase, "tasks": args.tasks, "units": args.units,
            "packages": dict(sorted((dist.metadata["Name"], dist.version) for dist in distributions())),
        })

    with state.main_process_first():
        cal = ls.calibration(lm.tokenizer, args)
    probe = cal[0][:512][None].to(device)
    plan = ls.Plan(CFG, B)
    ls.verify(lm, plan, probe)
    scores = None
    if args.phase in ("all", "score"):
        budget = {pct: math.floor(pct * B * R / 100 + 0.5) for pct in (10, 25, 50)}
        scores = ls.run_scores(args, lm, plan, cal, budget, B * R, state)
    elif (args.out / "scores" / "scores.json").is_file():
        scores = json.loads((args.out / "scores" / "scores.json").read_text(encoding="utf-8"))
    if args.phase == "score":
        if torch.distributed.is_initialized():
            torch.distributed.destroy_process_group()
        return
    if scores is not None:
        plan = ls.Plan(CFG, B, choices(scores, B, R))
        ls.verify(lm, plan, probe)
        removed = {name: [[l, k] for k, keep in enumerate(keeps, 1) for l in range(1, B + 1) if l not in keep]
                   for name, keeps in plan.sched.items() if name[:1] in "spt" and name[-1].isdigit()}
        ls.rank0(state, lambda: ls.write_json(args.out / "scores" / "selections.json", removed))

    chosen = set()
    for name in args.units:
        if name in GROUPS:
            chosen |= {u for u, (s, _, _) in plan.units.items() if GROUPS[name](s)}
        elif name in plan.units:
            chosen.add(name)
        else:
            raise ValueError(f"Unknown unit or group {name!r}; score-based units need --phase score first")
    units = [u for u in plan.units if u in chosen | {"baseline"}]

    for bench in args.tasks:
        if bench in ls.TASKS:
            with state.main_process_first():
                tasks, docs = ls.load_bench(bench, args.seed, 0)
            items = list(docs)

            def scorer(key):
                return score_doc(lm, tasks[key[0]], docs[key])

            ident = ls.TASK_IDENTITY
            extra = {"shots": 0, "leaves": sorted(tasks), "fingerprints": {
                leaf: {split: getattr(data, "_fingerprint", None) for split, data in task.dataset.items()}
                for leaf, task in sorted(tasks.items())}}
        else:
            label, repo, conf, rev, field, sep = ls.PPLS[bench]
            with state.main_process_first():
                tokens, source, fp = ls.tokenize(lm.tokenizer, repo, conf, rev, "test", field, sep,
                                                 ls.PPL_FILES.get(bench))
            items = [(bench, i) for i in range(len(tokens) // args.ppl_len)]

            def scorer(key):
                return ls.score_win(lm, bench, tokens, key[1], args.ppl_len)

            ident = ls.PPL_IDENTITY
            extra = {"source": source, "length": args.ppl_len, "fingerprint": fp,
                     "tokens_sha256": hashlib.sha256(tokens.numpy().tobytes()).hexdigest()}
        if args.subset is not None:
            if args.subset > len(items):
                raise ValueError(f"--subset exceeds the {len(items)} items of {bench}")
            items = sorted(ls.random.Random(args.seed).sample(items, args.subset))
        bdir = args.out / "tasks" / bench
        tconf = ls.plain({"task": bench, "subset": args.subset, "n_items": len(items),
                          "items_sha256": ls.digest([list(key) for key in items]),
                          "items": [list(key) for key in items], **extra})
        ls.rank0(state, lambda: ls.setup_bench(args, lm, plan, units, bench, bdir, tconf, ident, items, scorer))
        state.wait_for_everyone()

        for unit in units:
            path = bdir / "variants" / unit
            done = ls.read_done(path, bench)
            todo = [key for key in items if key not in done]
            mine = todo[rank::world]
            # All ranks read the stored records before any rank appends (see looped_suite.py).
            state.wait_for_everyone()
            ls.use(lm, plan, unit)
            if mine:
                with (path / f"rank{rank}.jsonl").open("a", encoding="utf-8") as handle:
                    label = ls.TASKS[bench][0] if bench in ls.TASKS else ls.PPLS[bench][0]
                    for key in ls.tqdm(mine, desc=f"{label} {unit} ({len(todo)} left)", disable=rank != 0):
                        handle.write(json.dumps(scorer(key), allow_nan=False) + "\n")
                        handle.flush()
            state.wait_for_everyone()
        if rank == 0:
            ls.bench_report(bench, bdir, items, plan)
        if bench in ls.TASKS:
            del tasks, docs

    state.wait_for_everyone()
    if rank == 0:
        ls.suite_report(args, plan, rec, args.tasks)
        rep = args.out / "tasks" / "arc_challenge" / "report.json"
        if args.subset is None and rep.is_file():
            got = {u["unit"]: u["acc_norm"] for u in json.loads(rep.read_text(encoding="utf-8"))["units"]}
            print("ARC-C acc_norm, ours vs paper: " + "; ".join(
                f"{u} {got[u]:.2f} vs {p:.2f}" if u in got else f"{u} - vs {p:.2f}" for u, p in PAPER.items()))
        print(f"Saved: {args.out.resolve()}", flush=True)
    if torch.distributed.is_initialized():
        torch.distributed.destroy_process_group()


if __name__ == "__main__":
    main()
