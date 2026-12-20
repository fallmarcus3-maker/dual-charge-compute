"""A trained language model run with the chip's errors.

What it tests
  Whether a real, trained language model keeps working when every matrix product carries the error the
  design predicts (8.4% of a typical result), when attention scores are bounded to 16 nats, and when both
  apply. It also tests the outlier objection: whether a few very large activations or weights do most of
  the damage, and whether protecting the top 1% of them rescues it.

How to run (needs torch and transformers, a model folder under llm/models/ and the test text; see README)
  .venv/bin/python -I llm_test.py --selfcheck                      # the matrix model against modules.py
  .venv/bin/python -I llm_test.py --model SmolLM2-135M --suite full --windows 6 --seeds 2 --grid 6 --tune_windows 4
  .venv/bin/python -I llm_test.py --model SmolLM2-360M --suite key  --windows 5 --seeds 1 --grid 3 --tune_windows 4
  .venv/bin/python -I llm_test.py --model Qwen2.5-0.5B --suite key  --windows 4 --seeds 1 --grid 3 --tune_windows 2
  These three lines produced the published numbers. Add --scratch <folder> to keep the calibration samples on
  disk (about 5 GB for the largest model) instead of in memory.

What it writes
  llm_results.json (one entry per model, one line per setting) and a log on standard output.

How ranges are chosen
  Statistics come from 16 windows of training text. Where a setting says "tuned", the range is the best of a
  few candidates on further training windows, never on the test text. Every random draw is seeded.

Inputs are marked [design] (taken from architecture.py, modules.py, context.py) or [assumed].
Nothing here is a measurement of hardware. The models are small (0.1 to 0.5 billion weights) and are used
as published, with no retraining; the design targets 70 billion weights. How a model of that size would
behave is not known from this, so these numbers are a warning light, not a forecast.
"""
import argparse, json, math, os, time, types

p = argparse.ArgumentParser()
p.add_argument("--model", default="SmolLM2-135M")
p.add_argument("--suite", default="key", choices=["key", "full"])
p.add_argument("--only", default="")                      # run only settings whose name contains one of these (comma separated)
p.add_argument("--windows", type=int, default=12)         # test windows of 512 tokens
p.add_argument("--threads", type=int, default=6)
p.add_argument("--seeds", type=int, default=3)            # simulated chips per noisy setting
p.add_argument("--tune_windows", type=int, default=4)     # windows of held-out training text used to pick ranges
p.add_argument("--grid", type=int, default=6)             # how many candidate ranges to try per layout
p.add_argument("--selfcheck", action="store_true")
p.add_argument("--custom", default="")                    # a JSON file of extra settings to run instead of the suite: [{"name":..., "noisy":..., "cfg":{...}}]
p.add_argument("--out", default="llm_results.json")
p.add_argument("--scratch", default="")                   # a folder for the calibration samples, to keep them out of memory (several GB; delete it afterwards)
args = p.parse_args()
os.environ.setdefault("OMP_NUM_THREADS", str(args.threads))

import torch, torch.nn as nn, torch.nn.functional as F
torch.set_num_threads(args.threads)
HERE = os.path.dirname(os.path.abspath(__file__))

# ---------------------------------------------------------------- the chip, as the design files have it
KB = 1.380649e-23
T_K = 85.0 + 273.15                      # [design] operating temperature
G_HI, SPAN = 100e-9, 40.0                # [design] top conductance and on/off span
G_LO = G_HI / SPAN; WINDOW = G_HI - G_LO; G_MID = (G_HI + G_LO) / 2
V_READ, T_READ = 0.2, 100e-9             # [design] read voltage and integration time
LEVELS, CLIP = 16, 2.5                   # [design] levels per cell; weights clipped at 2.5 standard deviations
SIGMA_CELL = 0.9105 / 100                # [design] stored error of one cell, as a share of its window (ion counting)
N_REF, TILE = 8, 256                     # [design] reference columns per tile; cells per tile side
IN_BITS, OUT_BITS = 8, 8                 # [design] input drivers and result converters
WIRE = 0.015                             # [design result] error left by wire resistance after calibration; here a fixed random error
# The design's 8.4% splits into parts that are new on every read (thermal 6.5, converter 1.2)
# and parts that are fixed once a chip is written (stored error 4.8, wires 1.5).
FRESH, FIXED = math.hypot(6.5, 1.2) / 8.31, math.hypot(4.8, 1.5) / 8.31
KV_STEPS, Q_STEPS = 15, 31               # [design] a stored key or value has 32 levels; a query is a 6-bit pulse
KV_NOISE = 0.0063                        # [design] write error of a stored key or value, as a share of its range
SCORE_NOISE, SCORE_BOUND = 0.2, 16.0     # [design result] a score is read to 0.2 nats when scores are bounded to 16 nats
RAMP_REACH = 12.3                        # [design] the ramp stops this many nats below the top score
SAMPLE = 512                             # tokens kept per calibration batch, for percentiles and for ranges in a rotated basis
QUANT = {"p99": 0.99, "p999": 0.999, "p9999": 0.9999}


def q_sym(x, fs, steps):
    """Round to `steps` levels each side of zero, clipping at +-fs."""
    return torch.round(torch.clamp(x / fs, -1, 1) * steps) / steps * fs


def park(t, name):
    """Keeps a large calibration sample in a file instead of in memory. The numbers are the same."""
    if not args.scratch: return t
    import numpy as np
    os.makedirs(args.scratch, exist_ok=True)
    m = np.memmap(os.path.join(args.scratch, name + ".bin"), dtype=np.float32, mode="w+", shape=tuple(t.shape)); m[:] = t.numpy(); m.flush()
    return torch.from_numpy(m)

class Lazy(dict):
    """A table of statistics whose bulky samples are rebuilt only when something asks for them."""
    def __init__(self, make, **kw): super().__init__(**kw); self.make = make
    def __missing__(self, key): return self.make()[key]

def quantile(v, q, cap=4_000_000):
    v = v.flatten()
    if v.numel() > cap: v = v[torch.randint(v.numel(), (cap,))]
    return float(torch.quantile(v, q))


class ChipLinear(nn.Module):
    """Stands in for one matrix of the model. `plan` says what the chip does to it; no plan means exact."""

    def __init__(self, lin, name):
        super().__init__()
        self.lin, self.name = lin, name
        self.kind = "head" if name == "lm_head" else ("attn" if "self_attn" in name else "mlp")
        self.collect, self.st, self.plan = False, None, None
        self.role, self.turned = {}, {}                      # what feeds this matrix and what it feeds: set in main()

    # ---- calibration on training text, with the exact model
    def _collect(self, x, y):
        if self.lin.bias is not None: y = y - self.lin.bias
        if x.dim() == 2: x, y = x[None], y[None]
        s = self.st
        if s is None:
            z = lambda n, **k: torch.zeros(n, **k)
            s = self.st = dict(n=0, n_rest=0, in4=0.0, xs=[], ys=[], tok=[])
            for side, n in (("in", x.shape[-1]), ("out", y.shape[-1])):
                for sfx in ("", "_rest"): s[f"{side}_sq{sfx}"] = z(n, dtype=torch.float64); s[f"{side}_max{sfx}"] = z(n)
        for sfx, xx, yy in (("", x, y), ("_rest", x[:, 1:], y[:, 1:])):        # "_rest" leaves out the first token of every window
            xf, yf = xx.reshape(-1, xx.shape[-1]), yy.reshape(-1, yy.shape[-1])
            s["n" + sfx] += xf.shape[0]
            s["in_sq" + sfx] += (xf ** 2).sum(0).double(); s["out_sq" + sfx] += (yf ** 2).sum(0).double()
            s["in_max" + sfx] = torch.maximum(s["in_max" + sfx], xf.abs().amax(0)); s["out_max" + sfx] = torch.maximum(s["out_max" + sfx], yf.abs().amax(0))
        s["in4"] += float((xf.double() ** 4).sum())
        pick = torch.randperm(xf.shape[0])[:SAMPLE if yf.shape[-1] < 20000 else 128]
        s["xs"].append(xf[pick].clone()); s["ys"].append(yf[pick].clone())
        s["tok"].append((y.reshape(-1, y.shape[-1]) ** 2).mean(1))                # mean square of each token's result

    def stats(self):
        s = self.st
        if "done" not in s:
            d = dict(xs=park(torch.cat(s["xs"]), self.name + ".xs"), ys=park(torch.cat(s["ys"]), self.name + ".ys"))
            for sfx in ("", "_rest"):
                n = s["n" + sfx]
                for side in ("in", "out"):
                    d[f"{side}_rms_ch{sfx}"] = (s[f"{side}_sq{sfx}"] / n).sqrt().float()
                    d[f"{side}_rms{sfx}"] = math.sqrt(float(s[f"{side}_sq{sfx}"].mean() / n))
                    d[f"{side}_max{sfx}"] = s[f"{side}_max{sfx}"]
            d["out_rms_typ"] = math.sqrt(float(torch.cat(s["tok"]).median()))     # a typical token, not the few huge ones
            d["in_kurt"] = s["in4"] / s["n_rest"] / len(s["in_sq"]) / d["in_rms_rest"] ** 4
            d["in_p999"] = quantile(d["xs"].abs(), 0.999)
            s["done"] = d; s["xs"], s["ys"], s["tok"] = [], [], []          # the joined copy is kept; the pieces are not
        return s["done"]

    def in_range(self, st, how, keep, a, sfx):
        scale = 1.0 if a is None else 1.0 / a
        if how == "max": return float((st["in_max" + sfx] * scale)[keep].max())
        if how.startswith("rms/"): return math.sqrt(float(((st["in_rms_ch" + sfx] * scale)[keep] ** 2).mean())) / float(how[4:])
        return quantile((st["xs"] * scale)[:, keep].abs(), QUANT[how])

    def turn(self, how):
        """The same matrix written in a rotated basis (as QuaRot and SpinQuant do): no channel is special any more.
        Rotations of the list between layers, and of each attention head's values, fold into the stored weights at no cost.
        how == "all" also rotates the feed-forward hidden values, which costs a digital transform per token."""
        if how not in self.turned:
            r = self.role; rin = r.get("rin_online") if (how == "all" and r.get("rin_online") is not None) else r.get("rin")
            rout, gamma = r.get("rout"), r.get("gamma")
            if gamma is not None: gamma = torch.where(gamma.abs() < 1e-6, torch.ones_like(gamma), gamma)      # the gain of the normalisation in front, folded in
            W = self.lin.weight.detach().float(); base = self.stats()
            def samples():                                               # the calibration samples in the rotated basis
                xs, ys = base["xs"], base["ys"]
                if gamma is not None: xs = xs / gamma
                if rin is not None: xs = xs @ rin.T
                if rout is not None: ys = ys @ rout.T
                return dict(xs=xs, ys=ys)
            xs, ys = samples().values()
            if gamma is not None: W = W * gamma
            if rin is not None: W = W @ rin.T
            if rout is not None: W = rout @ W
            d = Lazy(samples, out_rms=float(ys.pow(2).mean().sqrt()), out_rms_typ=math.sqrt(float(ys.pow(2).mean(1).median())))
            for sfx in ("", "_rest"):                                    # ranges come from the sample, which leaves out first tokens
                d["in_rms_ch" + sfx], d["in_max" + sfx] = xs.pow(2).mean(0).sqrt(), xs.abs().amax(0)
                d["out_rms_ch" + sfx], d["out_max" + sfx] = ys.pow(2).mean(0).sqrt(), ys.abs().amax(0)
            self.turned = {how: (W, d, rin, rout, gamma)}          # one rotated copy at a time: two of them doubled the memory
        return self.turned[how]

    # ---- what the chip stores and how it reads, for one setting
    def configure(self, plan, gen):
        self.W = self.Wd = self.idx = self.sig = self.step = self.x_fs = self.in_steps = self.a = self.Rin = self.Rout = self.gamma = None
        self.tok_rel, self.first, self.plan = 0.0, False, None
        if not plan or plan.get("where", "all") not in ("all", self.kind): return
        W = self.lin.weight.detach().float(); out_n, in_n = W.shape
        st = self.stats(); sfx = "_rest" if plan.get("first_exact") else ""
        if not plan.get("rotate"): self.turned = {}
        if plan.get("rotate") and self.role:
            assert not plan.get("protect_in") and not plan.get("protect_w") and not plan.get("balance")
            W, st, self.Rin, self.Rout, self.gamma = self.turn(plan["rotate"])
        R = lambda *shape: torch.randn(*shape, generator=gen)
        keep = torch.ones(in_n, dtype=torch.bool)
        if plan.get("protect_in"):                             # the most active input channels go through exact digital arithmetic
            k = max(1, round(plan["protect_in"] * in_n)); self.idx = torch.topk(st["in_rms_ch" + sfx], k).indices; keep[self.idx] = False
        Wa, mask = W * keep, keep
        if plan.get("protect_w"):                              # the largest weights are held exactly, outside the array
            flat = W.abs().flatten(); flat = flat[torch.randint(flat.numel(), (min(flat.numel(), 4_000_000),), generator=gen)]
            big = W.abs() >= torch.quantile(flat, 1 - plan["protect_w"])
            self.Wd = W * big * keep; mask = ~big & keep; Wa = W * mask
        if plan.get("balance"):                                # trade range between input channels, as SmoothQuant and AWQ do
            al = plan["balance"]; wmax = Wa.abs().amax(0).clamp_min(1e-8)
            a = st["in_rms_ch" + sfx].clamp_min(1e-8) ** al / wmax ** (1 - al); self.a = a / torch.exp(torch.log(a[keep]).mean())
            Wa = Wa * self.a
        if plan.get("in_range"): self.x_fs = self.in_range(st, plan["in_range"], keep, self.a, sfx)
        if plan.get("in_bits"): self.in_steps = 2 ** (plan["in_bits"] - 1) - 1
        row_rms = Wa.pow(2).mean(1, keepdim=True).sqrt().clamp_min(1e-12)
        L = plan.get("levels")
        if L or plan.get("scatter") or plan.get("thermal") or plan.get("adc_bits"):
            per_row = plan.get("scale", "matrix") == "row"; clip = plan.get("clip", CLIP)
            top = Wa.abs().amax(1, keepdim=True) if per_row else Wa.abs().max()
            s = top if clip == "max" else torch.minimum(top, clip * (Wa.std(dim=1, keepdim=True) if per_row else Wa.std()))    # never wider than the largest weight
            s = (s if per_row else torch.full((out_n, 1), float(s))).clamp_min(1e-12)
            c = 0.5 + torch.clamp(Wa / s, -1, 1) / 2                             # where each cell sits in its window, 0 to 1
            if L: c = torch.round(c * (L - 1)) / (L - 1)
            if plan.get("scatter"): c = torch.clamp(c + SIGMA_CELL * R(out_n, in_n), 0, 1)
            Wq = 2 * s * (c - 0.5) if (L or plan.get("scatter") or plan.get("thermal")) else Wa     # a stored weight cannot lie outside its cell's window
            if plan.get("scatter"):                                              # each tile's reference columns carry their own stored error
                e = R(math.ceil(out_n / TILE), in_n) * SIGMA_CELL / math.sqrt(N_REF)
                Wq = Wq - 2 * s * e[torch.arange(out_n) // TILE]
            unit = 2 * s[:, 0] * (self.x_fs or 1.0)                              # the array's full scale, in the model's own numbers
            if plan.get("thermal"):
                assert self.x_fs, "thermal noise needs an input range"
                k_th = math.sqrt(4 * KB * T_K / (2 * plan.get("t_read", T_READ))) / (V_READ * WINDOW)
                gsum = in_n * G_LO + WINDOW * c.sum(1)
                self.sig = k_th * torch.sqrt(gsum + in_n * G_MID / N_REF) * unit
            if plan.get("adc_bits"):
                how = plan.get("adc_range", "max")
                top = float((st["out_max" + sfx] / unit).max()) if how == "max" else quantile((st["ys"] / unit).abs(), QUANT[how])
                self.adc_steps = 2 ** (plan["adc_bits"] - 1) - 1; self.step = 1.3 * top * unit / self.adc_steps
            if plan.get("wires"): Wq = Wq + WIRE * row_rms * R(out_n, in_n)
            Wa = Wq * mask
        if plan.get("rel"):                                    # the generic model: an error that is a set share of a typical result
            r, ref = plan["rel"], plan.get("ref", "typ")
            fixed, fresh = r * FIXED, r * FRESH
            if plan.get("split") == "fresh": fixed, fresh = 0.0, r
            if plan.get("split") == "fixed": fixed, fresh = r, 0.0
            if fixed: Wa = Wa + fixed * (row_rms if ref == "row" else Wa.pow(2).mean().sqrt()) * R(out_n, in_n) * mask
            if fresh:
                if ref == "token": self.tok_rel = fresh
                else: self.sig = fresh * (st["out_rms_ch"] if ref == "row" else torch.full((out_n,), st["out_rms" + sfx] if ref == "matrix" else st["out_rms_typ"]))
        self.W, self.plan, self.first = Wa, plan, bool(plan.get("first_exact"))

    def forward(self, x):
        if self.collect:
            y = self.lin(x); self._collect(x.detach(), y.detach()); return y
        if self.plan is None: return self.lin(x)
        xa = x
        if self.gamma is not None: xa = xa / self.gamma
        if self.Rin is not None: xa = xa @ self.Rin.T
        if self.a is not None: xa = xa / self.a
        if self.x_fs is not None:
            xa = torch.clamp(xa, -self.x_fs, self.x_fs)
            if self.in_steps: xa = torch.round(xa * (self.in_steps / self.x_fs)) * (self.x_fs / self.in_steps)
        y = F.linear(xa, self.W)
        if self.sig is not None: y = y + self.sig * torch.randn_like(y)
        if self.tok_rel: y = y + self.tok_rel * y.pow(2).mean(-1, keepdim=True).sqrt() * torch.randn_like(y)
        if self.step is not None: y = torch.clamp(torch.round(y / self.step), -self.adc_steps, self.adc_steps) * self.step
        if self.Rout is not None: y = y @ self.Rout
        if self.idx is not None: y = y + F.linear(x[..., self.idx], self.lin.weight[:, self.idx])
        if self.Wd is not None: y = y + F.linear(x, self.Wd)
        if self.lin.bias is not None: y = y + self.lin.bias
        if self.first: y = torch.cat([self.lin(x[:, :1]), y[:, 1:]], 1)           # the first token of a conversation done digitally
        return y


def selfcheck():
    """The matrix model above against modules.py on the same kind of random data."""
    torch.manual_seed(0); gen = torch.Generator().manual_seed(1)
    lin = nn.Linear(8192, 256, bias=False); lin.weight.data = torch.randn(256, 8192)
    m = ChipLinear(lin, "check"); x = torch.clamp(torch.randn(2048, 8192) * 0.3, -1, 1)
    m.collect = True; m(x); m.collect = False
    base = dict(levels=LEVELS, clip=CLIP, in_range="rms/0.3", in_bits=IN_BITS)
    def err(**plan):
        m.configure(dict(base), gen); want = m(x)
        m.configure({**base, **plan}, gen); got = m(x)
        return float(((got - want) ** 2).mean().sqrt() / (want ** 2).mean().sqrt()) * 100
    rows = [("thermal noise only", err(thermal=True), 6.5), ("stored error only", err(scatter=True), 4.8), ("8-bit converter only", err(adc_bits=OUT_BITS), 1.2),
            ("wire stand-in only", err(wires=True), 1.5), ("all four together", err(thermal=True, scatter=True, adc_bits=OUT_BITS, wires=True), 8.4),
            ("generic 8.4% model", err(rel=0.084, ref="matrix"), 8.4)]
    for k, v, want in rows: print(f"   {k:22s} {v:5.2f}%   modules.py: {want}%")
    return rows


# ---------------------------------------------------------------- attention, written out so that scores can be changed
def attention_forward(self, hidden_states, position_embeddings=None, attention_mask=None, **kwargs):
    B, T, _ = hidden_states.shape; D = self.head_dim; a = self.chip; plan = a["plan"]
    q = self.q_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    k = self.k_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    v = self.v_proj(hidden_states).view(B, T, -1, D).transpose(1, 2)
    cos, sin = position_embeddings
    q, k = a["rotary"](q, k, cos, sin)
    mask = torch.ones(T, T, dtype=torch.bool).triu(1)
    if a["collect"]:
        c = a["st"]
        for name, t in (("q", q), ("k", k), ("v", v), ("vr", v @ a["H"].T), ("q1", q[:, :, 1:]), ("k1", k[:, :, 1:]), ("v1", v[:, :, 1:]), ("vr1", v[:, :, 1:] @ a["H"].T)):
            c.setdefault(name + "_p999", []).append(quantile(t.abs(), 0.999, 1_000_000)); c.setdefault(name + "_max", []).append(float(t.abs().max()))
    chip = plan.get("chip") if plan else None                   # True: the whole read; "kv": only the stored keys and values; "score": only the score read
    fx = bool(plan and plan.get("first_exact"))                 # the first token's key, value and score are held and computed digitally
    if chip in (True, "kv"):                                    # keys and values sit in 32-level cells; a query is a 6-bit pulse
        turn = plan.get("rotate")                               # values kept in a rotated basis, which the output matrix undoes for free
        fs = {n: a["fs"][("vr" if (n == "v" and turn) else n) + ("1" if fx else "") + "_" + plan.get("kv_range", "p999")] for n in "qkv"}
        k0, v0 = k[:, :, :1], v[:, :, :1]
        if turn: v = v @ a["H"].T
        steps = plan.get("kv_steps", KV_STEPS)
        k = q_sym(k, fs["k"], steps) + KV_NOISE * 2 * fs["k"] * torch.randn_like(k)
        v = q_sym(v, fs["v"], steps) + KV_NOISE * 2 * fs["v"] * torch.randn_like(v)
        if turn: v = v @ a["H"]
        if fx: k, v = torch.cat([k0, k[:, :, 1:]], 2), torch.cat([v0, v[:, :, 1:]], 2)
        q = q_sym(q, fs["q"], Q_STEPS)
    rep = q.shape[1] // k.shape[1]
    if rep > 1: k, v = k.repeat_interleave(rep, 1), v.repeat_interleave(rep, 1)
    if plan and plan.get("mode") == "cos": s = plan["bound"] * torch.matmul(F.normalize(q, dim=-1), F.normalize(k, dim=-1).transpose(2, 3))
    else: s = torch.matmul(q, k.transpose(2, 3)) * self.scaling
    if a["collect"]:
        c["amp"] = torch.maximum(c.get("amp", torch.zeros(s.shape[1])), s.masked_fill(mask, 0).abs().amax((0, 2, 3)))
        c["amp1"] = torch.maximum(c.get("amp1", torch.zeros(s.shape[1])), s.masked_fill(mask, 0)[..., 1:].abs().amax((0, 2, 3)))        # the same without the first token
        c.setdefault("over1", []).append(float(((s.abs() > SCORE_BOUND) & ~mask)[..., 1:].sum() / ((~mask)[:, 1:].sum() * B * s.shape[1])))
        top, low = s.masked_fill(mask, -1e9).amax(-1), s.masked_fill(mask, 1e9).amin(-1)
        c.setdefault("spread", []).append((top - low)[:, :, 64:].flatten())           # queries with at least 64 earlier tokens
        c.setdefault("over", []).append(float(((s.abs() > SCORE_BOUND) & ~mask).sum() / ((~mask).sum() * B * s.shape[1])))
    if plan:
        s0 = s[..., :1]
        if plan.get("mode") == "clip": s = torch.clamp(s, -plan["bound"], plan["bound"])
        if chip in (True, "score"):
            amp = plan["bound"] if plan.get("mode") in ("clip", "cos") else a["amp1" if fx else "amp"].view(1, -1, 1, 1)
            s = s + SCORE_NOISE * amp / SCORE_BOUND * torch.randn_like(s)
        if fx: s = torch.cat([s0, s[..., 1:]], -1)
    s = s.masked_fill(mask, float("-inf"))
    if chip in (True, "score"):
        cut = s < (s[..., 1:] if fx else s).amax(-1, keepdim=True) - RAMP_REACH
        if fx: cut[..., 0] = False
        s = s.masked_fill(cut, float("-inf"))
    out = torch.matmul(torch.softmax(s, -1), v).transpose(1, 2).reshape(B, T, -1)
    return self.o_proj(out), None


def load(name):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    path = os.path.join(HERE, "llm", "models", name)
    tok = AutoTokenizer.from_pretrained(path, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(path, dtype=torch.float32, local_files_only=True).eval()
    return tok, model


def windows(tok, split, n, skip=0, T=512):
    """n windows of T tokens of running text; each starts with the model's start token if it has one."""
    text = open(os.path.join(HERE, "llm", "data", "wikitext", f"wiki.{split}.raw"), encoding="utf-8").read()
    bos = tok.bos_token_id; body = T - (bos is not None)
    ids = tok(text[: 8000 * (n + skip) + 20000], return_tensors="pt", add_special_tokens=False)["input_ids"][0]
    ids = ids[skip * body: (skip + n) * body].view(n, body)
    return ids if bos is None else torch.cat([torch.full((n, 1), bos), ids], 1)


@torch.no_grad()
def run(model, ids, batch):
    nll, n, tops = 0.0, 0, []
    for b in range(0, len(ids), batch):
        x = ids[b: b + batch]; logits = model(input_ids=x, use_cache=False).logits[:, :-1]
        nll += float(F.cross_entropy(logits.reshape(-1, logits.shape[-1]), x[:, 1:].reshape(-1), reduction="sum")); n += x[:, 1:].numel()
        tops.append(logits.argmax(-1))
    return nll / n, torch.cat(tops)


# ---------------------------------------------------------------- the settings
def rel(r=0.084, **kw): return dict(rel=r, **kw)
NOISE = dict(in_bits=IN_BITS, scatter=True, thermal=True, adc_bits=OUT_BITS, adc_range="max", wires=True)
AS_DESIGNED = dict(NOISE, levels=LEVELS, scale="matrix", clip=CLIP, in_range="rms/0.3")          # the paper's chip: ranges set as if every value were Gaussian
PLAIN = dict(NOISE, levels=LEVELS, scale="row", first_exact=True)                                # the same layout with ranges set from the model's own values
REV = dict(NOISE, levels=LEVELS, scale="row", first_exact=True, rotate="all", tuned="rotated")   # the revised layout
REV_A = dict(REV, levels=None, tuned="rotated analog")                                           # and cells written to analog targets, not to 16 levels
ATT = dict(mode="clip", bound=SCORE_BOUND, chip=True)
ATT_F = dict(ATT, first_exact=True)                                                               # the first token's key, value and score held digitally
ATT_RF = dict(ATT_F, rotate=True)
LIST8 = dict(bits=8, range="rot_p9999", rotate=True, first_exact=True)
GRIDS = {"rotated": [[2.5, 'rms/0.3'], [2.5, 'rms/0.25'], [3.0, 'rms/0.3'], [2.0, 'rms/0.3'], [2.5, 'rms/0.4'], [2.0, 'rms/0.4']],
         "rotated analog": [[2.5, 'rms/0.3'], [2.5, 'rms/0.25'], [3.0, 'rms/0.25'], [3.0, 'rms/0.3'], [2.5, 'rms/0.4'], [2.0, 'rms/0.3']],
         "plain": [[2.5, 'rms/0.2'], [4.0, 'rms/0.12'], [4.0, 'p9999'], [2.5, 'rms/0.12'], [2.5, 'p9999'], ['max', 'p9999']]}       # (weight clip in sd, input full scale) tried for each layout


def suite(kind):
    S, G = [], [""]
    def group(title): G[0] = title
    def add(name, key=False, noisy=True, tune=None, seeds=None, **cfg): S.append(dict(name=name, group=G[0], key=key, noisy=noisy, tune=tune, seeds=seeds, cfg=cfg))
    group("Reference"); add("exact model", key=True, noisy=False)

    group("1. The two variables apart, then together (weights exact; the error is a set share of a typical result)")
    add("A. matrix error 8.4% on every matrix, attention exact", key=True, matrix=rel())
    add("B. attention scores clipped to +-16 nats, nothing else", key=True, noisy=False, attn=dict(mode="clip", bound=SCORE_BOUND))
    add("B. scores clipped to +-16 nats, the first token's score left exact", key=True, noisy=False, attn=dict(mode="clip", bound=SCORE_BOUND, first_exact=True))
    add("B. attention as the chip reads it, scores bounded to 16 nats", key=True, attn=ATT)
    add("B. attention as the chip reads it, first token held digitally", key=True, attn=ATT_F)
    add("B, part: keys and values stored at 32 levels", key=True, attn=dict(mode="own", chip="kv"))
    add("B, part: keys and values at 32 levels, first token held digitally", key=True, attn=dict(mode="own", chip="kv", first_exact=True))
    add("B, part: keys and values at 32 levels, first token digital, values rotated", attn=dict(mode="own", chip="kv", first_exact=True, rotate=True))
    add("B, part: scores read with noise and a ramp, bounded to 16 nats", key=True, attn=dict(mode="clip", bound=SCORE_BOUND, chip="score"))
    add("B, part: scores read with noise and a ramp, first token digital", key=True, attn=dict(mode="clip", bound=SCORE_BOUND, chip="score", first_exact=True))
    for b in (32, 64, 128): add(f"B. what it would take: scores clipped to +-{b} nats, nothing else", key=True, noisy=False, attn=dict(mode="clip", bound=float(b)))
    add("B. what it would take: keys and values at 256 levels, first token digital", key=True, attn=dict(mode="own", chip="kv", first_exact=True, kv_steps=127))
    add("B. attention as the chip reads it, over the model's own score range", attn=dict(mode="own", chip=True))
    add("B. the same, first token held digitally", key=True, attn=dict(mode="own", chip=True, first_exact=True))
    add("B. 16 x cosine in place of the scores, no retraining", key=True, noisy=False, attn=dict(mode="cos", bound=SCORE_BOUND))
    add("C. both: matrix error 8.4% and attention as the chip reads it", key=True, matrix=rel(), attn=ATT)
    add("C. both, first token held digitally in attention", key=True, matrix=rel(), attn=ATT_F)

    group("2. How much error a trained model takes (same generic error)")
    for r in (0.02, 0.04, 0.12, 0.17, 0.24): add(f"matrix error {r * 100:g}%", key=r in (0.04, 0.17), matrix=rel(r))
    add("8.4%, all of it new on every read", matrix=rel(split="fresh")); add("8.4%, all of it fixed per chip", matrix=rel(split="fixed"))
    for w, label in (("attn", "attention matrices"), ("mlp", "feed-forward matrices"), ("head", "output matrix")): add(f"8.4% on the {label} only", matrix=rel(where=w))
    add("8.4% of the result size averaged over all tokens, the first included", key=True, matrix=rel(ref="matrix"))
    add("8.4% of each token's own result", matrix=rel(ref="token"))

    group("3. Outliers: the chip's steps one at a time, without noise, and what rescues each")
    I8 = dict(in_range="rms/0.3", in_bits=8)
    add("8-bit inputs, full scale 3.3 x typical (as designed)", key=True, noisy=False, matrix=dict(I8))
    add("8-bit inputs, full scale at the 99th percentile (top 1% of values clamped)", noisy=False, matrix=dict(in_range="p99", in_bits=8))
    add("8-bit inputs, full scale at the largest value seen", key=True, noisy=False, matrix=dict(in_range="max", in_bits=8))
    add("8-bit inputs as designed, first token exact", key=True, noisy=False, matrix=dict(I8, first_exact=True))
    add("8-bit inputs, first token exact, top 1% of input channels computed exactly", key=True, noisy=False, matrix=dict(I8, first_exact=True, protect_in=0.01))
    add("8-bit inputs, first token exact, input channels rescaled to share the range", key=True, noisy=False, matrix=dict(I8, first_exact=True, balance=0.5))
    add("8-bit inputs, first token exact, full scale at the 99.99th percentile", key=True, noisy=False, matrix=dict(in_range="p9999", in_bits=8, first_exact=True))
    add("8-bit inputs, first token exact, rotated layout without the feed-forward part", noisy=False, matrix=dict(I8, first_exact=True, rotate=True))
    add("8-bit inputs, first token exact, rotated layout", key=True, noisy=False, matrix=dict(I8, first_exact=True, rotate="all"))
    add("16 levels, one scale per matrix, clipped at 2.5 sd (as designed)", key=True, noisy=False, matrix=dict(levels=16, scale="matrix", clip=CLIP))
    add("16 levels, one scale per output, range at the largest weight", key=True, noisy=False, matrix=dict(levels=16, scale="row", clip="max"))
    add("16 levels per output, top 1% of weights kept exact", key=True, noisy=False, matrix=dict(levels=16, scale="row", clip="max", protect_w=0.01))
    add("16 levels per output, input channels rescaled", noisy=False, matrix=dict(levels=16, scale="row", clip="max", balance=0.5))
    add("16 levels per output, rotated layout, clipped at 2.5 sd", key=True, noisy=False, matrix=dict(levels=16, scale="row", clip=2.5, rotate="all"))
    add("64 levels per output, rotated layout, clipped at 3 sd", noisy=False, matrix=dict(levels=64, scale="row", clip=3.0, rotate="all"))
    add("8-bit results, rotated layout, first token exact", noisy=False, matrix=dict(scale="row", clip=2.5, rotate="all", adc_bits=8, adc_range="max", first_exact=True))
    add("list between layers at 8 bits, range at the largest value", key=True, noisy=False, stream=dict(bits=8, range="max"))
    add("list at 8 bits, first token exact", noisy=False, stream=dict(bits=8, range="max_rest", first_exact=True))
    add("list at 8 bits, first token exact, rotated layout", key=True, noisy=False, stream=LIST8)
    add("list at 16 bits, range at the largest value", noisy=False, stream=dict(bits=16, range="max"))

    group("4. The chip with its noise")
    add("chip as designed", key=True, matrix=dict(AS_DESIGNED))
    add("chip as designed, first token exact", key=True, matrix=dict(AS_DESIGNED, first_exact=True))
    for c, r in GRIDS["plain"][:args.grid]: add(f"tuning the plain layout: weights {c}, inputs {r}", key=True, tune="plain", seeds=1, matrix=dict(PLAIN, clip=c, in_range=r))
    add("plain layout, ranges tuned to the model, first token exact", key=True, matrix=dict(PLAIN, tuned="plain"))
    add("plain layout tuned, top 1% of input channels computed exactly", key=True, matrix=dict(PLAIN, tuned="plain", protect_in=0.01))
    add("plain layout tuned, top 1% of weights kept exact", key=True, matrix=dict(PLAIN, tuned="plain", protect_w=0.01))
    add("plain layout tuned, input channels rescaled", matrix=dict(PLAIN, tuned="plain", balance=0.5))
    for c, r in GRIDS["rotated"][:args.grid]: add(f"tuning the rotated layout: weights {c} sd, inputs {r}", key=True, tune="rotated", seeds=1, matrix=dict(REV, tuned=None, clip=c, in_range=r))
    add("revised chip: rotated layout, first token exact, ranges tuned, 16 levels", key=True, matrix=dict(REV))
    add("revised chip, without the first token computed exactly", key=True, matrix=dict(REV, first_exact=False))
    add("revised chip, without rotating the feed-forward hidden values", key=True, matrix=dict(REV, rotate=True))
    add("revised chip, thermal noise switched off", matrix=dict(REV, thermal=False))
    add("revised chip, 400 ns read", key=True, matrix=dict(REV, t_read=4e-7))
    for c, r in GRIDS["rotated analog"][:args.grid]: add(f"tuning analog targets: weights {c} sd, inputs {r}", key=True, tune="rotated analog", seeds=1, matrix=dict(REV_A, tuned=None, clip=c, in_range=r))
    add("revised chip, cells written to analog targets", key=True, matrix=dict(REV_A))
    add("revised chip, analog targets, 400 ns read", key=True, matrix=dict(REV_A, t_read=4e-7))
    add("revised chip, analog targets, thermal noise switched off", key=True, matrix=dict(REV_A, thermal=False))

    group("5. Everything together")
    add("everything: revised chip, attention as the chip reads it, 8-bit list", key=True, matrix=dict(REV), attn=ATT_RF, stream=LIST8)
    add("everything, analog targets and a 400 ns read", key=True, matrix=dict(REV_A, t_read=4e-7), attn=ATT_RF, stream=LIST8)
    add("everything, analog targets, 400 ns, attention over the model's own score range", key=True, matrix=dict(REV_A, t_read=4e-7), attn=dict(mode="own", chip=True, first_exact=True, rotate=True), stream=LIST8)
    if args.custom:
        S = S[:1] + [dict(name=e["name"], group="custom", key=True, noisy=e.get("noisy", True), tune=None, seeds=None, cfg=e["cfg"]) for e in json.load(open(args.custom))]
    assert len({x["name"] for x in S}) == len(S), "two settings share a name"
    if kind == "key": S = [x for x in S if x["key"]]
    if args.only: S = [x for x in S if x["name"] == "exact model" or x["tune"] or any(w.strip() in x["name"] for w in args.only.split(","))]
    return S


def rnd(o):
    if isinstance(o, dict): return {k: rnd(v) for k, v in o.items()}
    return float(f"{o:.3g}") if isinstance(o, float) else o


def main():
    torch.manual_seed(0)                                        # the calibration samples are drawn at random: fix the draw so a re-run gives the same numbers
    if args.selfcheck: selfcheck(); return
    t0 = time.time(); tok, model = load(args.model); cfg = model.config
    from transformers.models.llama.modeling_llama import apply_rotary_pos_emb
    lins = {}
    for name, mod in list(model.named_modules()):
        for child, sub in list(mod.named_children()):
            full = f"{name}.{child}" if name else child
            if isinstance(sub, nn.Linear) and (full == "lm_head" or ".layers." in full):
                lins[full] = ChipLinear(sub, full); setattr(mod, child, lins[full])
    layers = model.model.layers; attns = [l.self_attn for l in layers]
    def orth(n, seed):                                          # a random rotation
        q, r = torch.linalg.qr(torch.randn(n, n, generator=torch.Generator().manual_seed(seed))); return q * torch.sign(torch.diagonal(r))
    D = attns[0].head_dim; Qh, Hd, Qm = orth(cfg.hidden_size, 1), orth(D, 2), orth(cfg.intermediate_size, 3)
    for l in layers:
        g1, g2, at = l.input_layernorm.weight.detach().float(), l.post_attention_layernorm.weight.detach().float(), l.self_attn
        at.q_proj.role = at.k_proj.role = dict(rin=Qh, gamma=g1)
        at.v_proj.role = dict(rin=Qh, gamma=g1, rout=torch.block_diag(*[Hd] * (at.v_proj.lin.out_features // D)))
        at.o_proj.role = dict(rin=torch.block_diag(*[Hd] * (at.o_proj.lin.in_features // D)), rout=Qh)
        l.mlp.gate_proj.role = l.mlp.up_proj.role = dict(rin=Qh, gamma=g2)
        l.mlp.down_proj.role = dict(rout=Qh, rin_online=Qm)
    model.lm_head.role = dict(rin=Qh, gamma=model.model.norm.weight.detach().float())
    test = windows(tok, "test", args.windows); cal = windows(tok, "train", 16, skip=4)
    val = windows(tok, "train", args.tune_windows, skip=24)        # ranges are tuned on this held-out training text, never on the test text
    batch = 4 if cfg.vocab_size > 100_000 else 8
    ref_nll, _ = run(model, test[:2], batch)                    # the library's own attention, before it is replaced
    for at in attns:
        at.chip = dict(plan=None, collect=False, st={}, fs=None, amp=None, rotary=apply_rotary_pos_emb, H=Hd); at.forward = types.MethodType(attention_forward, at)
    nll2, _ = run(model, test[:2], batch)
    weights = sum(p.numel() for p in model.parameters()) / 1e6
    print(f"{args.model}: {cfg.num_hidden_layers} layers, width {cfg.hidden_size}, {weights:.0f} million weights, {len(lins)} matrices on the chip; "
          f"start token {'yes' if tok.bos_token_id is not None else 'none'}; attention rewritten here matches the library's to {abs(nll2 - ref_nll):.1e} nats per token", flush=True)
    assert abs(nll2 - ref_nll) < 1e-3
    # calibration: the exact model on training text
    stream = {n: dict(max=0.0, max_rest=0.0, rot_max_rest=0.0, sq=0.0, n=0, samp=[], rot_samp=[]) for n in range(len(layers))}
    def watch(n):
        def hook(m, i, o):
            d = stream[n]; r = o[:, 1:].abs(); t = (o[:, 1:] @ Qh.T).abs()
            d["max"] = max(d["max"], float(o.abs().max())); d["max_rest"] = max(d["max_rest"], float(r.max())); d["rot_max_rest"] = max(d["rot_max_rest"], float(t.max()))
            d["sq"] += float((r.double() ** 2).sum()); d["n"] += r.numel()
            for key, v in (("samp", r), ("rot_samp", t)): f = v.flatten(); d[key].append(f[torch.randint(f.numel(), (400_000,))])
        return hook
    hooks = [l.register_forward_hook(watch(n)) for n, l in enumerate(layers)]
    for m in lins.values(): m.collect = True
    for at in attns: at.chip["collect"] = True
    run(model, cal, batch)
    for h in hooks: h.remove()
    for m in lins.values(): m.collect = False; m.stats()
    for d in stream.values():
        d["p9999"], d["rot_p9999"] = quantile(torch.cat(d.pop("samp")), 0.9999), quantile(torch.cat(d.pop("rot_samp")), 0.9999); d["rms"] = math.sqrt(d["sq"] / d["n"])
    spreads, over, amps, over1, amps1 = [], [], [], [], []
    for at in attns:
        c = at.chip; c["collect"] = False; st = c["st"]
        c["fs"] = {f"{k}_{how}": (max(st[f"{k}_max"]) if how == "max" else sum(st[f"{k}_p999"]) / len(st[f"{k}_p999"])) for k in ("q", "k", "v", "vr", "q1", "k1", "v1", "vr1") for how in ("p999", "max")}
        c["amp"], c["amp1"] = st["amp"], st["amp1"]; spreads.append(torch.cat(st["spread"])); over.append(sum(st["over"]) / len(st["over"])); amps.append(st["amp"])
        over1.append(sum(st["over1"]) / len(st["over1"])); amps1.append(st["amp1"])
    sp, am, am1 = torch.cat(spreads), torch.cat(amps), torch.cat(amps1)
    med = lambda f: float(torch.tensor([f(m.stats()) for m in lins.values()]).median())
    top = lambda f: float(torch.tensor([f(m.stats()) for m in lins.values()]).max())
    peak = lambda s: float(s["in_max"].max()) / s["in_rms_rest"]; peak_rest = lambda s: float(s["in_max_rest"].max()) / s["in_rms_rest"]
    facts = dict(layers=cfg.num_hidden_layers, width=cfg.hidden_size, weights_million=weights, start_token=tok.bos_token_id is not None,
                 score_spread_nats=dict(median=quantile(sp, 0.5), p99=quantile(sp, 0.99), max=float(sp.max())),
                 score_size_nats_per_head=dict(median=float(am.median()), max=float(am.max()), share_of_heads_over_16=float((am > SCORE_BOUND).float().mean())),
                 share_of_scores_beyond_16_nats=sum(over) / len(over),
                 score_size_nats_per_head_without_first_token=dict(median=float(am1.median()), max=float(am1.max()), share_of_heads_over_16=float((am1 > SCORE_BOUND).float().mean())),
                 share_of_scores_beyond_16_nats_without_first_token=sum(over1) / len(over1),
                 input_peak_over_typical=dict(median=med(peak), max=top(peak)), input_peak_over_typical_without_first_token=dict(median=med(peak_rest), max=top(peak_rest)),
                 input_p999_over_typical=dict(median=med(lambda s: s["in_p999"] / s["in_rms_rest"])), input_kurtosis_median=med(lambda s: s["in_kurt"]),
                 result_size_all_tokens_over_typical_token=dict(median=med(lambda s: s["out_rms"] / s["out_rms_typ"]), max=top(lambda s: s["out_rms"] / s["out_rms_typ"])),
                 list_peak_over_typical=dict(median=float(torch.tensor([d["max"] / d["rms"] for d in stream.values()]).median()), max=max(d["max"] / d["rms"] for d in stream.values())),
                 list_peak_over_typical_rotated_without_first_token=dict(median=float(torch.tensor([d["rot_max_rest"] / d["rms"] for d in stream.values()]).median()), max=max(d["rot_max_rest"] / d["rms"] for d in stream.values())),
                 list_peak_over_typical_without_first_token=dict(median=float(torch.tensor([d["max_rest"] / d["rms"] for d in stream.values()]).median()), max=max(d["max_rest"] / d["rms"] for d in stream.values())))
    print("   measured on training text: " + json.dumps(rnd(facts)), flush=True)

    def stream_hook(n, plan):
        fs = stream[n][plan["range"]]; steps = 2 ** (plan["bits"] - 1) - 1; turn = plan.get("rotate")
        def hook(m, i, o):
            x = o @ Qh.T if turn else o
            xq = q_sym(x, fs, steps)
            if plan.get("first_exact"): xq = torch.cat([x[:, :1], xq[:, 1:]], 1)
            return xq @ Qh if turn else xq
        return hook

    path = os.path.join(HERE, args.out)
    results, best, clean_top = {}, {k: list(v[0]) for k, v in GRIDS.items()}, None
    best_nll = {}
    for m in lins.values(): m.configure(None, None)
    for at in attns: at.chip["plan"] = None
    val_nll, val_top = run(model, val, batch)
    for s in suite(args.suite):
        data, ref_top = (val, val_top) if s["tune"] else (test, clean_top)
        c = json.loads(json.dumps(s["cfg"])); plan = c.get("matrix")
        if plan and "tuned" in plan:
            t = plan.pop("tuned")
            if t: plan["clip"], plan["in_range"] = best[t]
        nlls, agree, t1 = [], [], time.time()
        for seed in range((s["seeds"] or args.seeds) if s["noisy"] else 1):
            gen = torch.Generator().manual_seed((500 if s["tune"] else 1000) + seed); torch.manual_seed(seed)
            for m in lins.values(): m.configure(plan, gen)
            for at in attns: at.chip["plan"] = c.get("attn")
            hooks = [l.register_forward_hook(stream_hook(n, c["stream"])) for n, l in enumerate(layers)] if c.get("stream") else []
            nll, tops = run(model, data, batch)
            for h in hooks: h.remove()
            if clean_top is None: clean_top = ref_top = tops
            nlls.append(nll); agree.append(float((tops == ref_top).float().mean()))
        nll = sum(nlls) / len(nlls); base = math.exp(val_nll) if s["tune"] else results.get("exact model", {}).get("perplexity", math.exp(nll))
        results[s["name"]] = dict(perplexity=math.exp(nll), times_exact=math.exp(nll) / base, nats_per_token=nll, each_chip=[math.exp(v) for v in nlls],
                                  same_top_word_pct=100 * sum(agree) / len(agree), group=s["group"], on_tuning_text=bool(s["tune"]), setting=c)
        print(f"   {s['name']:86s} perplexity {min(math.exp(nll), 9.99e8):10.2f}  x{min(math.exp(nll) / base, 9.99e5):9.2f}   same top word {100 * sum(agree) / len(agree):5.1f}%   ({time.time() - t1:.0f} s)", flush=True)
        if s["tune"] and nll < best_nll.get(s["tune"], 1e9): best_nll[s["tune"]], best[s["tune"]] = nll, [plan["clip"], plan["in_range"]]
        allr = json.load(open(path)) if os.path.exists(path) else {}
        prev = allr.get(args.model, {}).get("results", {}) if args.only else {}
        allr[args.model] = dict(facts=rnd(facts), windows=args.windows, tokens=int(test[:, 1:].numel()), chips_per_noisy_setting=args.seeds, tuned=dict(best), results={**prev, **results})
        json.dump(allr, open(path, "w"), indent=1)
    print(f"   done in {(time.time() - t0) / 60:.1f} min; tuned choices: {best}")


if __name__ == "__main__":
    main()
