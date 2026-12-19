"""context.py: the conversation memory ("electron tiles"), tested on small attention tasks.

For every new token a transformer re-reads its whole conversation. Per attention head:
    score_i = q . K_i                 one number per earlier token
    weight  = softmax(score)
    out     = sum_i weight_i * V_i
K and V get one new row per token and are read by every later token, so they cannot live in the
ion cells (0.8 ms writes at 400 C). Here they are electrons on small capacitors, and the three
steps happen inside the arrays:
  1. K array. Each cell is a current source set by its stored charge. The query arrives as pulse
     widths in two passes. Pass + (the positive query numbers) charges the token's score capacitor;
     the capacitor is then turned round, and pass - takes charge off it again. What is left is the score.
  2. Softmax in time. Each token's line feeds a comparator against one shared falling ramp shaped
     like a logarithm. A token's switch stays on for a time proportional to exp(score - top score).
  3. V array. Every cell conducts for its token's time. A column collects sum(time_i * V_ij); a
     reference column of full-scale cells collects sum(time_i). Their ratio is the answer.
A second candidate for step 2 and 3 ("current sharing": transistors below threshold split one
fixed current, which is a softmax by physics) is modelled for comparison.

The chip reads a score to a fraction of the range it has to cover, so the model's scores are bounded:
score = TAU x cosine(query, key). This is query-key normalisation (Henry et al. 2020; nGPT 2024),
used in real language models. A model trained the usual way, whose scores grow freely, is kept for contrast.

Inputs are marked [paper] measured on a published device, [assumed] my choice or estimate.
Run:  .venv/bin/python context.py        (writes context_results.json, about 30 minutes on 4 threads)
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "4")
import json, math, sys, time
import numpy as np

F = np.float32
D, NVAL = 128, 32                 # numbers per head (as in a 70B model), answer classes
Q_E, KB, T_K = 1.602e-19, 1.381e-23, 358.0     # 85 C

# ------------------------------------------------------------------ the electron cell and its circuits
C_STORE   = 0.5e-15    # [assumed] storage capacitor, F: a ring 75 nm tall around the read pillar
V_SWING   = 0.5        # [assumed] volts between lowest and highest stored level
LEAK_RT   = 3e-19      # [paper] A per um of transistor width, imec IGZO cell (IEDM 2020), room temperature
LEAK_W_UM = 0.05       # [assumed] write transistor width (circumference of a 16 nm pillar)
LEAK_HOT  = 100.0      # [assumed] leakage at 85 C over room temperature; no 85 C measurement found
LEAK_OTHER = 1.0       # [assumed] capacitor and gate leakage, as a multiple of the transistor's
I_CELL    = 100e-9     # [assumed] cell read current at full scale
DT        = 100e-12    # [assumed] one time step of the pulse and ramp clocks
C_SCORE   = 48e-15     # [assumed] the one capacitor on each token's score line
V_FS      = 0.4        # [assumed] voltage range of a score line
HEAD      = 0.8        # [assumed] share of that range the larger pass may fill; the rest is room below a score of zero
TAU       = 16.0       # [assumed] bound on scores, nats: score = TAU x cosine(query, key)
T_ADC, E_ADC = 10e-9, 1.9e-12   # [assumed] as in chip.py

STORE_SIGMA = math.sqrt(KB * T_K / C_STORE) / V_SWING            # thermal noise frozen into each write, fraction of range
LEVELS_MAX  = int(1 / (4 * STORE_SIGMA)) + 1                     # levels at 4 sigma spacing
I_LEAK      = LEAK_RT * LEAK_W_UM * LEAK_HOT * (1 + LEAK_OTHER)
SCORE_NOISE = math.sqrt(2 * KB * T_K / C_SCORE                   # thermal, frozen in twice (charge, turn round)
                        + HEAD * V_FS * Q_E / C_SCORE)             # counting the electrons the two passes move, typical token

HW = dict(levels=32, store_sigma=STORE_SIGMA, droop=0.0,   # droop: fraction of range the oldest cells have leaked since refresh
          q_bits=6, ramp_bits=6, passes=3, min_steps=2,   # ramp: steps = 2^bits - 1; how many ramps; shortest on-time a ramp accepts
          jitter=0.3,                                     # [assumed] timing error, in steps
          gain_sigma=0.003,                               # [assumed] score-capacitor mismatch left after a per-row trim (about 1% before)
          flip_sigma=0.003,                               # [assumed] how differently the two passes are weighed (stray capacitance of the line)
          charge=1.0, line_noise=1.0,                     # capacitor size as a multiple of C_SCORE; thermal and counting noise on or off
          comp_offset_v=1e-3,                             # [assumed] comparator offset left after auto-zero
          adc_bits=8)
SEEDS = (10, 20, 30)   # every model is trained three times from different starts; the headline is their average


def hold_seconds(levels):
    """Time for leakage to move a cell half a level."""
    return C_STORE * V_SWING / (levels - 1) / 2 / I_LEAK


# ------------------------------------------------------------------ three small tasks
def task_lookup(rng, B, L, confusers=0, rho=0.85):
    """Find the one earlier token whose key matches the query; answer with its value."""
    keys = (rng.standard_normal((B, L, D), dtype=F) / math.sqrt(D)).astype(F)
    vals = rng.integers(0, NVAL, (B, L))
    b = np.arange(B); tgt = rng.integers(0, L, B)
    xq = keys[b, tgt].copy()
    for c in range(confusers):                                   # near-copies of the right key, with wrong values
        idx = (tgt + 1 + c * 7) % L
        keys[b, idx] = rho * xq + math.sqrt(1 - rho * rho) * rng.standard_normal((B, D), dtype=F) / math.sqrt(D)
        vals[b, idx] = (vals[b, tgt] + 1 + rng.integers(0, NVAL - 1, B)) % NVAL
    return xq, keys, vals, vals[b, tgt]

def task_confusable(rng, B, L):
    return task_lookup(rng, B, L, confusers=8)

def task_group(rng, B, L, G=8):
    """An eighth of the tokens share the query's group. Answer with the most common value among them."""
    codes = (rng.standard_normal((B, G, D), dtype=F) / math.sqrt(D)).astype(F)
    grp = rng.integers(0, G, (B, L)); b = np.arange(B)
    win = rng.integers(0, NVAL, (B, G))
    extra = 0.06 * math.sqrt(2048 / L)                           # keeps the task about as hard at every length
    vals = np.where(rng.random((B, L)) < extra, win[b[:, None], grp], rng.integers(0, NVAL, (B, L)))
    qg = rng.integers(0, G, B)
    return codes[b, qg], codes[b[:, None], grp], vals, win[b, qg]

TASKS = {"lookup": task_lookup, "confusable lookup": task_confusable, "group majority": task_group}


# ------------------------------------------------------------------ a one-layer attention model, trained in software
def softmax(S):
    e = np.exp(S - S.max(1, keepdims=True)); return e / e.sum(1, keepdims=True)

def parts(P, xq, keys, vals):
    Q, K = xq @ P["Wq"], keys @ P["Wk"]
    if "tau" in P:                                               # bounded scores: only the directions of query and key count
        Q = float(P["tau"]) * Q / np.linalg.norm(Q, axis=-1, keepdims=True); K = K / np.linalg.norm(K, axis=-1, keepdims=True)
    return Q.astype(F), K.astype(F), P["Ev"][vals]

def train(task, seed, steps=700, lr=0.02, tau=None):
    """tau None: scores are a plain dot product and free to grow, the usual way.
    tau given: score = tau x cosine(query, key), so no two scores can be more than 2 tau apart."""
    rng = np.random.default_rng(seed)
    P = dict(Wq=(3 * np.eye(D) + 0.02 * rng.standard_normal((D, D))).astype(F), Wk=(3 * np.eye(D) + 0.02 * rng.standard_normal((D, D))).astype(F),
             Ev=(0.3 * rng.standard_normal((NVAL, D))).astype(F), Wo=(0.1 * rng.standard_normal((D, NVAL))).astype(F), b=np.zeros(NVAL, F))
    m = {k: np.zeros_like(v) for k, v in P.items()}; v2 = {k: np.zeros_like(v) for k, v in P.items()}
    for it in range(1, steps + 1):
        L, B = (4096, 8) if it % 2 else (1024, 32)
        xq, keys, vals, y = task(rng, B, L)
        Q, K, V = xq @ P["Wq"], keys @ P["Wk"], P["Ev"][vals]
        if tau:
            nq, nk = np.linalg.norm(Q, axis=-1, keepdims=True), np.linalg.norm(K, axis=-1, keepdims=True)
            Q, K = tau * Q / nq, K / nk
        S = np.einsum("bd,bld->bl", Q, K)
        A = softmax(S); O = np.einsum("bl,bld->bd", A, V)
        p = softmax(O @ P["Wo"] + P["b"])
        dZ = p; dZ[np.arange(B), y] -= 1; dZ /= B
        dO = dZ @ P["Wo"].T
        dA = np.einsum("bd,bld->bl", dO, V); dS = A * (dA - (A * dA).sum(1, keepdims=True))
        dQ = np.einsum("bl,bld->bd", dS, K)
        if tau:                                                  # back through the two normalisations
            qh = Q / tau; dK = dS[:, :, None] * Q[:, None, :]
            gq = xq.T @ (tau * (dQ - qh * (qh * dQ).sum(-1, keepdims=True)) / nq)
            gk = keys.reshape(-1, D).T @ ((dK - K * (K * dK).sum(-1, keepdims=True)) / nk).reshape(-1, D)
        else:
            gq, gk = xq.T @ dQ, np.einsum("bl,bld->bd", dS, keys).T @ Q
        onehot = np.zeros((B * L, NVAL), F); onehot[np.arange(B * L), vals.ravel()] = 1
        g = dict(Wo=O.T @ dZ, b=dZ.sum(0), Ev=onehot.T @ (A[:, :, None] * dO[:, None, :]).reshape(-1, D), Wq=gq, Wk=gk)
        step = lr * (0.3 if it > 0.7 * steps else 1.0)           # smaller steps at the end, so the result depends less on where training stops
        for k in g:
            m[k] = 0.9 * m[k] + 0.1 * g[k]; v2[k] = 0.999 * v2[k] + 0.001 * g[k] ** 2
            P[k] -= (step * (m[k] / (1 - 0.9 ** it)) / (np.sqrt(v2[k] / (1 - 0.999 ** it)) + 1e-8)).astype(F)
    if tau: P["tau"] = np.float32(tau)
    return P


# ------------------------------------------------------------------ the chip's version of one attention read
# The loud-token test: token 0 carries nothing (value zero) and its score is set a fixed number of nats
# above every other token's. It is set at the score line, in software and on the chip alike, so the test
# is about the ramp and not about how a huge key would fit in a cell.

def calibrate(P, task, L, rng, loud=None):
    """Fixed scales, chosen once per model from sample data, as a real chip would be set up."""
    xq, keys, vals, _ = task(rng, 16, L)
    Q, K, V = parts(P, xq, keys, vals)
    cal = dict(sQ=float(np.percentile(np.abs(Q), 99.9)), sK=float(np.percentile(np.abs(K), 99.9)), sV=float(np.percentile(np.abs(V), 99.9)))
    qt = np.clip(Q / cal["sQ"], -1, 1); ck = (np.clip(K / cal["sK"], -1, 1) + 1) / 2
    cal["nats_per_raw"] = 2 * cal["sQ"] * cal["sK"]              # one unit of charge = one full-scale cell held on for one full pulse
    fill = max(float(np.einsum("bd,bld->bl", np.maximum(s * qt, 0), ck).max()) for s in (1, -1))
    cal["cap_max"] = 1.15 * fill + (loud or 0) / cal["nats_per_raw"]      # units of charge the larger pass may put on the capacitor
    S = np.einsum("bd,bld->bl", Q, K)
    cal["score_span_nats"] = float(S.max() - np.median(S))
    return cal

def store(x, scale, hw, age, rng):
    """A value as the cell actually holds it: current fraction 0..1, rounded to a level, plus write noise and leakage."""
    n = hw["levels"]
    c = np.round((np.clip(x / scale, -1, 1) + 1) / 2 * (n - 1)) / (n - 1)
    c += hw["store_sigma"] * rng.standard_normal(c.shape, dtype=F)
    if hw["droop"]:
        c -= hw["droop"] * age * np.exp(0.5 * rng.standard_normal(c.shape, dtype=F))
    return c.astype(F)

def chip_scores(Q, K, cal, hw, age, rng):
    """One capacitor per token. Pass + charges it, it is turned round, pass - takes charge off again.
    Its mismatch then acts on what is left (the score), not on the two large charges separately."""
    B, L, _ = K.shape
    nq = 2 ** hw["q_bits"] - 1; z = lambda: rng.standard_normal((B, L), dtype=F)
    qt = (np.round(np.clip(Q / cal["sQ"], -1, 1) * nq) / nq).astype(F)
    c = store(K, cal["sK"], hw, age, rng)
    C = C_SCORE * hw["charge"]; k = HEAD * V_FS / cal["cap_max"]                   # volts per unit of charge
    vp = np.minimum(np.einsum("bd,bld->bl", np.maximum(qt, 0), c) * k, V_FS)
    vm = np.einsum("bd,bld->bl", np.maximum(-qt, 0), c) * k
    vp *= 1 + hw["flip_sigma"] * z()                                              # the two passes are not weighed exactly alike
    v = (vp - vm) * (1 + hw["gain_sigma"] * z())                                  # capacitor value, after trim
    v = np.maximum(v, -(1 - HEAD) * V_FS)                                         # far-down tokens run into the floor; they count for nothing anyway
    v += hw["line_noise"] * np.sqrt(2 * KB * T_K / C + np.maximum(vp + vm, 0) * Q_E / C) * z()   # thermal, and counting the electrons moved
    v += hw["comp_offset_v"] * z()
    return (v / k * cal["nats_per_raw"]).astype(F)                                # plus a constant shared by all tokens, which softmax ignores

def read_noise_nats(cal, hw):
    """Line noise and comparator offset on a typical token's score, in nats (mismatch and storage errors come on top)."""
    C = C_SCORE * hw["charge"]
    return math.hypot(hw["line_noise"] * math.sqrt(2 * KB * T_K / C + HEAD * V_FS * Q_E / C), hw["comp_offset_v"]) * cal["cap_max"] / (HEAD * V_FS) * cal["nats_per_raw"]

def ramp_reach(hw):
    """(nats below the top score that still count, nanoseconds the ramps take)."""
    N, m, P = 2 ** hw["ramp_bits"] - 1, hw["min_steps"], hw["passes"]
    return math.log(2 * N * (N / (m - 0.5)) ** (P - 1)), P * N * DT * 1e9

def chip_time_coded(Q, K, V, cal, hw, rng, loud=None):
    """The chosen design: softmax in time, reference column for the total.
    A token switches on only if the ramp reaches its score; a token far below never does.
    With several ramps, each later one picks up the tokens the earlier ones were too coarse for.
    Its charge is collected and converted separately, then added in with the right scale."""
    B, L, _ = K.shape
    age = rng.random((B, L, 1), dtype=F)
    nats = chip_scores(Q, K, cal, hw, age, rng)
    if loud is not None:
        nats[:, 0] = np.median(nats[:, 1:] - loud[:, 1:], 1) + loud[:, 0] + read_noise_nats(cal, hw) * rng.standard_normal(B, dtype=F)
    N, m, a = 2 ** hw["ramp_bits"] - 1, hw["min_steps"], 2 ** hw["adc_bits"] - 1
    n1 = I_CELL * N * DT / Q_E                                                    # electrons from one full-scale cell held on for a whole ramp
    cv = store(V, cal["sV"], hw, age, rng)
    cref = (1 + hw["store_sigma"] * rng.standard_normal((B, L), dtype=F) - hw["droop"] * age[:, :, 0]).astype(F)
    w = np.exp(nats - nats.max(1, keepdims=True))
    left = np.ones((B, L), bool); weff = np.zeros((B, L), F); num = np.zeros((B, D), F); den = np.zeros(B, F); gain = 1.0
    for k in range(hw["passes"]):
        x = w * (gain * N)
        fire = left & (x >= (0.5 if k == hw["passes"] - 1 else m - 0.5))
        t = (np.where(fire, np.clip(np.round(x + hw["jitter"] * rng.standard_normal((B, L), dtype=F)), 1, N), 0) / N).astype(F)
        col = np.einsum("bl,bld->bd", t, cv); ref = (t * cref).sum(1)
        col += np.sqrt(np.maximum(col, 0) / n1) * rng.standard_normal(col.shape, dtype=F)
        ref += np.sqrt(np.maximum(ref, 0) / n1) * rng.standard_normal(ref.shape, dtype=F)
        rs = 2.0 ** np.clip(np.ceil(np.log2(np.maximum(ref, 1e-9))), -4, 14)      # integrating capacitors switched so the reference fits the converter
        num += np.round(np.clip(col / rs[:, None], 0, 1) * a) / a * rs[:, None] / gain
        den += np.round(np.clip(ref / rs, 0, 1) * a) / a * rs / gain
        weff += t / gain; left &= ~fire; gain *= N / (m - 0.5)
    O = (2 * num / np.maximum(den, 1e-6)[:, None] - 1) * cal["sV"]
    return O.astype(F), weff / np.maximum(weff.sum(1, keepdims=True), 1e-12)

def chip_current_sharing(Q, K, V, cal, hw, rng, itot_over_is=3.0, mismatch_nats=0.3):
    """The alternative: in each column, one transistor per token (gate = score) shares a fixed current.
    Below threshold that split is exactly a softmax; above it the split flattens. Each transistor's
    threshold is a little off, which multiplies its weight by a random factor."""
    B, L, _ = K.shape
    age = rng.random((B, L, 1), dtype=F)
    nats = chip_scores(Q, K, cal, hw, age, rng)
    x = nats[:, :, None] + mismatch_nats * rng.standard_normal((B, L, D), dtype=F)
    f = lambda y: np.log1p(np.exp(np.minimum(y / 2, 40))) ** 2                    # transistor current, smooth across threshold
    top = x.max(1); lo, hi = top - 60, top + 40
    for _ in range(34):
        mid = (lo + hi) / 2; over = f(x - mid[:, None, :]).sum(1) > itot_over_is
        lo = np.where(over, mid, lo); hi = np.where(over, hi, mid)
    wgt = f(x - hi[:, None, :]) / itot_over_is
    cv = store(V, cal["sV"], hw, age, rng)
    a = 2 ** hw["adc_bits"] - 1
    O = (2 * np.round((wgt * cv).sum(1) / np.maximum(wgt.sum(1), 1e-9) * a) / a - 1) * cal["sV"]
    return O.astype(F), wgt.mean(2)


def evaluate(P, task, L, n, hw, seed, chip=chip_time_coded, loud=None, **kw):
    rng = np.random.default_rng(seed); cal = calibrate(P, task, L, np.random.default_rng(999), loud)
    B = max(1, min(32, int(2 ** 24 // (L * D)) * (4 if chip is chip_time_coded else 1)))
    ok_sw = ok_hw = tv = cos = share = tot = 0; err = None
    while tot < n:
        xq, keys, vals, y = task(rng, B, L)
        Q, K, V = parts(P, xq, keys, vals)
        S = np.einsum("bd,bld->bl", Q, K)
        if err is None:                                          # measured error of the chip's scores among the tokens that count (within 10 nats of the top)
            r2 = np.random.default_rng(seed + 1); e = chip_scores(Q, K, cal, hw, r2.random((B, L, 1), dtype=F), r2) - S
            near = S > S.max(1, keepdims=True) - 10
            err = float(np.mean([e[i][near[i]].std() if near[i].sum() >= 8 else np.sqrt(np.mean((e[i][near[i]] - np.median(e[i])) ** 2)) for i in range(B)]))
        if loud is not None:
            V[:, 0] = 0; S[:, 0] = S[:, 1:].max(1) + loud; kw = dict(kw, loud=S)   # the chip is handed the same score for token 0
        A = softmax(S); O = np.einsum("bl,bld->bd", A, V)
        Oh, Ah = chip(Q, K, V, cal, hw, rng, **kw)
        ok_sw += int(((O @ P["Wo"] + P["b"]).argmax(1) == y).sum()); ok_hw += int(((Oh @ P["Wo"] + P["b"]).argmax(1) == y).sum())
        tv += float(0.5 * np.abs(A - Ah).sum()); tot += B; share += float(A[:, 0].sum())
        cos += float(((O * Oh).sum(1) / (np.linalg.norm(O, axis=1) * np.linalg.norm(Oh, axis=1) + 1e-12)).sum())
    return dict(software=ok_sw / tot, chip=ok_hw / tot, weight_error=tv / tot, output_match=cos / tot, n=tot, token0_share=share / tot,
                cap_max=cal["cap_max"], score_span_nats=cal["score_span_nats"], score_noise_nats=err)

def software_with_noise(P, task, L, n, sigma, seed):
    """Exact attention with plain noise of sigma nats on every score: what a task can stand, whatever the chip."""
    rng = np.random.default_rng(seed); ok = tot = 0
    while tot < n:
        xq, keys, vals, y = task(rng, 32, L)
        Q, K, V = parts(P, xq, keys, vals)
        S = np.einsum("bd,bld->bl", Q, K)
        if sigma: S = S + sigma * rng.standard_normal(S.shape, dtype=F)
        O = np.einsum("bl,bld->bd", softmax(S), V)
        ok += int(((O @ P["Wo"] + P["b"]).argmax(1) == y).sum()); tot += 32
    return ok / tot


def main():
    t0 = time.time(); out = dict(cell=dict(store_sigma_pct=STORE_SIGMA * 100, levels_max=LEVELS_MAX, leak_a=I_LEAK,
                                           hold_s={n: hold_seconds(n) for n in (8, 16, 32)}, score_noise_mv=SCORE_NOISE * 1e3),
                                 design=dict(tau=TAU, c_score_ff=C_SCORE * 1e15, head=HEAD, hw={k: v for k, v in HW.items()}))
    print(f"Electron cell: {C_STORE*1e15:.1f} fF, write noise {STORE_SIGMA*100:.2f}% of range -> up to {LEVELS_MAX} levels; "
          f"leak {I_LEAK:.1e} A -> half a level of 32 in {hold_seconds(32):.1f} s; score-line noise {SCORE_NOISE*1e3:.2f} mV on {C_SCORE*1e15:.0f} fF")
    KINDS = (("model trained the usual way", None), (f"model with scores bounded at {TAU:.0f} nats", TAU))
    trained = {label: {} for label, _ in KINDS}
    for i, (name, task) in enumerate(TASKS.items()):
        for label, tau in KINDS: trained[label][name] = [train(task, sd + i, tau=tau) for sd in SEEDS]
        print(f"trained '{name}' both ways, {len(SEEDS)} times each ({time.time()-t0:.0f} s)", flush=True)
    usual, models = ({t: ms[0] for t, ms in trained[label].items()} for label, _ in KINDS)     # the first training of each, for the smaller tables
    head = f"   {'':38s}" + "".join(f"{t:>20s}" for t in TASKS)
    avg = lambda xs: float(np.mean(xs))

    print(f"\nA. Whole design, 8,192 tokens of conversation (each figure is the average of {len(SEEDS)} trainings)"); print(head); out["headline"] = {}
    for label, _ in KINDS:
        runs = {t: [evaluate(P, TASKS[t], 8192, 512, HW, 77) for P in trained[label][t]] for t in TASKS}
        r = {t: dict({k: avg([x[k] for x in runs[t]]) for k in runs[t][0]}, software_runs=[x["software"] for x in runs[t]], chip_runs=[x["chip"] for x in runs[t]]) for t in TASKS}
        out["headline"][label] = r
        print(f"   {label}")
        for name, key, f in (("right answers in software", "software", "{:19.1%}"), ("right answers on the chip", "chip", "{:19.1%}"),
                             ("span of scores, nats", "score_span_nats", "{:20.0f}"), ("chip's error on a score, nats", "score_noise_nats", "{:20.2f}"),
                             ("attention on the wrong tokens", "weight_error", "{:19.1%}"), ("output match (1 = identical)", "output_match", "{:20.3f}")):
            print(f"      {name:35s}" + "".join(f.format(r[t][key]) for t in TASKS), flush=True)
        print(f"      {'chip, each training':35s}" + "".join(f"{'  '.join(f'{x*100:.0f}' for x in r[t]['chip_runs']):>20s}" for t in TASKS), flush=True)

    g = "group majority"; sig = (0, 0.1, 0.2, 0.3, 0.5, 0.75, 1.0); out["tolerance"] = {}
    print(f"\nH. What the averaging task can stand: exact attention with plain noise on every score ({g}, 8,192 tokens)")
    print(f"   {'noise on each score, nats':46s}" + "".join(f"{x:>8}" for x in sig))
    for label, ms in ((KINDS[0][0], usual), (KINDS[1][0], models)):
        vals = [software_with_noise(ms[g], TASKS[g], 8192, 512, x, 77) for x in sig]; out["tolerance"][label] = dict(zip(map(str, sig), vals))
        print(f"   {label:46s}" + "".join(f"{v*100:7.1f}%" for v in vals), flush=True)

    def table(title, key, rows, L, n, chip=chip_time_coded):
        print(f"\n{title}   (conversation of {L:,} tokens, bounded-score models)"); print(head)
        res = {}
        for label, hw, kw in rows:
            res[label] = {t: evaluate(models[t], TASKS[t], L, n, hw, 77, chip=chip, **kw) for t in TASKS}
            print(f"   {label:38s}" + "".join(f"{res[label][t]['chip']*100:19.1f}%" for t in TASKS), flush=True)
        sw = {t: next(iter(res.values()))[t]["software"] for t in TASKS}
        print(f"   {'software, exact arithmetic':38s}" + "".join(f"{sw[t]*100:19.1f}%" for t in TASKS))
        out[key] = dict(L=L, rows=res, software=sw)
        return res

    def ramp_label(hw):
        nats, ns = ramp_reach(hw); one = hw["passes"] == 1
        return f"{'one' if one else hw['passes']} {hw['ramp_bits']}-bit ramp{'' if one else 's'}: {nats:.1f} nats, {ns:.0f} ns"
    one = lambda bits, passes=1: dict(HW, ramp_bits=bits, passes=passes, min_steps=1)
    L, n = 8192, 512
    table("E. What each part of the read-out costs", "noise",
          [("as designed", HW, {}), ("capacitors not trimmed (1%)", dict(HW, gain_sigma=0.01), {}),
           ("passes weighed 1% differently", dict(HW, flip_sigma=0.01), {}), ("no comparator auto-zero (10 mV)", dict(HW, comp_offset_v=10e-3), {}),
           ("half the capacitor", dict(HW, charge=0.5), {}), ("twice the capacitor", dict(HW, charge=2.0), {}),
           ("64 levels per cell", dict(HW, levels=64), {}),
           ("no read-out errors at all", dict(HW, line_noise=0.0, comp_offset_v=0.0, gain_sigma=0.0, flip_sigma=0.0), {}),
           ("and perfect storage too", dict(HW, line_noise=0.0, comp_offset_v=0.0, gain_sigma=0.0, flip_sigma=0.0, store_sigma=0.0, levels=4097), {})], L, n)
    L, n = 2048, 256
    table("E2. Coarser timing and finer converters", "timing",
          [("as designed", HW, {}), ("4-bit query pulses", dict(HW, q_bits=4), {}), ("timing error 3 steps (0.3 ns)", dict(HW, jitter=3.0), {}),
           ("10-bit converters", dict(HW, adc_bits=10), {})], L, n)
    table("B. Levels per cell", "levels", [(f"{k} levels", dict(HW, levels=k), {}) for k in (4, 8, 16, 32, 64)], L, n)
    table("C. Ramp choices (how far below the top score a token still counts, and how long it takes)", "ramp",
          [(ramp_label(h), h, {}) for h in (one(4), one(6), one(8), one(10), one(8, 2), HW)], L, n)
    table("D. Leakage since the last refresh (oldest cells, fraction of range)", "droop",
          [(f"{d*100:.1f}% = {d*(32-1)*2*hold_seconds(32):.1f} s", dict(HW, droop=d), {}) for d in (0.0, 0.005, 0.02, 0.05, 0.15)], L, n)
    table("F1. Chosen design at this length", "alt_ref", [("softmax in time", HW, {})], 1024, 128)
    table("F2. Alternative: current sharing", "alt",
          [("far below threshold", HW, dict(itot_over_is=0.03)), ("at threshold (fast)", HW, dict(itot_over_is=3.0)), ("above threshold (fastest)", HW, dict(itot_over_is=100.0))],
          1024, 128, chip=chip_current_sharing)

    gaps = (0, 4, 6, 8, 10); out["loud"] = {}
    print(f"\nG. One loud token that carries nothing sits some nats above about 250 quiet tokens that hold the answer ({g}, 2,048 tokens)")
    print(f"   {'nats the loud token is above the rest':46s}" + "".join(f"{d:>9d}" for d in gaps))
    for label, hw in (("share of attention the quiet tokens should get", None), (ramp_label(one(8)), one(8)), (ramp_label(one(8, 2)), one(8, 2)), (ramp_label(HW), HW)):
        es = [evaluate(models[g], TASKS[g], 2048, 96, hw or HW, 77, loud=d) for d in gaps]
        vals = [(1 - e["token0_share"]) if hw is None else e["weight_error"] for e in es]
        print(f"   {label if hw is None else 'wrong: ' + label:46s}" + "".join(f"{v*100:8.1f}%" for v in vals), flush=True)
        out["loud"][label] = dict(zip(map(str, gaps), vals))
    json.dump(out, open("context_results.json", "w"), indent=1)
    print(f"\ndone in {time.time()-t0:.0f} s")


if __name__ == "__main__":
    main()
