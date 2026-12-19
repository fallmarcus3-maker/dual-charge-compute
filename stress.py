"""Stress tests for the inference chip (Li in MoS2, 1 cell per weight + reference column).

A. A stronger SRAM baseline: 1-, 2-, 4- and 8-bit weights TRAINED at that precision.
B. Cell size and periphery: how much area per weight can the ion chip afford?
C. Wire resistance (IR drop) on a 256x256 tile, solved as a real resistor network.
D. Full-size chip arithmetic: 70B weights, 10,000 tokens/s, 750 mm2.

Run:  .venv/bin/python stress.py [A B C D]
"""
import json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim
from sim import (SRAM_BIT_UM2, ION_CELL_UM2, LEVELS, VERIFY_STD_LSB, G_MIN, G_MAX, V_READ, T_READ, KT, N_CLASS)

HERE = os.path.dirname(os.path.abspath(__file__))
ARRAY_UM2 = 64.0
SRAM_OVERHEAD = 1.0          # digital chip: logic area = 1x its memory area (assumed)
SEEDS = 3


# ------------------------------------------------------------------ A. QAT
def quantize(W, bits):
    if bits == 1:
        return np.sign(W) * np.abs(W).mean()
    if bits == 2:                                  # ternary
        th = 0.7 * np.abs(W).mean(); m = np.abs(W) > th
        return np.sign(W) * m * (np.abs(W[m]).mean() if m.any() else 1.0)
    s = 2.5 * W.std() + 1e-12; q = 2 ** (bits - 1) - 1
    return np.round(np.clip(W / s, -1, 1) * q) / q * s

def train_qat(rng, Xtr, ytr, H, bits, epochs=40):
    """Same MLP as sim.train, but the forward pass always uses the quantised weights
    and the gradient goes straight through to the full-precision copy."""
    d = Xtr.shape[1]
    W1 = rng.normal(size=(H, d)) * math.sqrt(2 / d); b1 = np.zeros(H)
    W2 = rng.normal(size=(N_CLASS, H)) * math.sqrt(1 / H); b2 = np.zeros(N_CLASS)
    P = [W1, b1, W2, b2]; m = [np.zeros_like(p) for p in P]; v = [np.zeros_like(p) for p in P]
    lr, t, Y = 2e-3, 0, np.eye(N_CLASS)[ytr]
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(idx), 128):
            j = idx[i:i + 128]; x = Xtr[j]
            q1, q2 = quantize(W1, bits), quantize(W2, bits)
            a = x @ q1.T + b1; h = np.maximum(a, 0); o = h @ q2.T + b2
            o -= o.max(1, keepdims=True); p = np.exp(o); p /= p.sum(1, keepdims=True)
            g = (p - Y[j]) / len(j)
            gh = (g @ q2) * (a > 0)
            t += 1
            for k, gr in enumerate([gh.T @ x, gh.sum(0), g.T @ h, g.sum(0)]):
                m[k] = 0.9 * m[k] + 0.1 * gr; v[k] = 0.999 * v[k] + 0.001 * gr * gr
                P[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
        if ep == int(epochs * 0.7):
            lr *= 0.3
    return quantize(W1, bits), b1, quantize(W2, bits), b2

def float_acc(p, X, y):
    W1, b1, W2, b2 = p
    return float(((np.maximum(X @ W1.T + b1, 0) @ W2.T + b2).argmax(1) == y).mean())

def part_a(data, out):
    (Xtr, ytr), (Xte, yte) = data
    print("A. SRAM baseline trained at low precision (array = 64 um2)")
    rows = []
    for bits in (1, 2, 4, 8):
        H = int(ARRAY_UM2 / (bits * SRAM_BIT_UM2)) // (sim.D_IN + N_CLASS)
        accs = [float_acc(train_qat(np.random.default_rng(200 + s), Xtr, ytr, H, bits), Xte, yte) for s in range(SEEDS)]
        rows.append(dict(bits=bits, hidden=H, acc=float(np.mean(accs)), std=float(np.std(accs))))
        print(f"   {bits}-bit weights  hidden {H:3d}  accuracy {np.mean(accs)*100:5.1f}% +- {np.std(accs)*100:.1f}", flush=True)
    out["A_sram_qat"] = rows
    return max(r["acc"] for r in rows)


# ------------------------------------------------------------ B. periphery
def part_b(data, out, best_sram):
    (Xtr, ytr), (Xte, yte) = data
    total = ARRAY_UM2 * (1 + SRAM_OVERHEAD)
    print(f"\nB. Same TOTAL footprint ({total:.0f} um2). SRAM chip spends half on logic. Best SRAM = {best_sram*100:.1f}%")
    print("   ion chip: area per weight including converters, drivers, wiring")
    chip = sim.IonRef(); rows = []
    for a_w in (0.02, 0.04, 0.08, 0.16, 0.32, 0.64, 1.3, 21.0):
        H = int(total / a_w) // (sim.D_IN + N_CLASS)
        if H < 1:
            rows.append(dict(area_per_weight=a_w, hidden=0, acc=None))
            print(f"   {a_w:6.2f} um2/weight ({a_w / ION_CELL_UM2:5.0f}x the bare cell)  does not fit one hidden unit")
            continue
        accs = []
        for s in range(SEEDS):
            p = sim.train(np.random.default_rng(100 + s), Xtr, ytr, H)
            accs.append(sim.accuracy(chip, p, Xte, yte, np.random.default_rng(1000 + s)))
        rows.append(dict(area_per_weight=a_w, hidden=H, acc=float(np.mean(accs))))
        flag = "ahead" if np.mean(accs) > best_sram + 0.003 else "behind" if np.mean(accs) < best_sram - 0.003 else "tie"
        print(f"   {a_w:6.2f} um2/weight ({a_w / ION_CELL_UM2:5.0f}x the bare cell)  hidden {H:3d}  accuracy {np.mean(accs)*100:5.1f}%  {flag}", flush=True)
    out["B_periphery"] = dict(total_um2=total, best_sram=best_sram, rows=rows)


# -------------------------------------------------------------- C. IR drop
def crossbar_solver(G, r_wire):
    """G[i, j]: cell between input row i and output column j (siemens).
    Rows are driven from the left end, columns are sensed at the bottom end (virtual ground).
    Returns f(V[rows, samples]) -> column currents [cols, samples]."""
    import scipy.sparse as sp
    from scipy.sparse.linalg import splu
    nr, nc = G.shape; gw = 1.0 / r_wire; n = nr * nc
    ii, jj = np.meshgrid(np.arange(nr), np.arange(nc), indexing="ij")
    a = (ii * nc + jj).ravel(); b = a + n; g = G.ravel()
    R, C, V = [], [], []
    def link(p, q, val):                      # conductance val between nodes p and q
        R.extend([p, q, p, q]); C.extend([p, q, q, p]); V.extend([val, val, -val, -val])
    link(a, b, g)
    m = (jj > 0).ravel();  link(a[m], a[m] - 1, np.full(m.sum(), gw))       # along each row wire
    m = (ii > 0).ravel();  link(b[m], b[m] - nc, np.full(m.sum(), gw))      # along each column wire
    src = (ii * nc)[:, 0]                                                    # left end of each row
    sink = n + ((nr - 1) * nc + np.arange(nc))                               # bottom end of each column
    R.extend([src, sink]); C.extend([src, sink]); V.extend([np.full(nr, gw), np.full(nc, gw)])
    A = sp.csc_matrix((np.concatenate([np.atleast_1d(x) for x in V]),
                       (np.concatenate([np.atleast_1d(x) for x in R]), np.concatenate([np.atleast_1d(x) for x in C]))),
                      shape=(2 * n, 2 * n))
    lu = splu(A)
    def run(Vin):
        outs = []
        for k in range(0, Vin.shape[1], 64):
            rhs = np.zeros((2 * n, Vin[:, k:k + 64].shape[1])); rhs[src] = gw * Vin[:, k:k + 64]
            outs.append(gw * lu.solve(rhs)[sink])
        return np.concatenate(outs, 1)
    return run

def part_c(out):
    print("\nC. Wire resistance on one 256x256 tile (task rebuilt with 256 inputs, 256 hidden units)")
    old = sim.D_IN; sim.D_IN = 256
    rng = np.random.default_rng(7)
    (Xtr, ytr), (Xte, yte) = sim.make_task(rng)
    W1, b1, W2, b2 = sim.train(np.random.default_rng(100), Xtr, ytr, 256)
    sim.D_IN = old
    Xcal, Xev, yev = Xtr[:256], Xte[:600], yte[:600]
    ideal = float_acc((W1, b1, W2, b2), Xev, yev)
    s = np.percentile(np.abs(W1), 99.7); g = np.clip(W1 / s, -1, 1)
    r = np.random.default_rng(3)
    c = np.clip(sim.quant(0.5 + g / 2, LEVELS) + VERIFY_STD_LSB / (LEVELS - 1) * r.normal(size=g.shape), 0, 1)
    c = np.concatenate([c[:128], np.full((1, 256), 0.5), c[128:]], 0)       # reference column in the middle
    print(f"   software accuracy {ideal*100:.1f}%. Wire resistance is per cell-to-cell segment.")
    print(f"   {'cell conductance':>18s} {'wire':>6s} {'signal lost':>12s} {'raw acc':>8s} {'calibrated':>11s} {'thermal noise':>14s}")
    rows = []
    for k in (1.0, 0.1, 0.01):
        Gc = k * (G_MIN + (G_MAX - G_MIN) * c.T)        # [rows=inputs, cols=outputs+ref]
        for rw in (1.0, 5.0):
            t0 = time.time(); run = crossbar_solver(Gc, rw)
            def layer1(X, noisy=True):
                I = run(V_READ * X.T)                    # [257, samples]
                y = np.delete(I - I[128:129], 128, 0).T / (k * (G_MAX - G_MIN) * V_READ) * 2 * s
                if noisy:                                # Johnson noise of every cell on the column
                    sig = math.sqrt(4 * KT * 2 * 256 * k * (G_MIN + G_MAX) / 2 / (2 * T_READ))
                    y = y + sig / (k * (G_MAX - G_MIN) * V_READ) * 2 * s * r.normal(size=y.shape)
                return y
            def acc(y):
                return float(((np.maximum(y + b1, 0) @ W2.T + b2).argmax(1) == yev).mean())
            ycal, tcal = layer1(Xcal), Xcal @ W1.T
            # CAL: one gain and offset per output column, fitted on 256 known inputs
            ga = ((ycal - ycal.mean(0)) * (tcal - tcal.mean(0))).sum(0) / (((ycal - ycal.mean(0)) ** 2).sum(0) + 1e-30)
            of = tcal.mean(0) - ga * ycal.mean(0)
            y = layer1(Xev); t = Xev @ W1.T
            lost = 1 - float((y * t).sum() / (t * t).sum())
            noise = math.sqrt(4 * KT * 2 * 256 * k * (G_MIN + G_MAX) / 2 / (2 * T_READ)) / (k * (G_MAX - G_MIN) * V_READ) * 2 * s / t.std()
            row = dict(g_scale=k, r_wire=rw, signal_lost=lost, acc_raw=acc(y), acc_cal=acc(y * ga + of), noise_rel=float(noise))
            rows.append(row)
            print(f"   {k*G_MIN*1e6:5.2f}-{k*G_MAX*1e6:5.2f} uS   {rw:4.0f} ohm {lost*100:11.1f}% {row['acc_raw']*100:7.1f}% {row['acc_cal']*100:10.1f}% "
                  f"{noise*100:12.1f}%   ({time.time()-t0:.0f}s)", flush=True)
    out["C_ir_drop"] = dict(software_acc=ideal, rows=rows)


# ------------------------------------------------------------ D. full size
def part_d(out):
    print("\nD. Full-size claim: 70B weights, 10,000 tokens/s, one 750 mm2 die")
    weights, tps, die = 70e9, 1e4, 750.0
    macs = weights * tps
    print(f"   every weight is used once per token -> {macs:.1e} multiply-adds per second")
    res = dict(macs_per_s=macs, power=[], area=[])
    print("   analog core power (converters + heat in the cells), by tile size and converter energy:")
    for tile in (256, 1024):
        for e_conv in (0.25e-12, 1.9e-12, 10e-12):
            for k, label in ((1.0, "1-10 uS"), (0.01, "0.01-0.1 uS")):
                p_adc = macs / tile * e_conv
                p_cell = macs * 2 * k * (G_MIN + G_MAX) / 2 * V_READ ** 2 * 0.1 * T_READ   # x^2 averages ~0.1; x2 for reference
                res["power"].append(dict(tile=tile, e_conv=e_conv, cells=label, adc_w=p_adc, cell_w=p_cell))
                print(f"     tile {tile:4d}  {e_conv*1e12:5.2f} pJ/conversion  cells {label:11s}  converters {p_adc:6.1f} W + cells {p_cell:6.2f} W")
    print("   area: can the converters fit?")
    for tile, cell_um2, layers, label in ((256, 0.01, 1, "100 nm cells, 1 layer"), (256, 0.0016, 8, "20 nm cells, 8 layers"),
                                          (1024, 0.0016, 8, "20 nm cells, 8 layers")):
        array = weights * cell_um2 / layers / 1e6
        n_adc = weights / tile
        left = (die - array) * 1e6 / n_adc
        res["area"].append(dict(tile=tile, cells=label, array_mm2=array, converters=n_adc, um2_left_per_converter=left))
        print(f"     {label:22s} tile {tile:4d}: array {array:6.0f} mm2, {n_adc:.1e} converters, {left:5.1f} um2 left for each")
    hermes = 1.2 * 1.16 * 1e6 / 65536
    res["hermes_um2_per_weight"] = hermes
    print(f"   for scale: IBM's HERMES chip (14 nm) uses {hermes:.0f} um2 of die per weight; 70B weights at that rate = {weights*hermes/1e6:,.0f} mm2")
    out["D_fullsize"] = res


def main():
    parts = [a.upper() for a in sys.argv[1:]] or list("ABCD")
    path = os.path.join(HERE, "stress_results.json")
    out = json.load(open(path)) if os.path.exists(path) else {}
    data = sim.make_task(np.random.default_rng(7))
    if "A" in parts:
        best = part_a(data, out)
    else:
        best = max(r["acc"] for r in out["A_sram_qat"])
    if "B" in parts: part_b(data, out, best)
    if "C" in parts: part_c(out)
    if "D" in parts: part_d(out)
    json.dump(out, open(path, "w"), indent=1)

if __name__ == "__main__":
    main()
