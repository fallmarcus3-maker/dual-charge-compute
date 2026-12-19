"""Dual charge compute: tiny candidate chips vs a conventional SRAM chip, same footprint.

Every chip gets the same weight-array footprint (BUDGET_UM2). We ask two things:
  1. Combinations: how many distinguishable states can the array hold?
     (cells x mutual information per cell, from a write->read noise channel)
  2. Compute: with weights stored that way, how well does the chip classify?

All physical numbers are at the top and are assumptions you can change.
Run:  .venv/bin/python sim.py
"""
import json, math, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np

# ----------------------------------------------------------------- assumptions
BUDGET_UM2 = 64.0            # 8 um x 8 um weight array, every chip
KT = 1.380649e-23 * 300      # J
Q = 1.602e-19
SRAM_BIT_UM2 = 0.0175        # TSMC N2 6T cell (published)
ION_CELL_UM2 = 0.01          # 100 nm x 100 nm ion cell + access device (artifact estimate)
XPT_CELL_UM2 = 0.0016        # 20 nm cross-point, 40 nm pitch (artifact estimate)
STACK_LAYERS = 8
LI_SITES_NM2 = 11.6          # Li sites per nm^2 per MoS2 gap
GAPS = 3
X_ANALOG = 0.4               # usable Li fraction before the 2H->1T phase flip
G_MIN, G_MAX = 1e-6, 10e-6   # S; ~13x analog window below the phase threshold
V_READ = 0.2                 # V
T_READ = 100e-9              # s
LEVELS = 32                  # realistic levels per ion cell (5 bits), write-verified
VERIFY_STD_LSB = 0.29        # residual error after write-verify to +-0.5 LSB
ADC_BITS = DAC_BITS = 8
TAU_COUNT = 10 * 3.156e7     # s, retention of ion COUNT in a sealed cell (assumed)
RATE_SPREAD = 0.5            # lognormal sigma of cell-to-cell decay rate
SPECIES_PURITY = 0.9         # fresh Li-vs-Na contrast of a "pure" cell (assumed)
SPECIES_STD = 0.03           # cell-to-cell spread of that contrast
EMF_SPLIT = 0.3              # V between Li-rich and Na-rich cell EMF (Li/Li+ vs Na/Na+ ~0.33 V)
TAU_SPECIES = {"shared reservoir": 86400.0, "selective reservoirs": 10 * 3.156e7}
DAY, YEAR = 86400.0, 3.156e7

D_IN, N_CLASS = 64, 10
SEEDS = 3
HW_TRIALS = 4


# ------------------------------------------------------------ combinations math
def ions_per_cell(side_nm):
    return LI_SITES_NM2 * side_nm ** 2 * GAPS * X_ANALOG

def johnson_sigma_cell():
    """Read noise of one cell as a fraction of its conductance window."""
    return math.sqrt(4 * KT * G_MAX / (2 * T_READ)) / ((G_MAX - G_MIN) * V_READ)

def mi_bits(levels, sigma):
    """Mutual information (bits) of L evenly spaced levels in [0,1] + Gaussian noise."""
    if sigma <= 0:
        return math.log2(levels)
    lv = np.linspace(0, 1, levels)
    n = int(min(4e5, max(4000, 12 / sigma)))
    y = np.linspace(-6 * sigma, 1 + 6 * sigma, n)
    p = np.zeros(n)
    for chunk in np.array_split(lv, max(1, levels // 64)):
        p += np.exp(-0.5 * ((y[:, None] - chunk[None]) / sigma) ** 2).sum(1)
    p /= levels * sigma * math.sqrt(2 * math.pi)
    dy = y[1] - y[0]
    hy = -(p[p > 0] * np.log2(p[p > 0])).sum() * dy
    return float(min(math.log2(levels), hy - 0.5 * math.log2(2 * math.pi * math.e * sigma ** 2)))

def best_bits(sigma, max_levels):
    best = (0, 2)
    L = 2
    while L <= max_levels:
        b = mi_bits(L, sigma)
        if b > best[0] + 1e-3:
            best = (b, L)
        L *= 2
    b = mi_bits(int(max_levels), sigma)
    return max(best, (b, int(max_levels)))

def species_bits(states, err):
    """Bits from S species states read with symmetric error probability err."""
    if states < 2:
        return 0.0
    if err <= 0:
        return math.log2(states)
    h = -(err * math.log2(err / (states - 1)) + (1 - err) * math.log2(1 - err))
    return max(0.0, math.log2(states) - h)


# ----------------------------------------------------------------------- task
def make_task(rng, n_train=20000, n_test=5000, latent=8, protos=6):
    """10 classes, each a union of 6 blobs in an 8-D latent space, seen through a
    fixed nonlinear 64-D sensor. Needs hidden units; more weights help."""
    P = rng.normal(size=(N_CLASS * protos, latent))
    A = rng.normal(size=(latent, D_IN)) / math.sqrt(latent)
    def draw(n):
        k = rng.integers(0, len(P), n)
        z = P[k] + 0.3 * rng.normal(size=(n, latent))
        x = np.tanh(z @ A) + 0.1 * rng.normal(size=(n, D_IN))
        return np.clip(x, -1, 1), k // protos
    return draw(n_train), draw(n_test)

def train(rng, Xtr, ytr, H, epochs=30, zero_row_sum=False, noise=0.02):
    """Small numpy MLP with Adam and weight-noise injection (analog-aware training).
    zero_row_sum: every neuron's input weights must sum to 0 (ion conservation)."""
    W1 = rng.normal(size=(H, D_IN)) * math.sqrt(2 / D_IN); b1 = np.zeros(H)
    W2 = rng.normal(size=(N_CLASS, H)) * math.sqrt(1 / H); b2 = np.zeros(N_CLASS)
    params = [W1, b1, W2, b2]
    m = [np.zeros_like(p) for p in params]; v = [np.zeros_like(p) for p in params]
    lr, bs, t = 2e-3, 128, 0
    Y = np.eye(N_CLASS)[ytr]
    for ep in range(epochs):
        idx = rng.permutation(len(Xtr))
        for i in range(0, len(idx), bs):
            j = idx[i:i + bs]; x = Xtr[j]
            n1 = W1 * (1 + noise * rng.normal(size=W1.shape))
            n2 = W2 * (1 + noise * rng.normal(size=W2.shape))
            a = x @ n1.T + b1; h = np.maximum(a, 0)
            o = h @ n2.T + b2
            o -= o.max(1, keepdims=True); p = np.exp(o); p /= p.sum(1, keepdims=True)
            g = (p - Y[j]) / len(j)
            gW2 = g.T @ h; gb2 = g.sum(0)
            gh = (g @ n2) * (a > 0)
            gW1 = gh.T @ x; gb1 = gh.sum(0)
            t += 1
            for k, gr in enumerate([gW1, gb1, gW2, gb2]):
                m[k] = 0.9 * m[k] + 0.1 * gr; v[k] = 0.999 * v[k] + 0.001 * gr * gr
                params[k] -= lr * (m[k] / (1 - 0.9 ** t)) / (np.sqrt(v[k] / (1 - 0.999 ** t)) + 1e-8)
            if zero_row_sum:
                W1 -= W1.mean(1, keepdims=True); W2 -= W2.mean(1, keepdims=True)
        if ep == int(epochs * 0.7):
            lr *= 0.3
    return W1, b1, W2, b2


# ------------------------------------------------------------- hardware models
def quant(x, levels):
    return np.round(np.clip(x, 0, 1) * (levels - 1)) / (levels - 1)

def decay(c, t, rng, target=0.5):
    """Ion count relaxes toward equilibrium, each cell at its own rate."""
    if t <= 0:
        return c
    r = rng.lognormal(0, RATE_SPREAD, size=c.shape)
    return target + (c - target) * np.exp(-t * r / TAU_COUNT)

class Chip:
    name = ""; kind = ""; area_per_weight = 1.0; cells_per_weight = 1
    count_levels = 2; species_states = 1; zero_row_sum = False; side_nm = 100
    def n_weights(self):
        return int(BUDGET_UM2 / self.area_per_weight)
    def hidden(self):
        return max(1, min(4096, self.n_weights() // (D_IN + N_CLASS)))
    def store(self, W, rng, t=0.0, **kw):      # -> effective weights as read back
        raise NotImplementedError
    analog = True

class Sram(Chip):
    analog = False; kind = "digital baseline"
    def __init__(self, bits):
        self.bits = bits; self.name = f"SRAM-{bits}b (N2, digital)"
        self.area_per_weight = bits * SRAM_BIT_UM2; self.cells_per_weight = bits
    def store(self, W, rng, t=0.0, **kw):
        s = np.abs(W).max(); q = 2 ** (self.bits - 1) - 1
        return np.round(W / s * q) / q * s

class IonPair(Chip):
    """Two ion cells per weight (G+ and G-), count only. Today's standard analog layout."""
    kind = "ion count"; cells_per_weight = 2; count_levels = LEVELS
    def __init__(self, name="ION-PAIR (2 cells/weight)", cell=ION_CELL_UM2, layers=1, side_nm=100):
        self.name = name; self.area_per_weight = 2 * cell / layers; self.side_nm = side_nm
    def store(self, W, rng, t=0.0, **kw):
        s = np.percentile(np.abs(W), 99.7); g = np.clip(W / s, -1, 1)
        sig = VERIFY_STD_LSB / (LEVELS - 1)
        cp = quant(np.maximum(g, 0), LEVELS) + sig * rng.normal(size=g.shape)
        cn = quant(np.maximum(-g, 0), LEVELS) + sig * rng.normal(size=g.shape)
        return (decay(cp, t, rng, 0.5) - decay(cn, t, rng, 0.5)) * s

class IonRef(Chip):
    """One cell per weight; sign comes from subtracting a shared mid-level reference
    column. Known trick. Costs one bit of range (the sign eats half the levels)."""
    kind = "ion count"; cells_per_weight = 1; count_levels = LEVELS
    def __init__(self, conserve=False):
        self.zero_row_sum = conserve
        self.name = "ION-REF+CONSERVE (row shares one reservoir)" if conserve else "ION-REF (1 cell + reference column)"
        self.area_per_weight = ION_CELL_UM2
    def store(self, W, rng, t=0.0, **kw):
        s = np.percentile(np.abs(W), 99.7); g = np.clip(W / s, -1, 1)
        c = quant(0.5 + g / 2, LEVELS) + VERIFY_STD_LSB / (LEVELS - 1) * rng.normal(size=g.shape)
        c = decay(c, t, rng, 0.5)
        if self.zero_row_sum:   # shared reservoir: the row's total ion count cannot change
            c -= c.mean(1, keepdims=True) - 0.5
        return (c - 0.5) * 2 * s

class IonIdent(Chip):
    """ARCH-IDENT: one cell per weight. Ion COUNT sets |w|, ion SPECIES sets the sign
    (Li-rich = +, Na-rich = -, 50/50 mix = 0). Read by letting each cell's own EMF
    drive the column: weight = G * (E_mid - E_cell). Species contrast relaxes with
    its own time constant because Li<->Na exchange needs no external electrons."""
    kind = "ion count x species"; cells_per_weight = 1; count_levels = LEVELS; species_states = 3
    def __init__(self, reservoir):
        self.reservoir = reservoir; self.tau_x = TAU_SPECIES[reservoir]
        self.name = f"ION-IDENT ({reservoir})"; self.area_per_weight = ION_CELL_UM2
    def species_contrast(self, t):
        return SPECIES_PURITY * math.exp(-t / self.tau_x)
    def store(self, W, rng, t=0.0, **kw):
        s = np.percentile(np.abs(W), 99.7); g = np.clip(W / s, -1, 1)
        c0 = G_MIN / G_MAX                       # a cell can never conduct less than G_MIN
        mag = np.abs(g)
        sign = np.where(mag < c0 / 2, 0.0, np.sign(g))
        c = c0 + (1 - c0) * quant((np.maximum(mag, c0) - c0) / (1 - c0), LEVELS)
        c = c + VERIFY_STD_LSB / (LEVELS - 1) * (1 - c0) * rng.normal(size=g.shape)
        c = decay(c, t, rng, 0.5)
        r = rng.lognormal(0, RATE_SPREAD, size=g.shape) if t > 0 else 1.0
        contrast = SPECIES_PURITY * np.exp(-t * r / self.tau_x) + SPECIES_STD * rng.normal(size=g.shape)
        return sign * contrast * c * s / SPECIES_PURITY


def infer(chip, params, X, rng, t=0.0):
    """Run the network on the chip. Digital chips are exact given their stored weights.
    Analog chips add DAC quantisation, Johnson noise on each column and an ADC."""
    W1, b1, W2, b2 = params
    acts = X
    for li, (W, b) in enumerate([(W1, b1), (W2, b2)]):
        We = chip.store(W, rng, t)
        if chip.analog:
            xs = np.percentile(np.abs(acts), 99.9) + 1e-12
            xq = np.round(np.clip(acts / xs, -1, 1) * (2 ** (DAC_BITS - 1) - 1)) / (2 ** (DAC_BITS - 1) - 1) * xs
            y = xq @ We.T
            ws = np.percentile(np.abs(W), 99.7)
            # Johnson noise: every cell on the column adds 4kT*G*B, whatever its weight
            n_cells = W.shape[1] * chip.cells_per_weight + (W.shape[1] if isinstance(chip, IonRef) else 0)
            sig_i = math.sqrt(4 * KT * n_cells * (G_MIN + G_MAX) / 2 / (2 * T_READ))
            drive = EMF_SPLIT / 2 if isinstance(chip, IonIdent) else V_READ
            unit = (G_MAX - G_MIN) * drive       # amps per unit of normalised weight x input
            y = y + sig_i / unit * ws * xs * rng.normal(size=y.shape)
            ys = np.percentile(np.abs(y), 99.9) + 1e-12   # CAL: ADC range re-fitted
            q = 2 ** (ADC_BITS - 1) - 1
            y = np.round(np.clip(y / ys, -1, 1) * q) / q * ys
        else:
            y = acts @ We.T
        y = y + b
        acts = np.maximum(y, 0) if li == 0 else y
    return acts

def accuracy(chip, params, X, y, rng, t=0.0):
    return float(np.mean([(infer(chip, params, X, rng, t).argmax(1) == y).mean() for _ in range(HW_TRIALS)]))


# ---------------------------------------------------------------------- report
def combos(chip, t=0.0):
    """Distinguishable states of the whole weight array, in bits (log2 of combinations)."""
    cells = int(BUDGET_UM2 / chip.area_per_weight * chip.cells_per_weight)
    if not chip.analog:
        return cells, 1.0, 0.0
    sig = math.hypot(VERIFY_STD_LSB / (LEVELS - 1), johnson_sigma_cell())
    cb = mi_bits(LEVELS, sig)
    sb = 0.0
    if isinstance(chip, IonIdent):
        # species read = contrast vs its cell-to-cell spread; 3 states spaced by `contrast`
        z = chip.species_contrast(t) / (2 * SPECIES_STD)
        err = math.erfc(z / math.sqrt(2))
        sb = species_bits(3, min(err, 2 / 3))
    return cells, cb, sb

def physics_table():
    rows = []
    jn = johnson_sigma_cell()
    for side in (100, 20, 5):
        n = ions_per_cell(side)
        open_loop = best_bits(math.hypot(1 / math.sqrt(n), jn), n + 1)
        verified = best_bits(jn, n + 1)
        rows.append(dict(side_nm=side, ions=round(n), open_loop_bits=round(open_loop[0], 2),
                         verified_bits=round(verified[0], 2), verified_levels=verified[1]))
    return rows

def main():
    rng = np.random.default_rng(7)
    (Xtr, ytr), (Xte, yte) = make_task(rng)
    chips = [Sram(8), Sram(4), IonPair(), IonRef(), IonRef(conserve=True),
             IonIdent("shared reservoir"), IonIdent("selective reservoirs"),
             IonPair(f"ION-STACK{STACK_LAYERS} (pairs, 20 nm, {STACK_LAYERS} layers)", XPT_CELL_UM2, STACK_LAYERS, 20)]
    times = [("fresh", 0.0), ("1 day", DAY), ("1 year", YEAR)]
    out = dict(budget_um2=BUDGET_UM2, physics=physics_table(), chips=[])
    cache = {}
    for chip in chips:
        H = chip.hidden()
        accs = {k: [] for k, _ in times}; ideal = []
        for s in range(SEEDS):
            key = (H, chip.zero_row_sum, s)
            if key not in cache:
                cache[key] = train(np.random.default_rng(100 + s), Xtr, ytr, H, zero_row_sum=chip.zero_row_sum)
            p = cache[key]; r = np.random.default_rng(1000 + s)
            W1, b1, W2, b2 = p
            ideal.append(float(((np.maximum(Xte @ W1.T + b1, 0) @ W2.T + b2).argmax(1) == yte).mean()))
            for k, t in times:
                accs[k].append(accuracy(chip, p, Xte, yte, r, t if chip.analog else 0.0))
        cells, cb, sb = combos(chip)
        row = dict(name=chip.name, kind=chip.kind, hidden=H, weights=H * (D_IN + N_CLASS), cells=cells,
                   count_bits_per_cell=round(cb, 2), species_bits_per_cell=round(sb, 2),
                   total_bits=round(cells * (cb + sb)),
                   float_acc=round(float(np.mean(ideal)), 4),
                   acc={k: round(float(np.mean(v)), 4) for k, v in accs.items()},
                   acc_std={k: round(float(np.std(v)), 4) for k, v in accs.items()})
        if isinstance(chip, IonIdent):
            row["total_bits_by_time"] = {k: round(cells * (cb + combos(chip, t)[2])) for k, t in times}
        out["chips"].append(row)
        print(f"{chip.name:48s} H={H:5d} cells={cells:7d} bits/cell={cb + sb:5.2f} total={row['total_bits']:8d} b"
              f"  acc fresh/day/year = " + " / ".join(f"{row['acc'][k]*100:5.1f}" for k, _ in times), flush=True)

    # read disturb of the EMF read: each read lets the cell's own battery push charge
    n100 = ions_per_cell(100)
    q_dc = (G_MIN + G_MAX) / 2 * (EMF_SPLIT / 2) * T_READ      # cell battery drives the column directly
    q_cap = 1e-15 * (EMF_SPLIT / 2)                            # cell charges a 1 fF sense capacitor instead
    out["emf_read_disturb"] = dict(ions_in_cell=round(n100),
                                   dc_read_ions_moved=round(q_dc / Q), dc_fraction_of_cell=round(q_dc / Q / n100, 2),
                                   cap_read_ions_moved=round(q_cap / Q), cap_reads_to_move_1pct=round(0.01 * n100 / (q_cap / Q), 1))
    out["johnson_sigma_cell"] = johnson_sigma_cell()
    print("\nphysics limit per cell:", json.dumps(out["physics"]))
    print("EMF read disturb:", json.dumps(out["emf_read_disturb"]))
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json"), "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
