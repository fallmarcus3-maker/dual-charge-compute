"""modules.py: can the cells be arranged into modules that each do one precise job?

Eight ideas, each tested with the cell and wire numbers of architecture.py.
  A  adder bus         the tiles that feed one output add their currents on a shared line; one conversion
  B  reference module  several reference columns, averaged
  C  table module      cells that hold exact data: few levels, one row read at a time, read slowly
  D  gates             a column of cells and a comparator as a majority gate (the carry of an adder)
  E  exact sums        binary cells, inputs one bit at a time, every column sum read as a whole number
  F  residue numbers   small exact sums in several moduli, recombined
  G  coarse + fine     a second cell per weight that holds the first cell's error
  H  checksum column   a column that should always equal the mean of the others
Also: the small test network of chip.py, run at the conductance architecture.py uses.

Run:  .venv/bin/python modules.py        (about 6 minutes on 2 threads; writes modules_results.json)
"""
import json, math, os, sys, time
import architecture as A                      # sets the thread caps before numpy loads
import numpy as np
from scipy.special import erfc
import sim, stress, chip, levels

HERE = os.path.dirname(os.path.abspath(__file__))
KB = 1.380649e-23
T_K = A.T_OP + 273.15
G_HI, G_LO = A.G_TOP, A.G_TOP / A.SPAN
WINDOW, G_MID = G_HI - G_LO, (G_HI + G_LO) / 2
V_READ, T_READ = A.V_READ, A.T_READ
SEG = A.RHO_LINE * A.PITCH / (A.LINE_W * A.LINE_H)      # ohm per cell-to-cell wire segment
SIGMA_CELL = A.cell()["count_noise_pct"] / 100          # stored error of one cell, as a fraction of its window
L = A.LEVELS
CLIP = 2.5                                              # weights clipped at this many standard deviations (levels.py)
X_RMS = 0.3                                             # [assumed] typical input, as a fraction of the largest input
BITS_IN = 8
Z = 7.0                                                 # "exact" means 7 standard deviations of margin: 1 error in 10^12
N = 256


def q_tail(z):
    return 0.5 * erfc(z / math.sqrt(2))


# ------------------------------------------------------------------ A, B: one output block fed by K tiles
def build_group(K, rng, samples=192, wires=True, sigma=SIGMA_CELL, one_sided=False, n_ref=8):
    """K tiles that feed the same 256 outputs: the currents with no noise, what was intended, and the
    conductance each line carries (for its thermal noise)."""
    W = rng.normal(size=(N, K * N))
    s = CLIP * W.std()
    target = np.round((0.5 + np.clip(W / s, -1, 1) / 2) * (L - 1)) / (L - 1)        # [output, input]
    x = rng.normal(size=(samples, K * N)) * X_RMS
    if one_sided:
        x = np.abs(x)
    q = 2 ** (BITS_IN - 1) - 1
    x = np.round(np.clip(x, -1, 1) * q) / q
    tiles = []
    for k in range(K):
        sl = slice(k * N, (k + 1) * N)
        c = np.full((N, N + n_ref), 0.5); c[:, :N] = target[:, sl].T
        G = G_LO + WINDOW * np.clip(c + sigma * rng.normal(size=c.shape), 0, 1)
        V = V_READ * x[:, sl]
        I = stress.crossbar_solver(G, SEG)(V.T).T if wires else V @ G
        tiles.append(dict(I=I, want=V @ (WINDOW * (target[:, sl].T - 0.5)), gsum=G.sum(0)))
    return tiles


def read_out(tiles, scheme, n_ref=1, t_read=T_READ, bits=8, thermal=True, n_cal=64, seed=0):
    """Error of the 256 results, as a fraction of their typical size.
    scheme 'tile': convert every tile's columns, correct each digitally, add (as chip.py does).
    scheme 'bus' : add the currents of all tiles first, convert once, correct once."""
    rng = np.random.default_rng(seed)
    raws = []
    for t in tiles:
        raw = t["I"][:, :N] - t["I"][:, N:N + n_ref].mean(1, keepdims=True)
        if thermal:
            sig = np.sqrt(4 * KB * T_K * t["gsum"] / (2 * t_read))
            raw = raw + sig[:N] * rng.normal(size=raw.shape)
            raw = raw + math.sqrt((sig[N:N + n_ref] ** 2).sum()) / n_ref * rng.normal(size=(len(raw), 1))
        raws.append(raw)

    def convert(raw, want):
        if bits:
            top = 1.3 * np.abs(raw[:n_cal]).max(); q = 2 ** (bits - 1) - 1
            raw = np.round(np.clip(raw / top, -1, 1) * q) / q * top
        rm, wm = raw[:n_cal].mean(0), want[:n_cal].mean(0)
        gain = ((raw[:n_cal] - rm) * (want[:n_cal] - wm)).sum(0) / (((raw[:n_cal] - rm) ** 2).sum(0) + 1e-300)
        return raw * gain + (wm - gain * rm)

    want = sum(t["want"] for t in tiles)
    got = sum(convert(r, t["want"]) for r, t in zip(raws, tiles)) if scheme == "tile" else convert(sum(raws), want)
    e = got[n_cal:] - want[n_cal:]
    return float(math.sqrt((e ** 2).mean() / (want[n_cal:] ** 2).mean()))


def part_ab(out):
    print("A, B. One block of 256 outputs fed by 32 tiles (8,192 inputs). Error of a result, as % of a typical result")
    rng = np.random.default_rng(1)
    t0 = time.time()
    g = build_group(32, rng)
    rows = {}
    def row(name, v):
        rows[name] = v * 100; print(f"   {name:66s} {v * 100:5.1f}%", flush=True)
    row("as built: every tile converted (8 bits), added digitally", read_out(g, "tile"))
    row("adder bus: currents added first, one 8-bit conversion", read_out(g, "bus"))
    row("adder bus, 6-bit conversion", read_out(g, "bus", bits=6))
    row("adder bus, 5-bit conversion", read_out(g, "bus", bits=5))
    row("adder bus, 10-bit conversion", read_out(g, "bus", bits=10))
    row("adder bus, 2 reference columns", read_out(g, "bus", n_ref=2))
    row("adder bus, 4 reference columns", read_out(g, "bus", n_ref=4))
    row("adder bus, 8 reference columns", read_out(g, "bus", n_ref=8))
    row("adder bus, read for 200 ns", read_out(g, "bus", t_read=2e-7))
    row("adder bus, read for 400 ns", read_out(g, "bus", t_read=4e-7))
    row("adder bus, 200 ns and 2 reference columns", read_out(g, "bus", t_read=2e-7, n_ref=2))
    row("adder bus, 200 ns and 8 reference columns", read_out(g, "bus", t_read=2e-7, n_ref=8))
    row("adder bus, 400 ns and 8 reference columns", read_out(g, "bus", t_read=4e-7, n_ref=8))
    row("parts: no thermal noise, perfect converter (cells and wires only)", read_out(g, "bus", thermal=False, bits=0))
    row("parts: same, every tile corrected on its own", read_out(g, "tile", thermal=False, bits=0))
    print(f"   ({time.time() - t0:.0f} s)")
    rng = np.random.default_rng(2)
    exact = build_group(32, rng, wires=False, sigma=0.0)
    row("parts: thermal noise only", read_out(exact, "bus", bits=0))
    row("parts: thermal noise only, 8 reference columns", read_out(exact, "bus", bits=0, n_ref=8))
    row("parts: 8-bit converter only, on the bus", read_out(exact, "bus", thermal=False))
    row("parts: 8-bit converters only, one per tile column", read_out(exact, "tile", thermal=False))
    cells = build_group(32, np.random.default_rng(2), wires=False)
    row("parts: stored cell error only", read_out(cells, "bus", thermal=False, bits=0))
    rng = np.random.default_rng(3)
    t0 = time.time()
    pos = build_group(32, rng, one_sided=True)
    row("inputs all positive: as built", read_out(pos, "tile"))
    row("inputs all positive: adder bus", read_out(pos, "bus"))
    rng = np.random.default_rng(4)
    wide = build_group(112, rng, samples=128)
    row("112 tiles (28,672 inputs): as built", read_out(wide, "tile"))
    row("112 tiles (28,672 inputs): adder bus", read_out(wide, "bus"))
    row("112 tiles (28,672 inputs): adder bus, 8 reference columns", read_out(wide, "bus", n_ref=8))
    print(f"   ({time.time() - t0:.0f} s)")
    # typical signal and noise on one tile column, in amperes
    sig_i = math.sqrt(N) * V_READ * X_RMS * WINDOW / (2 * CLIP)
    th = math.sqrt(4 * KB * T_K * N * G_MID / (2 * T_READ))
    out["bus"] = dict(rows=rows, typical_column_signal_na=sig_i * 1e9, column_thermal_noise_na=th * 1e9,
                      column_full_scale_na=N * V_READ * G_HI * 1e9, level_step_error_pct=100 / (L - 1) / math.sqrt(12) * 2 * CLIP)
    print(f"   one tile column: typical signal {sig_i * 1e9:.1f} nA, thermal noise {th * 1e9:.2f} nA, largest possible {N * V_READ * G_HI * 1e9:.0f} nA")
    print(f"   for scale: rounding weights to {L} levels alone changes a result by {out['bus']['level_step_error_pct']:.1f}%")


# ------------------------------------------------------------------ the small test network at this conductance
def toy(out):
    print("\nThe test network of chip.py (1,024 inputs, 512 hidden units, 10 classes), 16-level cells, no wire loss")
    old = sim.D_IN; sim.D_IN = 1024
    (Xtr, ytr), (Xte, yte) = sim.make_task(np.random.default_rng(7), latent=12, protos=60)
    sim.D_IN = old
    stress.quantize = levels.grid_quantize
    p = stress.train_qat(np.random.default_rng(400), Xtr, ytr, 512, 16, epochs=30)
    soft = levels.soft_acc(p, Xte, yte)
    print(f"   software, same 16-level weights: {soft * 100:.1f}%")
    base = dict(chip.CELLS["oxide"]); res = dict(software=soft, rows=[])
    n_ref = [1]
    def raw(self, x, rng):                          # as chip.Tile._raw, but one reference reading serves every output of the tile
        q = 2 ** (chip.DAC_BITS - 1) - 1
        I = self._currents(chip.V_READ * np.round(np.clip(x, -1, 1) * q) / q)
        col_g = self.G().sum(0); k = 4 * chip.K_B * (chip.T_OPERATE_C + 273.15) / (2 * self.cell["t_read"])
        return (I[:, :N] - I[:, N:] + np.sqrt(k * col_g[:N]) * rng.normal(size=(len(x), N))
                + math.sqrt(k * col_g[N] / n_ref[0]) * rng.normal(size=(len(x), 1)))
    old_raw = chip.Tile._raw; chip.Tile._raw = raw

    def bus_acc(c, X, y, bits):
        acts = X
        for li, layer in enumerate(c.plan):
            yv = np.zeros((len(acts), layer["W"].shape[0])); groups = {}
            for bl in layer["blocks"]:
                groups.setdefault(bl["o"], []).append(bl)
            for o, bls in groups.items():
                def raw_of(a):
                    tot = 0.0
                    for bl in bls:
                        xin = np.zeros((len(a), N)); w = bl["i"][1] - bl["i"][0]
                        xin[:, :w] = a[:, bl["i"][0]:bl["i"][1]]
                        tot = tot + c.tiles[bl["tile"]]._raw(xin, c.rng)
                    return tot[:, :o[1] - o[0]]
                raw = raw_of(layer["cal"]); top = 1.3 * np.abs(raw).max(); q = 2 ** (bits - 1) - 1
                conv = lambda r: np.round(np.clip(r / top, -1, 1) * q) / q * top
                raw = conv(raw); want = layer["cal"] @ layer["W"][o[0]:o[1]].T
                rm, wm = raw.mean(0), want.mean(0)
                gain = ((raw - rm) * (want - wm)).sum(0) / (((raw - rm) ** 2).sum(0) + 1e-300)
                yv[:, o[0]:o[1]] = (conv(raw_of(acts / layer["xs"])) * gain + wm - gain * rm) * layer["xs"]
            yv += layer["b"]
            acts = np.maximum(yv, 0) if li < len(c.plan) - 1 else yv
        return float((acts.argmax(1) == y).mean())

    print(f"   {'top conductance':>16s} {'read time':>10s} {'as built':>9s} {'adder bus':>10s} {'adder bus, 8 reference columns':>31s}")
    for g_top in (1e-6, 100e-9):
        for t_read in (100e-9, 200e-9, 400e-9):
            if g_top == 1e-6 and t_read != 100e-9:
                continue
            chip.CELLS["oxide"] = dict(base, g_top=g_top, levels=16, t_read=t_read)
            c = chip.Chip("oxide", wires=False, seed=1)
            c.compile([(p[0], p[1]), (p[2], p[3])], Xtr[:2000])
            for layer in c.plan:
                layer["ws"] = float(np.abs(layer["W"]).max())
            n_ref[0] = 1
            c.program()
            a = float(np.mean([c.accuracy(Xte, yte) for _ in range(3)]))
            b1 = float(np.mean([bus_acc(c, Xte, yte, 8) for _ in range(3)]))
            n_ref[0] = 8                                                # 8 reference columns averaged: their stored error averages too
            for t in c.tiles:
                t.c[:, N] = 0.5 + (t.c[:, N] - 0.5) / math.sqrt(8)
            b8 = float(np.mean([bus_acc(c, Xte, yte, 8) for _ in range(3)]))
            res["rows"].append(dict(g_top_ns=g_top * 1e9, t_read_ns=t_read * 1e9, as_built=a, bus=b1, bus_8_references=b8))
            print(f"   {g_top * 1e9:13.0f} nS {t_read * 1e9:7.0f} ns {a * 100:8.1f}% {b1 * 100:9.1f}% {b8 * 100:30.1f}%", flush=True)
    chip.CELLS["oxide"] = base; chip.Tile._raw = old_raw
    out["toy"] = res


def model_weights():
    M = A.MODEL; h = M["hidden"]; kv = M["kv_heads"] * M["head_dim"]
    return M["layers"] * (2 * h * h + 2 * kv * h + 3 * M["mlp"] * h) + 2 * M["vocab"] * h


# ------------------------------------------------------------------ C: table module
def table(out):
    print("\nC. Table module: cells holding exact data, one row read at a time. Chance that one cell is read wrong")
    g_line = N * G_MID * 2                               # the column and a reference column; every cell stays connected
    rows = []; pick = None
    print(f"   {'levels':>6s} {'bits':>5s}" + "".join(f"{t:>12.1f} us" for t in (0.1, 0.4, 1.6, 6.4, 25.6)))
    for lv in (2, 4, 8, 16):
        line = f"   {lv:6d} {math.log2(lv):5.0f}"
        for t in (0.1e-6, 0.4e-6, 1.6e-6, 6.4e-6, 25.6e-6):
            th = math.sqrt(4 * KB * T_K * g_line / (2 * t)) / (V_READ * WINDOW)
            p = 2 * (lv - 1) / lv * q_tail(0.5 / (lv - 1) / math.hypot(SIGMA_CELL, th))
            rows.append(dict(levels=lv, read_us=t * 1e6, p_wrong=p)); line += f"{p:15.1e}"
            if p < 1e-9 and (pick is None or lv > pick[0]):          # most bits per cell that still reads safely, at its shortest read
                pick = (lv, t, p)
        print(line)
    lv, t, p = pick
    M = A.MODEL
    outs = M["hidden"] * 3 + 2 * M["kv_heads"] * M["head_dim"] + 2 * M["mlp"]            # converted results per model layer
    cal_mb = (outs * M["layers"] + M["vocab"]) * 2 * 2 / 1e6                              # gain and offset, 16 bits each
    trim_mb = (A.E_BLOCKS_X * A.E_BLOCKS_Y * A.E_STACKS_X * A.E_STACKS_Y * A.E_LAYERS * A.E_ROWS) / 1e6
    need_bits = (cal_mb + trim_mb) * 8e6 * 72 / 64                                        # with a single-error-correcting code
    per_stack = N * N * math.log2(lv) * A.LAYERS
    stacks = math.ceil(need_bits / per_stack)
    g = A.geometry()
    pitch_mm2 = g["stack_pitch_um"][0] * g["stack_pitch_um"][1] / 1e6
    sram_mm2 = (cal_mb + trim_mb) * 8 / 38.1
    out["table"] = dict(rows=rows, levels=lv, bits_per_cell=math.log2(lv), read_us=t * 1e6, p_wrong=p,
                        calibration_mb=cal_mb, trim_mb=trim_mb, stacks=stacks, share_of_stacks_pct=stacks / g["stacks"] * 100,
                        mm2=stacks * pitch_mm2, sram_mm2_at_38_mbit=sram_mm2,
                        read_whole_table_s_one_stack=A.LAYERS * N * t, results_per_layer=outs,
                        mb_per_s_per_stack=N * math.log2(lv) / 8 / t / 1e6,
                        spare_stacks=g["stacks"] - math.ceil(model_weights() / g["weights_stack"]))
    print(f"   chosen: {lv} levels ({math.log2(lv):.0f} bits per cell), {t * 1e6:.1f} us per row, {p:.0e} wrong per cell before the code corrects")
    print(f"   the die has {out['table']['spare_stacks']} stacks more than the model's {model_weights() / 1e9:.2f} billion weights need")
    print(f"   needed: {cal_mb:.0f} MB of correction numbers + {trim_mb:.0f} MB of trim = {stacks} stacks "
          f"({stacks / g['stacks'] * 100:.2f}% of the die's stacks, {stacks * pitch_mm2:.2f} mm2; as 2 nm memory {sram_mm2:.0f} mm2)")


# ------------------------------------------------------------------ D: gates
def gates(out):
    print("\nD. A majority gate from a column of cells (each input on a pair of rows) and a comparator")
    rows = []
    print(f"   {'inputs':>6s} {'wrong, however long the read':>30s} {'read time for 1 wrong in 10^12':>32s}")
    for n in (3, 5, 9, 17, 31, 63, 127, 255):
        margin = 0.5                                                   # in units of one cell's window at the read voltage
        static = SIGMA_CELL * math.sqrt(2 * n)                         # n driven cells on the column, n on the reference
        floor = q_tail(margin / static)
        left = (margin / Z) ** 2 - static ** 2
        t = 4 * KB * T_K * 2 * n * (G_HI + G_LO) / (2 * left * (V_READ * WINDOW) ** 2) if left > 0 else None
        rows.append(dict(inputs=n, floor=floor, read_ns=t * 1e9 if t else None))
        print(f"   {n:6d} {floor:30.1e} {(f'{t * 1e9:.1f} ns' if t else 'never'):>32s}")
    out["gates"] = dict(rows=rows, logic_gate_ps=10.0, logic_majority3_um2=12 / 300, comparator_um2=0.5,
                        largest_exact_fan_in=max(r["inputs"] for r in rows if r["read_ns"]))
    print("   for scale [assumed]: a 3-input majority gate in the logic underneath is about 12 transistors (0.04 um2) and switches in about 10 ps;")
    print("   the comparator this needs is about 0.5 um2 on its own")


# ------------------------------------------------------------------ E: exact sums, one bit at a time
def exact(out):
    print("\nE. Exact sums: binary cells, inputs one bit at a time, each column sum read as a whole number")
    rows = []
    for t in (100e-9, 400e-9, 1.6e-6):
        th = math.sqrt(4 * KB * T_K * N * G_MID / (2 * t)) / (V_READ * WINDOW)
        left = (0.5 / Z) ** 2 - th ** 2
        n = int(left / SIGMA_CELL ** 2) if left > 0 else 0              # rows that may be driven at once
        reads = BITS_IN * math.ceil(N / 2 / n) if n else None           # half the rows carry a 1 in any bit plane
        rows.append(dict(read_ns=t * 1e9, rows_at_once=n, reads_per_product=reads,
                         time_vs_analog=reads * t / T_READ if reads else None))
        print(f"   read {t * 1e9:6.0f} ns: {n:3d} rows may be driven at once -> {reads} reads for one 8-bit product, "
              f"{reads * t / T_READ:.0f}x the time, {int(math.log2(L))}x the cells" if n else f"   read {t * 1e9:6.0f} ns: not possible")
    out["exact"] = dict(rows=rows, cells_per_weight=int(math.log2(L)))


# ------------------------------------------------------------------ F: residue numbers
def residue(out):
    print("\nF. Residue numbers: a product of two residues must be read as a whole number")
    rows = []
    for m in (3, 4, 5, 7, 16):
        one = SIGMA_CELL * (m - 1) ** 2                                 # one cell at the largest input, in product units
        n = int((0.5 / Z / one) ** 2)
        rows.append(dict(modulus=m, error_of_one_product=one, cells_per_exact_sum=n))
        print(f"   modulus {m:2d}: one product is off by {one:.2f} of a unit; cells that can be added and still read exactly: {n}")
    out["residue"] = rows


# ------------------------------------------------------------------ G: coarse + fine
def pair(out):
    print("\nG. A second cell per weight that holds the first cell's error, scaled down 16 times")
    step = 1 / (L - 1) / math.sqrt(12)
    rms = 1 / (2 * CLIP)                                                # typical weight, as a fraction of the window
    one = math.hypot(step, SIGMA_CELL) / rms
    t_meas = 0.8e-3                                                     # [assumed] read long enough to measure the first cell this well
    th = math.sqrt(4 * KB * T_K * N * G_MID * 2 / (2 * t_meas)) / (V_READ * WINDOW)
    two = math.hypot(math.hypot(step, SIGMA_CELL) / L, th) / rms
    lv = json.load(open(os.path.join(HERE, "levels_results.json")))
    acc = {r["levels"]: r["chip"] for r in lv["rows"]}
    out["pair"] = dict(weight_error_one_cell_pct=one * 100, weight_error_pair_pct=two * 100,
                       toy_chip_accuracy_16_levels=acc.get(16), toy_chip_accuracy_100_levels=acc.get(100),
                       weights_on_die_billion=A.geometry()["weights_die"] / 2e9)
    print(f"   error of a stored weight: {one * 100:.1f}% of a typical weight with one cell, {two * 100:.1f}% with the pair")
    print(f"   but the die then holds {A.geometry()['weights_die'] / 2e9:.1f} billion weights instead of {A.geometry()['weights_die'] / 1e9:.1f}, "
          f"and on the test task finer weights bought nothing (levels.py: {acc.get(16) * 100:.1f}% at 16 levels, {acc.get(100) * 100:.1f}% at 100)")


# ------------------------------------------------------------------ H: checksum column
def checksum(out):
    print("\nH. Checksum column: one column per tile holds the mean of the other 256, so its current should equal their mean")
    th = math.sqrt(4 * KB * T_K * N * G_MID / (2 * T_READ))
    stuck = V_READ * X_RMS * WINDOW / 2 / N                             # one cell stuck half a window off, seen in the mean
    snr = stuck / th
    reads_located = (5 / snr) ** 2                                      # with a running sum per input row
    reads_blind = 2 * (5 / snr ** 2) ** 2                               # watching only the size of the mismatch
    per_s = json.load(open(os.path.join(HERE, "architecture.json")))["electron"]["speed"]["tokens_per_s_all_streams"]
    selftest = A.LAYERS * N * 3.2e-6
    out["checksum"] = dict(per_read_signal_over_noise=snr, reads_with_a_sum_per_row=reads_located, reads_without=reads_blind,
                           seconds_with=reads_located / per_s, hours_without=reads_blind / per_s / 3600,
                           sums_needed_billion=A.geometry()["tile_layers"] * N / 1e9, direct_self_test_ms_per_stack=selftest * 1e3)
    print(f"   one stuck cell shifts the mismatch by {snr:.3f} of its noise per read")
    print(f"   found after {reads_located:,.0f} reads ({reads_located / per_s:.0f} s) only if every row keeps its own running sum "
          f"({A.geometry()['tile_layers'] * N / 1e9:.2f} billion sums); otherwise {reads_blind:.1e} reads ({reads_blind / per_s / 3600:,.0f} hours)")
    print(f"   cells that all fade by the same share leave no mismatch at all")
    print(f"   reading every row of a stack directly, the way the table module reads, takes {selftest * 1e3:.1f} ms")


def main():
    out = {}; t0 = time.time()
    only = sys.argv[1:]
    for name, fn in (("ab", part_ab), ("toy", toy), ("table", table), ("gates", gates), ("exact", exact),
                     ("residue", residue), ("pair", pair), ("checksum", checksum)):
        if not only or name in only:
            fn(out)
    if not only:
        json.dump(out, open(os.path.join(HERE, "modules_results.json"), "w"), indent=1)
    print(f"\n({time.time() - t0:.0f} s)")


if __name__ == "__main__":
    main()
