"""The dual charge inference chip, as a working simulated design.

  Tile      256x256 ion cells + a reference column, row drivers (DAC), column converters (ADC).
            Solved as a real resistor network, so wire resistance is included.
  Chip      a set of tiles + a digital core. Keeps the clock and the energy meter.
  compile   cuts a trained network into 256x256 blocks, one per tile, and writes the program.

Instruction set (from the "Programming and density" page, minus on-chip learning):
  HEAT t        warm one tile to its write temperature (oxide cells only)
  SETW t, blk   write-and-verify a block of weights into tile t
  CAL t         run known vectors through tile t, fit a gain and offset per column
  MVM t, x->y   put x on the rows, read the column sums
  ACC / ACT     add partial sums, add bias, apply ReLU (digital core)
  REFRESH t     re-read every cell and nudge the ones that drifted

Life cycle run by main(): program model A -> run -> sit at 85 C -> refresh -> swap in model B.

Run:  .venv/bin/python chip.py [oxide|proton] [--no-wires]
"""
import json, math, os, sys, time
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim, stress

HERE = os.path.dirname(os.path.abspath(__file__))
K_B, K_EV, YEAR, DAY = 1.380649e-23, 8.617e-5, 3.156e7, 86400.0
N = 256                      # tile is N inputs x N outputs
PITCH_NM = 100.0             # cell pitch
R_WIRE = 5.0                 # ohm per cell-to-cell wire segment
V_READ = 0.2
ADC_BITS = DAC_BITS = 8
E_ADC = 1.9e-12              # J per conversion (modelled figure, not a measurement)
T_ADC = 10e-9                # s per conversion, all columns at once (assumed)
MAX_ROUNDS = 12              # write-verify passes before giving up on a cell
PULSE_SPREAD = 0.3           # each pulse moves the cell by 1 step +- 30% (assumed)
RATE_SPREAD = 0.5            # cell-to-cell spread of drift rate (assumed)
INSULATION_UM, INSULATION_K = 1.0, 1.0   # thermal barrier under a tile: thickness, W/m/K (assumed)
T_OPERATE_C = 85.0

# Cell numbers come from cells.py (measured device values and the stated assumptions).
# One extra assumption here: the cell is shaped so its top conductance is G_TOP, keeping the
# measured on/off span. Measured devices are far wider than a 100 nm cell.
CELLS = {
    "oxide": dict(name="TaOx on zirconia film (Li 2025)", levels=100, native_levels=100, span=40.0, g_top=1e-6, t_read=1e-7,
                  mode="relax", ret_frac=0.10, ret_s=DAY, ret_c=400.0, ea=1.1, write_s=8e-4, write_c=400.0),
    "proton": dict(name="tungsten oxide with ZrO2 (Cui 2023)", levels=64, span=20.0, g_top=20e-9, t_read=1e-6,
                   mode="power", nu=(0.0002, 0.005), write_s=3.0, write_c=None),
}


class Tile:
    def __init__(self, cell, chip, idx, wires=True):
        self.cell, self.chip, self.idx, self.wires = cell, chip, idx, wires
        self.g_max = cell["g_top"]; self.g_min = self.g_max / cell["span"]
        self.L = cell["levels"]; self.lsb = 1.0 / (self.L - 1)
        self.step = 1.0 / (max(self.L, cell.get("native_levels", self.L)) - 1)   # size of one write pulse
        self.c = np.full((N, N + 1), 0.5)          # [input row, output column]; last column = reference
        self.target = self.c.copy()
        self.gain = np.ones(N); self.offset = np.zeros(N); self.adc_range = 1.0
        self.used_out = N; self._run = None

    # ---- physics helpers
    def G(self):
        return self.g_min + (self.g_max - self.g_min) * np.clip(self.c, 0, 1)

    def read_sigma(self):
        """Noise of reading ONE cell, as a fraction of the conductance window."""
        return math.sqrt(4 * K_B * (T_OPERATE_C + 273.15) * self.g_max / (2 * self.cell["t_read"])) / ((self.g_max - self.g_min) * V_READ)

    def _verify(self, rng):
        """Write-and-verify every cell toward self.target. Returns (rounds, pulses, seconds)."""
        cell = self.cell; pulses = 0; seconds = 0.0; rounds = 0
        for rounds in range(1, MAX_ROUNDS + 1):
            seen = self.c + self.read_sigma() * rng.normal(size=self.c.shape)      # READG every cell
            steps = np.round((self.target - seen) / self.step)
            todo = np.abs(steps) >= 1
            self.chip.meter["cell_reads"] += self.c.size
            if not todo.any():
                break
            n = np.abs(steps)
            move = np.sign(steps) * self.step * (n + PULSE_SPREAD * np.sqrt(n) * rng.normal(size=n.shape))
            self.c = np.clip(self.c + np.where(todo, move, 0.0), 0, 1)
            pulses += int(n.sum())
            seconds += float(n.max(axis=1).sum()) * cell["write_s"]     # one row at a time, columns in parallel
        self._run = None
        return rounds, pulses, seconds

    # ---- instructions
    def setw(self, block, scale, rng):
        """SETW: block is [outputs, inputs] of signed weights; scale maps |w| = scale to full range."""
        o, i = block.shape
        self.block, self.scale, self.used_out = np.zeros((N, N)), scale, o
        self.block[:o, :i] = block
        g = np.clip(self.block / scale, -1, 1)
        self.target = np.full((N, N + 1), 0.5)
        self.target[:, :N] = (np.round((0.5 + g / 2) * (self.L - 1)) / (self.L - 1)).T
        m = self.chip.meter; heat_j = 0.0
        rounds, pulses, seconds = self._verify(rng)
        if self.cell["write_c"]:                    # HEAT: hold the tile hot for the whole write
            area = (N * PITCH_NM * 1e-9) ** 2; dT = self.cell["write_c"] - T_OPERATE_C
            heat_j = INSULATION_K * area / (INSULATION_UM * 1e-6) * dT * seconds
        m["write_s"] += seconds; m["write_pulses"] += pulses; m["heater_j"] += heat_j
        return dict(rounds=rounds, pulses=pulses, seconds=seconds, heater_j=heat_j)

    def refresh(self, rng):
        before = float(np.abs(self.c - self.target).mean() / self.lsb)
        rounds, pulses, seconds = self._verify(rng)
        heat_j = 0.0
        if self.cell["write_c"]:
            area = (N * PITCH_NM * 1e-9) ** 2
            heat_j = INSULATION_K * area / (INSULATION_UM * 1e-6) * (self.cell["write_c"] - T_OPERATE_C) * seconds
        m = self.chip.meter; m["write_s"] += seconds; m["write_pulses"] += pulses; m["heater_j"] += heat_j
        return dict(mean_error_lsb_before=before, pulses=pulses, seconds=seconds, heater_j=heat_j)

    def age(self, seconds, temp_c, rng):
        """Let every cell drift for `seconds` at temp_c."""
        cell = self.cell
        if cell["mode"] == "power":
            lo, hi = cell["nu"]; t0, t1 = self.chip.age_s + 1.0, self.chip.age_s + 1.0 + seconds
            if not hasattr(self, "nu"):
                self.nu = np.exp(rng.uniform(math.log(lo), math.log(hi), size=self.c.shape))
            self.c = (self.G() * (t1 / t0) ** -self.nu - self.g_min) / (self.g_max - self.g_min)
        else:
            tau_ref = -cell["ret_s"] / math.log(1 - cell["ret_frac"])
            tau = tau_ref * math.exp(cell["ea"] / K_EV * (1 / (temp_c + 273.15) - 1 / (cell["ret_c"] + 273.15)))
            if not hasattr(self, "rate"):
                self.rate = rng.lognormal(0, RATE_SPREAD, size=self.c.shape)
            self.c = 0.5 + (self.c - 0.5) * np.exp(-seconds * self.rate / tau)
        self._run = None

    def _currents(self, V):
        """V: [samples, N] row voltages -> column currents [samples, N+1]."""
        if not self.wires:
            return V @ self.G()
        if self._run is None:
            self.chip.drop_solvers(keep=self)
            self._run = stress.crossbar_solver(self.G(), R_WIRE)
        return self._run(V.T).T

    def _raw(self, x, rng):
        """Analog part of MVM: DAC -> crossbar -> subtract reference -> ADC. x in [-1, 1]."""
        q = 2 ** (DAC_BITS - 1) - 1
        xq = np.round(np.clip(x, -1, 1) * q) / q
        I = self._currents(V_READ * xq)
        col_g = self.G().sum(0)
        sig = np.sqrt(4 * K_B * (T_OPERATE_C + 273.15) * (col_g[:N] + col_g[N]) / (2 * self.cell["t_read"]))
        raw = I[:, :N] - I[:, N:] + sig * rng.normal(size=(len(x), N))
        m = self.chip.meter
        m["mvms"] += len(x); m["conversions"] += len(x) * self.used_out
        m["adc_j"] += len(x) * self.used_out * E_ADC
        m["cell_j"] += float((((V_READ * xq) ** 2) @ self.G().sum(1)).sum()) * self.cell["t_read"]   # heat in the cells
        return raw

    def _adc(self, raw):
        q = 2 ** (ADC_BITS - 1) - 1
        return np.round(np.clip(raw / self.adc_range, -1, 1) * q) / q * self.adc_range

    def cal(self, x_cal, rng):
        """CAL: the digital core knows the intended weights, so it knows the right answers."""
        raw = self._raw(x_cal, rng)
        self.adc_range = 1.3 * np.abs(raw[:, :self.used_out]).max() + 1e-30
        raw = self._adc(raw); want = x_cal @ self.block.T
        rm, wm = raw.mean(0), want.mean(0)
        self.gain = ((raw - rm) * (want - wm)).sum(0) / (((raw - rm) ** 2).sum(0) + 1e-300)
        self.offset = wm - self.gain * rm

    def mvm(self, x, rng):
        return self._adc(self._raw(x, rng)) * self.gain + self.offset


class Chip:
    def __init__(self, cell_key, wires=True, seed=0):
        self.cell = CELLS[cell_key]; self.wires = wires; self.rng = np.random.default_rng(seed)
        self.tiles = []; self.plan = []; self.listing = []; self.age_s = 0.0
        self.meter = dict(mvms=0, conversions=0, adc_j=0.0, cell_j=0.0, cell_reads=0, write_pulses=0, write_s=0.0, heater_j=0.0)

    def drop_solvers(self, keep=None):
        for t in self.tiles:
            if t is not keep:
                t._run = None

    def compile(self, layers, x_sample):
        """layers: list of (W [out, in], bias). Cuts each W into tile-sized blocks and records the
        input scale of each layer from sample data. Returns the human-readable program."""
        self.plan, self.listing, acts, t = [], [], x_sample, 0
        for li, (W, b) in enumerate(layers):
            xs = float(np.percentile(np.abs(acts), 99.9)) + 1e-12
            ws = float(np.percentile(np.abs(W), 99.7))
            blocks = []
            for o0 in range(0, W.shape[0], N):
                for i0 in range(0, W.shape[1], N):
                    blocks.append(dict(tile=t, o=(o0, min(o0 + N, W.shape[0])), i=(i0, min(i0 + N, W.shape[1]))))
                    self.listing.append(f"SETW t{t}, L{li + 1}[{o0}:{blocks[-1]['o'][1]}, {i0}:{blocks[-1]['i'][1]}]")
                    t += 1
            for bl in blocks:
                self.listing.append(f"MVM  t{bl['tile']}, x{li}[{bl['i'][0]}:{bl['i'][1]}] -> p{bl['tile']}")
            self.listing.append(f"ACC  x{li + 1} = sum(p) + bias{li + 1}" + ("; ACT relu" if li < len(layers) - 1 else ""))
            self.plan.append(dict(W=W, b=b, xs=xs, ws=ws, blocks=blocks, cal=acts[:64] / xs))
            acts = np.maximum(acts @ W.T + b, 0)
        while len(self.tiles) < t:
            self.tiles.append(Tile(self.cell, self, len(self.tiles), self.wires))
        return self.listing

    def program(self):
        """HEAT + SETW + CAL for every tile. Returns totals."""
        tot = dict(pulses=0, seconds=0.0, heater_j=0.0, rounds=0)
        for layer in self.plan:
            for bl in layer["blocks"]:
                tile = self.tiles[bl["tile"]]
                r = tile.setw(layer["W"][bl["o"][0]:bl["o"][1], bl["i"][0]:bl["i"][1]], layer["ws"], self.rng)
                for k in ("pulses", "seconds", "heater_j"):
                    tot[k] += r[k]
                tot["rounds"] = max(tot["rounds"], r["rounds"])
        self.calibrate()
        return tot

    def calibrate(self):
        for layer in self.plan:
            for bl in layer["blocks"]:
                xc = np.zeros((len(layer["cal"]), N)); w = bl["i"][1] - bl["i"][0]
                xc[:, :w] = layer["cal"][:, bl["i"][0]:bl["i"][1]]
                self.tiles[bl["tile"]].cal(xc, self.rng)

    def refresh(self):
        tot = dict(pulses=0, seconds=0.0, heater_j=0.0, mean_error_lsb_before=0.0)
        for tile in self.tiles:
            r = tile.refresh(self.rng)
            for k in ("pulses", "seconds", "heater_j"):
                tot[k] += r[k]
            tot["mean_error_lsb_before"] = max(tot["mean_error_lsb_before"], r["mean_error_lsb_before"])
        self.calibrate()
        return tot

    def age(self, seconds, temp_c=T_OPERATE_C):
        for tile in self.tiles:
            tile.age(seconds, temp_c, self.rng)
        self.age_s += seconds

    def run(self, x):
        """Execute the compiled program on a batch of inputs."""
        acts = x
        for li, layer in enumerate(self.plan):
            y = np.zeros((len(acts), layer["W"].shape[0]))
            for bl in layer["blocks"]:
                xin = np.zeros((len(acts), N)); w = bl["i"][1] - bl["i"][0]
                xin[:, :w] = acts[:, bl["i"][0]:bl["i"][1]] / layer["xs"]
                out = self.tiles[bl["tile"]].mvm(xin, self.rng) * layer["xs"]
                y[:, bl["o"][0]:bl["o"][1]] += out[:, :bl["o"][1] - bl["o"][0]]       # ACC
            y += layer["b"]
            acts = np.maximum(y, 0) if li < len(self.plan) - 1 else y                 # ACT
        return acts

    def accuracy(self, X, y):
        return float((self.run(X).argmax(1) == y).mean())


# ----------------------------------------------------------------------- demo
def make_model(task_seed, hidden=512, d_in=256, latent=12, protos=60):
    """A harder version of the task (600 blobs in 12-D), so that model size matters."""
    old = sim.D_IN; sim.D_IN = d_in
    (Xtr, ytr), (Xte, yte) = sim.make_task(np.random.default_rng(task_seed), latent=latent, protos=protos)
    W1, b1, W2, b2 = sim.train(np.random.default_rng(100 + task_seed), Xtr, ytr, hidden)
    sim.D_IN = old
    soft = float(((np.maximum(Xte[:1000] @ W1.T + b1, 0) @ W2.T + b2).argmax(1) == yte[:1000]).mean())   # same 1000 samples the chip sees
    return dict(layers=[(W1, b1), (W2, b2)], Xtr=Xtr, ytr=ytr, Xte=Xte[:1000], yte=yte[:1000], software=soft)

def fmt_t(s):
    for unit, n in (("years", YEAR), ("days", DAY), ("hours", 3600), ("minutes", 60), ("s", 1), ("ms", 1e-3), ("us", 1e-6)):
        if s >= n:
            return f"{s / n:.3g} {unit}"
    return f"{s * 1e9:.3g} ns"

def fmt_j(j):
    for unit, n in (("J", 1), ("mJ", 1e-3), ("uJ", 1e-6), ("nJ", 1e-9), ("pJ", 1e-12)):
        if j >= n:
            return f"{j / n:.3g} {unit}"
    return f"{j * 1e15:.3g} fJ"

def main():
    args = sys.argv[1:]
    key = next((a for a in args if a in CELLS), "oxide"); wires = "--no-wires" not in args
    cell = CELLS[key]; t0 = time.time()
    print(f"CHIP with {key} cell: {cell['name']}; wire resistance {'on' if wires else 'off'}\n")
    A, B = make_model(7), make_model(11)
    chip = Chip(key, wires)
    listing = chip.compile(A["layers"], A["Xtr"][:2000])
    n_tiles = len(chip.tiles); weights = sum(W.size for W, _ in A["layers"])
    print("program:"); [print("   " + line) for line in listing]
    array_um2 = n_tiles * (N * PITCH_NM * 1e-3) ** 2
    bits = sim.mi_bits(cell["levels"], math.hypot(0.29 / (cell["levels"] - 1), chip.tiles[0].read_sigma()))
    print(f"\nlayout: {n_tiles} tiles, {n_tiles * N * (N + 1):,} cells, array {array_um2:,.0f} um2, "
          f"{cell['levels']} levels = {bits:.1f} bits per cell; model A uses {weights:,} weights")
    out = dict(cell=key, wires=wires, tiles=n_tiles, array_um2=array_um2, bits_per_cell=bits, weights=weights, steps=[])

    def step(label, acc=None, **extra):
        out["steps"].append(dict(label=label, acc=acc, **extra))
        print(f"   {label:46s}" + (f" accuracy {acc*100:5.1f}%" if acc is not None else "") +
              "".join(f"  {k} {v}" for k, v in extra.items()), flush=True)

    print(f"\nlife cycle (software accuracy of model A: {A['software']*100:.1f}%)")
    r = chip.program()
    step("program model A", None, time=fmt_t(r["seconds"]), pulses=f"{r['pulses']:,}", passes=r["rounds"],
         heater=fmt_j(r["heater_j"]) if r["heater_j"] else "none")
    m0 = dict(chip.meter)
    step("run, fresh", chip.accuracy(A["Xte"], A["yte"]))
    n = len(A["Xte"]); m = chip.meter
    e_inf = (m["adc_j"] - m0["adc_j"] + m["cell_j"] - m0["cell_j"]) / n
    t_inf = len(chip.plan) * (cell["t_read"] + T_ADC)
    out["per_inference"] = dict(energy_j=e_inf, adc_j=(m["adc_j"] - m0["adc_j"]) / n, cell_j=(m["cell_j"] - m0["cell_j"]) / n,
                                time_s=t_inf, conversions=(m["conversions"] - m0["conversions"]) / n)
    for label, dt in (("after 30 days at 85 C, no refresh", 30 * DAY), ("after 1 year at 85 C, no refresh", YEAR - 30 * DAY),
                      ("after 10 years at 85 C, no refresh", 9 * YEAR)):
        chip.age(dt); chip.calibrate()
        step(label + " (recalibrated)", chip.accuracy(A["Xte"], A["yte"]))
    r = chip.refresh()
    step("refresh, then run", chip.accuracy(A["Xte"], A["yte"]), time=fmt_t(r["seconds"]), pulses=f"{r['pulses']:,}",
         drift_before=f"{r['mean_error_lsb_before']:.2f} steps")
    chip.compile(B["layers"], B["Xtr"][:2000]); r = chip.program()
    step(f"swap in model B (software {B['software']*100:.1f}%)", chip.accuracy(B["Xte"], B["yte"]), time=fmt_t(r["seconds"]),
         heater=fmt_j(r["heater_j"]) if r["heater_j"] else "none")

    pi = out["per_inference"]
    print(f"\nper inference: {fmt_t(pi['time_s'])} ({1 / pi['time_s']:,.0f} per second if run back to back), "
          f"{fmt_j(pi['energy_j'])} = converters {fmt_j(pi['adc_j'])} + cells {fmt_j(pi['cell_j'])}")

    # SRAM chip on the same array footprint, weights trained at 1 or 2 bits; keep the better one
    sram_bits = array_um2 / sim.SRAM_BIT_UM2; best = None
    for wb in (1, 2):
        h = int(sram_bits / wb) // (256 + sim.N_CLASS)
        p = stress.train_qat(np.random.default_rng(300), A["Xtr"], A["ytr"], h, wb)
        acc = float(((np.maximum(A["Xte"] @ p[0].T + p[1], 0) @ p[2].T + p[3]).argmax(1) == A["yte"]).mean())
        print(f"SRAM chip, same array area ({sram_bits:,.0f} bits): {wb}-bit weights, hidden {h}: accuracy {acc*100:.1f}%", flush=True)
        if best is None or acc > best["acc"]:
            best = dict(weight_bits=wb, hidden=h, acc=acc)
    out["sram"] = dict(bits=sram_bits, **best)
    print(f"ion chip states: {n_tiles * N * N * bits:,.0f} bits in the same area ({n_tiles * N * N * bits / sram_bits:.1f}x)")
    out["meter"] = chip.meter
    json.dump(out, open(os.path.join(HERE, f"chip_{key}.json"), "w"), indent=1, default=float)
    print(f"\n(simulated in {time.time() - t0:.0f} s)")

if __name__ == "__main__":
    main()
