"""Cell bake-off for the inference chip: same architecture, different ion cell.

Architecture is fixed (1 cell per weight + reference column, write-verify, per-column
calibration, refresh from a stored copy). Each candidate cell is described only by
numbers taken from a published device; see CELLS below, where every entry says
where the number came from and what had to be assumed.

Tests per cell:
  1. levels it can hold        -> bits per cell, and task accuracy when fresh
  2. retention vs temperature  -> how long weights hold at 45 C and 85 C, refreshes per year
  3. wire resistance           -> signal lost on a 256x256 tile at that cell's conductance
  4. reload time               -> how long a full weight swap takes

Run:  .venv/bin/python cells.py
"""
import json, math, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim, inference, stress

K_EV = 8.617e-5
YEAR = 3.156e7
TEMPS_C = [45, 85]
VERIFY_ROUNDS = 8            # write-verify passes per cell (assumed)
TILE = 256
R_WIRE = 5.0                 # ohm per cell-to-cell wire segment
TOL = 0.01

# Each cell: measured numbers from one published device + the assumptions needed to use them.
#   levels      distinguishable states demonstrated
#   g_min,g_max conductance window in siemens
#   ret_frac    fraction of a state's offset from equilibrium that was lost ...
#   ret_s       ... after this many seconds ...
#   ret_c       ... at this temperature (C)
#   ea          activation energy of that loss in eV (measured if the paper gives one)
#   write_s     duration of one write pulse
CELLS = {
 "Li / MoS2 (LiCoO2 reservoir, AlOx) - Levit 2025": dict(
    ion="Li", levels=20, g_min=2.5e-9, g_max=4.5e-9, mode="relax", ret_frac=0.02, ret_s=1000, ret_c=25, ea=0.6, write_s=1.0,
    measured="1.8x window, 1 s pulses, 'no significant loss' over 1000 s with gate grounded",
    assumed="20 levels ('tens'); window of 2.5-4.5 nS from 20 pS/pulse x 100 pulses; loss taken as 2% in 1000 s (so hold time is a FLOOR); 0.6 eV; 25 C"),
 "Li / LixTiO2 symmetric cell - Sandia 2019": dict(
    ion="Li", levels=32, g_min=1.0e-6, g_max=2.0e-6, mode="relax", ret_frac=0.03, ret_s=36000, ret_c=25, ea=0.6, write_s=5e-3,
    measured="1-2 uS, 5 ms pulses at 150 mV, a few percent drift over 10 h with the gate switched off",
    assumed="32 levels; 'a few percent' taken as 3%; 0.6 eV; 25 C (read from slides, paper text not reached)"),
 "O / TiO2-x on YSZ crystal - Li 2020": dict(
    ion="O", levels=100, g_min=6e-6, g_max=14e-6, mode="relax", ret_frac=0.003, ret_s=604800, ret_c=26, ea=1.1, write_s=3e-3, write_c=206,
    measured="100 states in a 3x window, <0.3% decay in a week at room temperature, 1.1 eV, written with 3 ms pulses at 206 C",
    assumed="numbers are for the thick-crystal device; the thin-film version retains much less"),
 "O / TaOx on YSZ film - Li 2025": dict(
    ion="O", levels=100, g_min=20e-6, g_max=800e-6, mode="relax", ret_frac=0.10, ret_s=86400, ret_c=400, ea=1.1, write_s=8e-4, write_c=400,
    measured="100 states, 20-800 uS, 10% loss in 24 h at 400 C with gate shorted, written with 0.8 ms pulses at 400 C",
    assumed="1.1 eV borrowed from YSZ ion conduction to extrapolate from 400 C down (no measurement below 400 C)"),
 "H / HxWO3 with ZrO2 - Cui 2023": dict(
    ion="H", levels=64, g_min=1e-9, g_max=20e-9, mode="power", nu=(0.0002, 0.005), write_s=3.0,
    measured="64 states, 1-20 nS, 3 s pulses, power-law drift exponent 0.0002-0.005 over 1000 s (0.0003 at 80 C, one state)",
    assumed="the power law keeps holding far beyond the 2000 s that was measured; same exponent range at 45 and 85 C"),
 "H / WO3 with PSG - Onen 2022": dict(
    ion="H", levels=64, g_min=11.4e-9, g_max=234e-9, mode="relax", ret_frac=0.632, ret_s=1000, ret_c=25, ea=0.5, write_s=5e-9,
    measured="20.5x window (11-234 nS), 5 ns pulses, retention 'in the ~100 s to 1000 s range'",
    assumed="64 levels (count not stated); 1000 s taken as the time constant; 0.5 eV; 25 C"),
}



def relax_time(cell, temp_c):
    """Time constant (s) for a state to relax toward equilibrium at temp_c."""
    tau_ref = -cell["ret_s"] / math.log(max(1e-12, 1 - cell["ret_frac"]))
    T, T0 = temp_c + 273.15, cell["ret_c"] + 273.15
    return tau_ref * math.exp(cell["ea"] / K_EV * (1 / T - 1 / T0))

def configure(cell, read_s=1e-7):
    """Point the shared simulation code at this cell's window, level count and read time."""
    for mod in (sim, inference, stress):
        mod.G_MIN, mod.G_MAX, mod.LEVELS, mod.T_READ = cell["g_min"], cell["g_max"], cell["levels"], read_s

_relax_drift = inference.drift
def drift(c, t, tau, design, v_read, rng):
    """'power': conductance falls as (t / 1 s)^-nu, each cell with its own nu. Otherwise relax toward mid."""
    if design != "power":
        return _relax_drift(c, t, tau, design, v_read, rng)
    if t <= 1:
        return c
    lo, hi = tau
    nu = np.exp(rng.uniform(math.log(lo), math.log(hi), size=np.shape(c)))
    g = inference.G_MIN + (inference.G_MAX - inference.G_MIN) * c
    return np.clip((g * t ** -nu - inference.G_MIN) / (inference.G_MAX - inference.G_MIN), 0, 1)
inference.drift = drift
READ_TIMES = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3]

def fmt_t(s):
    return inference.fmt_t(s)

def main():
    rng = np.random.default_rng(7)
    (Xtr, ytr), (Xte, yte) = sim.make_task(rng)
    H = int(sim.BUDGET_UM2 / sim.ION_CELL_UM2) // (sim.D_IN + sim.N_CLASS)
    nets = [sim.train(np.random.default_rng(100 + s), Xtr, ytr, H) for s in range(3)]
    times = [10 ** e for e in np.arange(0.0, 9.76, 0.25)]

    # one 256x256 tile for the wire-resistance test
    old = sim.D_IN; sim.D_IN = TILE
    (Xa, ya), (Xb, yb) = sim.make_task(np.random.default_rng(7))
    big = sim.train(np.random.default_rng(100), Xa, ya, TILE)
    sim.D_IN = old

    def acc(t, tau, temp_c, mode="relax"):
        a = []
        for s, p in enumerate(nets):
            r = np.random.default_rng(5000 + s)
            a += [(inference.infer(p, Xte, t, tau, "power" if mode == "power" else "symmetric", 0.0, temp_c, r).argmax(1) == yte).mean()
                  for _ in range(2)]
        return float(np.mean(a))

    out = {}
    for name, cell in CELLS.items():
        configure(cell, 1.0); quiet = acc(0.0, 1.0, 45)          # accuracy with no thermal noise
        for read_s in READ_TIMES:                                # shortest read that keeps it
            configure(cell, read_s)
            if acc(0.0, 1.0, 45) >= quiet - 0.005:
                break
        sig = math.hypot(sim.VERIFY_STD_LSB / (cell["levels"] - 1), sim.johnson_sigma_cell())
        bits = sim.mi_bits(cell["levels"], sig)
        row = dict(bits_per_cell=bits, span=cell["g_max"] / cell["g_min"], read_s=read_s, temps={})
        print(f"\n{name}\n   measured: {cell['measured']}\n   assumed:  {cell['assumed']}")
        print(f"   {cell['levels']} levels over a {row['span']:.3g}x window -> {bits:.2f} bits per cell; read time needed {fmt_t(read_s) if read_s >= 1 else f'{read_s*1e6:g} us'}")
        for tc in TEMPS_C:
            tau = cell["nu"] if cell["mode"] == "power" else relax_time(cell, tc)
            fresh = acc(0.0, tau, tc, cell["mode"]); ok = 0.0
            for t in times:
                if acc(t, tau, tc, cell["mode"]) < fresh - TOL:
                    break
                ok = t
            capped = bool(ok >= times[-1])
            row["temps"][tc] = dict(relax_s=None if cell["mode"] == "power" else tau, fresh=fresh, hold_s=float(ok), capped=capped)
            rpy = "none needed" if capped else f"{YEAR / ok:,.1f} per year" if ok else "continuous"
            print(f"   {tc} C: fresh accuracy {fresh*100:.1f}%, holds {'>' if capped else ''}{fmt_t(ok) if ok else '< 1 s'}  (refresh: {rpy})")
        # wire resistance at this cell's conductance
        W1, b1, W2, b2 = big
        s = np.percentile(np.abs(W1), 99.7); g = np.clip(W1 / s, -1, 1)
        c = np.clip(sim.quant(0.5 + g / 2, cell["levels"]), 0, 1)
        c = np.concatenate([c[:128], np.full((1, TILE), 0.5), c[128:]], 0)
        run = stress.crossbar_solver(cell["g_min"] + (cell["g_max"] - cell["g_min"]) * c.T, R_WIRE)
        Xev = Xb[:300]
        I = run(sim.V_READ * Xev.T)
        y = np.delete(I - I[128:129], 128, 0).T / ((cell["g_max"] - cell["g_min"]) * sim.V_READ) * 2 * s
        t = Xev @ W1.T
        row["signal_lost"] = 1 - float((y * t).sum() / (t * t).sum())
        row["acc_wire_raw"] = float(((np.maximum(y + b1, 0) @ W2.T + b2).argmax(1) == yb[:300]).mean())
        row["reload_s"] = TILE * VERIFY_ROUNDS * cell["write_s"]
        print(f"   256x256 tile at {R_WIRE:.0f} ohm per segment: {row['signal_lost']*100:.1f}% of signal lost, "
              f"accuracy before calibration {row['acc_wire_raw']*100:.1f}%")
        hot = f", with the tile heated to {cell['write_c']} C" if "write_c" in cell else ""
        rl = fmt_t(row["reload_s"]) if row["reload_s"] >= 1 else f"{row['reload_s']*1e3:.3g} ms"
        print(f"   full reload (every tile in parallel, one row at a time, {VERIFY_ROUNDS} passes): {rl}{hot}", flush=True)
        out[name] = dict(cell=cell, **row)
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "cells_results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
