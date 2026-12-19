"""Inference-only dual charge chip: Li in MoS2, one cell per weight + reference column.

Weights are written rarely (write-and-verify) and read constantly. The question is
how long they hold, and how often the chip must refresh them from the stored file.

Retention is no longer an assumed number. It comes from the electrolyte's electronic
leakage: electrons that sneak through the electrolyte let ions follow, which
self-discharges the cell.   time to drain the full range = N*q*R_e / V
  N   ions in the analog range of the cell          (sim.ions_per_cell)
  R_e electronic resistance of the electrolyte film (resistivity * thickness / area)
  V   voltage pushing the leak

Two cell designs:
  battery   reservoir is a different material from the channel, so a standing voltage
            V0 always pushes ions one way (every cell creeps the same direction).
  symmetric reservoir is MoS2 too, so the voltage is zero at mid-level and grows with
            distance from it (every cell relaxes toward mid-level).

Run:  .venv/bin/python inference.py
"""
import json, math, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim
from sim import (BUDGET_UM2, ION_CELL_UM2, LEVELS, VERIFY_STD_LSB, G_MIN, G_MAX, V_READ, T_READ,
                 ADC_BITS, DAC_BITS, RATE_SPREAD, D_IN, N_CLASS, Q)

K_EV = 8.617e-5
ELECTROLYTE_NM = 50.0        # electrolyte thickness
CELL_NM = 100.0
V0_BATTERY = 1.0             # V, standing voltage of a dissimilar-reservoir cell (assumed)
S_SYMMETRIC = 0.5            # V across the full analog range of a MoS2|MoS2 cell (assumed)
EA_LEAK = 0.6                # eV, activation energy of electronic leakage (assumed)
RHO = {"LiPON as measured (1e14 ohm cm)": 1e14, "1,000x better (1e17)": 1e17, "1,000,000x better (1e20)": 1e20}
TEMPS_C = [27, 45, 85]
READ_DUTY = 1.0              # fraction of time the chip is reading (worst case)
N_CAL = 32                   # calibration cells per layer at known levels
TOL = 0.01                   # allowed accuracy loss before a refresh is due
SEEDS, TRIALS = 3, 2
YEAR = 3.156e7


def drain_time(rho, temp_c, volts):
    """Seconds for leakage to move the cell's whole analog range of ions."""
    T = temp_c + 273.15
    r_e = rho * (ELECTROLYTE_NM * 1e-7) / (CELL_NM * 1e-7) ** 2
    r_e *= math.exp(EA_LEAK / K_EV * (1 / T - 1 / 300.0))
    return sim.ions_per_cell(CELL_NM) * Q * r_e / volts

def drift(c, t, tau, design, v_read, rng):
    """Move every cell for t seconds. v_read: extra average voltage from reads (per cell)."""
    if t <= 0:
        return c
    r = rng.lognormal(0, RATE_SPREAD, size=c.shape)
    if design == "battery":
        return np.clip(c + r * t / tau * (1 + v_read / V0_BATTERY), 0, 1)
    eq = 0.5 + v_read / S_SYMMETRIC
    return np.clip(eq + (c - eq) * np.exp(-t * r / tau), 0, 1)

def stored_weights(W, x_mean, t, tau, design, duty, rng):
    """Write-verify W into cells, let them drift for t, read back through the
    reference column and the calibration cells."""
    s = np.percentile(np.abs(W), 99.7); g = np.clip(W / s, -1, 1)
    sig = VERIFY_STD_LSB / (LEVELS - 1)
    v_rd = (V_READ / 2) * x_mean * duty                 # per input line; gate clamped (worst case)
    c = drift(sim.quant(0.5 + g / 2, LEVELS) + sig * rng.normal(size=g.shape), t, tau, design, v_rd[None, :], rng)
    ref = drift(0.5 + sig * rng.normal(size=g.shape[1]), t, tau, design, v_rd, rng)
    hi = drift(0.75 + sig * rng.normal(size=N_CAL), t, tau, design, 0.0, rng).mean()
    lo = drift(0.25 + sig * rng.normal(size=N_CAL), t, tau, design, 0.0, rng).mean()
    gain = 0.5 / max(hi - lo, 0.02)                      # CAL: undo the average loss of contrast
    return (c - ref[None, :]) * 2 * s * gain

def infer(params, X, t, tau, design, duty, temp_c, rng):
    W1, b1, W2, b2 = params
    kt = 1.380649e-23 * (temp_c + 273.15)
    acts = X
    for li, (W, b) in enumerate([(W1, b1), (W2, b2)]):
        xs = np.percentile(np.abs(acts), 99.9) + 1e-12
        qd = 2 ** (DAC_BITS - 1) - 1
        xq = np.round(np.clip(acts / xs, -1, 1) * qd) / qd
        We = stored_weights(W, xq.mean(0), t, tau, design, duty, rng)
        y = (xq * xs) @ We.T
        ws = np.percentile(np.abs(W), 99.7)
        sig_i = math.sqrt(4 * kt * 2 * W.shape[1] * (G_MIN + G_MAX) / 2 / (2 * T_READ))
        y = y + sig_i / ((G_MAX - G_MIN) * V_READ) * ws * xs * rng.normal(size=y.shape)
        ys = np.percentile(np.abs(y), 99.9) + 1e-12
        qa = 2 ** (ADC_BITS - 1) - 1
        y = np.round(np.clip(y / ys, -1, 1) * qa) / qa * ys + b
        acts = np.maximum(y, 0) if li == 0 else y
    return acts

def fmt_t(s):
    for unit, n in (("years", YEAR), ("days", 86400), ("hours", 3600), ("minutes", 60)):
        if s >= n:
            return f"{s / n:.3g} {unit}"
    return f"{s:.3g} s"

def main():
    rng = np.random.default_rng(7)
    (Xtr, ytr), (Xte, yte) = sim.make_task(rng)
    H = int(BUDGET_UM2 / ION_CELL_UM2) // (D_IN + N_CLASS)
    nets = [sim.train(np.random.default_rng(100 + s), Xtr, ytr, H) for s in range(SEEDS)]
    times = [0.0] + [10 ** e for e in np.arange(1.0, 9.76, 0.25)]

    def acc(t, tau, design, duty, temp_c):
        a = []
        for s, p in enumerate(nets):
            r = np.random.default_rng(5000 + s)
            a += [(infer(p, Xte, t, tau, design, duty, temp_c, r).argmax(1) == yte).mean() for _ in range(TRIALS)]
        return float(np.mean(a))

    def hold_time(tau, design, duty, temp_c):
        """Longest time since the last write with accuracy within TOL of fresh."""
        fresh = acc(0.0, tau, design, duty, temp_c); ok = 0.0; curve = {}
        for t in times[1:]:
            a = acc(t, tau, design, duty, temp_c); curve[t] = a
            if a < fresh - TOL:
                break
            ok = t
        return fresh, ok, curve

    out = dict(hidden=H, cells=H * (D_IN + N_CLASS), tol=TOL, rows=[])
    print(f"chip: {out['cells']} cells, hidden {H}, {LEVELS} levels/cell, refresh when accuracy drops {TOL*100:.0f} point\n")
    print(f"{'cell':10s} {'electrolyte':34s} {'temp':>5s} {'drain time':>12s} {'fresh':>6s} {'holds for':>12s} {'refreshes/yr':>13s}")
    for design, volts in (("battery", V0_BATTERY), ("symmetric", S_SYMMETRIC)):
        for label, rho in RHO.items():
            for tc in TEMPS_C:
                tau = drain_time(rho, tc, volts)
                fresh, ok, _ = hold_time(tau, design, READ_DUTY, tc)
                capped = bool(ok >= times[-1])
                row = dict(design=design, electrolyte=label, rho=rho, temp_c=tc, drain_time_s=float(tau), fresh_acc=round(fresh, 4),
                           hold_s=float(ok), hold_capped=capped, refreshes_per_year=None if capped else round(YEAR / ok, 2) if ok else None)
                out["rows"].append(row)
                hold = (">" if capped else "") + (fmt_t(ok) if ok else "< 10 s")
                rpy = "none" if capped else f"{YEAR / ok:,.0f}" if ok and YEAR / ok >= 1 else f"{YEAR / ok:.2f}" if ok else "-"
                print(f"{design:10s} {label:34s} {tc:4d}C {fmt_t(tau):>12s} {fresh*100:5.1f}% {hold:>12s} {rpy:>13s}", flush=True)

    # how much of the hold time is a fixed fraction of the drain time?
    fr = [r["hold_s"] / r["drain_time_s"] for r in out["rows"] if r["hold_s"] and not r["hold_capped"]]
    out["hold_fraction_of_drain"] = dict(min=float(min(fr)), max=float(max(fr))) if fr else None

    # does reading itself matter? symmetric cell, long-lived electrolyte, reads on vs off
    tau = drain_time(1e17, 85, S_SYMMETRIC)
    out["read_leakage"] = {}
    for duty in (0.0, 1.0):
        fresh, ok, _ = hold_time(tau, "symmetric", duty, 85)
        long_run = acc(0.3 * tau, tau, "symmetric", duty, 85)
        out["read_leakage"][f"duty_{duty}"] = dict(hold_s=float(ok), acc_at_30pct_of_drain_time=round(long_run, 4))
        print(f"\nread leakage, symmetric cell at 85C, reads {'on' if duty else 'off'}: holds {fmt_t(ok)}, "
              f"accuracy at 30% of drain time = {long_run*100:.1f}%")

    # resistivity needed to go 10 years at 85C with no refresh, from the measured hold fraction
    need = {}
    for design, volts in (("battery", V0_BATTERY), ("symmetric", S_SYMMETRIC)):
        f = np.median([r["hold_s"] / r["drain_time_s"] for r in out["rows"]
                       if r["design"] == design and r["hold_s"] and not r["hold_capped"]])
        need[design] = dict(hold_fraction=float(f), rho_for_10yr_85C=float(10 * YEAR / f / drain_time(1.0, 85, volts)),
                            rho_for_10yr_27C=float(10 * YEAR / f / drain_time(1.0, 27, volts)))
        print(f"{design}: holds for {f*100:.2g}% of drain time; 10 years without refresh needs "
              f"{need[design]['rho_for_10yr_85C']:.1e} ohm cm at 85C ({need[design]['rho_for_10yr_27C']:.1e} at 27C)")
    out["needed"] = need
    with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "inference_results.json"), "w") as f:
        json.dump(out, f, indent=1)

if __name__ == "__main__":
    main()
