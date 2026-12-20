"""noise.py: slow noise and step-like jumps in a 16 nm cell.

The design's 8.4% matrix error counts thermal noise, stored error, the converter and the wires. It leaves out
noise that does not average away with a longer read: slow wander of a cell's conductance (1/f noise) and
sudden steps when a single trap fills or empties (random telegraph noise). modules.py only asks "what if 1% or 3%".
This script estimates how large that term could be, and why the answer is not known.

The point a reviewer raised: the pillar holds about 12,000 mobile ions, but the current is carried by electrons,
and far fewer of those are in the pillar at any moment. Slow noise scales with the number of carriers, not ions.

Run:  .venv/bin/python noise.py     (writes noise_results.json)
No noise has been measured on any electrochemical cell of this kind and size; every figure below is an estimate
from a textbook relation or from other kinds of memory.
"""
import json, math, os
import architecture as A

Q, EPS0 = 1.602e-19, 8.854e-12
C = A.cell()
VOL_CM3 = C["pillar_nm3"] * 1e-21
G_HI, G_LO = A.G_TOP, A.G_TOP / A.SPAN
G_MID = (G_HI + G_LO) / 2
T_K = A.T_OP + 273.15


def carriers(g, mobility):
    """Electrons in the pillar when it conducts g siemens, for a mobility in cm2/V/s."""
    sigma = g * A.PILLAR_H / (math.pi * (A.PILLAR_D / 2) ** 2) / 100          # S/cm
    n = sigma / (Q * mobility)                                                 # per cm3
    debye = math.sqrt(25 * EPS0 * A.KB * T_K / (Q ** 2 * n * 1e6))             # [assumed] relative permittivity 25
    return n * VOL_CM3, n, debye


def result_error(sigma_cell, state_dependent=False):
    """Error of a matrix result, as a share of a typical result, when every cell's conductance is off by sigma_cell of itself.
    The signal is the difference from the reference column; the noise rides on the whole conductance, so it is amplified."""
    w_rms = 0.39 * (G_HI - G_LO) / 2                        # spread of the stored conductances: weights clipped at 2.5 sd (modules.py)
    if state_dependent:                                     # noise set by carrier count, so it grows towards low conductance: variance ~ G
        g_noise = math.sqrt(G_HI * G_MID)
        ref = math.sqrt(G_HI * G_MID / A.REFS)
    else:
        g_noise = math.sqrt(G_MID ** 2 + w_rms ** 2)
        ref = G_MID / math.sqrt(A.REFS)
    return sigma_cell * math.hypot(g_noise, ref) / w_rms


def main():
    out = dict(mobile_ions=C["mobile_sites"], channel_s_per_cm=[C["channel_s_per_cm_at_top"] / A.SPAN, C["channel_s_per_cm_at_top"]], carriers={}, hooge={}, telegraph={}, transfer={})
    amp, amp_sd = result_error(1.0), result_error(1.0, True)
    out["transfer"] = dict(result_error_per_unit_cell_noise=amp, same_if_noise_grows_at_low_conductance=amp_sd,
                           check=f"modules.py: 1% extra noise takes 8.4% to 8.9%, which is 2.9% added in quadrature; this formula gives {amp:.1f}%")
    print(f"A cell has {C['mobile_sites']:,.0f} mobile ions. Its channel must conduct {C['channel_s_per_cm_at_top'] / A.SPAN:.4f} to {C['channel_s_per_cm_at_top']:.2f} S/cm.")
    print(f"One per cent of conductance noise on every cell becomes {amp:.1f}% on a matrix result ({amp_sd:.1f}% if the noise is worst at low conductance),")
    print("because the result is the small difference between a column and its reference while the noise rides on the whole current.\n")

    print("Electrons in the pillar (the count that sets slow noise), by assumed mobility:")
    for mu in (0.01, 0.1, 1.0):
        row = {}
        for name, g in (("lowest level", G_LO), ("middle", G_MID), ("top level", G_HI)):
            n_e, dens, debye = carriers(g, mu); row[name] = dict(electrons=n_e, per_cm3=dens, screening_length_nm=debye * 1e9)
        out["carriers"][mu] = row
        print(f"   {mu:5.2f} cm2/V/s: " + ", ".join(f"{k} {v['electrons']:,.1f}" for k, v in row.items()) +
              f";  screening length {row['top level']['screening_length_nm']:.1f} to {row['lowest level']['screening_length_nm']:.1f} nm (pillar radius {A.PILLAR_D / A.nm / 2:.0f} nm)")
    print("   (mobility in amorphous tantalum oxide is not well known; electrons hop, which argues for the low end and the larger counts)\n")

    # 1/f noise, Hooge's relation: relative variance = alpha / N * ln(f_high / f_low)
    f_hi = 1 / (2 * A.T_READ)
    spans = {"since a recalibration 1 s ago": 1.0, "since the weights were written a month ago": 2.6e6}
    print("Slow wander (1/f noise) of one cell, as a share of its own conductance, from Hooge's relation:")
    for alpha, label in ((1e-3, "quiet oxide"), (2e-3, "textbook value"), (1.4e-2, "noisy oxide (measured on IrO2 wires, Chien 2023)")):
        out["hooge"][alpha] = {}
        for mu in (0.01, 0.1, 1.0):
            n_e = carriers(G_MID, mu)[0]
            row = {k: math.sqrt(alpha * math.log(f_hi * t) / n_e) for k, t in spans.items()}
            out["hooge"][alpha][mu] = dict(electrons_mid_level=n_e, cell_noise=row, result_error={k: result_error(v, True) for k, v in row.items()})
        r = out["hooge"][alpha]
        print(f"   alpha {alpha:g} ({label}): " + "; ".join(f"{mu:g} cm2/V/s -> cell {r[mu]['cell_noise']['since the weights were written a month ago'] * 100:.1f}%, result {r[mu]['result_error']['since the weights were written a month ago'] * 100:.1f}%" for mu in r))
    print("   Per-column calibration cannot remove this: each cell wanders on its own, and only rewriting the cell resets it.\n")

    print("Steps (random telegraph noise): one trap that fills and empties changes the conductance by about one electron's share")
    for mu in (0.01, 0.1, 1.0):
        n_mid, n_lo = carriers(G_MID, mu)[0], carriers(G_LO, mu)[0]
        step_mid, step_lo = min(1.0, 1 / n_mid), min(1.0, 1 / n_lo)
        out["telegraph"][mu] = dict(step_mid_level=step_mid, step_lowest_level=step_lo, rms_if_one_active_trap_per_cell=step_mid / 2, result_error_one_trap_per_cell=result_error(step_mid / 2, True),
                                    result_error_one_cell_in_twenty=result_error(step_mid / 2, True) / math.sqrt(20))
        print(f"   {mu:5.2f} cm2/V/s: step {step_mid * 100:.2f}% of the conductance at mid level ({step_lo * 100:.1f}% at the lowest); "
              f"one active trap in every cell -> result {out['telegraph'][mu]['result_error_one_trap_per_cell'] * 100:.1f}%, in one cell of twenty -> {out['telegraph'][mu]['result_error_one_cell_in_twenty'] * 100:.2f}%")
    one_ion = 1 / C["mobile_sites"]
    out["one_ion_step"] = one_ion
    print(f"   For comparison, one ion entering or leaving moves the conductance by {one_ion * 100:.3f}% of the window: that part is harmless.\n")

    pcm = {q: math.sqrt(q * math.log(f_hi * 2.6e6)) for q in (5.1e-5, 4e-4, 1.1e-3)}
    out["phase_change_memory_measured"] = dict(source="Petropoulos 2020: S_I/I^2 = Q/f with Q from 5.1e-5 to 1.1e-3", cell_noise=pcm, result_error={q: result_error(v) for q, v in pcm.items()})
    print("Measured on another analog memory (phase-change cells, Petropoulos 2020), over the same span: cell " +
          ", ".join(f"{v * 100:.1f}%" for v in pcm.values()) + "; on this design's result that would be " + ", ".join(f"{result_error(v) * 100:.0f}%" for v in pcm.values()))
    budget = {s: math.hypot(8.36, s * 100 * amp) for s in (0.005, 0.01, 0.03, 0.10)}
    out["matrix_error_with_extra_cell_noise_pct"] = budget
    print("Matrix error with this added to the 8.4%: " + ", ".join(f"{s * 100:g}% per cell -> {v:.1f}%" for s, v in budget.items()))
    out["verdict"] = ("Unknown to within a factor of about 30. If the channel holds thousands of slow hopping electrons the term is under 1% per cell and the 8.4% stands. "
                      "If it holds tens of fast ones, slow noise alone exceeds the whole error budget and single traps move a cell by several per cent. "
                      "The 12,000 ions do not decide this; the electron count does, and that needs a noise spectrum measured on one scaled cell. "
                      "Levers if it is bad: a wider or taller pillar (noise falls as the square root of volume), two to four cells per weight, or storing each weight as the difference of two cells so that small weights sit at low conductance "
                      "(the reference-column scheme used here keeps every cell near mid-range, which is what multiplies cell noise by three; a pair halves the density).")
    print("\n" + out["verdict"])
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "noise_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
