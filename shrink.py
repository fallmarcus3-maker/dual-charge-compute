"""Shrinking: flash cell vs ion cell at 100, 20 and 5 nm.

A flash cell stores electrons on a capacitor, so its charge is capped by SURFACE area:
    electrons = permittivity * area * voltage window / (oxide thickness * q)
An ion cell stores atoms inside a solid, so its count grows with VOLUME:
    ions = usable sites per nm^3 * footprint * film height

Both lose a few percent of their carriers over the chip's life, one carrier at a time,
so the leftover count has square-root (Poisson) scatter. Fewer carriers -> coarser levels.

For each size and cell type: carriers -> noise -> usable levels -> run the chip
(4 tiles, 256 -> 512 -> 10 model trained for that number of levels, wire resistance on).

Run:  .venv/bin/python shrink.py
"""
import json, math, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim, stress, chip, levels

HERE = os.path.dirname(os.path.abspath(__file__))
Q, EPS0 = 1.602e-19, 8.854e-12
# flash: charge on a capacitor
FLASH_K = 3.9                # oxide permittivity (SiO2)
FLASH_EOT_NM = 10.0          # insulator between stored charge and gate; thinner leaks by tunnelling
FLASH_WINDOW_V = 6.0         # threshold-voltage window (about what 16-level flash uses)
CELL_HEIGHT_NM = 20.0        # vertical size both cell types may use (wrap-around gate / film height)
# ion: atoms in a volume
OXIDE_SITES_NM3 = 1.0        # usable oxygen-vacancy swing in the oxide cell, per nm^3 (assumed)
# shared
LIFE_LOSS = 0.05             # fraction of carriers that leak away over the chip's life (assumed, same for both)
READ_SIGMA = 1.6e-3          # read noise as a fraction of the window (from chip.py, 1 uS cell, 100 ns)
SPACING_SIGMAS = 4.0         # levels are placed at least this many noise sigmas apart
LEVEL_CHOICES = [2, 3, 4, 8, 16, 32]      # 32 is plenty: the levels sweep showed no gain past 8
# cell footprint and wire resistance per cell-to-cell segment (thinner wires resist more; assumed geometry)
SIZES = {100: dict(cell_um2=0.01, r_wire=1.0), 20: dict(cell_um2=0.0016, r_wire=4.0), 5: dict(cell_um2=0.0001, r_wire=60.0)}


def flash_electrons(side_nm):
    """Electrons across the full window; the cell may use a flat gate or wrap the gate around a pillar."""
    area_nm2 = max(side_nm ** 2, 4 * side_nm * CELL_HEIGHT_NM)
    return FLASH_K * EPS0 * area_nm2 * 1e-18 / (FLASH_EOT_NM * 1e-9) * FLASH_WINDOW_V / Q

def ion_count(side_nm):
    return OXIDE_SITES_NM3 * side_nm ** 2 * CELL_HEIGHT_NM

def noise_fraction(carriers, flash):
    """State noise as a fraction of the window: placing the last carrier, life-time loss scatter,
    and for flash one more carrier's worth of read flicker (a single trapped charge in the channel)."""
    count = math.sqrt(1 + (1 if flash else 0) + LIFE_LOSS * carriers)
    return math.hypot(count / carriers, READ_SIGMA)

def usable_levels(carriers, sigma):
    most = min(int(carriers) + 1, int(1 / (SPACING_SIGMAS * sigma)) + 1)
    ok = [L for L in LEVEL_CHOICES if L <= most]
    return (ok[-1] if ok else 0), most

def main():
    A = chip.make_model(7)
    Xtr, ytr, Xte, yte = A["Xtr"], A["ytr"], A["Xte"], A["yte"]
    stress.quantize = levels.grid_quantize
    models = {}
    out = dict(software_full_precision=A["software"], rows=[])
    print(f"full-precision software model: {A['software']*100:.1f}%;  Li-in-MoS2 counts for comparison: "
          + ", ".join(f"{s} nm: {sim.ions_per_cell(s):,.0f}" for s in SIZES))
    print(f"\n{'size':>6s} {'cell':>6s} {'carriers':>9s} {'noise':>7s} {'levels it can hold':>19s} {'used':>5s} {'on the chip':>12s} {'Gbit/mm2 per layer':>19s}")
    for side, geo in SIZES.items():
        for kind in ("flash", "ion"):
            n = flash_electrons(side) if kind == "flash" else ion_count(side)
            sigma = noise_fraction(n, kind == "flash")
            L, most = usable_levels(n, sigma)
            row = dict(side_nm=side, cell=kind, carriers=n, noise=sigma, levels_possible=most, levels_used=L)
            if L >= 2:
                if L not in models:
                    models[L] = stress.train_qat(np.random.default_rng(400), Xtr, ytr, 512, L, epochs=30)
                p = models[L]
                chip.CELLS["oxide"]["levels"] = L; chip.R_WIRE = geo["r_wire"]; chip.PITCH_NM = math.sqrt(geo["cell_um2"]) * 1e3
                c = chip.Chip("oxide", wires=True, seed=1)
                c.compile([(p[0], p[1]), (p[2], p[3])], Xtr[:2000])
                for layer in c.plan:
                    layer["ws"] = float(np.abs(layer["W"]).max())
                c.program()
                for t in c.tiles:                      # carrier-count scatter on every cell
                    t.c = np.clip(t.c + sigma * c.rng.normal(size=t.c.shape), 0, 1); t._run = None
                c.calibrate()
                row["chip_acc"] = c.accuracy(Xte, yte)
                row["gbit_mm2"] = math.log2(L) / geo["cell_um2"] / 1e3
                res = f"{row['chip_acc']*100:11.1f}% {row['gbit_mm2']:19.2f}"
            else:
                row["chip_acc"] = None; row["gbit_mm2"] = 0.0
                res = f"{'cannot hold 2':>12s} {0:19.2f}"
            out["rows"].append(row)
            print(f"{side:4d}nm {kind:>6s} {n:9,.0f} {sigma*100:6.1f}% {most:19,d} {L:5d} {res}", flush=True)
    json.dump(out, open(os.path.join(HERE, "shrink_results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
