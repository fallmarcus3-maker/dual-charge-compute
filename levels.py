"""What if the cell only holds a few stable levels?

Same chip, same 4 tiles, same model shape (256 -> 512 -> 10). Only the number of levels
each cell can hold changes, and the model is TRAINED for that number of levels (the same
courtesy the SRAM baseline gets).

This is also the flash comparison. In this architecture a floating-gate or charge-trap cell
is just a cell with fewer levels: about 4-8 demonstrated in MoS2 arrays, 16 in shipping
QLC NAND. At the same cell size, a flash chip IS the 4-, 8- or 16-level row below.

Run:  .venv/bin/python levels.py
"""
import json, os
os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "4")
import numpy as np
import sim, stress, chip

LEVELS = [2, 3, 4, 8, 16, 32, 100]
HERE = os.path.dirname(os.path.abspath(__file__))


CLIP = {4: 1.5, 8: 2.05, 16: 2.5, 32: 2.9}     # best clipping point, in standard deviations, for evenly spaced levels

def grid_quantize(W, L):
    """Snap weights to the L evenly spaced levels a cell offers between -s and +s."""
    if L == 2:
        return np.sign(W) * np.abs(W).mean()
    if L == 3:                                   # -s, 0, +s
        m = np.abs(W) > 0.7 * np.abs(W).mean()
        return np.sign(W) * m * (np.abs(W[m]).mean() if m.any() else 1.0)
    s = CLIP.get(L, 3.3) * W.std() + 1e-12
    g = np.clip(W / s, -1, 1)
    return (np.round((0.5 + g / 2) * (L - 1)) / (L - 1) - 0.5) * 2 * s

def soft_acc(p, X, y):
    return float(((np.maximum(X @ p[0].T + p[1], 0) @ p[2].T + p[3]).argmax(1) == y).mean())

def main():
    A = chip.make_model(7)                       # full-precision model, for reference
    Xtr, ytr, Xte, yte = A["Xtr"], A["ytr"], A["Xte"], A["yte"]
    stress.quantize = grid_quantize              # train_qat calls quantize(W, bits); here "bits" carries L
    out = dict(software_full_precision=A["software"], rows=[])
    print(f"full-precision software model: {A['software']*100:.1f}%\n")
    print(f"{'levels per cell':>15s} {'bits':>5s} {'trained model':>14s} {'on the chip':>12s} {'passes':>7s} {'write time':>11s}")
    for L in LEVELS:
        p = stress.train_qat(np.random.default_rng(400), Xtr, ytr, 512, L, epochs=30)
        soft = soft_acc(p, Xte, yte)
        chip.CELLS["oxide"]["levels"] = L
        c = chip.Chip("oxide", wires=True, seed=1)
        c.compile([(p[0], p[1]), (p[2], p[3])], Xtr[:2000])
        for layer in c.plan:                     # weights already sit on the cell's grid: use its exact scale
            layer["ws"] = float(np.abs(layer["W"]).max())
        r = c.program()
        acc = c.accuracy(Xte, yte)
        out["rows"].append(dict(levels=L, bits=float(np.log2(L)), software=soft, chip=acc, passes=r["rounds"], write_s=r["seconds"]))
        print(f"{L:15d} {np.log2(L):5.1f} {soft*100:13.1f}% {acc*100:11.1f}% {r['rounds']:7d} {chip.fmt_t(r['seconds']):>11s}", flush=True)
    json.dump(out, open(os.path.join(HERE, "levels_results.json"), "w"), indent=1)

if __name__ == "__main__":
    main()
