"""thermal3d.py: one stack held at 400 C among cool neighbours, solved in three dimensions.

architecture.py's heat() is one-dimensional. It assumes the logic under the stack is a flat sheet at 85 C,
that every line contact lands on metal at 85 C, and that neighbours stay at 85 C. This script drops those
assumptions: it solves steady heat conduction on a 3D grid for one hot stack in a field of 9 x 9 stacks
(one stack in 81 hot, close to the one in 76 that a 200 W reload implies), with the silicon back held at 85 C.

It answers four questions a reviewer asked:
  1. How hot does the logic wiring and the silicon under a hot stack really get?
  2. How hot do neighbouring stacks get, and does that disturb what they store?
  3. How even is the temperature inside the hot stack?
  4. How large are the stresses from uneven expansion? (hand estimates from the solved temperatures, not a stress simulation)

Run:  .venv/bin/python thermal3d.py     (about a minute per case on two threads; writes thermal3d_results.json)
Inputs marked [assumed] are my estimates; [paper] values are from the sources named beside them.
Nothing here is measured on this structure. The grid pairs the 8 cell layers into 4 and treats line and
contact arrays as blocks with averaged conductivity.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import json, math, time
import numpy as np, scipy.sparse as sp, scipy.sparse.linalg as spla
import architecture as A

um = 1e-6
G = A.geometry()
AX, AY = [v * um for v in G["active_um"]]
STAIR = A.LAYERS * A.STAIR
PX, PY = [v * um for v in G["stack_pitch_um"]]
FX, FY = AX + 2 * STAIR, AY + STAIR
CELLS_H = A.LAYERS * A.LAYER_H

# ---------------------------------------------------------------- conductivities, W/m/K
K_SI = 110.0                 # [paper] silicon near 100 C (148 at room temperature)
K_OX = 1.2                   # [assumed] deposited oxide between lines
K_NITRIDE = 2.0              # [assumed] thin deposited nitride (floor and seals)
K_CU_FILM = 200.0            # [assumed] a 60 nm copper film (bulk 400)
K_TOP = 0.8                  # [assumed] passivation and package above the stacks, as in heat()
K_TRENCH = A.BARRIER_K       # the trench is filled with the same porous oxide as the barrier, as in heat()
TOP_T, SI_T = 40 * um, 100 * um      # [assumed] package layer modelled above; thinned wafer below
VIA_FILL = A.ROWS * A.LAYERS * A.LINE_W ** 2 / (STAIR * AY)      # share of a staircase's area that is tungsten contact
# cell layers: tungsten lines carry heat along themselves; across the layers the oxide and the seal are in series
KX_CELL = A.K_LINE * (A.LINE_W / A.PITCH * A.LINE_H + A.GATE_W / A.PITCH * A.GATE_H) / A.LAYER_H + K_OX      # row and gate lines
KY_CELL = A.K_LINE * (A.LINE_W / A.PITCH * A.LINE_H) / A.LAYER_H + K_OX                                        # column lines
_slab = lambda h, k: h / k
KZ_CELL = A.LAYER_H / (2 * _slab(A.LINE_H, 0.5 * A.K_LINE) + _slab(A.GATE_H, 0.8 * A.K_LINE) + _slab(A.PILLAR_H - A.GATE_H, 1.5) + _slab(A.SEAL, K_NITRIDE))
K_STAIR_LINES = A.K_LINE * (A.LINE_W / A.PITCH * A.LINE_H) / A.LAYER_H + K_OX      # lines running out over a staircase

BASE = dict(beol_kz=A.BEOL_K, beol_kxy=2 * A.BEOL_K,      # [assumed] logic wiring: 2.0 across (as heat()), twice that along the metal
            barrier_k=A.BARRIER_K, contacts_through_wiring=True,   # each line's contact continues down to its transistor as stacked metal
            heater_under_stairs=False, stair=A.STAIR)


def edges_one_stack(level, along_x):
    """Cell edges across one stack pitch, relative to the stack centre, finer for the hot stack (0) and its neighbours (1)."""
    if along_x:
        a0, a1, lo, hi = -AX / 2, AX / 2, -PX / 2, PX / 2
        parts = [("gap", lo, a0 - STAIR), ("ring", a0 - STAIR, a0), ("act", a0, a1), ("ring", a1, a1 + STAIR), ("gap", a1 + STAIR, hi)]
    else:
        a0, a1, lo, hi = -FY / 2, -FY / 2 + AY, -PY / 2, PY / 2
        parts = [("gap", lo, a0), ("act", a0, a1), ("ring", a1, a1 + STAIR), ("gap", a1 + STAIR, hi)]
    e = [lo]
    for kind, s, t in parts:
        if level == 2:
            n = 2 if kind == "act" else 1
            if kind == "gap": continue                      # merged with the staircase or the active block beside it
        elif kind == "gap": n = 1
        elif kind == "ring": n = 4
        else:
            if level == 0:                                  # 0.4 um at the edges, about 1 um in the middle
                fine = [s + 0.4 * um, s + 0.8 * um, s + 1.4 * um, s + 2.0 * um]
                mid = list(np.linspace(s + 2.0 * um, t - 2.0 * um, 13)[1:])
                e += fine + mid + [t - 1.4 * um, t - 0.8 * um, t - 0.4 * um, t]; continue
            fine = [s + 0.5 * um, s + 1.0 * um, s + 1.5 * um]
            mid = list(np.linspace(s + 1.5 * um, t - 1.5 * um, 7)[1:])
            e += fine + mid + [t - 1.0 * um, t - 0.5 * um, t]; continue
        e += list(np.linspace(s, t, n + 1)[1:])
    if e[-1] < hi - 1e-12: e.append(hi)
    return e


def grid(n_side=4):
    xs, ys = [], []
    for n in range(-n_side, n_side + 1):
        lvl = min(abs(n), 2)
        xs += [n * PX + v for v in edges_one_stack(lvl, True)[(0 if n == -n_side else 1):]]
        ys += [n * PY + v for v in edges_one_stack(lvl, False)[(0 if n == -n_side else 1):]]
    def geo(total, n, r):                                   # n cells growing by r, summing to total
        h = r ** np.arange(n); return h / h.sum() * total
    zones = [("si", geo(SI_T, 12, 1.6)[::-1]), ("beol", np.full(4, A.BEOL_T / 4)), ("shield", [A.SHIELD_T]), ("barrier", np.full(3, A.BARRIER_T / 3)),
             ("heater", [A.HEATER_T]), ("floor", [A.FLOOR_T]), ("cells", np.full(4, CELLS_H / 4)), ("top", geo(TOP_T, 7, 2.0))]
    dz = np.concatenate([np.asarray(z, float) for _, z in zones]); zone = sum([[name] * len(z) for name, z in zones], [])
    return np.array(xs), np.array(ys), dz, np.array(zone)


def plan(xs, ys, stair_per_layer):
    """For every column of the grid: which stack it belongs to, and whether it is active area, staircase or trench."""
    xc, yc = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
    nx_, ny_ = np.round(xc / PX).astype(int), np.round(yc / PY).astype(int)
    xl, yl = xc - nx_ * PX, yc - ny_ * PY
    x_gap = np.abs(xl) > AX / 2 + STAIR; x_ring = (np.abs(xl) > AX / 2) & ~x_gap; dx_ring = np.abs(xl) - AX / 2
    y_gap = (yl < -FY / 2) | (yl > FY / 2); y_ring = (yl > -FY / 2 + AY) & ~y_gap; dy_ring = yl - (-FY / 2 + AY)
    gap = x_gap[:, None] | y_gap[None, :]
    ringx = x_ring[:, None] & ~gap                                     # row and gate staircases (corners counted here)
    ringy = y_ring[None, :] & ~gap & ~ringx                            # column staircase
    act = ~gap & ~ringx & ~ringy
    dist = np.where(ringx, dx_ring[:, None], np.where(ringy, dy_ring[None, :], 0.0))
    band = np.floor(dist / (2 * stair_per_layer)).astype(int)          # which pair of layers ends at this distance
    sx, sy = np.broadcast_to(nx_[:, None], gap.shape), np.broadcast_to(ny_[None, :], gap.shape)
    return dict(gap=gap, ringx=ringx, ringy=ringy, act=act, band=band, sx=sx, sy=sy)


def conductivity(P, zone, c):
    nx, ny = P["gap"].shape; nz = len(zone)
    kx, ky, kz = (np.empty((nx, ny, nz)) for _ in range(3))
    ring = P["ringx"] | P["ringy"]; f = VIA_FILL
    via = lambda k: f * A.K_LINE + (1 - f) * k                          # a block with contacts running down through it
    cell_j = 0
    for k, name in enumerate(zone):
        if name == "si": a = b = d = np.full((nx, ny), K_SI)
        elif name == "beol":
            a = b = np.full((nx, ny), c["beol_kxy"]); d = np.where(ring & c["contacts_through_wiring"], c["beol_kz"] + f * A.K_LINE, c["beol_kz"])
        elif name == "shield": a = b = d = np.where(ring, K_CU_FILM / 2, K_CU_FILM)       # holes for the contacts
        elif name == "barrier": a = b = np.full((nx, ny), c["barrier_k"]); d = np.where(ring, via(c["barrier_k"]), c["barrier_k"])
        elif name == "heater":
            metal = P["act"] | (ring & c["heater_under_stairs"])
            a = b = np.where(metal, A.K_LINE, np.where(ring, K_OX, K_TRENCH)); d = np.where(metal, A.K_LINE, np.where(ring, via(K_OX), K_TRENCH))
        elif name == "floor":
            a = b = np.where(P["gap"], K_TRENCH, K_NITRIDE); d = np.where(ring, via(K_NITRIDE), a)
        elif name == "cells":
            lines = cell_j >= P["band"]                                 # in a staircase: lines of this layer pair still run here; below them, contacts
            a = np.where(P["act"], KX_CELL, np.where(P["ringx"], np.where(lines, K_STAIR_LINES, K_OX), K_OX))
            b = np.where(P["act"], KY_CELL, np.where(P["ringy"], np.where(lines, K_STAIR_LINES, K_OX), K_OX))
            d = np.where(P["act"], KZ_CELL, np.where(lines, 2.0, via(K_OX)))
            a, b, d = (np.where(P["gap"], K_TRENCH, v) for v in (a, b, d)); cell_j += 1
        else: a = b = d = np.full((nx, ny), K_TOP)
        kx[:, :, k], ky[:, :, k], kz[:, :, k] = a, b, d
    return kx, ky, kz


def solve(c, tag):
    t0 = time.time()
    xs, ys, dz, zone = grid(); P = plan(xs, ys, c["stair"])
    dx, dy = np.diff(xs), np.diff(ys); nx, ny, nz = len(dx), len(dy), len(dz)
    kx, ky, kz = conductivity(P, zone, c)
    idx = np.arange(nx * ny * nz).reshape(nx, ny, nz)
    DX, DY, DZ = dx[:, None, None], dy[None, :, None], dz[None, None, :]
    gx = DY * DZ / (DX[:-1] / (2 * kx[:-1]) + DX[1:] / (2 * kx[1:]))
    gy = DX * DZ / (DY[:, :-1] / (2 * ky[:, :-1]) + DY[:, 1:] / (2 * ky[:, 1:]))
    gz = DX * DY / (DZ[:, :, :-1] / (2 * kz[:, :, :-1]) + DZ[:, :, 1:] / (2 * kz[:, :, 1:]))
    rows = np.concatenate([idx[:-1].ravel(), idx[:, :-1].ravel(), idx[:, :, :-1].ravel()])
    cols = np.concatenate([idx[1:].ravel(), idx[:, 1:].ravel(), idx[:, :, 1:].ravel()])
    g = np.concatenate([gx.ravel(), gy.ravel(), gz.ravel()])
    n = idx.size
    diag = np.bincount(rows, g, n) + np.bincount(cols, g, n)
    sink = (DX * DY * kz[:, :, :1] / (DZ[:, :, :1] / 2)).ravel()        # silicon back held at the operating temperature
    diag[idx[:, :, 0].ravel()] += sink
    M = sp.coo_matrix((np.concatenate([diag, -g, -g]), (np.concatenate([np.arange(n), rows, cols]), np.concatenate([np.arange(n), cols, rows]))), shape=(n, n)).tocsc()
    hot = (P["sx"] == 0) & (P["sy"] == 0)
    heated = hot & (P["act"] | ((P["ringx"] | P["ringy"]) & c["heater_under_stairs"]))
    kh = int(np.where(zone == "heater")[0][0])
    q = np.zeros((nx, ny, nz)); area = (dx[:, None] * dy[None, :]); q[:, :, kh] = np.where(heated, area, 0.0) / (area * heated).sum()      # 1 W, spread evenly
    # conjugate gradients, preconditioned by solving each vertical column of cells exactly (the thin films make the problem stiff across the layers)
    gzr = gz.ravel(); rz, cz = idx[:, :, :-1].ravel(), idx[:, :, 1:].ravel()
    col = sp.coo_matrix((np.concatenate([diag, -gzr, -gzr]), (np.concatenate([np.arange(n), rz, cz]), np.concatenate([np.arange(n), cz, rz]))), shape=(n, n)).tocsc()
    lu = spla.splu(col, permc_spec="NATURAL", diag_pivot_thresh=0.0)
    its = [0]
    theta, info = spla.cg(M, q.ravel(), rtol=1e-11, maxiter=60000, M=spla.LinearOperator((n, n), lu.solve), callback=lambda x: its.__setitem__(0, its[0] + 1))
    resid = np.linalg.norm(M @ theta - q.ravel()) / np.linalg.norm(q.ravel())
    assert info == 0 and resid < 1e-8, f"heat solve did not converge: info {info}, residual {resid:.1e} after {its[0]} steps"
    theta = theta.reshape(nx, ny, nz)
    kc = np.where(zone == "cells")[0]; vol = (area[:, :, None] * dz[None, None, kc])
    hot_act = hot & P["act"]
    mean_cells = (theta[:, :, kc] * vol)[hot_act].sum() / vol[hot_act].sum()
    dT = A.T_WRITE - A.T_OP; watts = dT / mean_cells                      # heater power that puts the hot stack's cells at 400 C on average
    T = A.T_OP + watts * theta
    cells = T[:, :, kc]; hc = cells[hot_act]
    k_wire, k_si, k_sh = int(np.where(zone == "beol")[0][-1]), int(np.where(zone == "si")[0][-1]), int(np.where(zone == "shield")[0][0])
    hot_ring = hot & (P["ringx"] | P["ringy"])
    def near(sx, sy): return (P["sx"] == sx) & (P["sy"] == sy) & P["act"]
    nb = {"beside (x)": near(1, 0), "behind (+y)": near(0, 1), "in front (-y)": near(0, -1), "diagonal": near(1, 1), "two away": near(2, 0)}
    # heat leaving the hot stack downwards: through the barrier under the cells, and through the contacts in its staircases
    kb = int(np.where(zone == "barrier")[0][0])
    flow = gz[:, :, kb - 1] * (T[:, :, kb] - T[:, :, kb - 1])              # W from the lowest barrier cell into the shield
    ea_k = 1.1 * A.Q / A.KB
    slow = lambda t_c: math.exp(ea_k * (1 / (t_c + 273.15) - 1 / (A.T_WRITE + 273.15)))
    tau_hot = 86400 / -math.log(0.9); half_level = 0.5 / (A.LEVELS - 1)
    hot_s = A.LAYERS * A.PROGRAM_S
    def disturb(t_c, writes=8): return writes * hot_s / (tau_hot * slow(t_c)) / half_level          # half-levels lost while 8 neighbours are written, at 1.1 eV
    def aged(t_c, ev, writes=8):                                           # the same exposure as hours at the operating temperature, for a given barrier
        return writes * hot_s * math.exp(ev * A.Q / A.KB * (1 / (A.T_OP + 273.15) - 1 / (t_c + 273.15))) / 3600
    share = lambda m: float(vol[hot_act][m].sum() / vol[hot_act].sum())
    xc, yc = (xs[1:] + xs[:-1]) / 2, (ys[1:] + ys[:-1]) / 2
    edge_x = np.minimum(xc + AX / 2, AX / 2 - xc)[:, None] * np.ones(ny)[None, :]; edge_y = np.ones(nx)[:, None] * np.minimum(yc + FY / 2, AY - FY / 2 - yc)[None, :]
    edge = np.minimum(edge_x, edge_y)                                      # distance of a column of cells from the nearest edge of the active area
    def ring_mean(lo, hi):
        m = hot_act & (edge >= lo * um) & (edge < hi * um); return float((cells * vol)[m].sum() / vol[m].sum())
    out = dict(case=tag, cells=n, residual=float(resid), solver_steps=its[0], seconds=time.time() - t0,
               heater_w=watts, heater_w_1d=A.heat(G)["per_hot_stack_w"],
               hot_cells_c=dict(mean=float(mean_cells * watts + A.T_OP), coolest=float(hc.min()), hottest=float(hc.max()),
                                share_within_10c_of_400=share(np.abs(hc - A.T_WRITE) <= 10), share_within_25c_of_400=share(np.abs(hc - A.T_WRITE) <= 25),
                                share_below_350c=share(hc < 350), share_above_450c=share(hc > 450),
                                mean_by_layer_pair_bottom_to_top=[float((cells[:, :, j] * vol[:, :, j])[hot_act].sum() / vol[:, :, j][hot_act].sum()) for j in range(len(kc))],
                                mean_by_distance_from_edge_um={"0-1": ring_mean(0, 1), "1-2": ring_mean(1, 2), "2-4": ring_mean(2, 4), "over 4": ring_mean(4, 99)},
                                coolest_cell_writes_times_slower=slow(float(hc.min())), hottest_cell_writes_times_faster=1 / slow(float(hc.max()))),
               wiring_top_c=dict(under_cells_max=float(T[:, :, k_wire][hot_act].max()), under_staircases_max=float(T[:, :, k_wire][hot_ring].max()),
                                 one_d_model=A.heat(G)["logic_wiring_top_c"]),
               shield_c=dict(under_cells_max=float(T[:, :, k_sh][hot_act].max()), under_staircases_max=float(T[:, :, k_sh][hot_ring].max())),
               silicon_top_c=dict(under_hot_stack_max=float(T[:, :, k_si][hot].max()), under_staircases_max=float(T[:, :, k_si][hot_ring].max()),
                                  field_mean=float((T[:, :, k_si] * area).sum() / area.sum()), far_corner=float(T[0, 0, k_si])),
               neighbour_cells_c={k: dict(hottest=float(cells[m].max()), mean=float((cells * vol)[m].sum() / vol[m].sum()),
                                          half_levels_lost_per_reload=disturb(float(cells[m].max())),
                                          same_as_hours_at_85c_by_barrier_ev={str(ev): aged(float(cells[m].max()), ev) for ev in (0.6, 0.8, 1.1)}) for k, m in nb.items()},
               heat_paths_w=dict(down_through_barrier_under_cells=float(flow[hot_act].sum()), down_through_staircase_contacts=float(flow[hot_ring].sum()),
                                 rest=float(watts - flow[hot_act].sum() - flow[hot_ring].sum())),
               stacks_hot_at_once_at_200w=A.HEAT_BUDGET / watts, reload_hours=G["stacks"] * hot_s * watts / A.HEAT_BUDGET / 3600)
    return out, dict(T=T, P=P, zone=zone)


def stress(r):
    """Hand estimates of thermal stress, from the solved temperatures. Not a stress simulation.
    Moduli (GPa), expansion (parts per million per K) and Poisson ratios: [paper] bulk or thick-film values
    (tungsten, silica, copper, silicon: standard; zirconia 204 GPa, 10.6 ppm/K: bulk ceramic with 3% yttria, as quoted by Wang 2017, not a 5 nm film; porous low-k 6-10 GPa)."""
    W, OX, CU, YSZ = (400e9, 4.5e-6, 0.28), (70e9, 0.6e-6, 0.17), (121e9, 17e-6, 0.34), (204e9, 10.6e-6, 0.30)
    e_bar, nu_bar = 8e9, 0.25                                            # [assumed] porous barrier film
    f_w = (A.LINE_W / A.PITCH * A.LINE_H + A.GATE_W / A.PITCH * A.GATE_H) / A.LAYER_H     # tungsten share along the row direction
    e_stack = f_w * W[0] + (1 - f_w) * OX[0]
    a_stack = (f_w * W[0] * W[1] + (1 - f_w) * OX[0] * OX[1]) / e_stack
    dT = A.T_WRITE - A.T_OP
    si_rise = r["silicon_top_c"]["under_hot_stack_max"] - A.T_OP
    strain = a_stack * dT - 3.0e-6 * si_rise                              # how much further the hot stack wants to grow than the silicon under it
    sigma = e_stack * strain                                              # if the stack is held completely
    g_bar = e_bar / (2 * (1 + nu_bar))
    lam = math.sqrt(e_stack * CELLS_H * A.BARRIER_T / g_bar)              # length over which the barrier passes the load (shear lag)
    tau = g_bar * strain * lam * math.tanh(AX / 2 / lam) / A.BARRIER_T
    release = sigma ** 2 * CELLS_H / (2 * e_stack)                        # energy per area available to peel the stack off
    cu_rise = r["wiring_top_c"]["under_staircases_max"] - A.T_OP
    return dict(stack_expansion_ppm_per_k=a_stack * 1e6, stack_modulus_gpa=e_stack / 1e9, mismatch_strain_pct=strain * 100,
                edge_would_move_nm_if_free=strain * AX / 2 * 1e9, stack_stress_if_held_mpa=sigma / 1e6,
                tungsten_line_stress_mpa=W[0] * (W[1] * dT - 3.0e-6 * si_rise) / 1e6, tungsten_yield_mpa="1,000-2,000 in thin films",
                barrier_shear_at_edge_mpa=tau / 1e6, shear_lag_length_um=lam / um, barrier_strength_mpa="tens (porous low-k, not well known)",
                peel_energy_j_per_m2=release, barrier_fracture_energy_j_per_m2="2-6 (a packaging study, D. Li 2025, takes 6 for low-k and 14 for oxide from earlier work)",
                zirconia_shell_stress_mpa=YSZ[0] / (1 - YSZ[2]) * (YSZ[1] - a_stack) * dT / 1e6,
                copper_under_staircase_strain_pct=CU[1] * cu_rise * 100, copper_stress_if_held_mpa=CU[0] / (1 - CU[2]) * CU[1] * cu_rise / 1e6,
                copper_yield_mpa="146-234 (calculated from grain size for the copper of through-silicon vias, T. Liu 2025)", vertical_growth_nm=a_stack * dT * CELLS_H * 1e9,
                cycles_per_stack="one per reload, plus partial warming when the 8 neighbours are written")


def main():
    cases = [("as designed", {}),
             ("logic wiring conducts 0.65 W/m/K across (a reported measurement, not verified)", dict(beol_kz=0.65, beol_kxy=2.0)),
             ("line contacts end on top of the wiring (no metal path through it)", dict(contacts_through_wiring=False)),
             ("barrier at 0.3 W/m/K (silica with 25% pores, Coquil 2009)", dict(barrier_k=0.3)),
             ("heater also under the staircases", dict(heater_under_stairs=True))]
    print(f"grid: {len(grid()[0]) - 1} x {len(grid()[1]) - 1} x {len(grid()[2])} cells; contacts fill {VIA_FILL * 100:.1f}% of a staircase; "
          f"cell layers conduct {KX_CELL:.1f} / {KY_CELL:.1f} / {KZ_CELL:.1f} W/m/K along rows / along columns / across layers")
    out = dict(inputs=dict(k_si=K_SI, k_oxide=K_OX, k_nitride=K_NITRIDE, k_copper_film=K_CU_FILM, k_top=K_TOP, k_line=A.K_LINE, via_fill=VIA_FILL,
                           k_cells=[KX_CELL, KY_CELL, KZ_CELL], silicon_um=SI_T / um, field="9 x 9 stacks, one hot, sides mirrored", base=BASE), cases=[])
    for tag, change in cases:
        r, _ = solve({**BASE, **change}, tag); r["stress"] = stress(r); out["cases"].append(r)
        h, w, s, nb = r["hot_cells_c"], r["wiring_top_c"], r["silicon_top_c"], r["neighbour_cells_c"]
        print(f"\n{tag}  ({r['seconds']:.0f} s, {r['solver_steps']} solver steps, residual {r['residual']:.0e})", flush=True)
        print(f"   heater power for a 400 C average: {r['heater_w'] * 1e3:.0f} mW (1D model {r['heater_w_1d'] * 1e3:.0f}); {r['stacks_hot_at_once_at_200w']:.0f} stacks at once at 200 W; reload {r['reload_hours']:.1f} h")
        print(f"   paths: barrier under cells {r['heat_paths_w']['down_through_barrier_under_cells'] * 1e3:.0f} mW, staircase contacts {r['heat_paths_w']['down_through_staircase_contacts'] * 1e3:.0f} mW, rest {r['heat_paths_w']['rest'] * 1e3:.0f} mW")
        print(f"   cells in the hot stack: {h['coolest']:.0f} to {h['hottest']:.0f} C; {h['share_within_10c_of_400'] * 100:.0f}% within 10 C of 400, {h['share_within_25c_of_400'] * 100:.0f}% within 25 C; "
              f"{h['share_below_350c'] * 100:.0f}% below 350 C, {h['share_above_450c'] * 100:.0f}% above 450 C; coolest cell writes {h['coolest_cell_writes_times_slower']:.0f}x slower, hottest {h['hottest_cell_writes_times_faster']:.0f}x faster")
        print("      by layer pair, bottom to top: " + ", ".join(f"{v:.0f}" for v in h["mean_by_layer_pair_bottom_to_top"]) + " C;  by distance from the edge: " + ", ".join(f"{k} um {v:.0f} C" for k, v in h["mean_by_distance_from_edge_um"].items()))
        print(f"   logic wiring top: {w['under_cells_max']:.0f} C under the cells, {w['under_staircases_max']:.0f} C under the staircases (1D model: {w['one_d_model']:.0f} C)")
        print(f"   silicon (transistors): {s['under_hot_stack_max']:.0f} C under the hot stack; field average {s['field_mean']:.1f} C")
        print("   neighbour cells, hottest: " + "; ".join(f"{k} {v['hottest']:.0f} C" for k, v in nb.items()) + f"; worst loss per reload {max(v['half_levels_lost_per_reload'] for v in nb.values()):.1e} half-levels at 1.1 eV;"
              f" the exposure equals {max(v['same_as_hours_at_85c_by_barrier_ev']['0.6'] for v in nb.values()):.1f} h at 85 C for a 0.6 eV barrier, {max(v['same_as_hours_at_85c_by_barrier_ev']['1.1'] for v in nb.values()):.0f} h for 1.1 eV")
        st = r["stress"]
        print(f"   stress estimates: stack {st['stack_stress_if_held_mpa']:.0f} MPa, tungsten lines {st['tungsten_line_stress_mpa']:.0f} MPa, barrier shear {st['barrier_shear_at_edge_mpa']:.0f} MPa, "
              f"peel energy {st['peel_energy_j_per_m2']:.2f} J/m2, zirconia shell {st['zirconia_shell_stress_mpa']:.0f} MPa, copper under staircase {st['copper_stress_if_held_mpa']:.0f} MPa")
        json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal3d_results.json"), "w"), indent=1)
    # the whole die during a reload
    flux = A.HEAT_BUDGET / (G["die_mm2"] * 1e-6 - A.DIGITAL_BAND * G["die_mm"][0] * 1e-3)
    out["die"] = dict(w_per_cm2_over_ion_area=flux / 1e4, silicon_rise_100um_c=flux * SI_T / K_SI, silicon_rise_full_wafer_775um_c=flux * 775 * um / K_SI,
                      cold_plate_rise_c=[flux / 1e4 * 0.1, flux / 1e4 * 0.2], cold_plate_basis="0.1-0.2 K cm2/W [assumed]; water in silicon microchannels removed 790 W/cm2 at a 71 K rise (Tuckerman and Pease 1981, as tabulated in the review by Hua 2026); air cooling stops near 100 W/cm2",
                      reload_hours_if_held_to_100_w_per_cm2=out["cases"][0]["reload_hours"] * flux / 1e6,
                      if_hot_stacks_were_side_by_side_w_per_cm2=out["cases"][0]["heater_w"] / (PX * PY) / 1e4)
    print(f"\nwhole die: {flux / 1e4:.0f} W/cm2 over the ion area during a reload; silicon rise {flux * SI_T / K_SI:.1f} C through 100 um; "
          f"hot stacks side by side would be {out['die']['if_hot_stacks_were_side_by_side_w_per_cm2'] / 1e3:.0f} kW/cm2, so they must be scattered. "
          f"A cold plate at 0.1-0.2 K cm2/W would rise {out['die']['cold_plate_rise_c'][0]:.0f}-{out['die']['cold_plate_rise_c'][1]:.0f} C; held to the 100 W/cm2 of air cooling, the reload takes {out['die']['reload_hours_if_held_to_100_w_per_cm2']:.1f} h")
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "thermal3d_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
