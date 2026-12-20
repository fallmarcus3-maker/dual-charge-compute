"""operating_point.py: a more forgiving operating point. Wider cells, fewer levels per cell, more dies or layers.

The design packs 16 levels into a 16 nm pillar on a 60 nm pitch. Every hard question the review raised gets harder
at that size: whether the oxide still separates into phases (retention.py C), how few electrons carry the current
(noise.py), and whether a converter fits under a stack (architecture.py budget). This script asks what is bought,
and what is paid, by backing off on two dials:

  pitch           60 nm (the design), 120, 160, 200 and 250 nm. The pillar grows into the freed pitch.
  levels per cell 16 (4 bits, the design), 8, 4 and 2. A weight still needs its precision (llm_test.py: rounding to
                  16 levels was the largest single loss, and the revised chip writes each cell to its weight's own
                  value instead), so with fewer levels each weight is split over several cells ("slices") read in
                  separate columns and added digitally after conversion. Schemes are listed in SCHEMES.

The model then needs more silicon, which is paid for with more dies or more cell layers per stack.

Two ways to grow the cell, because the answer depends on which one is meant:
  planar   only widths grow (pillar, gate, lines). Heights and the top conductance stay as designed, so the wires,
           thermal noise, read energy and speed are unchanged.
  scaled   heights grow with the pitch too (pillar, lines, layer), and the top conductance grows with the pitch, which
           keeps the voltage lost along a line the same (a line's resistance per cell falls as 1 / pitch).
  tall     as 'scaled', but the pillar keeps its 16 nm width. Ions enter the pillar from the side, so if a write step
           is limited by ions crossing the pillar, a wide pillar writes (width / 16 nm)^2 times slower; a tall thin
           one does not, but it gains nothing on phase separation.

Run after architecture.py:   .venv/bin/python operating_point.py     (writes operating_point_results.json)
Each input is marked [sim], [paper] or [assumed] as in architecture.py. Nothing here is measured. Every figure
is arithmetic on the same formulas the design uses, re-run with other dimensions; architecture.py is not changed.
"""
import architecture as A          # first: it caps the maths threads at 2
import itertools, json, math, os
import noise as NZ

HERE = os.path.dirname(os.path.abspath(__file__))
nm, um = A.nm, A.um
KB_EV, YEAR = 8.617e-5, 3.156e7

PITCHES_NM   = (60, 120, 160, 200, 250)
SCHEMES = [   # name, levels per cell, cells per weight, written to the weight's own value (no rounding)
    ("16 levels, own value (revised design)", 16, 1, True),
    ("16 levels, rounded",                    16, 1, False),
    ("8 levels x 2 cells (64 steps)",          8, 2, False),
    ("4 levels x 2 cells (16 steps)",          4, 2, False),
    ("4 levels x 3 cells (64 steps)",          4, 3, False),
    ("2 levels x 4 cells (16 steps)",          2, 4, False),
    ("2 levels x 6 cells (64 steps)",          2, 6, False),
]
LAYER_SET    = (8, 16, 32, 64)
RULES        = ("planar", "scaled", "tall")
T_READ       = A.READ_LONG         # [sim] the revised chip's 400 ns read
MAX_DIE_MM2  = 800.0               # [assumed] largest die
FIELD_MM     = (26.0, 33.0)        # [paper] one lithography field: a die must fit inside it, short side and long side
GATE_GAP     = 12 * nm             # [assumed] as in the design: 60 nm pitch, 48 nm gate
SHELL_IN     = A.ELECTROLYTE       # zirconia shell; set by physics (electrolyte_hold), not by the pitch
SHELL_OUT    = A.BARRIER           # tunnel barrier; set by tunnelling, not by the pitch
RES_H_SHARE  = 38 / 60             # the reservoir ring is 38 nm tall beside a 60 nm pillar (architecture.cell)
HOP_S        = 2e-9 + (A.MODEL["hidden"] * 8 + 128) / 2048e9   # [paper] one advanced-package link: 2 ns plus one list of 8,192 bytes at 2 Tbit/s (network.py)
MOBILITY     = (0.01, 0.1, 1.0)    # [assumed] cm2/V/s, as in noise.py; 0.1 is used for the headline
HOOGE        = 2e-3                # [assumed] textbook Hooge constant, as in noise.py
MONTH_S      = 2.6e6
CONVERTER_PUBLISHED_UM2 = 1600.0   # [paper] smallest published 8-bit converter (CORRECTIONS.md, 2026-12-19)
ADDED_ERROR_PCT = 2.0              # [assumed] slow drift allowed to add this much to a typical result before the weights are rewritten

BASE = {k: getattr(A, k) for k in ("PITCH", "PILLAR_D", "PILLAR_H", "GATE_W", "LINE_W", "LINE_H", "LAYER_H", "G_TOP",
                                  "LEVELS", "LAYERS", "RESERVOIR")}
BASE_BUDGET = list(A.BUDGET)       # the circuits under a stack as architecture.py counts them, for 8 layers
RES_RATIO = None                   # reservoir volume over pillar volume, as designed; set in main()
SIGMA_TOP0 = None                  # S/cm the channel must reach at the top level in the design; set in main()


def pillar_for(pitch, h):
    """Widest pillar that fits the pitch with its shells, keeping the reservoir as large against the pillar as designed.
    Outer radius = (pitch - gate gap) / 2 - (gate overhang 3 nm) is what the design draws at 60 nm: a 42 nm cell in a 48 nm gate."""
    outer_r = (pitch - GATE_GAP) / 2 - 3 * nm
    res_h = h * RES_H_SHARE

    def outer(r):
        a = r + SHELL_IN
        return math.sqrt(a * a + RES_RATIO * r * r * h / res_h) + SHELL_OUT
    lo, hi = 0.0, outer_r
    for _ in range(80):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if outer(mid) < outer_r else (lo, mid)
    r = lo; a = r + SHELL_IN
    return 2 * r, math.sqrt(a * a + RES_RATIO * r * r * h / res_h) - a


def configure(pitch_nm, rule, levels, layers):
    s = pitch_nm / 60
    for k, v in BASE.items(): setattr(A, k, v)
    A.PITCH = pitch_nm * nm
    A.GATE_W = A.PITCH - GATE_GAP
    A.LINE_W = BASE["LINE_W"] * s
    if rule in ("scaled", "tall"):
        A.PILLAR_H, A.LINE_H, A.G_TOP = BASE["PILLAR_H"] * s, BASE["LINE_H"] * s, BASE["G_TOP"] * s
    if rule == "tall":
        A.PILLAR_D, A.RESERVOIR = BASE["PILLAR_D"], BASE["RESERVOIR"]
    else:
        A.PILLAR_D, A.RESERVOIR = pillar_for(A.PITCH, A.PILLAR_H)
    A.LAYER_H = A.LINE_H + A.PILLAR_H + A.LINE_H + A.SEAL
    A.LEVELS, A.LAYERS = levels, layers
    # architecture.py builds its list of circuits once, for 8 layers. Every line needs one select switch per layer,
    # so those counts are rebuilt here for the layers asked for.
    A.BUDGET = [(n, c * layers / BASE["LAYERS"] if "layer-select" in n else c, a, note) for n, c, a, note in BASE_BUDGET]


def slice_factor(levels, k):
    """Noise of a sliced weight against its whole range, per unit of noise on one cell against that cell's range.
    Slice j counts levels**j times; the top slice carries most of the range, so slicing trims noise a little."""
    return (levels - 1) * math.sqrt(sum(levels ** (2 * j) for j in range(k))) / (levels ** k - 1)


def die_layout(blocks, g, spread=1.0):
    """Blocks of 16 x 16 stacks on as few dies as fit MAX_DIE_MM2 and one lithography field, each die with its own digital band.
    Same rule as geometry(): as square as it can be; a longer shape is tried only when the square one does not fit the field.
    spread > 1 sets the stacks further apart, where their circuits need more floor than the footprint gives."""
    bw, bd = (g["block_um"][i] * um / 1e-3 * math.sqrt(spread) for i in (0, 1))
    band, edge = A.DIGITAL_BAND / 1e-3, A.EDGE / 1e-3
    fits = lambda w, h: w * h <= MAX_DIE_MM2 and min(w, h) <= FIELD_MM[0] and max(w, h) <= FIELD_MM[1]

    def one(nb):
        bx0 = max(1, math.ceil(math.sqrt(nb * bd / bw)))
        others = (b for d in range(1, nb) for b in (bx0 - d, bx0 + d) if 1 <= b <= nb)
        for bx in itertools.chain([bx0], itertools.islice(others, 40)):
            by = math.ceil(nb / bx)
            w, h = bx * bw + 2 * edge, by * bd + band + 2 * edge
            if fits(w, h): return w, h
        return None
    for dies in range(1, 100000):
        wh = one(math.ceil(blocks / dies))
        if wh: return dict(dies=dies, die_mm=list(wh), die_mm2=wh[0] * wh[1], total_mm2=dies * wh[0] * wh[1])
    raise ValueError("no layout")


def errors(c, levels, k, own_value=False, mobility=0.1):
    """Error of one matrix result, as a share of a typical result. Same terms as architecture.revised(), plus slow noise (noise.py)."""
    g_lo, g_hi = A.G_TOP / A.SPAN, A.G_TOP; g_avg = (g_lo + g_hi) / 2
    refs = math.sqrt(1 + 1 / A.REFS); f = slice_factor(levels, k); clip = A.REV_W_CLIP
    noise = math.sqrt(4 * A.KB * (A.T_OP + 273.15) * A.ROWS * g_avg / (2 * T_READ))
    typical = math.sqrt(A.ROWS) * A.V_READ * A.REV_X_RMS * (g_hi - g_lo) / (2 * clip)
    eff = levels ** k
    n_e = g_avg * A.PILLAR_H ** 2 / (A.Q * mobility * 1e-4)            # conduction electrons in a mid-level pillar (noise.carriers)
    hooge = math.sqrt(HOOGE * math.log(1 / (2 * T_READ) * MONTH_S) / n_e)   # from once a month up to the bandwidth of this script's read
    parts = dict(thermal_pct=noise * refs / typical * 100 * f,
                 stored_pct=c["count_noise_pct"] * 2 * clip * refs * f,
                 rounding_pct=0.0 if own_value else 100 / (eff - 1) / math.sqrt(12) * 2 * clip,
                 write_placing_pct=A.WRITE_STEP / math.sqrt(12) * 2 * clip * 100 * f,
                 wires_pct=A.ERR_WIRES, converter_pct=A.ERR_CONVERTER * (f if k > 1 else 1.0),
                 slow_noise_pct=NZ.result_error(hooge, True) * 100 * f)
    return dict(parts, total_pct=math.sqrt(sum(v * v for v in parts.values())), electrons_mid=n_e, cell_slow_noise_pct=hooge * 100)


def retention(levels, k, d_nm):
    """How long weights last, three ways, all scaled from retention.py's anchor (10% lost in 24 h at 400 C)."""
    tau_hot = 86400 / -math.log(0.9)
    slower = lambda ea: math.exp(ea / KB_EV * (1 / (A.T_OP + 273.15) - 1 / (A.T_WRITE + 273.15)))
    half = 0.5 / (levels - 1)
    # 1. recoverable: a refresh can still read each cell back to its own level
    need = math.log(10 * YEAR / (tau_hot * half)) * KB_EV / (1 / (A.T_OP + 273.15) - 1 / (A.T_WRITE + 273.15))
    # 2. accurate: drift adds ADDED_ERROR_PCT to a typical result (same transfer as stored error in errors())
    drift = ADDED_ERROR_PCT / (2 * A.REV_W_CLIP * math.sqrt(1 + 1 / A.REFS) * slice_factor(levels, k) * 100)
    need_acc = math.log(10 * YEAR / (tau_hot * drift)) * KB_EV / (1 / (A.T_OP + 273.15) - 1 / (A.T_WRITE + 273.15))

    def hidden(share_target_years, share_of_range):           # largest share of the 400 C loss a 0.38 eV path may carry
        lo, hi = 1e-12, 1.0
        for _ in range(80):
            mid = math.sqrt(lo * hi)
            rate = (1 - mid) / (tau_hot * slower(1.1)) + mid / (tau_hot * slower(0.38))
            lo, hi = (mid, hi) if share_of_range / rate / YEAR > share_target_years else (lo, mid)
        return lo
    return dict(half_level_pct_of_range=half * 100, years_half_level_at_1p1_ev=tau_hot * slower(1.1) * half / YEAR,
                barrier_ev_for_10_years_recoverable=need, drift_allowed_pct_of_range=drift * 100,
                years_accurate_at_1p1_ev=tau_hot * slower(1.1) * drift / YEAR, barrier_ev_for_10_years_accurate=need_acc,
                hidden_038_share_allowed_recoverable=hidden(10, half), hidden_038_share_allowed_accurate=hidden(10, drift),
                widest_phase_boundary_nm=d_nm / 2.5,
                surface_share_vs_design=(BASE["PILLAR_D"] / nm) / d_nm)        # side surface over volume is 4 / width, whatever the height


def point(pitch_nm, rule, scheme, layers, base_ref):
    name, levels, k, own = scheme
    configure(pitch_nm, rule, levels, layers)
    g = A.geometry(); c = A.cell(); w = A.wires(g, solve=False); b = A.budget(g); h = A.heat(g); iso = A.isolation(c)
    weights = A.model_weights()
    stacks = math.ceil(weights * k / g["weights_stack"])
    blocks = math.ceil(stacks / (A.STACKS_X * A.STACKS_Y))
    spread = max(1.0, b["fill_pct"] / 100)          # circuits that need more floor than the footprint gives: the stacks are set further apart
    lay = die_layout(blocks, g, spread)
    # speed and analog energy: per stack nothing changes but the cells' conductance; there are k times as many stacks and results
    sp = A.speed(g, T_READ)
    per_w = lambda key: sp[key] / g["weights_die"]
    drive = A.G_TOP / BASE["G_TOP"]                  # [assumed] a column buffer's standing current grows with the largest current its column can carry
    e_buf = per_w("buffer_mj_per_token") * weights * k * drive
    e_cells = per_w("cell_mj_per_token") * weights * k
    e_conv = (sp["converter_mj_per_token"] + sp["bus_amplifier_mj_per_token"]) * k
    tok = base_ref["token_s"] + (lay["dies"] - 1) * HOP_S
    reload_j = stacks * layers * A.PROGRAM_S * h["per_hot_stack_w"]
    err = errors(c, levels, k, own_value=own)
    err_range = [errors(c, levels, k, own_value=own, mobility=m)["total_pct"] for m in MOBILITY]
    streams = min(A.MODEL_STAGES // layers, base_ref["conversations"])      # conversations served at full speed: a stack reads one layer at a time
    ret = retention(levels, k, A.PILLAR_D / nm)
    return dict(
        pitch_nm=pitch_nm, rule=rule, scheme=name, own_value=own, levels_per_cell=levels, bits_per_cell=math.log2(levels), cells_per_weight=k, layers=layers,
        cell=dict(pillar_d_nm=A.PILLAR_D / nm, pillar_h_nm=A.PILLAR_H / nm, reservoir_nm=A.RESERVOIR / nm, layer_h_nm=A.LAYER_H / nm,
                  top_conductance_ns=A.G_TOP * 1e9, mobile_ions=c["mobile_sites"], count_noise_pct=c["count_noise_pct"],
                  level_spacing_over_count_noise=c["spacing_over_noise"], stack_height_um=layers * A.LAYER_H / um,
                  hot_hold_s_through_barrier=iso["barrier_seconds_to_half_level"],
                  channel_s_per_cm_at_top=c["channel_s_per_cm_at_top"], channel_conductivity_vs_design=c["channel_s_per_cm_at_top"] / SIGMA_TOP0),
        size=dict(stack_footprint_um=g["footprint_um"], stack_pitch_um=g["stack_pitch_um"], weights_per_stack=g["weights_stack"],
                  stacks=stacks, blocks=blocks, **lay, weight_silicon_vs_design=lay["total_mm2"] / base_ref["total_mm2"]),
        under_stack=dict(fill_pct=b["fill_pct"], circuits_fit=b["fill_pct"] <= 100, stacks_set_apart_times=spread,
                         converter_room_um2=b["converter_um2_that_fills_the_footprint"],
                         published_converter_fits=b["converter_um2_that_fills_the_footprint"] >= CONVERTER_PUBLISHED_UM2),
        wires=dict(loss_pct_estimate=w["estimate_loss_pct"], ohm_per_segment=w["ohm_per_segment"]),
        error=dict(**err, total_pct_by_mobility=dict(zip(MOBILITY, err_range))),
        retention=ret,
        speed=dict(tokens_per_s_one_stream=1 / tok, conversations_at_full_speed=streams, tokens_per_s_all=streams / tok, hops_per_token=lay["dies"] - 1, hop_ns=HOP_S * 1e9,
                   conversions_per_token=sp["conversions_per_token"] * k,
                   arrays_mj_per_token=e_buf + e_cells + e_conv, cells_mj_per_token=e_cells, buffers_mj_per_token=e_buf, buffer_current_vs_design=drive),
        reload=dict(per_hot_stack_w=h["per_hot_stack_w"], hours_vs_design=reload_j / base_ref["reload_j"],
                    hours_3d_scaled=base_ref["reload_h_3d"] * reload_j / base_ref["reload_j"],
                    write_step_times_slower_if_diffusion_limited=(A.PILLAR_D / BASE["PILLAR_D"]) ** 2))


def dump(out, path):
    """The results as JSON: figures to five places, one sweep point to a line, so the file stays small enough to read and to serve."""
    def tidy(o):
        if isinstance(o, float): return float(f"{o:.5g}")
        if isinstance(o, dict): return {k: tidy(v) for k, v in o.items()}
        return [tidy(v) for v in o] if isinstance(o, (list, tuple)) else o
    out = tidy(out); short = lambda v: json.dumps(v, separators=(",", ":"))
    parts = [f' {json.dumps(k)}: ' + ("[\n" + ",\n".join("  " + short(p) for p in v) + "\n ]" if k == "points" else short(v)) for k, v in out.items()]
    with open(path, "w") as f: f.write("{\n" + ",\n".join(parts) + "\n}\n")


def main():
    global RES_RATIO, SIGMA_TOP0
    c0 = A.cell(); RES_RATIO = c0["reservoir_nm3"] / c0["pillar_nm3"]; SIGMA_TOP0 = c0["channel_s_per_cm_at_top"]
    arch = json.load(open(os.path.join(HERE, "architecture.json")))
    # reference: the design as drawn, run through the same layout rule
    configure(60, "planar", 16, 8)
    g = A.geometry(); h = A.heat(g)
    stacks = math.ceil(A.model_weights() / g["weights_stack"])
    lay = die_layout(math.ceil(stacks / 256), g)
    rv = arch["revised"]["reads"][f"{T_READ * 1e9:.0f} ns"]
    base_ref = dict(total_mm2=lay["total_mm2"], reload_j=stacks * A.LAYERS * A.PROGRAM_S * h["per_hot_stack_w"],
                    reload_h_3d=arch.get("heat3d", {}).get("reload_hours_at_budget", h["reload_hours_at_budget"]),
                    token_s=rv["token_us"] * 1e-6, conversations=rv["conversations"])
    check_pillar = pillar_for(60 * nm, BASE["PILLAR_H"])
    out = dict(reference=dict(design_die_mm2_weights_only=arch["geometry"]["die_mm2"], same_layout_rule_mm2=lay["total_mm2"],
                              pillar_rule_at_60nm_nm=[check_pillar[0] / nm, check_pillar[1] / nm], tokens_per_s_400ns=1 / base_ref["token_s"],
                              reload_hours_3d=base_ref["reload_h_3d"]),
               points=[])
    for rule in RULES:
        for p in PITCHES_NM:
            for sc in SCHEMES:
                for L in LAYER_SET:
                    out["points"].append(point(p, rule, sc, L, base_ref))
    # one cell per weight with fewer levels and no slices: why slices are needed
    unsliced = []
    for lv in (16, 8, 4, 2):
        configure(60, "planar", lv, 8); c = A.cell()
        unsliced.append(dict(levels=lv, error=errors(c, lv, 1)))
    out["unsliced"] = unsliced
    # counting: two-level cells read a row group at a time so each column total is a whole number of cells
    counting = []
    for rows in (256, 64, 16):
        z = 4.9                                                    # one wrong count in about a million results
        counting.append(dict(rows_per_read=rows, cell_spread_allowed_pct_of_on=0.5 / z / math.sqrt(rows) * 100,
                             reads_per_matrix_vs_analog=(256 / rows) * 8 * 4,     # row groups x 8 input bits x 4 weight bits
                             note="analog noise below this vanishes at the converter; above it, whole counts go wrong"))
    out["counting"] = counting
    for k, v in BASE.items(): setattr(A, k, v)
    A.BUDGET = BASE_BUDGET

    # ---------------------------------------------------------------- print
    P = {(d["rule"], d["pitch_nm"], d["scheme"], d["layers"]): d for d in out["points"]}
    S = {sc[0]: sc for sc in SCHEMES}; OWN, RND = SCHEMES[0][0], SCHEMES[1][0]
    r = out["reference"]
    print(f"Reference: the design (60 nm, 16 levels, 8 layers) laid out by this script's rule: {r['same_layout_rule_mm2']:.1f} mm2 of weight silicon "
          f"(architecture.py: {r['design_die_mm2_weights_only']:.1f} mm2); pillar rule gives {r['pillar_rule_at_60nm_nm'][0]:.1f} nm pillar, {r['pillar_rule_at_60nm_nm'][1]:.1f} nm reservoir at 60 nm (design: 16 and 4).")
    print(f"           {r['tokens_per_s_400ns']:,.0f} tokens/s for one conversation at the 400 ns read; reload {r['reload_hours_3d']:.2f} h (3D heat model).")

    print("\n1. The cell as it widens (8 layers, 16 levels, own value). 'planar' keeps heights and conductance; 'scaled' grows them with the pitch; 'tall' keeps a 16 nm pillar.")
    print(f"   {'rule':7s} {'pitch':>5s} {'pillar':>7s} {'height':>6s} {'ions':>11s} {'count':>6s} {'e-':>7s} {'slow':>6s} {'S/cm':>6s} {'phase OK':>9s} {'error':>6s} {'conv room':>9s} {'fill':>5s} {'wires':>6s}")
    for rule in RULES:
        for p in PITCHES_NM:
            d = P[(rule, p, OWN, 8)]; c, e = d["cell"], d["error"]
            print(f"   {rule:7s} {p:5d} {c['pillar_d_nm']:5.0f}nm {c['pillar_h_nm']:4.0f}nm {c['mobile_ions']:11,.0f} {c['count_noise_pct']:5.2f}% {e['electrons_mid']:7,.0f} "
                  f"{e['cell_slow_noise_pct']:5.2f}% {c['channel_s_per_cm_at_top']:6.2f} {'<' + format(d['retention']['widest_phase_boundary_nm'], '.0f') + 'nm':>9s} {e['total_pct']:5.1f}% "
                  f"{d['under_stack']['converter_room_um2']:7,.0f}um2 {d['under_stack']['fill_pct']:4.0f}% {d['wires']['loss_pct_estimate']:5.1f}%")
    print("   count = ion counting scatter of a cell; e- = conduction electrons in a mid-level cell at 0.1 cm2/V/s; slow = 1/f wander over a month;")
    print(f"   S/cm = what the channel must conduct at its top level (the design asks {SIGMA_TOP0:.2f}). 'tall' asks (pitch / 60)^2 times that of the same 16 nm pillar; 'scaled' asks less;")
    print("   phase OK = the oxide still separates if its phase boundary is narrower than this; error = one matrix result, 400 ns read, slow noise included;")
    print(f"   conv room = largest converter that fits under a stack (smallest published 8-bit: {CONVERTER_PUBLISHED_UM2:,.0f} um2); wires = signal lost along lines.")

    print("\n2. Fewer levels per cell, made up with slices (8 layers). Error at 60 nm planar and at 160 nm scaled; retention does not depend on the pitch here.")
    print(f"   {'scheme':38s} {'error 60':>8s} {'error 160s':>10s} {'years, recover':>15s} {'Ea 10 y':>8s} {'years, accurate':>16s} {'Ea 10 y':>8s} {'0.38 eV leak OK':>16s} {'silicon':>8s}")
    for sc in SCHEMES:
        d, d2 = P[("planar", 60, sc[0], 8)], P[("scaled", 160, sc[0], 8)]; rt = d["retention"]
        rec = "no levels" if sc[3] else f"{rt['years_half_level_at_1p1_ev']:,.0f}"
        rec_ea = "-" if sc[3] else f"{rt['barrier_ev_for_10_years_recoverable']:.2f}eV"
        leak = "-" if sc[3] else "<" + format(rt['hidden_038_share_allowed_recoverable'] * 100, '.1f') + "%"
        print(f"   {sc[0]:38s} {d['error']['total_pct']:7.1f}% {d2['error']['total_pct']:9.1f}% {rec:>15s} {rec_ea:>8s} {rt['years_accurate_at_1p1_ev']:16,.0f} "
              f"{rt['barrier_ev_for_10_years_accurate']:6.2f}eV {leak:>16s} {d['size']['weight_silicon_vs_design']:7.1f}x")
    print("   one cell per weight without slices, rounded: " + ", ".join(f"{u['levels']} levels {u['error']['total_pct']:.0f}%" for u in out["unsliced"]))
    print("   recover = time until a cell drifts half a level, so a refresh can still read it back exactly (scaled as retention.py, one 1.1 eV barrier);")
    print(f"   accurate = time until drift adds {ADDED_ERROR_PCT:.0f}% to a typical result, so the analog answer is still good. Fewer levels lengthen the first, barely the second.")
    print("   0.38 eV leak OK = largest share of the loss seen at 400 C that a hidden low-barrier path may carry and still leave 10 recoverable years.")

    print("\n3. What it costs in silicon: dies of up to 800 mm2 (weights only; the conversation band, about 23 mm2 in the design, is unchanged).")
    print("   The footprint does not depend on the rule, so only 'planar' is shown. Each entry: dies x mm2 per die. A die must fit a 26 x 33 mm field.")
    print("   * = the circuits under a stack (one select switch per line per layer) need more floor than its footprint, so the stacks are set further apart; the area shown includes that.")
    shown = [OWN, "4 levels x 2 cells (16 steps)", "4 levels x 3 cells (64 steps)", "2 levels x 6 cells (64 steps)"]
    print(f"   {'pitch':>5s} {'scheme':38s} " + " ".join(f"{str(L) + ' layers':>14s}" for L in LAYER_SET))
    for p in PITCHES_NM:
        for name in shown:
            row = [P[("planar", p, name, L)]["size"] for L in LAYER_SET]
            star = ["*" if not P[("planar", p, name, L)]["under_stack"]["circuits_fit"] else " " for L in LAYER_SET]
            print(f"   {p:5d} {name:38s} " + " ".join((f"{s['dies']:3d} x {s['die_mm2']:5.0f}" + st).rjust(14) for s, st in zip(row, star)))

    print("\n4. Candidate points (400 ns read)")
    picks = [("planar", 60, OWN, 8), ("planar", 120, OWN, 16), ("scaled", 120, OWN, 16), ("scaled", 160, OWN, 8), ("scaled", 160, OWN, 16), ("scaled", 160, OWN, 32),
             ("scaled", 250, OWN, 32), ("tall", 160, OWN, 8), ("tall", 160, OWN, 16), ("scaled", 160, "4 levels x 3 cells (64 steps)", 32), ("scaled", 250, "2 levels x 6 cells (64 steps)", 64)]
    out["candidates"] = []
    for key in picks:
        d = P[key]; s, sp, rl, e = d["size"], d["speed"], d["reload"], d["error"]
        out["candidates"].append(dict(rule=key[0], pitch_nm=key[1], scheme=key[2], layers=key[3]))
        print(f"   {key[0]} {key[1]} nm, {key[2]}, {key[3]} layers:")
        print(f"      {s['dies']} x {s['die_mm2']:.0f} mm2; error {e['total_pct']:.1f}% (electron mobility 0.01 to 1: {e['total_pct_by_mobility'][0.01]:.1f} to {e['total_pct_by_mobility'][1.0]:.1f}%); "
              f"{sp['tokens_per_s_one_stream']:,.0f} tokens/s per conversation, {sp['conversations_at_full_speed']} conversations, {sp['tokens_per_s_all']:,.0f} tokens/s in all; "
              f"arrays {sp['arrays_mj_per_token']:.3f} mJ/token (column buffers at {sp['buffer_current_vs_design']:.1f} x the design's current)")
        print(f"      stack {d['cell']['stack_height_um']:.1f} um tall; reload {rl['hours_3d_scaled']:.1f} h at 200 W (x{rl['write_step_times_slower_if_diffusion_limited']:.0f} if a write step is limited by ions crossing the pillar); "
              f"converter room {d['under_stack']['converter_room_um2']:,.0f} um2, circuits fill {d['under_stack']['fill_pct']:.0f}% of the footprint; "
              f"phase boundary must be under {d['retention']['widest_phase_boundary_nm']:.0f} nm; channel {d['cell']['channel_s_per_cm_at_top']:.2f} S/cm at the top level ({d['cell']['channel_conductivity_vs_design']:.1f} x the design's)")

    print("\n5. Two-level cells read as counts (bit-serial inputs, 4 slices): the converter rounds analog noise away if each cell is steady enough")
    for cn in out["counting"]:
        print(f"   {cn['rows_per_read']:3d} rows per read: each cell's spread must stay under {cn['cell_spread_allowed_pct_of_on']:.2f}% of its on value; "
              f"{cn['reads_per_matrix_vs_analog']:.0f} reads per matrix where the analog design does one")
    dump(out, os.path.join(HERE, "operating_point_results.json"))


if __name__ == "__main__":
    main()
