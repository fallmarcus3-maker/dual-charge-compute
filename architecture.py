"""architecture.py: the scalable chip, from one set of dimensions.

Every number the 3D model shows is computed here. Each input is marked
  [sim]     came out of an earlier simulation in this folder
  [paper]   measured on a published device
  [assumed] my design choice or estimate
Run:  .venv/bin/python architecture.py        (writes architecture.json)
      .venv/bin/python architecture.py --no-wires   (skips the 256 x 258 wire solve)

Two designs are in this file. Everything down to "the revised chip" is the first design, kept as it was so that
the scripts that tested it still reproduce. revised() then applies what the trained-model test (llm_test.py) kept,
and heat3d() reports the three-dimensional heat model (thermal3d.py) in place of the one-dimensional heat().
Both read the result files of those scripts when they are present; run thermal3d.py and llm_test.py first for the full output.
"""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS"):
    os.environ.setdefault(_v, "2")
import json, math, sys
import numpy as np

Q, KB, H, ME = 1.602e-19, 1.381e-23, 6.626e-34, 9.109e-31
nm, um = 1e-9, 1e-6

# ---------------------------------------------------------------- cell (metres)
PITCH        = 60 * nm     # [assumed] set by the radial stack below plus a 12 nm gap between gate lines
PILLAR_D     = 16 * nm     # [assumed] tantalum oxide channel
PILLAR_H     = 60 * nm
ELECTROLYTE  = 5 * nm      # [assumed] zirconia shell; see electrolyte_hold() for why not thinner
RESERVOIR    = 4 * nm      # [assumed] ring of the same tantalum oxide as the channel, one per cell, electrically floating.
                           #           Same material both sides keeps the cell's own voltage near zero (inference.py: 'symmetric' holds longest)
BARRIER      = 4 * nm      # [assumed] silicon oxide tunnel barrier between reservoir and gate line
GATE_W, GATE_H = 48 * nm, 30 * nm
LINE_W, LINE_H = 30 * nm, 60 * nm          # row and column lines
SEAL         = 20 * nm     # nitride between layers
LAYER_H      = LINE_H + PILLAR_H + LINE_H + SEAL
MOBILE_PER_NM3 = 1.0       # [assumed] mobile oxygen sites per nm^3 of channel (same as shrink.py)
G_TOP, SPAN  = 100e-9, 40.0                # [assumed] top conductance; [paper] on/off span (Li 2025)
LEVELS       = 16          # [sim] shrink.py: a 20 nm ion cell holds ~85, 32 usable; levels.py: 8 already enough on the test task
V_READ, T_READ = 0.2, 100e-9               # [assumed] as in chip.py
T_OP, T_WRITE = 85.0, 400.0                # [assumed] operating; [paper] write temperature
WRITE_PULSE  = 8e-4        # [paper] s per write step at 400 C
RHO_LINE     = 25e-8       # [assumed] ohm m, tungsten in a 30 nm line (bulk is 5.6e-8)
K_LINE       = 60.0        # [assumed] W/m/K, tungsten thin line (Wiedemann-Franz from RHO_LINE)

# ---------------------------------------------------------------- tile, stack, block, die
REFS         = 8           # [sim] reference columns, averaged (modules.py B): one alone adds as much noise and stored error as the column it is taken from
ROWS, COLS   = 256, 256 + REFS + 1    # 256 outputs + reference columns + calibration column
LAYERS       = 8           # [assumed] cell layers per stack, read one at a time
STAIR        = 0.2 * um    # [assumed] each layer's lines run this much further than the layer below
TRENCH       = 0.5 * um    # [assumed] gap between stacks
CONVERTERS   = 16          # [assumed] in one bank
BUS_TILES    = 32          # stacks in a line that share one set of sum lines and one converter bank: 8,192 inputs / 256 rows (modules.py A)
CONV_UM2     = 150.0       # [assumed] one 8-bit converter at about today's size. Before the adder bus the budget needed 16 per stack at 1.5 um2
T_ADC, E_ADC = 10e-9, 1.9e-12              # [assumed] as in chip.py
I_BUFFER, V_BUFFER = 2e-6, 0.6             # [assumed] per column while its tile is read: the buffer that holds the column line still and passes its current on
E_BUS_AMP    = 0.5e-12     # [assumed] J per sum line per read: the amplifier that collects the total and holds it
SUM_LINE     = dict(ohm_per_um=2.8, ff_per_um=0.2)     # [assumed] a 72 x 150 nm copper line in the intermediate wiring
TABLE        = dict(levels=8, read_s=25.6e-6)          # [sim] modules.py C: cells that hold exact data, one row read at a time
X_RMS, W_CLIP = 0.3, 2.5   # [assumed] typical input as a share of the largest; weights clipped at this many standard deviations (levels.py)
BARRIER_T, BARRIER_K = 0.6 * um, 0.2       # [assumed] thermal barrier under the heater: porous oxide with air gaps
BEOL_T, BEOL_K = 1.4 * um, 2.0             # [assumed] logic wiring under the barrier
SHIELD_T, HEATER_T, FLOOR_T = 0.06 * um, 0.05 * um, 0.03 * um   # [assumed] copper shield, tungsten heater, nitride floor
STACKS_X = STACKS_Y = 16
STRIP        = 40 * um     # [assumed] digital strip per block
BLOCKS_X, BLOCKS_Y = 22, 24
DIGITAL_BAND, EDGE = 2000 * um, 150 * um
PROGRAM_S    = 45.0 / 4    # [sim] chip.py: 45 s to write and verify 4 tiles, one row at a time
HEAT_BUDGET  = 200.0       # [assumed] W the package can remove during a reload
MODEL        = dict(layers=80, hidden=8192, heads=64, kv_heads=8, head_dim=128, mlp=28672, vocab=128256)   # [paper] published configuration of Llama 3 70B
MODEL_STAGES = MODEL["layers"] * 4         # [assumed] 4 matrix reads in sequence per layer

# ---------------------------------------------------------------- the revised chip (tested in llm_test.py)
# Trained language models did not survive the first design: its ranges assumed bell-curve values, and trained models
# carry a few values thousands of times larger (CORRECTIONS.md, 2026-12-19). These are the changes that test kept:
#   1. the model is stored in a rotated form, so no value is outsized. Most of the rotation folds into the stored weights.
#      The part inside each feed-forward block needs a digital transform on every token (sized below).
#   2. the first token of a conversation carries the largest values and is held digitally, not in the arrays.
#   3. one weight scale per output line, not per matrix. It folds into the gain already kept for each result.
#   4. each cell is written to its weight's own value, not to the nearest of LEVELS. The write already moves in small steps.
#   5. ranges come from sample text, not from a bell curve. A read four times longer is an option that halves thermal noise.
REV_X_RMS    = 0.25        # [sim] llm_test.py, tuned on held-out text: the input range is 4 x a typical input (first design: 3.3 x)
REV_W_CLIP   = 2.5         # [sim] same tuning: weights clipped at 2.5 standard deviations of their own output line
READ_LONG    = 400e-9      # [sim] the longer read llm_test.py tried
WRITE_STEP   = 0.01        # [paper] one write pulse moves a cell about 1% of its range (as in chip.py); the write stops within half a step
ERR_WIRES, ERR_CONVERTER = 1.5, 1.2        # [sim] modules.py and llm_test.py: percent of a typical result
ROT_STAGE_S  = 0.25e-9     # [assumed] one stage of add-and-subtract with its register
ROT_ADDER_UM2 = 4.0        # [assumed] a 16-bit add-and-subtract with register and steering: about 1,150 transistors at 300 per um2
FIRST_BITS   = 16          # [assumed] the first token's keys and values are kept as plain digital numbers

# ---------------------------------------------------------------- conversation memory: electron tiles (see context.py)
E_PX, E_PY   = 120 * nm, 60 * nm           # [assumed] cell: a read pillar and a write pillar side by side
E_ROW_H, E_READ_H, E_COL_H, E_WGATE_H, E_SEAL = 40 * nm, 55 * nm, 55 * nm, 35 * nm, 15 * nm
E_LAYER_H    = E_ROW_H + E_READ_H + E_COL_H + 15 * nm + E_WGATE_H + 15 * nm + E_COL_H + E_SEAL
E_LAYERS     = 8                           # [assumed] no heater or thermal barrier underneath, so 8 layers end level with the ion stacks
E_ROWS, E_COLS, E_KEYS = 256, 258, 128     # tokens per tile; 128 key columns + trim column, then 128 value columns + reference column
E_TRIM       = 1                           # key-side column whose cells even out the two scoring passes, row by row
E_PLATE_NM2  = (62 + 26) * 44              # [assumed] storage plate area facing ground: 62 x 44 nm below, 26 x 44 nm above (as drawn in the 3D model)
E_HIGHK_T, E_HIGHK_K = 4 * nm, 40.0        # [assumed] capacitor dielectric, zirconia class as used in memory chips
E_GATE_T, E_GATE_K, E_RING_H = 3 * nm, 20.0, 44 * nm     # [assumed] read transistor: storage ring around the pillar
E_I_KEY      = 100e-9                      # [assumed] full-scale cell current while keys are scored, the same as on the value side
E_CAP_UNITS  = 17.0                        # [sim] charge of the larger scoring pass, in units of one full cell held on for one full pulse (context.py)
E_GM_OVER_I  = 8.0                         # [assumed] per volt: how strongly a cell's current follows a sag on its supply line
E_STACKS_X = E_STACKS_Y = 16
E_SPARE      = 16                          # [assumed] stacks per block kept as spares
E_BLOCKS_X, E_BLOCKS_Y = 12, 10
E_Q_BITS     = 6                           # [assumed] query pulse resolution
E_RAMP       = dict(ramp_bits=6, passes=3, min_steps=2)   # [sim] context.py table C and G
E_T_FIND, E_T_GAP, E_T_WRITE = 4e-9, 0.5e-9, 10e-9        # [assumed] find the top score (8 search steps), switch-over; [paper] write < 10 ns
E_ROW_ENERGY = 0.1e-12                     # [assumed] J per token row per query: comparator, score capacitor (about 15 fC moved), cell current
E_CONVERTERS = 4                           # [assumed] per stack
E_REFRESH    = 0.25                        # [assumed] rewrite each cell after this fraction of its hold time
MEMORY_LINK  = 0.8e12                      # [assumed] bytes/s over one stacked-memory link, recalled
E_BUDGET = [  # circuits under one electron stack: name, count, um^2 each, note
    ("Score capacitor (48 fF per row)",      E_ROWS,              0.17,  "same high-k film as the cells, four plates deep"),
    ("Turn-round switches",                  E_ROWS * 4,          0.01,  "put the capacitor on the score line either way round"),
    ("Comparators with offset cancelling",   E_ROWS,              0.50,  "no measured comparator this small holds 1 mV"),
    ("Row drive and write-line drivers",     E_ROWS,              0.15,  ""),
    ("Row layer-select switches",            E_ROWS * 3 * E_LAYERS, 0.01, "score line, drive line, write line"),
    ("Key column pulse buffers",             E_KEYS + E_TRIM,     0.02,  "pulses come from the block strip"),
    ("Value column capacitors (3 ramps)",    E_COLS - E_KEYS - E_TRIM, 0.30, ""),
    ("Column layer-select switches",         E_COLS * 2 * E_LAYERS, 0.01, "read line and write line"),
    ("Converters (8-bit)",                   E_CONVERTERS,        1.5,   "same assumed size as under the ion stacks"),
    ("Tile control and timing",              1,                   10.0,  ""),
]

# circuit area under one stack, um^2 per unit [all assumed; 2 nm class logic packs ~300 transistors per um^2]
BUDGET = [  # name, count per stack, um^2 each, note
    ("Converters (8-bit), 16 per 32 stacks", CONVERTERS / BUS_TILES, CONV_UM2, "about today's size"),
    ("Column buffers",                     COLS,                0.03,  "hold each column line still and pass its current to the sum line"),
    ("Sum-line switches",                  COLS,                0.01,  "cut the sum lines so that a group is 32 or 112 stacks long"),
    ("Sum-line amplifiers, hold capacitors", (ROWS + 2) / BUS_TILES, 1.0, "one per sum line per group: collects the total and holds it until a converter is free"),
    ("Row buffers",                        ROWS,                0.02,  "input pulses come from the block strip, shared by all stacks in line"),
    ("Row layer-select switches",          ROWS * LAYERS,       0.01,  ""),
    ("Column layer-select switches",       COLS * LAYERS,       0.01,  ""),
    ("Gate write drivers (5 V)",           ROWS,                0.15,  "used only during a reload"),
    ("Gate layer-select switches (5 V)",   ROWS * LAYERS,       0.05,  "high-voltage devices are larger"),
    ("Heater switch",                      1,                   5.0,   ""),
    ("Tile control and timing",            1,                   10.0,  ""),
]


def geometry():
    ax, ay = COLS * PITCH, ROWS * PITCH
    stair = LAYERS * STAIR
    fx, fy = ax + 2 * stair, ay + stair                 # row stairs left, gate stairs right, column stairs at the back
    px, py = math.ceil((fx + TRENCH) / um * 10) / 10 * um, math.ceil((fy + TRENCH) / um * 10) / 10 * um
    bw, bd = STACKS_X * px + STRIP, STACKS_Y * py
    dw, dh = BLOCKS_X * bw + 2 * EDGE, BLOCKS_Y * bd + DIGITAL_BAND + 2 * EDGE
    w_stack = ROWS * 256 * LAYERS
    n_stacks = STACKS_X * STACKS_Y * BLOCKS_X * BLOCKS_Y
    return dict(active_um=[ax / um, ay / um], footprint_um=[fx / um, fy / um], footprint_um2=fx * fy / um**2,
                stack_pitch_um=[px / um, py / um], block_um=[bw / um, bd / um], die_mm=[dw / 1e-3, dh / 1e-3],
                die_mm2=dw * dh / 1e-6, layer_h_nm=LAYER_H / nm, stack_cells_h_um=LAYERS * LAYER_H / um,
                weights_stack=w_stack, weights_block=w_stack * STACKS_X * STACKS_Y, weights_die=w_stack * n_stacks,
                stacks=n_stacks, tile_layers=n_stacks * LAYERS)


def cell():
    vol = math.pi * (PILLAR_D / 2) ** 2 * PILLAR_H / nm**3
    ions = vol * MOBILE_PER_NM3
    r_res_in = PILLAR_D / 2 + ELECTROLYTE; r_res_out = r_res_in + RESERVOIR
    res_vol = math.pi * (r_res_out**2 - r_res_in**2) * 38 * nm / nm**3
    sigma_top = G_TOP * PILLAR_H / (math.pi * (PILLAR_D / 2) ** 2)             # S/m needed in the channel
    step = 1 / (LEVELS - 1)
    count_noise = math.sqrt(ions) / ions                                       # Poisson, as a fraction of full range
    outer_d = PILLAR_D + 2 * (ELECTROLYTE + RESERVOIR + BARRIER)
    return dict(pillar_nm3=vol, mobile_sites=ions, reservoir_nm3=res_vol, outer_diameter_nm=outer_d / nm,
                gate_gap_nm=(PITCH - GATE_W) / nm, channel_s_per_cm_at_top=sigma_top / 100,
                g_range_ns=[G_TOP / SPAN * 1e9, G_TOP * 1e9], levels=LEVELS, bits=math.log2(LEVELS),
                count_noise_pct=count_noise * 100, level_spacing_pct=step * 100,
                spacing_over_noise=step / count_noise)


def wires(g, solve=True):
    seg = RHO_LINE * PITCH / (LINE_W * LINE_H)
    g_lo, g_hi = G_TOP / SPAN, G_TOP
    g_avg = (g_lo + g_hi) / 2
    estimate = seg * g_avg * ROWS * COLS * 2 / 3            # matches stress.py: 11% simulated at 5 ohm, 0.1-1 uS
    out = dict(ohm_per_segment=seg, row_line_ohm=seg * COLS, estimate_loss_pct=estimate * 100)
    if solve:
        import stress
        rng = np.random.default_rng(11)
        G = g_lo + (g_hi - g_lo) * rng.integers(0, LEVELS, size=(ROWS, COLS)) / (LEVELS - 1)
        V = V_READ * rng.random((ROWS, 32))
        ideal = G.T @ V
        got = stress.crossbar_solver(G, seg)(V)
        out["solved_loss_pct"] = float(1 - (got * ideal).sum() / (ideal * ideal).sum()) * 100
        worst = 1 - got / ideal
        out["worst_column_loss_pct"] = float(worst.mean(1).max()) * 100
    # thermal noise on one column against its full scale, and against one converter step
    t_k = T_OP + 273.15
    noise = math.sqrt(4 * KB * t_k * ROWS * g_avg / (2 * T_READ))
    full = ROWS * V_READ * g_hi
    typical = math.sqrt(ROWS) * V_READ * X_RMS * (g_hi - g_lo) / (2 * W_CLIP)       # a typical result on one tile column
    out.update(column_full_scale_ua=full * 1e6, thermal_noise_pct_of_full=noise / full * 100, converter_step_pct=100 / 256,
               typical_column_signal_na=typical * 1e9, thermal_noise_na=noise * 1e9,
               thermal_noise_pct_of_typical=noise * math.sqrt(1 + 1 / REFS) / typical * 100,   # the column and the averaged reference
               thermal_noise_pct_of_typical_one_reference=noise * math.sqrt(2) / typical * 100)
    return out


def model_weights():
    M = MODEL; h = M["hidden"]; kv = M["kv_heads"] * M["head_dim"]
    return M["layers"] * (2 * h * h + 2 * kv * h + 3 * M["mlp"] * h) + 2 * M["vocab"] * h


def results_per_token():
    """Numbers the matrices hand back for one token: one per output of every matrix, once the adder bus has added the tiles."""
    M = MODEL; kv = M["kv_heads"] * M["head_dim"]
    return M["layers"] * (3 * M["hidden"] + 2 * kv + 2 * M["mlp"]) + M["vocab"] + M["hidden"]


def speed(g, t_read=None):
    t_read = T_READ if t_read is None else t_read                       # read at call time: power.py changes T_READ to try a longer read
    per_read = t_read + math.ceil((ROWS + 2) / CONVERTERS) * T_ADC      # one bank converts its group's 256 totals, the reference and the calibration line
    per_token = MODEL_STAGES * per_read
    conv_before = g["tile_layers"] * (ROWS + 2)                          # every column of every tile, as first designed (258 columns)
    conv = results_per_token()
    e_conv, e_amp = conv * E_ADC, conv * E_BUS_AMP
    e_buf = g["tile_layers"] * COLS * I_BUFFER * V_BUFFER * t_read
    g_avg = (G_TOP / SPAN + G_TOP) / 2
    e_cells = g["weights_die"] * V_READ**2 * g_avg * t_read / 3          # mean square input of 1/3
    analog = e_conv + e_amp + e_buf + e_cells
    streams = MODEL_STAGES // LAYERS                                     # tokens in flight before one stack is asked for two reads at once
    return dict(read_ns=per_read * 1e9, reads_in_sequence=MODEL_STAGES, token_us=per_token * 1e6, tokens_per_s_one_stream=1 / per_token,
                conversions_per_token=conv, conversions_per_token_before_bus=conv_before, times_fewer_conversions=conv_before / conv,
                converter_mj_per_token=e_conv * 1e3, converter_mj_per_token_before_bus=conv_before * E_ADC * 1e3,
                buffer_mj_per_token=e_buf * 1e3, bus_amplifier_mj_per_token=e_amp * 1e3, cell_mj_per_token=e_cells * 1e3,
                analog_mj_per_token=analog * 1e3, analog_w_one_stream=analog / per_token,
                converter_w_one_stream=e_conv / per_token, streams_interleaved=streams,
                tokens_per_s_all_streams=streams / per_token, converter_w_all_streams=streams * e_conv / per_token,
                mac_per_s_one_stream=g["weights_die"] / per_token)


def heat(g):
    ax, ay = [v * um for v in g["active_um"]]; area = ax * ay
    dT = T_WRITE - T_OP
    # down: barrier then logic wiring, in series
    r_down = BARRIER_T / BARRIER_K + BEOL_T / BEOL_K                      # m^2 K / W
    down = area * dT / r_down
    wiring_top_c = T_OP + (down / area) * (BEOL_T / BEOL_K)
    # out along every line and down its contact
    lines = (ROWS + ROWS + COLS) * LAYERS
    tot = 0.0
    for k in range(LAYERS):
        run = (k + 0.5) * STAIR
        drop = SHIELD_T + BARRIER_T + HEATER_T + FLOOR_T + k * LAYER_H     # contact length down to the logic wiring
        r = run / (K_LINE * LINE_W * LINE_H) + drop / (K_LINE * LINE_W * LINE_W)
        tot += (ROWS + ROWS + COLS) * dT / r
    # sideways across the trench, and up into the package (a small hot spot on a half space of k = 0.8)
    fx, fy = [v * um for v in g["footprint_um"]]
    side = BARRIER_K * 2 * (fx + fy) * LAYERS * LAYER_H / TRENCH * dT
    up = 4 * 0.8 * math.sqrt(area / math.pi) * dT
    total = down + tot + side + up
    hot_s = LAYERS * PROGRAM_S
    energy = g["stacks"] * hot_s * total
    cap = area * (LAYERS * LAYER_H) * 2.0e6                               # J/K, ~2 MJ/m^3/K
    return dict(lines=lines, down_w=down, lines_w=tot, side_w=side, up_w=up, per_hot_stack_w=total,
                logic_wiring_top_c=wiring_top_c, warmup_us=cap * dT / total * 1e6, warmup_uj=cap * dT * 1e6,
                program_s_per_layer=PROGRAM_S, hot_s_per_stack=hot_s, stacks_hot_at_once=HEAT_BUDGET / total,
                reload_mj=energy / 1e6, reload_hours_at_budget=energy / HEAT_BUDGET / 3600, heat_budget_w=HEAT_BUDGET)


def heat3d():
    """The three-dimensional conduction model (thermal3d.py), where it has been run. It replaces the figures of heat(),
    which took a hot stack to be evenly hot and its neighbours to stay cool."""
    if not os.path.exists("thermal3d_results.json"): return None
    t = json.load(open("thermal3d_results.json")); cases = t["cases"]; c0, die = cases[0], t["die"]; hc = c0["hot_cells_c"]
    top = [max(c["wiring_top_c"]["under_cells_max"], c["wiring_top_c"]["under_staircases_max"]) for c in cases]
    return dict(per_hot_stack_w=c0["heater_w"], stacks_hot_at_once=c0["stacks_hot_at_once_at_200w"], heat_budget_w=HEAT_BUDGET,
                reload_hours_at_budget=c0["reload_hours"], w_per_cm2_over_ion_area=die["w_per_cm2_over_ion_area"],
                reload_hours_if_air_cooled=die["reload_hours_if_held_to_100_w_per_cm2"],
                hot_cells_c=[hc["coolest"], hc["hottest"]], share_of_cells_within_25c_pct=hc["share_within_25c_of_400"] * 100,
                coolest_cell_writes_times_slower=hc["coolest_cell_writes_times_slower"],
                logic_wiring_top_c=[c0["wiring_top_c"]["under_cells_max"], max(top)],                 # as designed; the worst of the cases tried
                transistors_under_hot_stack_c=c0["silicon_top_c"]["under_hot_stack_max"],
                neighbour_cells_hottest_c=max(v["hottest"] for v in c0["neighbour_cells_c"].values()),
                copper_under_staircase_mpa=c0["stress"]["copper_stress_if_held_mpa"],
                cases_tried=len(cases), one_flat_heater_writes_evenly=False)


def revised(g, c):
    """The chip after the trained-model test: what each kept change costs in error, speed, area and writing.
    The error figures are the same formulas as wires() and modules.py, so the two designs can be set side by side;
    what a trained model makes of them is measured in llm_test.py and copied in below when its results are present."""
    M = MODEL; g_lo, g_hi = G_TOP / SPAN, G_TOP; g_avg = (g_lo + g_hi) / 2
    refs = math.sqrt(1 + 1 / REFS)                                        # a column is read against the average of the reference columns

    def error(x_rms, w_clip, t_read, levels, placing=True):
        noise = math.sqrt(4 * KB * (T_OP + 273.15) * ROWS * g_avg / (2 * t_read))
        typical = math.sqrt(ROWS) * V_READ * x_rms * (g_hi - g_lo) / (2 * w_clip)
        parts = dict(thermal_pct=noise * refs / typical * 100, stored_pct=c["count_noise_pct"] * 2 * w_clip * refs,
                     rounding_pct=100 / (levels - 1) / math.sqrt(12) * 2 * w_clip if levels else 0.0,
                     write_placing_pct=WRITE_STEP / math.sqrt(12) * 2 * w_clip * 100 if placing else 0.0,   # the write stops within half a step of its target
                     wires_pct=ERR_WIRES, converter_pct=ERR_CONVERTER)
        return dict(parts, total_pct=math.sqrt(sum(v * v for v in parts.values())))

    # --- the rotation inside each feed-forward block: a fast transform made of additions, done digitally for every token
    stages = math.ceil(math.log2(M["mlp"])); t_rot = stages * ROT_STAGE_S
    units = M["layers"] // LAYERS                                         # the layers that share a stack never need the transform at the same moment
    band_mm2 = (BLOCKS_X * g["block_um"][0] * um) * DIGITAL_BAND / 1e-6
    rot = dict(values_per_layer=M["mlp"], stages=stages, additions_per_token=M["layers"] * M["mlp"] * stages,
               delay_ns_per_layer=t_rot * 1e9, units=units, adders_per_unit=M["mlp"],
               mm2=units * M["mlp"] * ROT_ADDER_UM2 / 1e6, share_of_digital_band_pct=units * M["mlp"] * ROT_ADDER_UM2 / 1e6 / band_mm2 * 100,
               note="a sizing, not a design: one stage of adders used once per stage of the transform")
    # --- the first token: held as digital numbers, scored and mixed in digitally on every query
    kv = M["layers"] * 2 * M["kv_heads"] * M["head_dim"]
    first = dict(numbers_held=kv, megabytes=kv * FIRST_BITS / 8e6, multiply_adds_per_token=M["layers"] * M["heads"] * 2 * M["head_dim"],
                 note="a constant table if every conversation opens with the same start token; otherwise the host must compute it once per conversation")
    # --- writing a cell to its own value
    write = dict(step_pct_of_range=WRITE_STEP * 100, placing_error_pct_of_range=WRITE_STEP / math.sqrt(12) * 100,
                 counting_scatter_pct_of_range=c["count_noise_pct"], program_s_per_layer=PROGRAM_S,
                 note="the write-and-check loop and its time are those of the first design; only the targets change")
    # --- error, speed and energy for each read time
    reads = {}
    for t in (T_READ, READ_LONG):
        sp = speed(g, t); el = electron(g, sp)
        tok = el["speed"]["token_us"] * 1e-6 + M["layers"] * t_rot
        n = el["speed"]["streams_by_memory"]
        reads[f"{t * 1e9:.0f} ns"] = dict(
            read_ns=sp["read_ns"], layer_ns=tok / M["layers"] * 1e9, token_us=tok * 1e6,
            tokens_per_s_one_stream=1 / tok, conversations=n, tokens_per_s_all_streams=n / tok,
            tokens_per_s_first_design=el["speed"]["tokens_per_s_one_stream"],
            analog_mj_per_token=sp["analog_mj_per_token"] + el["energy"]["total_uj"] / 1e3,
            error_16_levels=error(REV_X_RMS, REV_W_CLIP, t, LEVELS), error_own_value=error(REV_X_RMS, REV_W_CLIP, t, None))
    base = reads[f"{T_READ * 1e9:.0f} ns"]; longer = reads[f"{READ_LONG * 1e9:.0f} ns"]
    out = dict(changes=["model stored in a rotated form", "first token held digitally", "one weight scale per output line",
                        "cells written to the weight's own value", "ranges set from sample text"],
               input_range_times_typical=1 / REV_X_RMS, input_range_times_typical_first_design=1 / X_RMS,
               error_first_design_as_published=error(X_RMS, W_CLIP, T_READ, None, placing=False),
               error_first_design_with_rounding=error(X_RMS, W_CLIP, T_READ, LEVELS),
               reads=reads, speed_lost_to_rotation_pct=(1 - base["tokens_per_s_one_stream"] / base["tokens_per_s_first_design"]) * 100,
               speed_lost_to_longer_read_pct=(1 - longer["tokens_per_s_one_stream"] / base["tokens_per_s_one_stream"]) * 100,
               rotation=rot, first_token=first, write=write)
    # --- what three small trained models made of it (perplexity as a multiple of the exact model)
    if os.path.exists("llm_results.json"):
        L = json.load(open("llm_results.json"))
        rows = [("first design, with its noise", "chip as designed"),
                ("revised, 16 levels, 100 ns read", "revised chip: rotated layout, first token exact, ranges tuned, 16 levels"),
                ("revised, 16 levels, 400 ns read", "revised chip, 400 ns read"),
                ("revised, own value, 100 ns read", "revised chip, cells written to analog targets"),
                ("revised, own value, 400 ns read", "revised chip, analog targets, 400 ns read"),
                ("whole chip with the conversation band, 16 levels, 100 ns", "everything: revised chip, attention as the chip reads it, 8-bit list"),
                ("whole chip with the conversation band, own value, 400 ns", "everything, analog targets and a 400 ns read")]
        out["measured_perplexity_times_exact"] = {name: {m: L[m]["results"][key]["times_exact"] for m in L if key in L[m]["results"]} for name, key in rows}
    return out


def tunnel_current(thick, barrier_ev, m_rel, volts, area):
    """Low-voltage direct tunnelling through a thin insulator (Simmons). An order-of-magnitude estimate."""
    phi = barrier_ev * Q; m = m_rel * ME
    kappa = math.sqrt(2 * m * phi) / (H / (2 * math.pi))
    j = 3 * math.sqrt(2 * m * phi) / (2 * thick) * (Q / H) ** 2 * volts * math.exp(-2 * kappa * thick)
    return j * area


def fn_field(j_target):
    """Field (V/cm) at which Fowler-Nordheim tunnelling through silicon oxide carries j_target (A/cm^2)."""
    A, B = 1.18e-6, 2.42e8                      # 3.1 eV barrier, 0.42 electron masses
    lo, hi = 1e6, 2e7
    for _ in range(60):
        mid = (lo + hi) / 2
        if A * mid * mid * math.exp(-B / mid) < j_target: lo = mid
        else: hi = mid
    return hi


def isolation(c):
    """Two things the cell needs that my first sketch lacked. Both only matter while a stack is hot:
    when it is cool the oxygen ions are frozen, so nothing can run down whatever the electrons do."""
    charge = c["mobile_sites"] * 2 * Q                                    # oxygen ions carry two charges
    half_level = charge / (LEVELS - 1) / 2
    ocv = 0.05                                                            # [assumed] volts between cells in different states
    hot_s = LAYERS * PROGRAM_S
    i_write = charge / 100 / WRITE_PULSE                                  # A: one measured write step moves 1% of the range
    # (1) One gate line and one row line shared along a row wire those cells in parallel, like batteries.
    v_write = 1.0                                                         # [assumed] volts across the electrolyte during a write step
    r_ion = v_write / i_write
    t_level = half_level / ((ocv / 2) / r_ion)
    # ...so each cell gets its own floating reservoir behind a tunnel barrier: shut at low voltage, open at high field.
    a_b = math.pi * (PILLAR_D + 2 * ELECTROLYTE + 2 * RESERVOIR + BARRIER) * 34 * nm
    i_leak = tunnel_current(BARRIER, 3.1, 0.4, ocv, a_b)
    j_write = i_write / a_b / 1e4                                         # A/cm^2 the barrier must pass during a write
    e_write = fn_field(j_write)
    share = (25 / (ELECTROLYTE / nm)) / (25 / (ELECTROLYTE / nm) + 3.9 / (BARRIER / nm))   # voltage share on the barrier (capacitive divider)
    v_gate = e_write * 100 * BARRIER / share
    j_half = 1.18e-6 * (e_write / 2) ** 2 * math.exp(-2.42e8 / (e_write / 2))
    # (2) Electrons tunnelling straight through the electrolyte short the cell from inside.
    a_el = math.pi * (PILLAR_D + ELECTROLYTE) * 46 * nm
    hot_hold = {f"{t} nm": half_level / tunnel_current(t * nm, 2.0, 0.3, ocv, a_el) for t in (3, 4, 5, 6)}   # [assumed] 2.0 eV, 0.3 masses
    return dict(cell_charge_fc=charge * 1e15, hot_seconds_per_stack=hot_s,
                no_barrier_seconds_to_half_level=t_level, ionic_resistance_hot_ohm=r_ion,
                barrier_seconds_to_half_level=half_level / i_leak,
                barrier_write_a_per_cm2=j_write, barrier_write_field_mv_per_cm=e_write / 1e6,
                gate_write_volts=v_gate, half_select_current_ratio=j_half / j_write,
                electrolyte_seconds_to_half_level=hot_hold)


def context(g, sp):
    """What the ion arrays do not hold: the conversation so far, and what it costs to keep it off the die."""
    per_token = MODEL["layers"] * 2 * MODEL["kv_heads"] * MODEL["head_dim"]   # numbers kept per token of conversation
    ctx = 8192
    gbytes = per_token * ctx / 1e9                                        # at 8 bits each
    band_mm2 = (BLOCKS_X * g["block_um"][0] * um) * DIGITAL_BAND / 1e-6
    sram_mb = band_mm2 * 0.30 / 0.0175e-6 / 2 / 8e6                       # 30% of the band as memory, cells at half array efficiency
    hbm = MEMORY_LINK
    return dict(numbers_per_token=per_token, context_tokens=ctx, context_gb=gbytes,
                read_tb_per_s_at_ion_speed=gbytes * 1e9 * sp["tokens_per_s_one_stream"] / 1e12,
                digital_band_mm2=band_mm2, on_die_memory_mb=sram_mb, on_die_context_tokens=sram_mb * 1e6 / per_token,
                tokens_per_s_one_memory_link=hbm / (gbytes * 1e9))


def electron(g, sp):
    """Conversation memory. Keys and values are electrons on small capacitors; attention is computed in the arrays."""
    import context as cx
    M, EPS0 = MODEL, 8.854e-12
    # --- cell
    c_plate = EPS0 * E_HIGHK_K * E_PLATE_NM2 * nm**2 / E_HIGHK_T
    c_ring = 2 * math.pi * EPS0 * E_GATE_K * E_RING_H / math.log((PILLAR_D / 2 + E_GATE_T) / (PILLAR_D / 2))
    levels = cx.HW["levels"]; hold = cx.hold_seconds(levels)
    cellp = dict(cell_nm=[E_PX / nm, E_PY / nm], layer_h_nm=E_LAYER_H / nm, c_from_geometry_ff=(c_plate + c_ring) * 1e15,
                 c_used_in_sim_ff=cx.C_STORE * 1e15, electrons_full_swing=cx.C_STORE * cx.V_SWING / Q,
                 write_noise_pct=cx.STORE_SIGMA * 100, levels_at_4_sigma=cx.LEVELS_MAX, levels=levels,
                 leak_a_at_85c=cx.I_LEAK, hold_s_half_level=hold, hold_s_room_temperature=hold * cx.LEAK_HOT,
                 score_line_noise_mv=cx.SCORE_NOISE * 1e3)
    # --- geometry
    ax, ay = E_COLS * E_PX, E_ROWS * E_PY
    stair = E_LAYERS * STAIR
    fx, fy = ax + 2 * stair, ay + stair
    px, py = math.ceil((fx + TRENCH) / um * 10) / 10 * um, math.ceil((fy + TRENCH) / um * 10) / 10 * um
    bw, bd = E_STACKS_X * px + STRIP, E_STACKS_Y * py
    band_w, band_h = E_BLOCKS_X * bw, E_BLOCKS_Y * bd
    die_w, die_h = g["die_mm"][0], g["die_mm"][1] + band_h / 1e-3
    geo = dict(active_um=[ax / um, ay / um], footprint_um=[fx / um, fy / um], footprint_um2=fx * fy / um**2,
               stack_pitch_um=[px / um, py / um], stack_cells_h_um=E_LAYERS * E_LAYER_H / um, block_um=[bw / um, bd / um],
               band_mm=[band_w / 1e-3, band_h / 1e-3], band_mm2=band_w * band_h / 1e-6,
               die_with_memory_mm=[die_w, die_h], die_with_memory_mm2=die_w * die_h, die_growth_pct=(die_h / g["die_mm"][1] - 1) * 100)
    # --- capacity: one stack serves 8 transformer layers of one head for 256 tokens
    rows_per_token = M["layers"] * M["kv_heads"]
    working = E_STACKS_X * E_STACKS_Y - E_SPARE
    tiles_per_block = working // (M["layers"] // E_LAYERS * M["kv_heads"])
    tok_block = tiles_per_block * E_ROWS
    blocks = E_BLOCKS_X * E_BLOCKS_Y
    ctx = 8192
    blocks_per_ctx = math.ceil(ctx / tok_block)
    numbers = rows_per_token * 2 * M["head_dim"]
    cap = dict(numbers_per_token=numbers, rows_per_token=rows_per_token, tokens_per_block=tok_block, blocks=blocks,
               stacks=blocks * E_STACKS_X * E_STACKS_Y, tokens_on_die=blocks * tok_block,
               conversations_of_8192=blocks * tok_block / ctx, blocks_per_8192=blocks_per_ctx,
               cells=blocks * E_STACKS_X * E_STACKS_Y * E_LAYERS * E_ROWS * E_COLS,
               mm2_per_8192_tokens=ctx / tok_block * bw * bd / 1e-6,
               sram_mm2_per_8192_tokens_8bit=numbers * ctx * 8 * 0.0175 / 1e6,
               cells_per_um2_active=E_LAYERS / (E_PX * E_PY / um**2))
    cap["times_denser_than_sram"] = cap["sram_mm2_per_8192_tokens_8bit"] / cap["mm2_per_8192_tokens"]
    # --- speed: per layer, write the new token's row, then 8 queries one after another on each of the 8 key/value heads
    reach, ramp_ns = cx.ramp_reach(dict(cx.HW, **E_RAMP))
    sim = json.load(open("context_results.json")) if os.path.exists("context_results.json") else {}
    bounded = next((v for k, v in sim.get("headline", {}).items() if "bounded" in k), {})
    cap_units = max([v["cap_max"] for v in bounded.values()] + [E_CAP_UNITS])   # what the larger pass must be able to put on the capacitor
    q_range = cx.C_SCORE * cx.HEAD * cx.V_FS                                    # charge the score capacitor takes from one pass
    t_pulse = q_range / (cap_units * E_I_KEY)                                   # longest query pulse that still fits
    t_score = 2 * t_pulse + 2 * E_T_GAP                                         # pass +, turn the capacitor round, pass -
    t_ramp = ramp_ns * 1e-9 + (E_RAMP["passes"] - 1) * E_T_GAP
    t_query = t_score + E_T_FIND + t_ramp + E_T_GAP
    q_seq = M["heads"] // M["kv_heads"]
    t_attn = E_T_WRITE + q_seq * t_query + T_ADC
    t_layer = 4 * sp["read_ns"] * 1e-9 + t_attn
    t_token = M["layers"] * t_layer
    link = MEMORY_LINK / (numbers * ctx)
    spd = dict(score_capacitor_ff=cx.C_SCORE * 1e15, score_charge_fc=q_range * 1e15, score_electrons=q_range / Q, charge_units_per_pass=cap_units,
               key_pulse_longest_ns=t_pulse * 1e9, key_pulse_step_ps=t_pulse / (2 ** E_Q_BITS - 1) * 1e12,
               score_ns=t_score * 1e9, find_top_ns=E_T_FIND * 1e9, ramps_ns=t_ramp * 1e9, ramp_reach_nats=reach, query_ns=t_query * 1e9,
               queries_in_sequence=q_seq, attention_ns_per_layer=t_attn * 1e9, layer_ns=t_layer * 1e9, token_us=t_token * 1e6,
               tokens_per_s_one_stream=1 / t_token, tokens_per_s_without_attention=sp["tokens_per_s_one_stream"],
               tokens_per_s_through_memory_link=link, times_faster_than_memory_link=1 / t_token / link,
               streams_by_memory=int(blocks * tok_block // ctx), tokens_per_s_all_streams=int(blocks * tok_block // ctx) / t_token,
               prompt_tokens_per_s=sp["streams_interleaved"] / t_token)
    # --- energy per generated token with 8,192 tokens of conversation
    queries = M["layers"] * M["heads"]
    e_rows = queries * ctx * E_ROW_ENERGY
    conv = queries * (M["head_dim"] + 1) * E_RAMP["passes"] * blocks_per_ctx
    e_conv = conv * E_ADC
    en = dict(row_reads_per_token=queries * ctx, rows_uj=e_rows * 1e6, conversions_per_token=conv, converters_uj=e_conv * 1e6,
              total_uj=(e_rows + e_conv) * 1e6, watts_one_stream=(e_rows + e_conv) / t_token,
              ion_converters_uj=sp["converter_mj_per_token"] * 1e3, ion_analog_uj=sp["analog_mj_per_token"] * 1e3)
    # --- keeping the charge: rewrite from a plain digital copy
    interval = hold * E_REFRESH
    bytes_ctx = numbers * ctx * math.log2(levels) / 8
    ref = dict(refresh_every_s=interval, droop_at_refresh_pct_of_range=E_REFRESH / (levels - 1) / 2 * 100,
               copy_gb_per_8192_tokens=bytes_ctx / 1e9, refresh_gb_per_s=bytes_ctx / interval / 1e9,
               share_of_one_memory_link_pct=bytes_ctx / interval / MEMORY_LINK * 100,
               new_token_bytes=numbers * math.log2(levels) / 8, park_or_restore_ms=bytes_ctx / MEMORY_LINK * 1e3,
               row_writes_per_stack_per_s=E_LAYERS * E_ROWS / interval, stack_busy_refreshing_pct=E_LAYERS * E_ROWS / interval * E_T_WRITE * 100)
    # --- supply-line sag: each cell is a current source, so only the sag on its source line matters
    r_row = RHO_LINE * E_PX / (LINE_W * E_ROW_H); r_col = RHO_LINE * E_PY / (LINE_W * E_COL_H)
    n_v, n_k = E_COLS - E_KEYS - E_TRIM, E_ROWS
    sag_v = cx.I_CELL / 2 * n_v**2 / 2 * r_row            # value half: the row line feeds 129 cells
    sag_k = E_I_KEY / 2 * n_k**2 / 2 * r_col              # key half: the column line feeds 256 cells
    spread = lambda n: 0.578 / math.sqrt(n)               # how much a line's total current varies with the data
    sag = dict(value_row_far_end_mv=sag_v * 1e3, key_column_far_end_mv=sag_k * 1e3,
               value_gain_error_far_end_pct=sag_v * E_GM_OVER_I * 100, key_gain_error_far_end_pct=sag_k * E_GM_OVER_I * 100,
               left_after_fixed_trim_pct=max(sag_v * spread(n_v), sag_k * spread(n_k)) * E_GM_OVER_I * 100,
               key_side_after_trim_and_averaging_pct=sag_k * spread(n_k) * E_GM_OVER_I * 100 / math.sqrt(E_KEYS / 2),
               capacitor_mismatch_used_in_sim_pct=cx.HW["gain_sigma"] * 100, pass_mismatch_used_in_sim_pct=cx.HW["flip_sigma"] * 100)
    # --- what the model and the set-up must provide
    rows_die = blocks * E_STACKS_X * E_STACKS_Y * E_LAYERS * E_ROWS
    need = dict(score_bound_nats=cx.TAU, sharpest_one_in_8192=math.exp(cx.TAU) / 8192, sharpest_one_in_all_tokens=math.exp(cx.TAU) / (blocks * tok_block),
                bound_for_1000_to_1_over_all_tokens=math.log(1000 * blocks * tok_block),
                token_rows_on_die=rows_die, trim_table_mb=rows_die / 1e6)
    # --- circuit area under one stack
    rows = [dict(name=n, count=c, each_um2=a, um2=c * a, note=note) for n, c, a, note in E_BUDGET]
    used = sum(r["um2"] for r in rows)
    bud = dict(items=rows, used_um2=used, footprint_um2=geo["footprint_um2"], fill_pct=used / geo["footprint_um2"] * 100)
    out = dict(cell=cellp, geometry=geo, capacity=cap, speed=spd, energy=en, refresh=ref, sag=sag, needs=need, budget=bud)
    if sim: out["sim"] = dict(headline=sim.get("headline"), tolerance=sim.get("tolerance"), loud=sim.get("loud"))
    return out


def budget(g):
    rows = [dict(name=n, count=c, each_um2=a, um2=c * a, note=note) for n, c, a, note in BUDGET]
    used = sum(r["um2"] for r in rows); per_stack = CONVERTERS / BUS_TILES
    rest = used - per_stack * CONV_UM2
    # the first design: 16 converters and 258 hold capacitors under every stack, no buffers and no sum lines
    old_rest = rest - sum(r["um2"] for r in rows[1:4]) + COLS * 0.12       # (on today's 265-column footprint; it was 81% on the 258-column one)
    return dict(items=rows, used_um2=used, footprint_um2=g["footprint_um2"], fill_pct=used / g["footprint_um2"] * 100,
                converters_per_stack=per_stack, converter_um2=CONV_UM2,
                converter_um2_that_fills_the_footprint=(g["footprint_um2"] - rest) / per_stack,
                before_bus=dict(converters_per_stack=CONVERTERS, converter_um2=1.5,
                                fill_pct=(old_rest + CONVERTERS * 1.5) / g["footprint_um2"] * 100,
                                fill_pct_with_todays_converters=(old_rest + CONVERTERS * CONV_UM2) / g["footprint_um2"] * 100))


def modules(g, sp):
    """Cells arranged for one precise job each. Tested in modules.py; this sizes the ones that were kept."""
    M = MODEL; py = g["stack_pitch_um"][1]
    sim = json.load(open("modules_results.json")) if os.path.exists("modules_results.json") else {}
    bus = dict(sum_lines_per_group=ROWS + 2, converters_per_group=CONVERTERS, reference_columns=REFS)
    for name, width in (("8192_inputs", M["hidden"]), ("28672_inputs", M["mlp"])):
        n = math.ceil(width / ROWS); length = n * py
        r, c = length * SUM_LINE["ohm_per_um"], length * SUM_LINE["ff_per_um"] * 1e-15
        bus[name] = dict(stacks=n, line_mm=length / 1e3, line_ohm=r, line_ff=c * 1e15, settle_ns=r * c * 1e9)
    bus.update(conversions_per_token=sp["conversions_per_token"], conversions_per_token_before=sp["conversions_per_token_before_bus"],
               times_fewer=sp["times_fewer_conversions"])
    lv = TABLE["levels"]; bits = math.log2(lv)
    cal_mb = (results_per_token() - M["hidden"]) * 2 * 2 / 1e6                 # a gain and an offset per result, 16 bits each
    trim_mb = E_BLOCKS_X * E_BLOCKS_Y * E_STACKS_X * E_STACKS_Y * E_LAYERS * E_ROWS / 1e6
    need_bits = (cal_mb + trim_mb) * 8e6 * 72 / 64                             # with a single-error-correcting code
    stacks = math.ceil(need_bits / (ROWS * 256 * bits * LAYERS))
    spare = g["stacks"] - math.ceil(model_weights() / g["weights_stack"])
    table = dict(levels=lv, bits_per_cell=bits, row_read_us=TABLE["read_s"] * 1e6, correction_numbers_mb=cal_mb, trim_numbers_mb=trim_mb,
                 stacks=stacks, spare_stacks_on_die=spare, mm2=stacks * g["stack_pitch_um"][0] * py / 1e6,
                 as_2nm_memory_mm2=(cal_mb + trim_mb) * 8 / 38.1, mb_per_s_per_stack=256 * bits / 8 / TABLE["read_s"] / 1e6,
                 model_weights_billion=model_weights() / 1e9)
    out = dict(bus=bus, table=table)
    if sim:
        out["sim"] = sim
    return out


def compare(g):
    bits = g["weights_die"] * math.log2(LEVELS)
    return dict(gbit=bits / 1e9, gbyte=bits / 8e9, gbit_per_mm2_die=bits / 1e9 / g["die_mm2"],
                weights_per_um2_active=256 * LAYERS / (COLS * (PITCH / um) ** 2),
                sram_n2_mm2_cells_only=bits * 0.0175 / 1e6,                # [paper] 0.0175 um^2 per bit, as in sim.py
                nand_gbit_per_mm2_from_memory=25.0)                         # [assumed] recalled, not checked this session


def main():
    solve = "--no-wires" not in sys.argv
    g = geometry(); c = cell()
    sp = speed(g)
    w = wires(g, solve)
    if not solve and os.path.exists("architecture.json"):          # keep the last solved wire figures when the solve is skipped
        old = json.load(open("architecture.json")).get("wires", {})
        w.update({k: old[k] for k in ("solved_loss_pct", "worst_column_loss_pct") if k in old})
    out = dict(geometry=g, cell=c, wires=w, speed=sp, heat=heat(g), isolation=isolation(c),
               budget=budget(g), modules=modules(g, sp), compare=compare(g), context=context(g, sp), electron=electron(g, sp),
               revised=revised(g, c))
    h3 = heat3d()
    if h3: out["heat3d"] = h3
    json.dump(out, open("architecture.json", "w"), indent=1)

    def p(title, d, keys=None):
        print(f"\n{title}")
        for k, v in d.items():
            if keys and k not in keys: continue
            if isinstance(v, bool): v = "yes" if v else "no"
            elif isinstance(v, float): v = f"{v:,.4g}"
            elif isinstance(v, int): v = f"{v:,}"
            elif isinstance(v, list) and v and isinstance(v[0], float): v = " x ".join(f"{x:.4g}" for x in v)
            if not isinstance(v, (dict, list)): print(f"  {k:38s} {v}")
    p("Geometry", g); p("Cell", c); p("Wires", out["wires"]); p("Speed and energy", out["speed"])
    p("Heat and reload, one-dimensional estimate (superseded by the three-dimensional model below)", out["heat"])
    if h3:
        p("Heat and reload, three-dimensional model (thermal3d.py)", h3)
        print(f"  cells of one hot stack: {h3['hot_cells_c'][0]:.0f} to {h3['hot_cells_c'][1]:.0f} C;  logic wiring top: {h3['logic_wiring_top_c'][0]:.0f} C as designed, "
              f"{h3['logic_wiring_top_c'][1]:.0f} C in the worst case tried")
    else: print("\nHeat, three-dimensional model: run thermal3d.py, then this script again")
    iso = out["isolation"]; p("Isolation", iso)
    print("  electrolyte thickness -> seconds for a hot cell to drift half a level:", {k: f"{v:.3g}" for k, v in iso["electrolyte_seconds_to_half_level"].items()})
    b = out["budget"]; print("\nCircuits under one stack")
    for r in b["items"]: print(f"  {r['name']:38s} {r['count']:8.2f} x {r['each_um2']:6.2f} = {r['um2']:6.1f} um2")
    print(f"  {'total':38s} {b['used_um2']:.0f} of {b['footprint_um2']:.0f} um2 = {b['fill_pct']:.0f}%   "
          f"(a converter could be {b['converter_um2_that_fills_the_footprint']:.0f} um2 before the footprint is full)")
    bb = b["before_bus"]
    print(f"  before the adder bus: {bb['converters_per_stack']} converters per stack; {bb['fill_pct']:.0f}% full at {bb['converter_um2']} um2 each, "
          f"{bb['fill_pct_with_todays_converters']:.0f}% at today's size")
    mo = out["modules"]; print("\nAdder bus")
    for k in ("8192_inputs", "28672_inputs"):
        v = mo["bus"][k]; print(f"  {k:38s} {v['stacks']} stacks in a line, sum line {v['line_mm']:.2f} mm, {v['line_ohm']:,.0f} ohm, settles in {v['settle_ns']:.2f} ns")
    p("", mo["bus"]); p("Table stacks", mo["table"])
    p("Compared", out["compare"]); p("Conversation memory if it is kept off the die", out["context"])
    e = out["electron"]
    for k, title in (("cell", "Electron cell"), ("geometry", "Electron tiles: geometry"), ("capacity", "Electron tiles: capacity"),
                     ("speed", "Speed with attention done in the electron tiles"), ("energy", "Attention energy per token, 8,192 tokens of conversation"),
                     ("refresh", "Keeping the charge"), ("sag", "Supply-line sag"), ("needs", "What the model and the set-up must provide")):
        p(title, e[k])
    b = e["budget"]; print("\nCircuits under one electron stack")
    for r in b["items"]: print(f"  {r['name']:38s} {r['count']:5d} x {r['each_um2']:5.2f} = {r['um2']:6.1f} um2")
    print(f"  {'total':38s} {b['used_um2']:.0f} of {b['footprint_um2']:.0f} um2 = {b['fill_pct']:.0f}%")

    r = out["revised"]; print("\nThe revised chip (after the trained-model test): " + "; ".join(r["changes"]))
    fmt = lambda e: (f"{e['total_pct']:5.1f}%  (thermal {e['thermal_pct']:.1f}, stored {e['stored_pct']:.1f}, rounding {e['rounding_pct']:.1f}, "
                     f"placing {e['write_placing_pct']:.1f}, wires {e['wires_pct']:.1f}, converter {e['converter_pct']:.1f})")
    print("  error of one result, as a share of a typical result:")
    print(f"    {'first design, as published (no rounding)':44s} {fmt(r['error_first_design_as_published'])}")
    print(f"    {'first design, rounding to 16 levels counted':44s} {fmt(r['error_first_design_with_rounding'])}")
    for name, d in r["reads"].items():
        print(f"    {'revised, 16 levels, ' + name + ' read':44s} {fmt(d['error_16_levels'])}")
        print(f"    {'revised, own value, ' + name + ' read':44s} {fmt(d['error_own_value'])}")
    print("  speed and analog energy:")
    for name, d in r["reads"].items():
        print(f"    {name + ' read':12s} {d['tokens_per_s_one_stream']:7,.0f} tokens/s for one conversation (first design {d['tokens_per_s_first_design']:,.0f}), "
              f"{d['tokens_per_s_all_streams']:,.0f} for all {d['conversations']}; arrays {d['analog_mj_per_token']:.3f} mJ per token")
    print(f"    the rotation costs {r['speed_lost_to_rotation_pct']:.2f}% of the speed; the longer read costs {r['speed_lost_to_longer_read_pct']:.0f}%")
    ro, ft, wr = r["rotation"], r["first_token"], r["write"]
    print(f"  rotation in the feed-forward blocks: {ro['additions_per_token'] / 1e6:.1f} million additions per token, {ro['stages']} stages, {ro['delay_ns_per_layer']:.2f} ns per layer; "
          f"{ro['units']} units of {ro['adders_per_unit']:,} adders, {ro['mm2']:.2f} mm2 ({ro['share_of_digital_band_pct']:.0f}% of the digital band). {ro['note']}")
    print(f"  first token: {ft['numbers_held']:,} keys and values held digitally ({ft['megabytes']:.2f} MB), {ft['multiply_adds_per_token'] / 1e6:.2f} million multiply-adds per token to score and mix it in. {ft['note']}")
    print(f"  writing: steps of {wr['step_pct_of_range']:.0f}% of range, so a cell lands within {wr['placing_error_pct_of_range']:.2f}% of its target; ion counting adds {wr['counting_scatter_pct_of_range']:.2f}%. {wr['note']}")
    if "measured_perplexity_times_exact" in r:
        print("  what trained models made of it (llm_test.py; perplexity as a multiple of the exact model):")
        for name, d in r["measured_perplexity_times_exact"].items():
            print(f"    {name:58s} " + "   ".join(f"{m} {'over 100,000' if v > 1e5 else format(v, ',.0f') if v >= 100 else format(v, '.2f')}" for m, v in d.items()))


if __name__ == "__main__":
    main()
