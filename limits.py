"""limits.py: what physics allows this chip, worked out from the same numbers the design uses.

Each limit is a formula first, then its value for the design in architecture.json.
Run after architecture.py:   .venv/bin/python limits.py        (writes limits_results.json)

  1. Thermal noise      a resistor of conductance G has current noise 4kTG per hertz (Johnson, Nyquist 1928)
  2. Ion counting       N mobile ions scatter by sqrt(N); levels a cell can hold follow from that
  3. Error budget       how the four error sources add up in one matrix result
  4. Wires              signal lost along resistive row and column lines grows with the square of the tile size
  5. Converters         assumed energy against the thermal floor and the usual figure of merit
  6. Holding and writing  one activation energy sets both how fast a hot cell writes and how long a cool one holds
  7. Charge storage     kT/C noise of the conversation memory's capacitors
  8. Speed              what sets the time per layer
  9. Arithmetic by other means  the same multiply-adds done digitally, from published energies
"""
import architecture as A          # first: it caps the maths threads at 2
import json, math

ARCH = json.load(open("architecture.json"))
G, SP, EL, W = ARCH["geometry"], ARCH["speed"], ARCH["electron"], ARCH["wires"]
K, Q = 1.380649e-23, 1.602177e-19
T_OP = 273.15 + A.T_OP
KT = K * T_OP


def thermal():
    """One column: 256 cells in parallel are one resistor of conductance sum(G). Read for a time t, the noise bandwidth is 1/(2t)."""
    g_lo, g_hi = A.G_TOP / A.SPAN, A.G_TOP
    g_avg = (g_lo + g_hi) / 2
    sigma_g = (g_hi - g_lo) / (2 * A.W_CLIP)                     # spread of the stored conductances: weights clipped at 2.5 sigma fill the window
    n = A.ROWS
    noise = math.sqrt(4 * KT * g_avg * n / (2 * A.T_READ))       # amperes, one column
    typical = A.V_READ * A.X_RMS * sigma_g * math.sqrt(n)        # amperes, a typical result
    refs = math.sqrt(1 + 1 / A.REFS)
    eps = noise * refs / typical
    e_weight = g_avg * (A.V_READ * A.X_RMS) ** 2 * A.T_READ      # joules dissipated in one cell by one read, typical input
    bound = lambda e: 2 * KT * (1 + 1 / A.REFS) * (g_avg / sigma_g) ** 2 / e ** 2      # joules per weight for a thermal error e
    one_cell_snr = math.sqrt(g_hi * A.V_READ ** 2 * A.T_READ / (2 * KT))               # a single fully-on cell, full input
    dial = {}
    for v, t in ((0.2, 100e-9), (0.2, 200e-9), (0.2, 400e-9), (0.4, 100e-9), (1.0, 100e-9)):
        dial[f"{v} V, {t * 1e9:.0f} ns"] = dict(thermal_error_pct=eps * (A.V_READ / v) * math.sqrt(A.T_READ / t) * 100,
                                                 cell_energy_times=(v / A.V_READ) ** 2 * t / A.T_READ)
    return dict(kt_j=KT, column_noise_na=noise * 1e9, typical_result_na=typical * 1e9, thermal_error_pct=eps * 100,
                thermal_error_one_reference_pct=noise * math.sqrt(2) / typical * 100,
                energy_per_weight_j=e_weight, energy_per_weight_kt=e_weight / KT,
                bound_kt_times_error_squared=bound(1.0) / KT,
                bound_j={"at this design's error": bound(eps), "1%": bound(0.01), "0.1%": bound(0.001)},
                single_cell_snr=one_cell_snr, single_cell_bits=math.log2(one_cell_snr),
                landauer_j=KT * math.log(2), energy_per_weight_in_landauer_units=e_weight / (KT * math.log(2)), dial=dial)


def counting():
    c = ARCH["cell"]
    n = c["mobile_sites"]; s = 1 / math.sqrt(n)
    z = c["spacing_over_noise"]
    stored = s * 2 * A.W_CLIP * math.sqrt(1 + 1 / A.REFS)        # a result's error from stored scatter: the window is 5 sigma of the weights
    rows = {}
    for pitch in (120, 60, 30, 15):                              # the same cell scaled in the plane, same height
        nn = n * (pitch / 60) ** 2
        rows[f"{pitch} nm"] = dict(ions=nn, scatter_pct=100 / math.sqrt(nn), levels_at_same_margin=int(math.sqrt(nn) / z) + 1,
                                   result_error_pct=stored * math.sqrt(n / nn) * 100, weights_per_um2=G["weights_stack"] / (A.COLS * A.ROWS * (pitch * 1e-3) ** 2))
    return dict(mobile_ions=n, scatter_pct=s * 100, margin_sigmas=z, levels=A.LEVELS, levels_formula="sqrt(N) / margin + 1",
                result_error_pct=stored * 100, by_pitch=rows)


def budget(th, cn):
    sim = ARCH["modules"].get("sim", {}).get("bus", {}).get("rows", {})
    both, stored_only = sim["parts: no thermal noise, perfect converter (cells and wires only)"], sim["parts: stored cell error only"]
    parts = dict(thermal=th["thermal_error_pct"], stored=cn["result_error_pct"],
                 converter=sim["parts: 8-bit converter only, on the bus"],
                 wires=math.sqrt(both ** 2 - stored_only ** 2))       # what the simulation leaves of the wire loss after one gain and offset per result
    # Not modelled: slow (1/f) noise in the cells. If every cell's conductance wandered by a share f of itself, a result would be off by
    # f x sqrt((mean/spread)^2 x (1 + 1/R) + 1). Phase-change cells show about 3% (Nandakumar 2018); no figure exists for these cells.
    g_lo, g_hi = A.G_TOP / A.SPAN, A.G_TOP
    ratio = ((g_lo + g_hi) / 2) / ((g_hi - g_lo) / (2 * A.W_CLIP))
    per_pct = math.sqrt(ratio ** 2 * (1 + 1 / A.REFS) + 1)
    total = sim["adder bus, 8 reference columns"]
    slow = {f"{f}% of each cell's conductance": dict(adds_pct=f * per_pct, result_error_pct=math.sqrt(total ** 2 + (f * per_pct) ** 2)) for f in (0.5, 1, 3)}
    return dict(parts_pct=parts, root_sum_square_pct=math.sqrt(sum(v * v for v in parts.values())),
                simulated_pct=sim.get("adder bus, 8 reference columns"), rounding_to_16_levels_pct=ARCH["modules"]["sim"]["bus"].get("level_step_error_pct"),
                slow_noise_what_if=slow)


def wires():
    seg, g_avg = W["ohm_per_segment"], (A.G_TOP / A.SPAN + A.G_TOP) / 2
    loss = lambda n, g=g_avg: seg * g * n * n * 2 / 3
    return dict(formula="loss = (2/3) x ohm per segment x mean conductance x rows x columns",
                ohm_per_segment=seg, solved_loss_pct=W["solved_loss_pct"],
                by_tile={f"{n} x {n}": loss(n) * 100 for n in (128, 256, 512, 1024)},
                by_conductance={f"{g * 1e9:.0f} nS top": loss(256, (g / A.SPAN + g) / 2) * 100 for g in (10e-9, 100e-9, 1e-6)},
                largest_tile_for_5pct=int(math.sqrt(0.05 * 1.5 / (seg * g_avg))))


def converters():
    bits = 8
    snr = 1.5 * 4 ** bits                                        # signal-to-quantisation-noise power ratio of an ideal 8-bit converter
    floor = 8 * K * 300 * snr                                    # the usual thermal bound for a sampled converter (class-B): 8 kT x SNR
    fit = 100e-15 * bits + 1e-18 * 4 ** bits                     # Murmann 2021: a conservative fit to published converters
    # The assumed converter is not a published one. What if published ones are used instead?
    # Numbers from Murmann's ADC survey (ISSCC and VLSI papers): area, time per sample, effective bits, energy per sample.
    b = ARCH["budget"]; sim = ARCH["modules"]["sim"]["bus"]["rows"]
    free = A.BUS_TILES * (b["footprint_um2"] - (b["used_um2"] - b["converters_per_stack"] * A.CONV_UM2))   # um2 under one group of stacks
    lines_, att = A.ROWS + 2, EL["speed"]["attention_ns_per_layer"]
    six = math.sqrt(sim["adder bus, 6-bit conversion"] ** 2 - sim["adder bus: currents added first, one 8-bit conversion"] ** 2)   # extra error of 6 bits
    opts = {}
    for name, um2, ns, enob, pj in (("assumed in the design", A.CONV_UM2, A.T_ADC * 1e9, 8.0, A.E_ADC * 1e12),
                                    ("Yonar 2023, 5 nm, smallest published", 313, 0.8, 6.24, 1.52),
                                    ("Kull 2017, 14 nm, smallest with 8 effective bits", 1600, 1 / 1.5, 8.03, 4.61)):
        n = min(int(free // um2), A.CONVERTERS) if name.startswith("assumed") else int(free // um2)
        conv = math.ceil(lines_ / n) * ns
        layer = 4 * (A.T_READ * 1e9 + conv) + att
        err = sim["adder bus, 8 reference columns"]
        opts[name] = dict(um2=um2, ns_per_sample=ns, effective_bits=enob, pj_per_sample=pj, fit_under_32_stacks=n, conversion_ns_per_read=conv,
                          read_ns=A.T_READ * 1e9 + conv, tokens_per_s=1e9 / (layer * A.MODEL["layers"]),
                          converter_mj_per_token=SP["conversions_per_token"] * pj * 1e-9,
                          result_error_pct=math.sqrt(err ** 2 + six ** 2) if enob < 7 else err)
    return dict(assumed_j=A.E_ADC, assumed_ns=A.T_ADC * 1e9, walden_fj_per_step=A.E_ADC / 2 ** bits * 1e15, thermal_floor_j=floor,
                times_above_floor=A.E_ADC / floor, published_fit_j=fit, area_um2=A.CONV_UM2, conversions_per_token=SP["conversions_per_token"],
                mj_per_token=SP["converter_mj_per_token"], free_um2_under_32_stacks=free, options=opts)


def holding():
    ea = 1.1                                                     # eV, oxygen-ion conduction in zirconia, as cells.py assumes
    ratio = math.exp(ea * Q / K * (1 / T_OP - 1 / (273.15 + A.T_WRITE)))
    tau_hot = 86400 / -math.log(0.9)                             # [paper] Li 2025: the worse of the two end states lost 10% in 24 h at 400 C, gate grounded (analog states: stable over 12 h)
    iso = ARCH["isolation"]
    return dict(activation_ev=ea, slower_at_85c_than_400c=ratio, write_step_s=A.WRITE_PULSE, same_step_at_85c_hours=A.WRITE_PULSE * ratio / 3600,
                relax_time_400c_days=tau_hot / 86400, relax_time_85c_years=tau_hot * ratio / 3.156e7,
                half_level_85c_years=tau_hot * ratio * (0.5 / (A.LEVELS - 1)) / 3.156e7,
                by_activation_ev={f"{e} eV": tau_hot * math.exp(e * Q / K * (1 / T_OP - 1 / (273.15 + A.T_WRITE))) * (0.5 / (A.LEVELS - 1)) / 3.156e7 for e in (0.6, 0.8, 1.0, 1.1)},
                hot_neighbour_s_without_barrier=iso["no_barrier_seconds_to_half_level"], hot_neighbour_s_with_barrier=iso["barrier_seconds_to_half_level"],
                electrolyte_hold_s=iso["electrolyte_seconds_to_half_level"], hot_s_per_stack=iso["hot_seconds_per_stack"])


def charge():
    c = EL["cell"]; cap = c["c_used_in_sim_ff"] * 1e-15
    vn = math.sqrt(KT / cap); swing = c["electrons_full_swing"] * Q / cap
    return dict(capacitor_ff=cap * 1e15, electrons=c["electrons_full_swing"], ktc_noise_mv=vn * 1e3, swing_v=swing, noise_pct_of_swing=vn / swing * 100,
                levels_at_4_sigma=int(swing / (4 * vn)), levels_used=c["levels"], capacitor_for_twice_the_levels_ff=cap * 4e15,
                hold_s=c["hold_s_half_level"], leak_a=c["leak_a_at_85c"], electrons_per_s_leaking=c["leak_a_at_85c"] / Q)


def speed():
    s = EL["speed"]
    integrate, convert = A.T_READ * 1e9, SP["read_ns"] - A.T_READ * 1e9
    return dict(read_ns=SP["read_ns"], integrate_ns=integrate, convert_ns=convert, attention_ns=s["attention_ns_per_layer"], layer_ns=s["layer_ns"],
                layer_ns_if_every_line_had_a_converter=4 * (integrate + A.T_ADC * 1e9) + s["attention_ns_per_layer"],
                tokens_per_s=s["tokens_per_s_one_stream"], tokens_per_s_if_every_line_had_a_converter=1 / (A.MODEL["layers"] * (4 * (A.T_READ + A.T_ADC) + s["attention_ns_per_layer"] * 1e-9)))


def digital():
    """The same arithmetic in logic, from Horowitz (ISSCC 2014), 45 nm: 8-bit add 0.03 pJ, 8-bit multiply 0.2 pJ."""
    macs = A.model_weights()
    e45 = macs * (0.2e-12 + 0.03e-12)
    return dict(multiply_adds_per_token=macs, mj_per_token_45nm=e45 * 1e3, analog_mj_per_token=SP["analog_mj_per_token"],
                attention_mj_per_token=EL["energy"]["total_uj"] / 1e3, times_less_than_45nm_logic=e45 * 1e3 / SP["analog_mj_per_token"],
                analog_fj_per_multiply_add=SP["analog_mj_per_token"] * 1e-3 / macs * 1e15,
                not_counted="digital core, input pulse distribution, clocks, links, the conversation copy in ordinary memory")


def main():
    th, cn = thermal(), counting()
    out = dict(thermal=th, counting=cn, budget=budget(th, cn), wires=wires(), converters=converters(), holding=holding(), charge=charge(),
               speed=speed(), digital=digital())
    p = lambda *a: print(*a)
    p("1. Thermal noise (85 C)")
    p(f"   one column, 100 ns: noise {th['column_noise_na']:.2f} nA, typical result {th['typical_result_na']:.1f} nA -> {th['thermal_error_pct']:.1f}% with {A.REFS} reference columns ({th['thermal_error_one_reference_pct']:.1f}% with one)")
    p(f"   energy in one cell per read {th['energy_per_weight_j']:.2e} J = {th['energy_per_weight_kt']:,.0f} kT = {th['energy_per_weight_in_landauer_units']:,.0f} x kT ln 2")
    p(f"   bound: energy per weight >= {th['bound_kt_times_error_squared']:.1f} kT / error^2   ->  1%: {th['bound_j']['1%']:.1e} J, 0.1%: {th['bound_j']['0.1%']:.1e} J")
    p(f"   one fully-on cell alone: signal-to-noise {th['single_cell_snr']:.0f} = {th['single_cell_bits']:.1f} bits")
    for k, v in th["dial"].items(): p(f"   read at {k:<14} thermal error {v['thermal_error_pct']:.1f}%, cell energy x{v['cell_energy_times']:.0f}")
    p("2. Ion counting")
    p(f"   {cn['mobile_ions']:,.0f} mobile ions -> scatter {cn['scatter_pct']:.2f}% of the window -> {cn['levels']} levels at {cn['margin_sigmas']:.1f} sigma apart; error of a result {cn['result_error_pct']:.1f}%")
    for k, v in cn["by_pitch"].items(): p(f"   pitch {k:<7} {v['ions']:>9,.0f} ions, {v['levels_at_same_margin']:>3} levels, result error {v['result_error_pct']:.1f}%, {v['weights_per_um2']:,.0f} weights per um2")
    b = out["budget"]
    p("3. Error budget of one result: " + ", ".join(f"{k} {v:.1f}%" for k, v in b["parts_pct"].items()) + f" -> {b['root_sum_square_pct']:.1f}% (simulated {b['simulated_pct']:.1f}%)")
    p("   not modelled, slow noise in the cells: " + "; ".join(f"{k} -> result error {v['result_error_pct']:.1f}%" for k, v in b["slow_noise_what_if"].items()))
    w = out["wires"]
    p("4. Wires: " + ", ".join(f"{k} {v:.1f}%" for k, v in w["by_tile"].items()) + f"; largest tile for 5%: {w['largest_tile_for_5pct']} on a side")
    p("   by conductance at 256 x 256: " + ", ".join(f"{k} {v:.1f}%" for k, v in w["by_conductance"].items()))
    c = out["converters"]
    p(f"5. Converter: {c['assumed_j'] * 1e12:.1f} pJ per 8-bit conversion = {c['walden_fj_per_step']:.1f} fJ per step; thermal floor {c['thermal_floor_j'] * 1e15:.1f} fJ ({c['times_above_floor']:.0f} times lower)")
    p(f"   a fit to published converters gives {c['published_fit_j'] * 1e12:.2f} pJ at 8 bits; room under 32 stacks: {c['free_um2_under_32_stacks']:,.0f} um2")
    for k, v in c["options"].items():
        p(f"   {k:<50} {v['um2']:>5} um2, {v['fit_under_32_stacks']:>2} fit, conversion {v['conversion_ns_per_read']:>5.1f} ns per read, {v['tokens_per_s']:>6,.0f} tokens/s, "
          f"{v['converter_mj_per_token']:.3f} mJ/token, result error {v['result_error_pct']:.1f}%")
    h = out["holding"]
    p(f"6. Holding: at 1.1 eV ions move {h['slower_at_85c_than_400c']:.2e} times slower at 85 C than at 400 C; half a level lost in {h['half_level_85c_years']:,.0f} years")
    p("   by activation energy: " + ", ".join(f"{k} {v:,.2f} years" for k, v in h["by_activation_ev"].items()))
    q = out["charge"]
    p(f"7. Charge storage: {q['capacitor_ff']:.1f} fF, {q['electrons']:.0f} electrons, kT/C noise {q['ktc_noise_mv']:.2f} mV = {q['noise_pct_of_swing']:.2f}% of the swing -> {q['levels_at_4_sigma']} levels; leak {q['electrons_per_s_leaking']:.0f} electrons/s")
    s = out["speed"]
    p(f"8. Speed: layer {s['layer_ns']:.0f} ns = 4 x ({s['integrate_ns']:.0f} + {s['convert_ns']:.0f}) + {s['attention_ns']:.0f}; with a converter per line {s['layer_ns_if_every_line_had_a_converter']:.0f} ns -> {s['tokens_per_s_if_every_line_had_a_converter']:,.0f} tokens/s")
    d = out["digital"]
    p(f"9. Same arithmetic in 45 nm logic: {d['mj_per_token_45nm']:.1f} mJ per token; analog read {d['analog_mj_per_token']:.3f} mJ ({d['times_less_than_45nm_logic']:.0f} times less), {d['analog_fj_per_multiply_add']:.2f} fJ per multiply-add")
    json.dump(out, open("limits_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
