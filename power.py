"""power.py: what the whole chip draws, not only its analog arrays.

architecture.py counts the energy of the ion arrays and the conversation band: cells, column buffers, sum-line
amplifiers and converters. That gives 0.10 mJ per token, 9.6 W, and the paper set it beside 16 mJ for digital
arithmetic alone at 45 nm. A reviewer objected that the comparison leaves out the chip's own digital side.
This script adds the parts that were left out, each as a low, middle and high estimate with its basis stated,
restates the comparison against fairer digital figures, and shows what a longer read would cost.

Run:  .venv/bin/python power.py     (writes power_results.json; needs architecture.json, and thermal3d_results.json if present)
The chip counted is the revised one of architecture.py: it includes the rotation and the digital first token, and the short delay the rotation adds.
Nothing here is measured. Items marked [paper] rest on published chips of other kinds; [assumed] are my estimates.
The digital side has not been designed, so the spread between low and high is wide and is the honest answer.
"""
import json, math, os
import architecture as A

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "architecture.json")))
G = J["geometry"]
RV = J["revised"]                                                # what the trained-model test added to the chip: a rotation and a digital first token
M = A.MODEL
V_LOGIC, C_WIRE = 0.7, 0.2e-9                                    # [assumed] logic swing; F per metre of wire (0.2 fF/um)
E_OP = 0.35e-12                                                  # [paper] a 16-bit multiply-add at 7 nm, scaled from Jouppi 2021 (8-bit: 0.077 pJ; 32-bit multiply: 1.48 pJ)
E_MAC_45, E_MAC_7 = 0.23e-12, 0.077e-12                          # [paper] an 8-bit multiply-add: Horowitz 2014 (45 nm), Jouppi 2021 (7 nm)
KEYS = ("low", "mid", "high")


def per_token_counts(sp, el):
    h, mlp, kv = M["hidden"], M["mlp"], M["kv_heads"] * M["head_dim"]
    inputs = M["layers"] * (3 * h + mlp) + h                    # input values per token: attention in, attention out, feed-forward in and hidden; final
    conv = sp["conversions_per_token"] + el["energy"]["conversions_per_token"]
    ops = dict(calibrate_each_converted_result=conv,                               # one gain and offset each
               normalise=(2 * M["layers"] + 1) * h * 2,                            # square and sum, then scale
               add_to_list=2 * M["layers"] * h,
               activation_and_gate=M["layers"] * mlp * 5,                          # a smooth switch (about 4 multiplies) and one product
               rotate_positions=M["layers"] * (h + kv) * 2,
               pick_next_word=3 * M["vocab"],
               rotate_feed_forward_hidden_values=RV["rotation"]["additions_per_token"] * 0.25,   # a fast transform made of additions, each about a quarter of a multiply-add; llm_test.py shows why it is needed
               score_and_mix_in_the_first_token=RV["first_token"]["multiply_adds_per_token"])   # the first token is held digitally (llm_test.py); every query scores it and mixes its value in
    return inputs, ops


def budget(sp, el):
    """Every part of the chip for one token, as low, middle and high estimates."""
    streams = el["speed"]["streams_by_memory"]
    tok_one = 1 / (el["speed"]["token_us"] * 1e-6 + M["layers"] * RV["rotation"]["delay_ns_per_layer"] * 1e-9)   # the rotation adds a short delay in every layer
    tok_s = streams * tok_one
    inputs, ops = per_token_counts(sp, el); n_ops = sum(ops.values())
    L = lambda lo, mid, hi: dict(low=lo, mid=mid, high=hi)
    rows = []
    def add(name, mj, basis): rows.append(dict(name=name, mj_per_token=mj, watts={k: v * 1e-3 * tok_s for k, v in mj.items()}, basis=basis))
    def from_watts(name, w, basis): rows.append(dict(name=name, mj_per_token={k: v / tok_s * 1e3 for k, v in w.items()}, watts=w, basis=basis))

    ion, band = sp["analog_mj_per_token"], el["energy"]["total_uj"] / 1e3
    add("Ion arrays: cells, column buffers, sum amplifiers, converters", L(ion, ion, ion), "architecture.py (already counted)")
    add("Conversation band: rows and converters", L(band, band, band), "architecture.py (already counted)")

    # input drivers: each input value becomes a pulse, runs along its line of stacks, and is repeated onto every row line it feeds
    wire_m = G["weights_die"] / A.ROWS * G["stack_pitch_um"][0] * 1e-6           # metres of input wire switched per token
    row_drives = G["tile_layers"] * A.ROWS
    drv = {k: (wire_m * C_WIRE * V_LOGIC ** 2 + row_drives * e_row + inputs * e_gen) * 1e3
           for k, (e_row, e_gen) in dict(low=(1e-15, 2e-14), mid=(3e-15, 5e-14), high=(1e-14, 2e-13)).items()}
    add("Input drivers: pulse makers, input wires, row buffers", drv,
        f"[assumed] {inputs / 1e6:.1f} million inputs per token at 20-200 fJ each to make a pulse; {wire_m:,.0f} m of wire at 0.2 fF/um and 0.7 V; {row_drives / 1e6:.0f} million row buffers at 1-10 fJ")

    bare = n_ops * E_OP * 1e3
    add("Digital arithmetic, control and clock", L(4 * bare, 10 * bare, 30 * bare),
        f"[paper] {n_ops / 1e6:.0f} million 16-bit operations per token at 0.35 pJ (7 nm, from Jouppi 2021) = {bare:.3f} mJ bare; times 4, 10, 30 for registers, control and clock "
        "(arithmetic was 3-9% of chip power and the clock 33-45% in Eyeriss; a whole layer cost 3-9 times the array-plus-converter energy in Le Gallo 2023)")

    bit_mm = (sp["conversions_per_token"] + inputs) * 8 * 0.5 + M["layers"] * 2 * M["hidden"] * 8 * 4.5      # block to block (about 0.5 mm); to the conversation band and back (about 4.5 mm)
    e_bit_mm = C_WIRE * 1e-3 * V_LOGIC ** 2 * 0.5 * 2            # per bit per mm: half the bits toggle; doubled for repeaters
    move = bit_mm * e_bit_mm * 1e3
    add("Moving numbers between blocks and to the conversation band", L(0.5 * move, move, 3 * move),
        f"[assumed] {bit_mm / 1e6:.0f} million bits moved one millimetre per token, at {e_bit_mm * 1e12:.2f} pJ per bit per mm; half and three times that as the range")

    strips_mm2 = A.BLOCKS_X * A.BLOCKS_Y * (A.STRIP * 1e3) * (G["block_um"][1] * 1e-3)
    band_mm2 = J["context"]["digital_band_mm2"] + strips_mm2
    under_mm2 = G["die_mm2"] - J["context"]["digital_band_mm2"] + J["electron"]["geometry"]["band_mm2"]
    from_watts("Static draw: leakage and circuits that are always on",
               L(band_mm2 * 0.02 + under_mm2 * 0.002, band_mm2 * 0.05 + under_mm2 * 0.01, band_mm2 * 0.14 + under_mm2 * 0.03),
               f"[assumed] {band_mm2:.0f} mm2 of digital band and strips at 0.02-0.14 W/mm2, {under_mm2:.0f} mm2 of switches and buffers under the stacks at 0.002-0.03 W/mm2. "
               "The high end is the idle draw of a 7 nm accelerator, 55 W over under 400 mm2 (Jouppi 2021), which includes its clocks")

    gbytes_s = streams * el["refresh"]["refresh_gb_per_s"]; bit_s = gbytes_s * 8e9
    writes_s = streams * el["capacity"]["numbers_per_token"] * 8192 / el["refresh"]["refresh_every_s"]
    from_watts("Refreshing the conversations from outside memory", L(bit_s * 4.4e-12 + writes_s * 2e-15, bit_s * 8e-12 + writes_s * 5e-15, bit_s * 22e-12 + writes_s * 2e-14),
               f"[paper] {gbytes_s:.1f} GB/s for {streams} conversations of 8,192 tokens; 3.9 pJ/bit for a whole access to stacked memory (O'Connor 2017) to 20 pJ/bit for board memory links (Jouppi 2021), "
               f"plus 0.5-2 pJ/bit to receive. Rewriting the cells themselves ({writes_s:.1e} writes per second at 2-20 fJ) adds under a milliwatt")
    from_watts("References, clock source, links to other chips", L(0.2, 0.5, 1.0), "[assumed]")
    sub = {k: sum(r["watts"][k] for r in rows) for k in KEYS}
    from_watts("Loss in power delivery", {k: sub[k] * f for k, f in zip(KEYS, (0.05, 0.10, 0.15))}, "[assumed] 5-15% of everything above")
    total_w = {k: sum(r["watts"][k] for r in rows) for k in KEYS}
    return dict(tokens_per_s=tok_s, tokens_per_s_one_conversation=tok_one, conversations=streams, inputs_per_token=inputs,
                digital_operations_per_token=ops, analog_mj_per_token=ion + band, rows=rows, total_w=total_w, total_mj_per_token={k: v / tok_s * 1e3 for k, v in total_w.items()})


def show(b, title):
    print(f"{title}: {b['tokens_per_s']:,.0f} tokens per second over {b['conversations']} conversations. mJ per token and watts: low / middle / high")
    for r in b["rows"]:
        m, w = r["mj_per_token"], r["watts"]
        print(f"   {r['name']:62s} {m['low']:7.4f} {m['mid']:7.4f} {m['high']:7.4f} mJ   {w['low']:6.2f} {w['mid']:6.2f} {w['high']:6.2f} W")
    m, w, a = b["total_mj_per_token"], b["total_w"], b["analog_mj_per_token"]
    print(f"   {'TOTAL':62s} {m['low']:7.3f} {m['mid']:7.3f} {m['high']:7.3f} mJ   {w['low']:6.1f} {w['mid']:6.1f} {w['high']:6.1f} W")
    print(f"   The analog arrays alone are {a:.3f} mJ and {a * 1e-3 * b['tokens_per_s']:.1f} W: {a / m['high'] * 100:.0f}-{a / m['low'] * 100:.0f}% of the whole.")


def main():
    base = budget(J["speed"], J["electron"]); show(base, "Whole chip, revised design (100 ns read)")

    # a longer read lowers thermal noise as one over the square root of the time; llm_test.py says a trained model wants it
    longer = {}
    t0 = A.T_READ
    for t in (2e-7, 4e-7):
        A.T_READ = t; sp = A.speed(A.geometry()); el = A.electron(A.geometry(), sp)
        b = longer[f"{t * 1e9:.0f} ns"] = budget(sp, el)
        b["thermal_error_times"] = math.sqrt(t0 / t)
    A.T_READ = t0
    print("\nIf the read is made longer (thermal noise falls as one over the square root of the read time):")
    print(f"   {'read':8s} {'thermal noise':>14s} {'tokens/s, one conversation':>28s} {'analog mJ':>10s} {'whole chip mJ, low-mid-high':>30s} {'watts, middle':>14s}")
    for name, b in [("100 ns", dict(base, thermal_error_times=1.0))] + list(longer.items()):
        m = b["total_mj_per_token"]
        print(f"   {name:8s} {'x %.2f' % b['thermal_error_times']:>14s} {b['tokens_per_s_one_conversation']:>28,.0f} {b['analog_mj_per_token']:>10.3f} {'%.2f - %.2f - %.2f' % (m['low'], m['mid'], m['high']):>30s} {b['total_w']['mid']:>14.1f}")

    # reloads
    heater_w = A.heat(G)["per_hot_stack_w"]; src = "1D model"
    p3 = os.path.join(HERE, "thermal3d_results.json")
    if os.path.exists(p3):
        t3 = json.load(open(p3))["cases"][0]
        if t3.get("residual", 1) < 1e-6: heater_w, src = t3["heater_w"], "3D model"
    reload_j = G["stacks"] * A.LAYERS * A.PROGRAM_S * heater_w
    reloads = {k: reload_j / s for k, s in (("monthly", 30 * 86400), ("weekly", 7 * 86400), ("daily", 86400))}
    print(f"\nReloading the weights takes {reload_j / 1e6:.2f} MJ of heater energy ({src}). Averaged over time: " + ", ".join(f"{k} {v:.1f} W" for k, v in reloads.items()) + ". Not in the totals above.")

    # the comparison
    macs, analog, total = G["weights_die"], base["analog_mj_per_token"], base["total_mj_per_token"]
    d45, d7 = macs * E_MAC_45 * 1e3, macs * E_MAC_7 * 1e3
    cmp = dict(this_design_analog_only_mj=analog, this_design_whole_chip_mj=total, digital_arithmetic_only_45nm_mj=d45, digital_arithmetic_only_7nm_mj=d7,
               measured_gpu_server_mj=dict(model_of_32_billion_weights_on_one_current_gpu=[151, 209], model_of_65_billion_weights_on_older_gpus=[3000, 4000]),
               ratios=dict(analog_only_vs_45nm_arithmetic=d45 / analog, analog_only_vs_7nm_arithmetic=d7 / analog,
                           whole_chip_vs_7nm_arithmetic={k: d7 / v for k, v in total.items()}, whole_chip_vs_measured_32b_server={k: 151 / v for k, v in total.items()},
                           whole_chip_400ns_vs_7nm_arithmetic={k: d7 / v for k, v in longer["400 ns"]["total_mj_per_token"].items()}))
    print("\nAgainst digital, mJ per token for 70.9 billion multiply-adds:")
    print(f"   arithmetic alone, 8-bit: {d45:.1f} at 45 nm (Horowitz 2014), {d7:.1f} at 7 nm (Jouppi 2021)")
    print(f"   this design, arrays alone: {analog:.2f}  -> {d45 / analog:.0f} x less than 45 nm arithmetic (the paper's first figure), {d7 / analog:.0f} x less than 7 nm arithmetic")
    print(f"   this design, whole chip:   {total['low']:.2f} to {total['high']:.2f} (middle {total['mid']:.2f})  -> {d7 / total['high']:.0f} to {d7 / total['low']:.0f} x less than 7 nm arithmetic alone")
    l4 = longer["400 ns"]["total_mj_per_token"]
    print(f"   with a 400 ns read:        {l4['low']:.2f} to {l4['high']:.2f} (middle {l4['mid']:.2f})  -> {d7 / l4['high']:.0f} to {d7 / l4['low']:.0f} x less")
    print("   A digital chip also has overheads, and it must fetch every weight for every token unless tokens are batched.")
    print("   Measured on real servers: 151-209 mJ per token for a 32-billion-weight model on one current GPU with 128-512 requests batched (Chung 2026, preprint),")
    print(f"   3-4 J per token for a 65-billion-weight model on older GPUs (Samsi 2023). Against the first, the whole-chip estimate is {151 / total['high']:.0f} to {151 / total['low']:.0f} x lower,")
    print("   for a model more than twice the size. That comparison sets an unbuilt estimate against a measurement and should be read with that in mind.")
    out = dict(base, analog_share_pct={k: analog / v * 100 for k, v in total.items()},
               longer_read={k: {x: b[x] for x in ("thermal_error_times", "tokens_per_s", "tokens_per_s_one_conversation", "analog_mj_per_token", "total_mj_per_token", "total_w")} for k, b in longer.items()},
               reload=dict(joules=reload_j, heater_source=src, average_w=reloads), comparison=cmp)
    json.dump(out, open(os.path.join(HERE, "power_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
