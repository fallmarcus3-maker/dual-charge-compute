"""boundary.py: where the analog arrays end and the digital chip begins, and what that edge costs.

The README lists two open questions this script takes up together: whether a converter small enough exists,
and what the digital side costs. The rest of the project assumes an 8-bit converter of 150 um2 that converts in
10 ns for 1.9 pJ under the ion stacks, and one of 1.5 um2 under the electron stacks. Neither size is published.

This script
  1. lists everything that crosses the analog-digital edge for one token, and how fast it must cross;
  2. reads the published converters (Murmann's survey, extract in adc_survey_extract.csv) and finds the
     smallest and the cheapest that meet the chip's accuracy;
  3. works out a physical floor for an 8-bit converter at the chip's 2 nm class logic: capacitors set by kT/C,
     a comparator set by its own noise, and the logic of a successive-approximation converter;
  4. fits each candidate into the room under the stacks, and gets the read time, the attention time,
     the area and the energy that follow;
  5. adds the digital side that sits at the edge: per-result calibration constants, the arithmetic between
     matrices, and the time each hand-over takes;
  6. sets the whole chip, under each assumption, against the fastest published digital result for a 70B model.

Run:  .venv/bin/python boundary.py     (writes boundary_results.json; needs architecture.json and adc_survey_extract.csv)
Marks: [paper] published; [survey] from Murmann's survey; [sim] from another script here; [assumed] my estimate;
[floor] a physical lower bound worked out here, not a circuit anyone has built.
"""
import csv, json, math, os
import architecture as A
import power as P

HERE = os.path.dirname(os.path.abspath(__file__))
J = json.load(open(os.path.join(HERE, "architecture.json")))
G, SP, EL, RV = J["geometry"], J["speed"], J["electron"], J["revised"]
M = A.MODEL
KT = A.KB * (A.T_OP + 273.15)
LINES = A.ROWS + 2                       # sum lines a group converts per read: 256 results, the reference and the calibration line
GROUPS = G["stacks"] / A.BUS_TILES
STREAMS = EL["speed"]["streams_by_memory"]
CEREBRAS_TOK_S = 2100                    # [paper] Llama 70B on Cerebras CS-3, measured by Artificial Analysis (Cerebras press release, 24 Oct 2024)
SRAM_MBIT_MM2 = 38.1                     # [paper] published 2 nm memory density, as architecture.py takes for these same constants. It is the figure for one large
                                         # memory; a few thousand bits beside each group of stacks will be less dense (room() prints what half of it would mean)
STRIP_SHARE = 0.5                        # [assumed] share of each block's digital strip converters may take; the rest holds the logic between matrices
CAL_BITS = 32                            # [assumed] a 16-bit gain and a 16-bit offset per sum line per layer of a stack, as in architecture.modules()
PULSE_TRANSISTORS = 300                  # [assumed] one input pulse maker in a block's strip: an 8-bit register, a comparison with a shared count, a line driver
TR_PER_UM2 = 300                         # [assumed] 2 nm class logic, as architecture.py's budgets take it
FIXED_POWER = ("Static draw: leakage and circuits that are always on", "Refreshing the conversations from outside memory",
               "References, clock source, links to other chips")                      # rows of power.py that are watts, whatever the speed
PER_TOKEN = ("Input drivers: pulse makers, input wires, row buffers", "Moving numbers between blocks and to the conversation band")


def effective_bits(bits, noise_steps):
    """What a converter is worth once its own noise (rms, in steps) is added to its rounding, which alone is 1 / sqrt(12) of a step."""
    return bits - 0.5 * math.log2(1 + 12 * noise_steps ** 2)


# ---------------------------------------------------------------- 1. what crosses the edge
def crossings():
    inputs, ops = P.per_token_counts(SP, EL)
    e_conv = EL["energy"]["conversions_per_token"]
    blocks_ctx = EL["capacity"]["blocks_per_8192"]
    per_layer_block = M["heads"] * (M["head_dim"] + 1) * A.E_RAMP["passes"]          # value results one block converts in one layer
    return dict(ion_results_per_token=SP["conversions_per_token"], electron_results_per_token=e_conv,
                inputs_per_token=inputs, digital_ops_per_token=sum(ops.values()),
                electron_results_per_layer_per_block=per_layer_block, electron_blocks_per_conversation=blocks_ctx,
                ion_results_per_read_per_group=LINES,
                note="analog to digital: every sum line of the ion arrays and every value line of the conversation band; "
                     "digital to analog: every input value of every matrix (pulse widths) and every query (6-bit pulses)")


# ---------------------------------------------------------------- 2. published converters
def survey():
    rows = []
    with open(os.path.join(HERE, "adc_survey_extract.csv")) as f:
        for r in csv.DictReader(line for line in f if not line.startswith("#")):
            for k in ("enob", "fs_nyq_hz", "power_w", "energy_pj", "area_um2", "node_um"): r[k] = float(r[k]) if r[k] not in ("", "nan") else float("nan")
            rows.append(r)
    def best(key, enob, fs):
        ok = [r for r in rows if r["enob"] >= enob and r["fs_nyq_hz"] >= fs]
        r = min(ok, key=lambda r: r[key]); return {k: r[k] for k in ("first_author", "year", "node_um", "architecture", "enob", "fs_nyq_hz", "energy_pj", "area_um2", "title")}
    out = dict(rows=len(rows),
               smallest_8b=best("area_um2", 7.8, 1e8), smallest_7b=best("area_um2", 7.0, 1e8), smallest_6b=best("area_um2", 6.0, 1e8),
               cheapest_8b=best("energy_pj", 7.8, 1e8), cheapest_7b=best("energy_pj", 7.0, 1e8))
    # area per unit of speed is what decides how many lines one converter can serve: um2 / (GS/s)
    ok = [r for r in rows if r["enob"] >= 7.8 and r["fs_nyq_hz"] >= 1e8]
    r = min(ok, key=lambda r: r["area_um2"] / r["fs_nyq_hz"]); out["least_area_per_speed_8b"] = dict(first_author=r["first_author"], year=r["year"], um2_per_gsps=r["area_um2"] / r["fs_nyq_hz"] * 1e9)
    return out


# ---------------------------------------------------------------- 3. a physical floor for one 8-bit converter
def floor_converter(bits=8, v_fs=0.5, v_dd=0.5, tr_per_um2=300):
    """Successive approximation, one per line, at a 2 nm class node. Each term is a bound, not a design."""
    lsb = v_fs / 2 ** bits
    c_dac = KT / (lsb / 2) ** 2                       # [floor] kT/C noise of the sampling capacitor at half a step
    c_cmp = 2 * KT / (lsb / 2) ** 2                   # [floor] comparator noise at half a step; the factor 2 is its own gain stages [assumed]
    e_cmp = bits * c_cmp * v_dd ** 2                  # one decision per bit
    e_dac = c_dac * v_fs ** 2 / 2                     # charge moved in the array, on average
    transistors = 24 * bits + 40 + 20                 # [assumed] a register and steering per bit, control, the comparator
    e_logic = bits * transistors / 3 * 0.1e-15 * v_dd ** 2   # [assumed] a third of the nodes switch each step, 0.1 fF each with wire
    area = transistors / tr_per_um2 * 2.5             # [assumed] 2.5 x for analog sizing and wiring; the capacitors sit above in the wiring layers
    tau = 4e-12                                       # [assumed] regeneration time constant of a latch at this node
    t_bit = tau * math.log(v_dd / (lsb / 4)) + 30e-12 + 20e-12     # decide, settle the capacitors, step the logic
    thermal_floor = 8 * KT * 10 ** ((6.02 * bits + 1.76) / 10)     # [paper-type] the bound 8 kT SNR per conversion used in Murmann's survey talks
    noise = math.hypot(0.5, 0.5)                      # capacitor and comparator each add half a step of noise, by the two lines above
    enob = effective_bits(bits, noise)                # so the floor has 8-bit steps but is worth fewer bits; the survey's converters are listed by this measure
    more = 12 * noise ** 2 / (2 ** (2 * (bits - 7.8)) - 1)         # capacitance and comparator energy over the floor's, for 7.8 effective bits
    return dict(bits=bits, noise_steps=noise, effective_bits=enob, capacitance_times_for_7p8_effective_bits=more,
                comparator_fj_for_7p8_effective_bits=e_cmp * more * 1e15, c_dac_ff=c_dac * 1e15, c_comparator_ff=c_cmp * 1e15, transistors=transistors,
                energy_pj=(e_cmp + e_dac + e_logic) * 1e12, energy_parts_fj=dict(comparator=e_cmp * 1e15, capacitors=e_dac * 1e15, logic=e_logic * 1e15),
                thermal_floor_pj=thermal_floor * 1e12, area_um2=area, conversion_ns=bits * t_bit * 1e9)


# ---------------------------------------------------------------- 4. fitting converters under the stacks
def room():
    """Area free for converters under one ion stack and one electron stack, and in the digital strips."""
    ion_used = sum(i["um2"] for i in J["budget"]["items"]) - J["budget"]["converters_per_stack"] * J["budget"]["converter_um2"]
    ion_free = G["footprint_um2"] - ion_used
    strip_per_stack = A.STRIP / A.um * G["block_um"][1] / (A.STACKS_X * A.STACKS_Y)        # the block's strip shared out
    e_items = EL["budget"]["items"]
    e_used = sum(i["um2"] for i in e_items if not i["name"].startswith("Converters"))
    e_free = EL["budget"]["footprint_um2"] - e_used
    cal_um2 = LINES * A.LAYERS * CAL_BITS / (SRAM_MBIT_MM2 * 1e6) * 1e6 / A.BUS_TILES   # constants of a group, shared out per stack
    # the strip is not empty: every row line of every line of stacks gets its input pulse from there (architecture.py: "pulses come from the block strip")
    pulse_per_stack = A.ROWS * A.STACKS_Y * PULSE_TRANSISTORS / TR_PER_UM2 / (A.STACKS_X * A.STACKS_Y)
    strip_free = strip_per_stack - pulse_per_stack
    return dict(ion_free_um2_per_stack=ion_free, strip_um2_per_stack=strip_per_stack, pulse_makers_um2_per_stack=pulse_per_stack, strip_free_um2_per_stack=strip_free,
                ion_group_um2=(ion_free + STRIP_SHARE * strip_free) * A.BUS_TILES,
                electron_free_um2_per_stack=e_free, electron_block_um2=e_free * A.E_STACKS_X * A.E_STACKS_Y,
                calibration_memory_um2_per_ion_stack=cal_um2)


def place(conv, rm, cal_local):
    """Converters for one group of 32 ion stacks, and for one electron block; the times and areas that follow."""
    a, fs, e = conv["area_um2"], conv["rate_sps"], conv["energy_pj"]
    per_line = conv.get("per_line", False)
    # ion side: the group's room, less the calibration memory if it sits there
    room_g = rm["ion_group_um2"] - (rm["calibration_memory_um2_per_ion_stack"] * A.BUS_TILES if cal_local else 0)
    n = conv.get("fixed_per_group") or min(LINES, int(room_g // a))
    fits = n >= 1
    n_used = max(n, 1)
    t_conv = (math.ceil(LINES / n_used) / fs) if not per_line or n_used < LINES else 1 / fs
    extra_mm2 = 0.0 if fits else a * GROUPS / 1e6                     # one per group placed outside the stacks
    # electron side: every converter of a block can be switched onto the block's value lines (pooled),
    # or only those under the stacks that hold the layer being read (local), which is how the budget draws them
    a_e = conv.get("electron_area_um2", a)
    n_e = int(rm["electron_block_um2"] // a_e)
    need = M["heads"] * (M["head_dim"] + 1) * A.E_RAMP["passes"]       # value results one block converts per layer
    t_attn_conv = math.ceil(need / max(n_e, 1)) / fs
    e_fits = n_e >= 1
    under_g = rm["ion_free_um2_per_stack"] * A.BUS_TILES
    used_g = min(n, LINES) * a + (rm["calibration_memory_um2_per_ion_stack"] * A.BUS_TILES if cal_local else 0)
    strip_used_pct = max(0.0, used_g - under_g) / (rm["strip_um2_per_stack"] * A.BUS_TILES) * 100
    return dict(ion_converters_per_group=n, ion_fits_under_stacks=fits, ion_conversion_ns_per_read=t_conv * 1e9,
                ion_converter_mm2=(min(n, LINES) * a * GROUPS / 1e6) if fits else extra_mm2, ion_extra_die_mm2=extra_mm2,
                electron_converters_per_block=n_e, electron_fits=e_fits, electron_conversion_ns_per_layer=t_attn_conv * 1e9,
                electron_converter_mm2=n_e * a_e * EL["capacity"]["blocks"] / 1e6 if e_fits else a_e * EL["capacity"]["blocks"] / 1e6,
                digital_strip_taken_pct=strip_used_pct)


def electron_local(conv):
    """The electron band as its budget draws it: 4 converters under each stack, serving only that stack's tiles."""
    tiles_per_block_per_head = EL["capacity"]["tokens_per_block"] // A.E_ROWS      # 3: stacks of one block that hold one head of one layer
    n = A.E_CONVERTERS * tiles_per_block_per_head * M["kv_heads"]
    need = M["heads"] * (M["head_dim"] + 1) * A.E_RAMP["passes"]
    return dict(converters_serving_a_layer=n, results_per_layer=need, conversion_ns_per_layer=math.ceil(need / n) / conv["rate_sps"] * 1e9)


# ---------------------------------------------------------------- 5 and 6. the whole chip under each assumption
def chip(name, conv, dig, rm, t_read):
    pl = place(conv, rm, dig["calibration_local"])
    e = EL["speed"]
    analog_attn = e["queries_in_sequence"] * e["query_ns"]
    t_attn = A.E_T_WRITE * 1e9 + max(analog_attn, pl["electron_conversion_ns_per_layer"]) + 1e9 / conv["rate_sps"]
    if conv.get("electron_local"):
        loc = electron_local(conv); t_attn = A.E_T_WRITE * 1e9 + max(analog_attn, loc["conversion_ns_per_layer"]) + 1e9 / conv["rate_sps"]
    read = t_read * 1e9 + pl["ion_conversion_ns_per_read"] + dig["handover_ns"]
    layer = 4 * read + t_attn + RV["rotation"]["delay_ns_per_layer"] + 2 * dig["reduction_ns"]
    tok_s = 1e9 / (M["layers"] * layer)
    parts = dict(RV["reads"][f"{t_read * 1e9:.0f} ns"]["error_own_value"]); parts.pop("total_pct")
    parts["converter_pct"] = A.ERR_CONVERTER * 2 ** (8 - min(conv["enob"], 8))       # one fewer bit doubles the step
    err = math.sqrt(sum(v * v for v in parts.values()))
    # energy per token, mJ
    base = P.budget(SP, EL)
    rows = {r["name"]: r for r in base["rows"]}
    # the arrays without their converters. Only the cells and the column buffers stay on for the whole read (power.py's longer_read);
    # the sum-line amplifiers and the conversation band's rows cost the same whatever the weight read lasts
    analog_wo_conv = ((SP["cell_mj_per_token"] + SP["buffer_mj_per_token"]) * t_read / A.T_READ
                      + SP["bus_amplifier_mj_per_token"] + EL["energy"]["rows_uj"] / 1e3)
    n_conv = SP["conversions_per_token"] + EL["energy"]["conversions_per_token"]
    e_conv = n_conv * conv["energy_pj"] * 1e-9
    e_cal = SP["conversions_per_token"] * CAL_BITS * dig["sram_pj_per_bit"] * 1e-9 if dig["calibration_local"] else 0.0
    e_dig = sum(base["digital_operations_per_token"].values()) * dig["pj_per_op"] * 1e-9
    # what is drawn all the time is watts, so a slower chip pays more of it for each token
    other = (sum(rows[n]["mj_per_token"][dig["rest"]] for n in PER_TOKEN)
             + sum(rows[n]["watts"][dig["rest"]] for n in FIXED_POWER) / (tok_s * STREAMS) * 1e3)
    sub = analog_wo_conv + e_conv + e_cal + e_dig + other
    total = sub * (1 + dig["delivery_loss"])
    area = pl["ion_extra_die_mm2"] + (0 if pl["electron_fits"] else pl["electron_converter_mm2"])
    return dict(name=name, converter=conv, digital=dig, read_ns=t_read * 1e9, placement=pl,
                read_cycle_ns=read, attention_ns_per_layer=t_attn, layer_ns=layer, tokens_per_s_one_conversation=tok_s,
                error_pct=err, tokens_per_s_all=tok_s * STREAMS, times_cerebras_70b=tok_s / CEREBRAS_TOK_S,
                mj_per_token=dict(analog_arrays=analog_wo_conv, converters=e_conv, calibration_fetch=e_cal, digital=e_dig, other=other, total=total),
                converter_share_pct=e_conv / total * 100, watts=total * 1e-3 * tok_s * STREAMS, die_area_added_mm2=area,
                share_of_read_spent_converting_pct=pl["ion_conversion_ns_per_read"] / read * 100)


def main():
    cx = crossings(); sv = survey(); fl = floor_converter(); rm = room()
    k17 = sv["smallest_8b"]
    convs = {
        "as drawn": dict(area_um2=A.CONV_UM2, rate_sps=1 / A.T_ADC, energy_pj=A.E_ADC * 1e12, enob=8, electron_local=True,
                         fixed_per_group=A.CONVERTERS, electron_area_um2=1.5,
                         basis="[assumed] the project's converter: 150 um2, 10 ns, 1.9 pJ under the ion stacks and 1.5 um2, 4 per stack, under the electron stacks"),
        "published today": dict(area_um2=k17["area_um2"], rate_sps=k17["fs_nyq_hz"], energy_pj=k17["energy_pj"], enob=k17["enob"],
                                basis=f"[survey] smallest published at 8 effective bits and 100 MS/s or more: {k17['first_author']} {k17['year']}, {k17['node_um'] * 1000:.0f} nm, "
                                      f"{k17['area_um2']:.0f} um2, {k17['fs_nyq_hz'] / 1e9:.1f} GS/s, {k17['energy_pj']:.1f} pJ. Shared by many lines in turn."),
        "engineered target": dict(area_um2=30.0, rate_sps=2e8, energy_pj=0.25, enob=effective_bits(8, fl["noise_steps"] / 2), per_line=True,
                                  basis="[assumed] 10 x the floor's area and 4 x its energy, 5 ns; four times the energy halves the floor's noise. The area has a published precedent in "
                                        "pixel-parallel image sensor converters, 14 bits in a 5.94 um pitch (35 um2) at 40 nm (Sakakibara, IISW 2025), "
                                        "but those convert in microseconds; no published converter this small is this fast"),
        "physical floor": dict(area_um2=fl["area_um2"], rate_sps=1e9 / fl["conversion_ns"], energy_pj=fl["energy_pj"], enob=fl["effective_bits"], per_line=True,
                               basis="[floor] worked out below for a 2 nm class node; nobody has built it"),
    }
    digs = {   # pj_per_op is per 16-bit digital operation including registers, control and clock (power.py's 4, 10 and 30 x 0.35 pJ)
        "as drawn": dict(pj_per_op=P.E_OP * 10 * 1e12, sram_pj_per_bit=0.0, calibration_local=False, handover_ns=0.0, reduction_ns=0.0, delivery_loss=0.10, rest="mid",
                         basis="power.py middle; calibration constants and hand-over time not counted, as in architecture.py"),
        "published today": dict(pj_per_op=P.E_OP * 10 * 1e12, sram_pj_per_bit=0.04, calibration_local=True, handover_ns=25.0, reduction_ns=25.0, delivery_loss=0.10, rest="mid",
                                basis="[paper] power.py middle (0.35 pJ at 7 nm, Jouppi 2021, x10); [assumed] SRAM 0.04 pJ/bit, a quarter of Horowitz 2014's 45 nm "
                                      "0.16 pJ/bit; 25 ns to calibrate, move and drive each result (25 cycles at 1 GHz) and 25 ns for each normalisation sum"),
        "engineered target": dict(pj_per_op=P.E_OP * 4 * 1e12, sram_pj_per_bit=0.02, calibration_local=True, handover_ns=10.0, reduction_ns=10.0, delivery_loss=0.07, rest="mid",
                                  basis="[assumed] power.py low (x4), SRAM at 0.02 pJ/bit, 10 cycles at 1 GHz per hand-over and per sum"),
        "physical floor": dict(pj_per_op=0.03, sram_pj_per_bit=0.005, calibration_local=True, handover_ns=2.0, reduction_ns=3.0, delivery_loss=0.05, rest="low",
                               basis="[floor] 0.03 pJ for a 16-bit operation with its register at 0.5 V; SRAM 5 fJ/bit; a hand-over is wire flight across a few mm "
                                     "(about 0.1 ns/mm repeated) plus a few gate delays; the sum is a tree of 13 adder stages"),
    }
    cases = {}
    for t in (A.T_READ, A.READ_LONG):
        for k in convs:
            cases[f"{k}, {t * 1e9:.0f} ns read"] = chip(k, convs[k], digs[k], rm, t)
    # the published converter at 6 effective bits, which the paper's table also tried
    s6 = sv["smallest_6b"]
    c6 = dict(area_um2=s6["area_um2"], rate_sps=s6["fs_nyq_hz"], energy_pj=s6["energy_pj"], enob=s6["enob"], basis=f"[survey] {s6['first_author']} {s6['year']}")
    for t in (A.T_READ, A.READ_LONG):
        cases[f"published 6-bit, {t * 1e9:.0f} ns read"] = chip("published 6-bit", c6, digs["published today"], rm, t)
    loc = electron_local(convs["as drawn"])
    pooled = dict(convs["as drawn"], electron_local=False)
    for t in (A.T_READ, A.READ_LONG):     # the project's own figure: the electron converters assumed free to serve any line of their block
        cases[f"as drawn, pooled, {t * 1e9:.0f} ns read"] = chip("as drawn, pooled", pooled, digs["as drawn"], rm, t)

    # ---------------------------------------------------------------- report
    print("1. What crosses the analog-digital edge for one token (70B model, 8,192 tokens of conversation)")
    print(f"   ion sum lines converted       {cx['ion_results_per_token'] / 1e6:6.2f} million   ({LINES} per read per group of {A.BUS_TILES} stacks)")
    print(f"   electron value lines converted {cx['electron_results_per_token'] / 1e6:6.2f} million   ({cx['electron_results_per_layer_per_block']:,} per layer in each of {cx['electron_blocks_per_conversation']} blocks)")
    print(f"   inputs turned into pulses       {cx['inputs_per_token'] / 1e6:6.2f} million")
    print(f"   digital operations              {cx['digital_ops_per_token'] / 1e6:6.2f} million")
    print("   The conversation band converts three times as many results as the weight arrays.")

    print("\n2. Published converters (Murmann survey, " + str(sv["rows"]) + " rows with area, >= 5.5 bits, >= 10 MS/s)")
    for key, label in (("smallest_8b", "smallest, >= 7.8 bits, >= 100 MS/s"), ("smallest_7b", "smallest, >= 7 bits"), ("smallest_6b", "smallest, >= 6 bits"),
                       ("cheapest_8b", "least energy, >= 7.8 bits, >= 100 MS/s"), ("cheapest_7b", "least energy, >= 7 bits")):
        r = sv[key]
        print(f"   {label:40s} {r['first_author']:>14s} {r['year']} {r['node_um'] * 1000:4.0f} nm  {r['enob']:4.1f} bits  {r['fs_nyq_hz'] / 1e9:5.2f} GS/s  {r['energy_pj']:5.2f} pJ  {r['area_um2']:7,.0f} um2")
    print(f"   least area per unit of speed at 8 bits: {sv['least_area_per_speed_8b']['um2_per_gsps']:,.0f} um2 per GS/s ({sv['least_area_per_speed_8b']['first_author']} {sv['least_area_per_speed_8b']['year']})")
    print(f"   The design's 150 um2 / 100 MS/s is 1,500 um2 per GS/s: about the same area per speed as the best published, but in a converter ten times smaller.")

    print("\n3. A physical floor for one 8-bit converter at 2 nm class logic, 85 C, 0.5 V full scale")
    print(f"   capacitors {fl['c_dac_ff']:.1f} fF (kT/C at half a step), comparator {fl['c_comparator_ff']:.1f} fF, about {fl['transistors']} transistors")
    print(f"   energy {fl['energy_pj'] * 1000:.0f} fJ (comparator {fl['energy_parts_fj']['comparator']:.0f}, capacitors {fl['energy_parts_fj']['capacitors']:.0f}, logic {fl['energy_parts_fj']['logic']:.0f}); "
          f"the pure thermal bound 8kT*SNR is {fl['thermal_floor_pj'] * 1000:.1f} fJ")
    print(f"   area about {fl['area_um2']:.1f} um2, conversion about {fl['conversion_ns']:.2f} ns")
    print(f"   Its steps are 8-bit, but that sizing leaves {fl['noise_steps']:.2f} of a step of noise, so it is worth {fl['effective_bits']:.1f} effective bits, the measure the survey lists converters by.")
    print(f"   The cases below carry that into the error. For 7.8 effective bits the capacitors and comparator must be {fl['capacitance_times_for_7p8_effective_bits']:.0f} x larger, "
          f"and the comparator alone then takes about {fl['comparator_fj_for_7p8_effective_bits']:.0f} fJ.")
    print(f"   Against the design's assumption: {A.CONV_UM2 / fl['area_um2']:.0f} x the floor's area, {A.E_ADC * 1e12 / fl['energy_pj']:.0f} x its energy. Against the smallest published: "
          f"{k17['area_um2'] / fl['area_um2']:.0f} x the area, {k17['energy_pj'] / fl['energy_pj']:.0f} x the energy.")

    print("\n4. Room for converters")
    print(f"   under one ion stack after everything else: {rm['ion_free_um2_per_stack']:.0f} um2. A block's strip gives {rm['strip_um2_per_stack']:.0f} um2 per stack, of which the input pulse makers take "
          f"{rm['pulse_makers_um2_per_stack']:.0f} um2")
    print(f"   ({A.ROWS * A.STACKS_Y:,} to a block, {PULSE_TRANSISTORS} transistors each, assumed); converters may take half of the {rm['strip_free_um2_per_stack']:.0f} um2 left -> {rm['ion_group_um2']:,.0f} um2 per group of {A.BUS_TILES}")
    print(f"   calibration constants beside the converters ({CAL_BITS} bits per line per layer): {rm['calibration_memory_um2_per_ion_stack']:.0f} um2 per stack of SRAM, "
          f"{rm['calibration_memory_um2_per_ion_stack'] * G['stacks'] / 1e6:.1f} mm2 on the die ({LINES * A.LAYERS * CAL_BITS * GROUPS / 8e6:.0f} MB)")
    print(f"   The project keeps these constants in slow table stacks that read a row in {A.TABLE['read_s'] * 1e6:.1f} us; per token they are needed at "
          f"{SP['conversions_per_token'] * CAL_BITS / 8 * EL['speed']['tokens_per_s_all_streams'] / 1e12:.1f} TB/s. They have to sit in fast memory next to the converters,")
    print("   or the gain and offset have to be folded into the write and the calibration column, which removes them but leaves drift uncorrected.")
    print(f"   {SRAM_MBIT_MM2} Mbit/mm2 is the density of one large memory. A memory of {LINES * A.LAYERS * CAL_BITS:,} bits per group will be less dense: at half that density the constants take "
          f"{2 * rm['calibration_memory_um2_per_ion_stack']:.0f} um2 per stack,")
    print(f"   more than the {rm['ion_free_um2_per_stack']:.0f} um2 free under it.")
    print(f"   under one electron stack: {rm['electron_free_um2_per_stack']:.0f} um2 free, {rm['electron_block_um2'] / 1e6:.3f} mm2 per block")
    print(f"   The electron band as costed: 4 converters per stack serve only that stack's tiles: {loc['converters_serving_a_layer']} converters for {loc['results_per_layer']:,} results per layer "
          f"-> {loc['conversion_ns_per_layer']:,.0f} ns per layer at 10 ns, against {EL['speed']['queries_in_sequence'] * EL['speed']['query_ns']:.0f} ns of analog attention.")
    print("   architecture.py charges one 10 ns conversion per layer. Pooling every converter in a block onto the block's value lines fixes the count.")

    print("\n5-6. The whole chip under each assumption (11 conversations; Cerebras reports 2,100 tokens/s for a 70B model on its CS-3)")
    hdr = f"   {'case':34s} {'conv/group':>10s} {'conv ns':>8s} {'read ns':>8s} {'attn ns':>8s} {'tok/s one':>10s} {'x Cerebras':>10s} {'error %':>8s} {'mJ/token':>9s} {'conv %':>7s} {'W':>6s} {'strip %':>8s}"
    print(hdr)
    for k, c in cases.items():
        pl = c["placement"]
        print(f"   {k:34s} {pl['ion_converters_per_group']:>10d} {pl['ion_conversion_ns_per_read']:>8.0f} {c['read_cycle_ns']:>8.0f} {c['attention_ns_per_layer']:>8.0f} "
              f"{c['tokens_per_s_one_conversation']:>10,.0f} {c['times_cerebras_70b']:>10.1f} {c['error_pct']:>8.1f} {c['mj_per_token']['total']:>9.3f} {c['converter_share_pct']:>7.0f} {c['watts']:>6.1f} {pl['digital_strip_taken_pct']:>8.0f}")
    print("   mJ/token by part (100 ns read):")
    for k, c in cases.items():
        if not k.endswith("100 ns read"): continue
        m = c["mj_per_token"]
        print(f"   {k:34s} arrays {m['analog_arrays']:.3f}  converters {m['converters']:.3f}  calibration {m['calibration_fetch']:.3f}  digital {m['digital']:.3f}  other {m['other']:.3f}")

    pub, pub4 = cases["published today, 100 ns read"], cases["published today, 400 ns read"]
    eng4, fl4 = cases["engineered target, 400 ns read"], cases["physical floor, 400 ns read"]
    print("\nVerdict")
    print(f"   With today's smallest 8-bit converter shared in turn, a group fits {pub['placement']['ion_converters_per_group']} and conversion takes "
          f"{pub['placement']['ion_conversion_ns_per_read']:.0f} ns of each {pub['read_cycle_ns']:.0f} ns read. One conversation runs at {pub['tokens_per_s_one_conversation']:,.0f} tokens/s "
          f"({pub4['tokens_per_s_one_conversation']:,.0f} with the 400 ns read), {pub['times_cerebras_70b']:.1f} x and {pub4['times_cerebras_70b']:.1f} x the fastest published digital result.")
    print(f"   Converters then take {pub['converter_share_pct']:.0f}% of the energy; the whole chip is {pub['mj_per_token']['total']:.2f} mJ per token, {pub['watts']:.0f} W.")
    print(f"   At the engineered target the 400 ns read gives {eng4['tokens_per_s_one_conversation']:,.0f} tokens/s ({eng4['times_cerebras_70b']:.1f} x) at {eng4['mj_per_token']['total']:.2f} mJ; "
          f"at the physical floor {fl4['tokens_per_s_one_conversation']:,.0f} tokens/s ({fl4['times_cerebras_70b']:.1f} x) at {fl4['mj_per_token']['total']:.2f} mJ.")
    d7 = P.E_MAC_7 * G["weights_die"] * 1e3
    print(f"   Against 8-bit digital arithmetic alone at 7 nm ({d7:.1f} mJ per token) that is {d7 / pub['mj_per_token']['total']:.0f} x less with today's converters (100 ns read), "
          f"{d7 / pub4['mj_per_token']['total']:.0f} x with the 400 ns read, {d7 / eng4['mj_per_token']['total']:.0f} x at the target and {d7 / fl4['mj_per_token']['total']:.0f} x at the floor.")
    dr = cases["as drawn, 100 ns read"]; dp = cases["as drawn, pooled, 100 ns read"]
    print(f"   The design as drawn is the weakest case: its electron converters, 4 under each stack, need {dr['attention_ns_per_layer']:,.0f} ns per layer for attention, and one conversation")
    print(f"   runs at {dr['tokens_per_s_one_conversation']:,.0f} tokens/s, not the {dp['tokens_per_s_one_conversation']:,.0f} the project reports. Any of the other choices fixes this by pooling converters per block.")
    print("   The speed advantage survives the converters in every case tried. What sets the speed is the integration time the noise needs,")
    print("   then the conversion, then the hand-overs. The energy advantage over digital arithmetic narrows with today's converters but does not close.")

    print("   Not counted here: the noise of the buffers and amplifiers that sit between the arrays and the converters. Every case takes the error of a result")
    print("   from architecture.py, which holds the cells' own thermal noise and none from that front end. It has not been sized, so the integration time above is a lower bound.")
    out = dict(crossings=cx, survey=sv, floor=fl, room=rm, electron_local=loc, cases=cases, cerebras_tokens_per_s=CEREBRAS_TOK_S)
    json.dump(out, open(os.path.join(HERE, "boundary_results.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
