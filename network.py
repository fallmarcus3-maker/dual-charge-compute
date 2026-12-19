"""Networking the chip: how many chips a model needs, what has to cross between them, and what sets the limits.

Run after architecture.py (it reads architecture.json):   .venv/bin/python network.py
Writes network_results.json.

The rule the design follows: cut the model only where it is narrow. Between two layers a transformer is one list of
`hidden` numbers per token. Weights, column currents (the adder bus) and the conversation memory never leave a chip.
"""
import architecture as A          # first: it caps the maths threads at 2
import json, math, sys, time
import numpy as np

ARCH = json.load(open("architecture.json"))
G, SP, EL = ARCH["geometry"], ARCH["speed"], ARCH["electron"]

LINK = dict(
    short_pj_bit=0.3,      # [paper] UCIe advanced-package target above 16 GT/s (0.25 below); reach about 2 mm
    short_ns=2.0,          # [paper] UCIe latency target, port to port
    long_pj_bit=4.63,      # [paper] measured 112 Gbit/s long-reach transceiver in 5 nm (ISSCC 2023)
    long_ns_per_m=5.0,     # [physics] signals cover about 0.2 m per ns in a board trace or a fibre
    port_gbps=2048.0,      # [paper] one advanced-package module: 64 lanes of 32 Gbit/s on 0.39 mm of die edge (5.2 Tbit/s per mm at 45 um bumps)
    port_edge_mm=0.39,
    port_mm2=0.4,          # [assumed] that edge, 1 mm deep
    short_ports=3,         # left, right, and across to the chip facing this one
    long_ports=1,          # to the next double row, the next slab, or the host
    header_bits=96,        # conversation, position in it, layer, which matrix
    check_bits=32,
    ber=1e-15)             # [assumed] raw errors per bit; a failed check means the list is sent again
GROUP_MAX = 128            # stacks on one sum line: its settling time grows with the square of its length
SLAB_MM, SCRIBE_MM = 215.0, 0.1      # [paper] square cut from a 300 mm wafer by the published wafer-scale processor; [assumed] gap between dies
HEAD = 128

MODELS = [   # name, source, layers, hidden, heads, key/value heads, mlp, vocabulary
    dict(name="Llama 3 70B",    src="paper",   layers=80,  hidden=8192,   heads=64,   kv_heads=8,   mlp=28672,  vocab=128256),
    dict(name="Llama 3.1 405B", src="paper",   layers=126, hidden=16384,  heads=128,  kv_heads=8,   mlp=53248,  vocab=128256),
    dict(name="1 trillion",     src="assumed", layers=130, hidden=24576,  heads=192,  kv_heads=24,  mlp=86016,  vocab=128256),
    dict(name="10 trillion",    src="assumed", layers=320, hidden=49152,  heads=384,  kv_heads=48,  mlp=172032, vocab=128256),
    dict(name="100 trillion",   src="assumed", layers=456, hidden=131072, heads=1024, kv_heads=128, mlp=458752, vocab=128256),
]   # the three "assumed" shapes are the 70B shape made wider and deeper (mlp = 3.5 x hidden, one key/value head per 8 heads)

TABLE_STACKS = ARCH["modules"]["table"]["stacks"]
USABLE = G["weights_die"] - TABLE_STACKS * G["weights_stack"]              # weights one chip can hold beside its own tables
E_WORKING = A.E_STACKS_X * A.E_STACKS_Y - A.E_SPARE                        # working electron stacks per block
E_BLOCKS = A.E_BLOCKS_X * A.E_BLOCKS_Y
ROWS_BLOCK = E_WORKING * A.E_LAYERS                                        # tile layers per block; each holds 256 tokens for one head of one layer
T_READ = SP["read_ns"] * 1e-9
T_QUERY = EL["speed"]["query_ns"] * 1e-9
E_PER_WEIGHT = (SP["buffer_mj_per_token"] + SP["cell_mj_per_token"]) * 1e-3 / G["weights_die"]     # J per weight read: its share of a column buffer, and the cell


def groups(n_in):
    """Sum-line groups one result is spread over: each group is converted once, then the groups are added as numbers."""
    return math.ceil(math.ceil(n_in / A.ROWS) / GROUP_MAX)


def matrices(m):
    """(name, inputs, outputs, how many per layer) for one layer, in the order they are read."""
    d, kv, mlp = m["hidden"], m["kv_heads"] * HEAD, m["mlp"]
    return [("query", d, d, 1), ("key and value", d, kv, 2), ("attention out", d, d, 1), ("mlp gate and up", d, mlp, 2), ("mlp down", mlp, d, 1)]


def reads(m):
    """The four reads of a layer, the stacks each needs at once (one tile per stack), and the passes it takes on one chip."""
    d, kv, mlp = m["hidden"], m["kv_heads"] * HEAD, m["mlp"]
    t = lambda i, o: math.ceil(i / A.ROWS) * math.ceil(o / A.ROWS)
    sets = [("query, key, value", t(d, d) + 2 * t(d, kv)), ("attention out", t(d, d)), ("mlp gate and up", 2 * t(d, mlp)), ("mlp down", t(mlp, d))]
    return [(n, s, math.ceil(s / (G["stacks"] - TABLE_STACKS))) for n, s in sets]


def size(m, contexts=(8192, 131072)):
    d, L, mlp = m["hidden"], m["layers"], m["mlp"]
    per_layer = sum(i * o * n for _, i, o, n in matrices(m))
    total = L * per_layer + 2 * m["vocab"] * d
    chips = math.ceil(total / USABLE)
    lc = L / chips                                                       # layers per chip
    # a read never spreads over chips: a matrix that needs more stacks at once than a chip has is read in passes
    rd = reads(m); passes = sum(p for _, _, p in rd); widest = max(s for _, s, _ in rd)
    # conversation memory: token rows on a chip / rows one token needs there
    rows_per_token_chip = m["kv_heads"] * (math.ceil(lc) if lc >= 1 else lc)   # a layer wider than a chip spreads its heads over its chips
    tok_block = max(1, int(ROWS_BLOCK / rows_per_token_chip)) * A.E_ROWS
    tokens = tok_block * E_BLOCKS
    # time
    q_seq = m["heads"] // m["kv_heads"]
    t_attn = A.E_T_WRITE + q_seq * T_QUERY + A.T_ADC
    t_layer = passes * T_READ + t_attn
    bits = d * 8 + LINK["header_bits"] + LINK["check_bits"]
    wide_bits = mlp * 8 + LINK["header_bits"] + LINK["check_bits"]
    t_hop = LINK["short_ns"] * 1e-9 + bits / (LINK["port_gbps"] * 1e9)
    t_wide = LINK["short_ns"] * 1e-9 + wide_bits / (LINK["port_gbps"] * 1e9)
    hops = chips                                                          # along the chain, and the chosen token back to the start
    inside = max(0, chips - L)                                            # cuts that fall inside a layer, where the list is mlp-wide
    t_hops = (hops - inside) * t_hop + inside * t_wide
    t_token = L * t_layer + t_hops
    in_flight = passes * L // A.LAYERS                                    # tokens in the pipe before one stack is asked for two reads at once
    prompt_rate = min(in_flight / t_token, LINK["port_gbps"] * 1e9 / (wide_bits if inside else bits))
    # energy per token
    conv = L * sum(o * n * groups(i) for _, i, o, n in matrices(m)) + m["vocab"] * groups(d) + d
    e_ion = total * E_PER_WEIGHT + conv * (A.E_ADC + A.E_BUS_AMP)
    e_link = ((hops - inside) * bits + inside * wide_bits) * LINK["short_pj_bit"] * 1e-12
    out = dict(name=m["name"], source=m["src"], layers=L, hidden=d, weights=total, weights_per_layer=per_layer, chips=chips, layers_per_chip=lc,
               reads_per_layer=passes, reads=[dict(name=n, stacks=s_, passes=p) for n, s_, p in rd], stacks_in_widest_read=widest, conversation_tokens=tokens,
               queries_in_sequence=q_seq, layer_ns=t_layer * 1e9, hop_ns=t_hop * 1e9, hops=hops, hops_inside_a_layer=inside, hops_share_of_time_pct=t_hops / t_token * 100,
               token_us=t_token * 1e6, tokens_per_s_one_conversation=1 / t_token, tokens_in_flight_max=in_flight, prompt_tokens_per_s=prompt_rate,
               bits_per_hop=bits, bits_one_layer_of_weights=per_layer * math.log2(A.LEVELS),
               link_gbps_at_prompt_rate=prompt_rate * (wide_bits if inside else bits) / 1e9,
               conversions_per_token=conv, ion_mj=e_ion * 1e3, link_mj=e_link * 1e3,
               sum_line_groups=dict(hidden_inputs=groups(d), mlp_inputs=groups(mlp)),
               slabs=chips / slab()["chips"], reload_hours=ARCH["heat"]["reload_hours_at_budget"], reload_kw_all_at_once=chips * A.HEAT_BUDGET / 1e3,
               copy_memory_gb_per_chip=EL["refresh"]["copy_gb_per_8192_tokens"] * EL["capacity"]["tokens_on_die"] / 8192, at={})
    for ctx in contexts:
        queries = L * m["heads"]
        blocks = math.ceil(ctx / tok_block)
        e_att = queries * (ctx * A.E_ROW_ENERGY + (HEAD + 1) * A.E_RAMP["passes"] * blocks * A.E_ADC)
        conversations = tokens // ctx
        running = min(conversations, in_flight)
        e = e_ion + e_att + e_link
        rate = running / t_token
        link_bits = rate * e_link / (LINK["short_pj_bit"] * 1e-12)
        out["at"][ctx] = dict(conversations=conversations, attention_mj=e_att * 1e3, total_mj=e * 1e3, tokens_per_s_all=rate, watts=rate * e,
                              watts_per_chip=rate * e / chips, link_w=rate * e_link,
                              hours_between_link_errors=(1 / (link_bits * LINK["ber"]) / 3600) if rate else None)
    return out


def slab():
    w, h = ARCH["electron"]["geometry"]["die_with_memory_mm"]
    nx, ny = int(SLAB_MM // (w + SCRIBE_MM)), int(SLAB_MM // (h + SCRIBE_MM))
    return dict(side_mm=SLAB_MM, chips_x=nx, chips_y=ny, chips=nx * ny, weights=nx * ny * USABLE, double_rows=ny // 2,
                chips_per_double_row=2 * nx, weights_per_double_row=2 * nx * USABLE)


def chip_changes():
    ports = LINK["short_ports"] + LINK["long_ports"]
    rc = lambda n: (n * G["stack_pitch_um"][1]) ** 2 * A.SUM_LINE["ohm_per_um"] * A.SUM_LINE["ff_per_um"] * 1e-15 * 1e9
    return dict(ports=ports, port_area_mm2=ports * LINK["port_mm2"], digital_band_mm2=ARCH["context"]["digital_band_mm2"],
                port_share_of_digital_band_pct=ports * LINK["port_mm2"] / ARCH["context"]["digital_band_mm2"] * 100,
                port_w_at_full_rate=LINK["port_gbps"] * 1e9 * LINK["short_pj_bit"] * 1e-12,
                long_hop_ns_per_m=LINK["long_ns_per_m"], long_hop_pj_bit=LINK["long_pj_bit"],
                sum_line_settle_ns={n: rc(n) for n in (32, 112, GROUP_MAX, 384)}, group_max_stacks=GROUP_MAX, group_max_inputs=GROUP_MAX * A.ROWS,
                usable_weights_per_chip=USABLE, token_rows_per_chip=ROWS_BLOCK * E_BLOCKS * A.E_ROWS,
                widest_hidden_4_reads=int(A.ROWS * math.sqrt((G["stacks"] - TABLE_STACKS) / 7)),       # mlp gate and up together: 7 x (hidden / 256)^2 stacks
                widest_hidden_5_reads=int(A.ROWS * math.sqrt((G["stacks"] - TABLE_STACKS) / 3.5)))     # gate, then up


def depth(sigma, depths=(1, 20, 80, 126, 320, 456, 912), d=256, alpha=0.3, trials=3):
    """Does the error of each matrix result pile up with depth? A stack of random layers of the transformer's shape
    (normalise, widen 3.5 times, activate, narrow, add to the stream), run twice on the same inputs: once exact, once with
    every matrix result off by `sigma` of its typical size. Returns how far apart the two streams end, as a share of the stream.
    Random layers, not a trained model: it shows whether errors compound, not whether a model's answers survive."""
    mlp = int(3.5 * d)
    norm = lambda v: v / np.sqrt((v ** 2).mean(1, keepdims=True))
    act = lambda v: v / (1 + np.exp(-v))
    res = {}
    for L in depths:
        dev = []
        for s in range(trials):
            r, nz = np.random.default_rng(10 + s), np.random.default_rng(500 + s)
            x = r.standard_normal((48, d)); y = x.copy()
            noisy = lambda o: o + sigma * np.sqrt((o ** 2).mean()) * nz.standard_normal(o.shape)
            for _ in range(L):
                W1 = r.standard_normal((d, mlp)) / math.sqrt(d); W2 = r.standard_normal((mlp, d)) / math.sqrt(mlp) * alpha
                x = x + act(norm(x) @ W1) @ W2
                y = y + noisy(act(noisy(norm(y) @ W1)) @ W2)
            dev.append(float(np.sqrt(((norm(y) - norm(x)) ** 2).mean())))
        res[L] = float(np.mean(dev))
    return res


def main():
    t0 = time.time()
    sl, ch = slab(), chip_changes()
    sizes = [size(m) for m in MODELS]
    print("What one chip brings")
    print(f"   weights it can hold beside its own tables      {ch['usable_weights_per_chip'] / 1e9:.2f} billion")
    print(f"   token rows of conversation memory               {ch['token_rows_per_chip'] / 1e6:.1f} million (one row = one token, one head, one layer)")
    print(f"   link ports                                      {LINK['short_ports']} short + {LINK['long_ports']} long, {LINK['port_gbps']:.0f} Gbit/s each, "
          f"{LINK['port_edge_mm']} mm of die edge each, {ch['port_area_mm2']:.1f} mm2 in all = {ch['port_share_of_digital_band_pct']:.0f}% of the digital band")
    print(f"   widest model one chip reads in 4 reads a layer  hidden {ch['widest_hidden_4_reads']:,} (5 reads: {ch['widest_hidden_5_reads']:,}); wider ones take more passes")
    print(f"   a port running flat out                         {ch['port_w_at_full_rate']:.2f} W")
    print("   sum line settling time by length                " + ", ".join(f"{n} stacks {t:.1f} ns" for n, t in ch["sum_line_settle_ns"].items())
          + f"   -> at most {GROUP_MAX} stacks ({ch['group_max_inputs']:,} inputs) per line")
    print(f"\nOne slab ({sl['side_mm']:.0f} mm square of an uncut wafer): {sl['chips_x']} x {sl['chips_y']} = {sl['chips']} chips, "
          f"{sl['weights'] / 1e12:.1f} trillion weights; one double row = {sl['chips_per_double_row']} chips, {sl['weights_per_double_row'] / 1e12:.2f} trillion")
    print("\nModels")
    hdr = f"   {'model':<16}{'weights':>9}{'chips':>7}{'layers':>8}{'per chip':>9}{'reads':>7}{'tok/s one':>11}{'memory, tokens':>16}{'hops':>7}{'hop ns':>8}{'hop time %':>11}{'bits/hop':>10}"
    print(hdr)
    for s in sizes:
        w = f"{s['weights'] / 1e9:.0f} B" if s["weights"] < 1e12 else f"{s['weights'] / 1e12:.1f} T"
        print(f"   {s['name']:<16}{w:>9}{s['chips']:>7}{s['layers']:>8}{s['layers_per_chip']:>9.2f}{s['reads_per_layer']:>7}{s['tokens_per_s_one_conversation']:>11,.0f}"
              f"{s['conversation_tokens']:>16,}{s['hops']:>7,}{s['hop_ns']:>8.0f}{s['hops_share_of_time_pct']:>11.2f}{s['bits_per_hop']:>10,}")
    for ctx in (8192, 131072):
        print(f"\n   with conversations of {ctx:,} tokens")
        print(f"   {'model':<16}{'conversations':>14}{'tok/s all':>11}{'mJ/token':>10}{'weights':>9}{'attention':>10}{'links':>9}{'watts':>8}{'W/chip':>8}")
        for s in sizes:
            a = s["at"][ctx]
            print(f"   {s['name']:<16}{a['conversations']:>14,}{a['tokens_per_s_all']:>11,.0f}{a['total_mj']:>10.2f}{s['ion_mj']:>9.2f}{a['attention_mj']:>10.2f}"
                  f"{s['link_mj']:>9.5f}{a['watts']:>8.1f}{a['watts_per_chip']:>8.2f}")
    print("\n   wide models")
    for s in sizes:
        print(f"   {s['name']:<16}hidden {s['hidden']:>7,}: sum-line groups per result {s['sum_line_groups']['hidden_inputs']} (hidden-wide inputs), "
              f"{s['sum_line_groups']['mlp_inputs']} (mlp-wide inputs); widest read needs {s['stacks_in_widest_read']:,} stacks at once, {s['reads_per_layer']} reads a layer; "
              f"reading a prompt {s['prompt_tokens_per_s']:,.0f} tokens/s, {s['link_gbps_at_prompt_rate']:.0f} Gbit/s on the busiest link")
    print("\n   what a wrong cut would cost: one list between layers is "
          + ", ".join(f"{s['bits_per_hop'] / 1e3:.0f} kbit ({s['name']})" for s in sizes[:3])
          + f"; one layer of weights is {sizes[0]['bits_one_layer_of_weights'] / 1e9:.1f} to {sizes[2]['bits_one_layer_of_weights'] / 1e9:.0f} Gbit")
    print("\n   reload: every chip writes its own weights, "
          + f"{sizes[0]['reload_hours']:.1f} hours whatever the size of the system; all at once that is "
          + ", ".join(f"{s['reload_kw_all_at_once']:.1f} kW ({s['name']})" for s in sizes))
    a = sizes[1]["at"][8192]
    print(f"\n   link errors at 1 in 10^15 bits: one every {a['hours_between_link_errors']:.0f} hours ({sizes[1]['name']}), "
          f"{sizes[3]['at'][8192]['hours_between_link_errors']:.1f} hours ({sizes[3]['name']}); each list carries a check and is sent again")
    print(f"   between slabs or boards: {LINK['long_pj_bit']} pJ per bit, {LINK['long_ns_per_m']:.0f} ns per metre")
    rows = ARCH["modules"].get("sim", {}).get("bus", {}).get("rows", {})                 # measured in modules.py
    sigma = round(rows.get("adder bus, 8 reference columns", 8.4) / 100, 4)
    dp = {str(sg): depth(sg) for sg in (sigma, round(rows.get("adder bus: currents added first, one 8-bit conversion", 11.2) / 100, 4))}
    print(f"\nDoes the error pile up with depth? Random layers, every matrix result off by a share of its typical size ({time.time() - t0:.0f} s)")
    print("   layers:            " + "".join(f"{L:>8}" for L in dp[str(sigma)]))
    for sg, r in dp.items():
        print(f"   {float(sg) * 100:>4.1f}% per result:  " + "".join(f"{v * 100:>7.1f}%" for v in r.values()) + "   (how far the stream ends from the exact one)")
    r = dp[str(sigma)]
    print(f"   per-result error that keeps 320 layers where 80 are today: {sigma * r[80] / r[320] * 100:.1f}%   (modules.py: 7.0% at a 200 ns read, 6.1% at 400 ns)")
    json.dump(dict(link=LINK, chip=ch, slab=sl, models=sizes, depth=dp), open("network_results.json", "w"), indent=1)


if __name__ == "__main__":
    main()
