# Dual charge compute: an inference chip that reads its weights in place

**Marcus A. Fall** · 19 December 2026 · a design study offered for criticism at [github.com/fallmarcus3-maker/dual-charge-compute](https://github.com/fallmarcus3-maker/dual-charge-compute)

## Abstract

Running a large language model is mostly reading: every token reads every weight once. Conventional memory makes a read expensive. Working memory drains a capacitor to read it and must then refill it, and every value must travel to a separate arithmetic unit. This paper describes a chip in which each weight is the number of oxygen ions in a 60 nm oxide cell and is read by passing a small current through the cell. The ions do not move, so nothing is refilled, and the current that comes out is already the weight multiplied by the input. A second array stores the conversation as electrons and computes attention the same way. In simulation built on published device measurements, one 95.5 mm² die holds 70.9 billion weights and runs a 70-billion-weight model at about 8,600 tokens per second per conversation, for about 0.1 mJ per token in its analog parts. Each matrix result is off by about 8%, a level set by thermal noise and by the counting of ions. Writing needs 400 °C and hours, so this is an inference chip. Nothing has been built, and the design rests on extrapolations that may not hold. The paper derives the limits that physics sets, lists what only a physical build can settle, and is offered for criticism: every number comes from a script that anyone can rerun and change, and corrections are logged in public.

## 1 Overview

**A conventional read empties the store.** Working memory (DRAM) keeps each bit as charge on a tiny capacitor behind one transistor: in effect a battery. In one published circuit model the capacitor is 24 fF charged to 1.2 V, a signal of about 90,000 electrons [@lee2017]. To read the bit the transistor opens and the charge spills onto a wire. A sense amplifier detects the small voltage step and must then push the charge back, because the read emptied the cell [@zhang2016]. The charge also leaks, so every cell is rewritten every 64 ms whether it is used or not [@liu2012]. The value then travels to a separate arithmetic unit, and the trip costs more than the arithmetic: at 45 nm an 8-bit multiplication takes 0.2 pJ, while fetching one word takes 100 pJ from a 1 MB cache and 1,300 to 2,600 pJ from DRAM [@horowitz2014]. A language model reads all of its weights for every token it produces, so memory traffic, not arithmetic, sets its speed [@pope2023].

**This design reads through the store.** Each weight is the number of oxygen ions in a pillar of tantalum oxide, and that number sets how well the pillar conducts [@li2025]. The cell is an electrochemical memory: a thin-film battery whose state of charge is read as the resistance of one electrode [@fuller2017; @talin2023]. To read it, 0.2 V is put across the pillar and the current that comes out is measured. By Ohm's law that current is the stored conductance times the applied voltage, which is the weight times the input, so the read is the multiplication. The currents of all cells on one column wire add by Kirchhoff's law, so one wire delivers a whole row of a matrix product [@burr2017; @sebastian2020]. The ions sit in the oxide and are frozen at the operating temperature of 85 °C. The read moves none of the stored charge, so there is nothing to restore and nothing to refresh.

The conversation is held the same way in a second array. Each number is a packet of electrons on the gate of a transistor, and reading it passes a current through that transistor without touching the gate [@somasekhar2009]. Attention is computed inside these arrays, following a circuit proposed by Leroux et al. [@leroux2025].

**The price is the write.** Moving ions needs the cell heated to 400 °C and takes 0.8 ms per step; reloading a whole chip takes about 1.9 hours. The energy barrier that makes the write slow is the same one that keeps the weights in place for years. A chip that reads in 100 ns and writes in hours is of no use for training, where weights change constantly. It fits inference, where weights change only when a new model is loaded. The design optimises for the read and gives up the write: it is an inference chip.

**What is new here, and what is not.** Computing inside resistive memory arrays, electrochemical cells as analog memory and attention computed in memory are established lines of work by others, cited throughout. This paper combines them into one concrete design with numbers attached, so that the combination can be checked and attacked. It reports no result beyond simulation.

::figure read | A conventional memory cell is read by emptying it and must then be refilled. The ion cell is read by passing a current through it, and the stored ions stay where they are. Values for the conventional cell from [@lee2017; @liu2012].

| | Working memory (DRAM) | Ion cell: weights | Electron cell: conversation |
|---|---|---|---|
| What is stored | about 90,000 electrons on a capacitor | about 12,000 mobile ions in an oxide pillar | about 1,600 electrons on a transistor gate |
| How it is read | the charge spills onto a wire | current passes through the pillar | current passes through the transistor |
| After a read | must be written back | nothing | nothing |
| Holds for | 64 ms between refreshes | years at 85 °C (extrapolated) | about 1 s; refreshed every 0.34 s |
| Values per cell | 2 | 16 | 32 |
| Time to write | nanoseconds | 0.8 ms per step, at 400 °C | 10 ns |
| A read also computes | nothing | weight × input, summed along a wire | key × query, summed along a wire |

## 2 Architecture

::figure scale | The same block repeats at every scale. More ion blocks hold a larger model, more electron blocks hold longer conversations, and more chips hold models that do not fit on one.

**Cell.** Cells sit on a 60 nm pitch. A vertical pillar of tantalum oxide 16 nm across is the channel. Around it are a 5 nm shell of yttria-stabilised zirconia, which passes oxygen ions only when hot, a tantalum reservoir ring, a 4 nm silicon oxide barrier and the gate line. The materials are those of Li et al., who showed 100 analog states at 400 °C in a device 500 µm × 1750 µm [@li2025]. Related cells have shown 50 to 1,000 states and write pulses as short as 5 ns [@fuller2019; @vandeburgt2017; @tang2018; @onen2022]. Here a cell holds 16 levels between 2.5 and 100 nS, set by about 12,000 mobile ions. A weight is the cell's conductance minus that of a reference column, so one cell holds a signed weight.

**Stack and block.** A tile layer has 256 rows and 265 columns: 256 of weights, 8 of references, 1 for calibration. Eight layers are stacked over the circuits that serve them, with a heater and a thermal barrier beneath. One stack is 19.6 × 17.5 µm and holds 524,288 weights. Stacking memory layers is production practice in flash memory, now at 280 layers [@jung2024], made by etching through all layers at once [@tanaka2007]; eight-layer resistive arrays have run neural networks [@lin2020; @huo2022]. A block is 16 × 16 stacks and a strip of logic. The ion part of the die holds 70.9 billion weights in 72.9 mm². The same weights at 4 bits each in 2 nm conventional memory, at the 38.1 Mbit/mm² published for it [@chang2025], would need about 7,400 mm².

**Three modules.** Cells are arranged for three jobs, each tested (section 4).

- *Adder bus.* The column wires of up to 128 stacks that hold parts of the same matrix row are joined, and their summed current is converted to a number once. Earlier designs convert at every array, and converters then take most of the power: 58% of a tile in ISAAC [@shafiee2016]. Adding in analog before converting follows CASCADE and TIMELY, the closest earlier work [@chou2019; @li2020timely; @cao2022]. It cuts conversions per token from 279 million to 6.85 million.
- *Reference columns.* Every column is read against the average of 8 reference columns in the same tile. Offsets and drift common to the tile cancel, and averaging removes most of the reference's own noise.
- *Table stacks.* 517 stacks are used as 8-level read-only memory for the chip's own calibration and trim tables: 90 MB in 0.17 mm², against 19 mm² as 2 nm memory.

**Electron band.** A 20 mm² band of two-transistor cells holds keys and values for 92,160 tokens: 11 conversations of 8,192 tokens for a 70-billion-weight model. Each cell stores about 1,600 electrons on 0.5 fF, in 32 levels, written in 10 ns. Oxide-semiconductor cells of this kind have shown retention above 400 s [@belmonte2020] and 3 bits per cell with 7,000 s retention at 85 °C [@hu2022]. Attention [@vaswani2017] is done in three steps inside the arrays. The query drives the key array and each token's score collects on a capacitor. A shared falling ramp turns each score into an on-time proportional to its exponential. The value array then conducts for those times, and a column collects the weighted sum. Leroux et al. simulated this circuit with 3-bit cells and 1,024 tokens [@leroux2025]; the design here uses 32 levels, 8,192 tokens and the 8 shared key heads of Llama 3 [@ainslie2023; @llama3]. The ramp covers a fixed range, so the model must keep its attention scores bounded, as query-key normalisation does [@henry2020; @loshchilov2025].

**Digital band and life cycle.** A 2 mm band of ordinary logic holds a small processor core, normalisation, sampling, link ports and control. A copy of each conversation in ordinary memory (0.84 GB per 8,192 tokens) refreshes the electron cells every 0.34 s. To load a model, heaters bring about 1,800 stacks at a time to 400 °C within a 200 W budget, and each cell is stepped and checked until it reads its target level. The chip then runs at 85 °C.

**Many chips.** A model is cut only between its layers, so one list of numbers per token crosses from chip to chip: 65,664 bits for a model 8,192 wide. Each chip has four ports of 2,048 Gbit/s, each one advanced-package link module of 64 lanes at 32 Gbit/s [@dassharma2024]. Chips sit in two facing rows, or stay joined on an uncut slab of wafer as in wafer-scale processors [@lie2022; @rocki2020]; longer hops use a serial link at 4.63 pJ per bit [@park2023].

## 3 Limits set by physics

Each limit below is a formula evaluated with the design's own numbers, in [limits.py](https://dual-charge-compute.vercel.app/files/limits.py.html). The formulas are textbook physics. The numbers put into them are this design's choices, and a wrong choice changes the conclusion.

**Thermal noise sets energy per weight.** A conductance G at temperature T carries a noise current of spectral density 4kTG [@johnson1928; @nyquist1928]. Over a read of length t at voltage V, with R reference columns, the energy that one weight must dissipate for a result with relative thermal error ε is

```math
E_{\text{weight}} = \bar{G}\,V^{2}\,t \;\ge\; \frac{2kT\,(1+1/R)\,(\bar{G}/\sigma_G)^{2}}{\varepsilon^{2}} \;\approx\; \frac{15.5\,kT}{\varepsilon^{2}}
```

where Ḡ and σ_G are the mean and spread of the stored conductances (their ratio is 2.63 here). The design spends 1.8 × 10⁻¹⁷ J per weight per read, about 3,700 kT, and gets 6.5%. An error of 1% would cost 42 times more and 0.1% another 100 times more. For scale, erasing one bit costs at least kT ln 2 [@landauer1961]. This is the general law of analog computing: each extra bit of precision costs four times the energy, so analog wins only below about 8 bits [@murmann2021; @sarpeshkar1998]. Inside the design the dial is read time: 200 ns gives 4.6% and 400 ns gives 3.2%.

**Counting ions sets levels per cell.** A level is a number of ions, and a count of N scatters by √N. With m standard deviations between neighbouring levels,

```math
L \;\le\; 1 + \frac{\sqrt{N}}{m}
```

With N = 12,064 and 16 levels, m is 7.3. Ions fill the volume of the pillar, so halving the pitch quarters N and halves the levels: 30 levels at 120 nm, 16 at 60 nm, 8 at 30 nm, 4 at 15 nm. Stored bits per area still rise as cells shrink, but each result gets noisier. Charge stored on a surface runs out sooner: a 20 nm flash cell holds about 200 electrons, the ion cell about 8,000 ions.

**One barrier sets both write time and holding time.** Ions hop at a rate proportional to exp(−E/kT), so

```math
\frac{\tau(T_{\text{hold}})}{\tau(T_{\text{write}})} \;=\; \exp\!\left[\frac{E}{k}\left(\frac{1}{T_{\text{hold}}}-\frac{1}{T_{\text{write}}}\right)\right]
```

Oxygen-ion conduction in this zirconia has a barrier of about 1.1 to 1.2 eV below 570 °C [@ahamer2017], and 1.2 eV was measured for the gate current of a similar cell [@kim2023]. With 1.1 eV, ions move 17 million times slower at 85 °C than at 400 °C. The worst loss published at 400 °C, 10% of an end state in 24 hours [@li2025], then becomes half a level in about 15,000 years. The exponent is steep: 0.8 eV would give 160 years and 0.6 eV only 8. A cell cannot both write fast when cool and hold for years. Lithium and fast proton cells, with lower barriers, write in nanoseconds and lose their state in seconds to hours at 85 °C (section 4).

**Wires set tile size and force conductance down.** The share of a column's signal lost in line resistance is, to first order,

```math
\frac{\Delta I}{I} \;\approx\; \tfrac{2}{3}\; r\,\bar{G}\;N_{\text{rows}}\,N_{\text{cols}}
```

with r the resistance of one cell-length of wire: 8.3 Ω for a 30 nm tungsten line at an assumed 25 µΩ·cm. Measured tungsten wires 27 nm wide show about 14 µΩ·cm [@choi2013], against 5.3 in bulk [@gall2016], so the assumption is cautious. The loss is 1.9% for a 256 × 256 tile, 7.5% at 512 and 30% at 1,024. The largest tile that loses 5% is 419 on a side. At the conductance of the published cell, 20 to 800 µS, 99% of the signal would be lost, which is the general case against high-conductance cells in large arrays [@xiao2020]. Hence nanosiemens. Lower conductance in turn means fewer electrons per read and more thermal noise. A top conductance of 100 nS balances the two: 1 µS loses 19% in the wires, and 10 nS triples the thermal error.

**Converters.** The design budgets 1.9 pJ for an 8-bit conversion. A fit to published converters gives 0.9 pJ [@murmann2021], so the energy is plausible; the thermal floor is several hundred times lower. The size is not established: the design assumes 150 µm², while the smallest published converters are 313 µm² at 6.2 effective bits [@yonar2023] and 1,600 µm² at 8.0 [@kull2017], both taken from the standard survey [@murmannsurvey]. Both are more than ten times faster than the assumed one, so a few of them can serve all 258 sum lines of a group in turn. In this model the design survives the swap, at the price of a hold-and-switch circuit that is untested.

| Converter under each group of 32 stacks | Area | How many fit | Conversion time per read | Tokens per second | Error of one result |
|---|---|---|---|---|---|
| Assumed in the design | 150 µm² | 16 | 170 ns | 8,634 | 8.4% |
| Published, 5 nm, 6.2 effective bits [@yonar2023] | 313 µm² | 10 | 21 ns | 14,689 | 9.5% |
| Published, 14 nm, 8.0 effective bits [@kull2017] | 1,600 µm² | 2 | 86 ns | 11,243 | 8.4% |

**Stored charge.** A capacitor C holds a voltage only to within √(kT/C): 3.1 mV on 0.5 fF at 85 °C, 0.63% of the 0.5 V swing. That allows 39 levels at four standard deviations; the design uses 32. The assumed leak of 3 × 10⁻¹⁸ A removes 19 electrons per second, half a level in 1.3 s.

**Speed.** A layer needs four matrix reads in sequence, 270 ns each (100 ns of integration, 170 ns of conversion), and 368 ns of attention: 1.45 µs per layer and 116 µs per token for 80 layers. With a converter on every line the layer would take 0.81 µs, 15,500 tokens per second. The integration time cannot shrink without raising the thermal error.

**Links.** One hop moves 65,664 bits in 32 ns for about 20 nJ at the 0.3 pJ per bit assumed here; 0.25 pJ per bit and under 2 ns of latency are published for these links [@dassharma2024]. That is thousands of times less than the time and energy of a token. Links begin to matter only when a model's layers are so wide that one matrix needs many passes.

**Against digital arithmetic.** A 70-billion-weight model needs 70.6 billion multiply-adds per token. At 45 nm, 0.23 pJ each makes 16 mJ per token before any memory is touched [@horowitz2014]. The analog reads take 0.056 mJ, or 0.8 fJ per multiply-add, in line with the few femtojoules that mixed-signal circuits can reach at 4 bits [@murmann2021]. Built analog chips with millions of cells report 9.8 and 12.4 trillion operations per joule [@legallo2023; @ambrogio2023], and another runs several kinds of network on resistive cells [@wan2022]. The figure here leaves out the digital band, clocks and input drivers and is not comparable until those are designed.

## 4 What simulation shows

All results come from the scripts on the [companion site](https://dual-charge-compute.vercel.app/files/). They model cells, wires, thermal noise, converters and write scatter; they are not circuit-level. Every result is a simulation of a model we chose, not a measurement.

**The error of one matrix result is 8.4%.** Its parts are thermal noise 6.5%, scatter in the stored ions 4.8%, wire resistance left after calibration 1.5% and the 8-bit converter 1.2%, which combine to 8.3%. Rounding the weights themselves to 16 levels changes a result by a further 9.6%; that belongs to any 4-bit model, and large language models rounded to 4 bits lose little [@frantar2023; @lin2024].

::chart error | Joining currents before converting leaves the error unchanged while cutting conversions 41-fold. Eight reference columns, and then a longer read, lower it.

**Small networks keep their accuracy.** A 1,024 → 512 → 10 classifier scores 98.2% in software and 97.9 to 98.3% on the simulated chip in every variant; the test is too easy to tell the variants apart. A four-tile chip of 136,192 weights, with its wires solved as a resistor network, scores 96.2% when fresh and 96.3% after ten simulated years at 85 °C without a refresh; a second model loaded over the first scores 96.5%. The same area of 2 nm memory holds fewer weights and scores 93.6%.

**Error grows slowly with depth.** In stacks of random layers, the output drifts from the exact one by 8.5% after 20 layers, 13.8% after 80 and 15.8% after 126, about 2.7 points per doubling. A 320-layer model would need 6% per result, a 400 ns read, to end where 80 layers end today. Random layers are not a trained model. For real language models the nearest evidence is that models of 1 and 4 billion weights lose 8 to 10 points of benchmark accuracy under analog noise and 4 to 5 after retraining with noise [@buchel2025], a method established on smaller networks [@joshi2020; @spoon2021; @rasch2023]. No one has tested a 70-billion-weight model.

::chart depth | How far the output of a stack of random layers ends from the exact output, for two levels of error per matrix result. Dashed lines mark the depth of three models.

**In this model, larger models need more chips rather than new parts.**

| Model | Chips | Tokens per second, one conversation | Conversations at once | Analog energy per token | Analog power | Time spent in links |
|---|---|---|---|---|---|---|
| Llama 3, 70 billion weights [@llama3] | 1 | 8,631 | 11 | 0.10 mJ | 9.6 W | 0.03% |
| Llama 3.1, 405 billion | 6 | 4,412 | 41 | 0.33 mJ | 59 W | 0.17% |
| 1 trillion (assumed shape) | 15 | 5,272 | 30 | 0.75 mJ | 118 W | 0.78% |
| 10 trillion (assumed shape) | 140 | 1,734 | 48 | 6.8 mJ | 564 W | 4.7% |
| 100 trillion (assumed shape) | 1,416 | 188 | 172 | 65 mJ | 2,085 W | 37% |

A slab 215 mm square holds 468 chips and 33 trillion weights. The last row is the limit case: layers are so wide that each matrix needs many passes.

**Module ideas: three kept, five dropped.**

| Idea | Verdict | Reason found in test |
|---|---|---|
| Adder bus | Kept | 41 times fewer conversions, same error |
| Eight reference columns | Kept | error 11.2% → 8.4% for 3% more cells |
| Table stacks | Kept | 90 MB of tables in 0.17 mm² |
| Logic gates and adders made of cells | Dropped | a 3-input gate needs a 3.5 ns read; a logic gate takes about 10 ps |
| Exact sums, one bit at a time | Dropped | 56 times slower, 4 cells per weight |
| Residue arithmetic [@demirkiran2024] | Dropped | at this error a small slip wraps round into a large one |
| Two cells per weight, coarse and fine | Dropped | halves the weights on the die; the test network did not improve |
| A checksum column per tile | Dropped | a direct self-test finds the same faults in 6.6 ms per stack |

**Which ion.** Six published cells were put through the same architecture; the four whose papers were re-read for this paper are listed. The choice follows from the barrier and wire limits of section 3.

| Cell as published | Levels | Conductance | Holds at 85 °C | Signal lost in wires |
|---|---|---|---|---|
| Lithium in MoS₂ [@levit2025] | 20 | 2.5 to 4.5 nS | 3 minutes | 0.4% |
| Protons in tungsten oxide, glass electrolyte [@onen2022] | 64 | 11 to 234 nS | 10 seconds | 2.9% |
| Protons in tungsten oxide, zirconia electrolyte [@cui2023] | 64 | 1 to 20 nS | years | 0.5% |
| Oxygen in tantalum oxide, zirconia electrolyte [@li2025] | 100 | 20 to 800 µS | years | 99% |

The design takes the oxygen cell for its barrier and scales it down until it conducts nanosiemens. The proton cell on zirconia is the alternative; its retention at 85 °C rests on the same extrapolation. A review of the field notes that fast writing and long retention have not been shown together [@kwak2024].

**Levels.** A network trained for 8 or 16 levels per weight scores 96.3% and 96.1% on the simulated chip against 96.7% at full precision; 100 levels score no better (95.3%).

**Conversation memory.** With attention scores bounded to 16 nats, the simulated arrays match software at 8,192 tokens on three small tasks: 100% against 100% on lookup, 96.4% against 99.1% on lookup among near-duplicates, 96.4% against 97.4% on a majority vote over a group. A model whose scores grow freely fails the vote on the chip (47.7% against 96.5%). Attention that must weigh many tokens evenly is where ordinary attention also weakens as contexts grow [@velickovic2025].

## 5 What only a physical build can answer

Simulation cannot settle the questions below, and a bad answer to several of them would end the design as drawn. Each is listed with the reason it is open and the first experiment that would answer it.

| Question | Why it is open | First experiment |
|---|---|---|
| Does the cell work at 60 nm? | The published device is 500 µm × 1750 µm and conducts 20 to 800 µS [@li2025]. The smallest cells of this family are 30 nm, in other materials [@kwak2024; @onen2022]. A 16 nm pillar with 12,000 mobile ions is an extrapolation | Single pillars at 200, 100 and 60 nm: number of states and conductance range |
| Do weights hold for years at 85 °C? | Measured for hours at 400 °C; the rest is a formula stretched over seven orders of magnitude. The authors attribute retention to phase separation rather than slow ion motion, so the formula may not apply, in either direction [@li2025; @kim2023] | Bake programmed cells at 150 to 300 °C and fit the barrier |
| How noisy is a read beyond thermal noise? | Slow and step-like noise is not modelled, and no measurement for this cell family was found. Phase-change cells show about 3% of their conductance [@nandakumar2018]. At 1% a result error becomes 8.9%; at 3%, 12.2% | Noise spectrum of one cell at 0.2 V |
| Do billions of reads move the ions? | The estimate says no, but nothing has been measured at this number of reads | Read one cell continuously for a week |
| How alike are cells, and how many steps does a write take? | Scatter is modelled as counting noise only | Program a 32 × 32 array to 16 levels |
| Can 400 °C sit above logic? | The heat model is one-dimensional and puts the logic wiring at 145 °C. Processing above copper wiring is held under about 450 °C [@ku2016]. A cell that heats itself during the write has been reported and may remove the problem [@gross2025] | One heated stack over a wiring test chip, cycled |
| Can eight layers of this cell be built? | Shells of zirconia and tantalum 5 nm thick must line a hole etched through all layers, as in flash memory [@tanaka2007] | Two layers first |
| Does the 4 nm barrier keep cells apart while their stack is hot? | A stack is hot for 90 s. Without the barrier a cell is estimated to lose half a level in 0.1 s; with it, in five weeks | Program one cell beside a monitored one |
| Is there a converter small enough? | 150 µm² is below anything published (section 3) | Build the hold-and-switch circuit with a published converter |
| How well matched are the column buffers? | They are the largest energy item (0.034 mJ per token) and assumed ideal apart from noise | Buffer array test chip |
| Do electron cells hold 32 levels at 85 °C? | 8 levels have been shown [@hu2022]; the attention circuit exists only in simulation [@leroux2025] | A 64 × 64 array with the ramp circuit |

Four further questions need no hardware and have not been done: running a trained language model with 8% error on every matrix result, with and without retraining for noise; training one with bounded attention scores; a circuit-level simulation of the adder bus and the ramp; and a three-dimensional heat model of the write.

## 6 Conclusion

Reading a stored number by passing current through it, instead of by emptying it, removes the refill, the refresh and the trip to the arithmetic unit at once, because the read is the multiplication. Ions make that store dense and lasting; electrons make a second store that is fast to write. The cost is fixed by physics and stated here: about 15 kT per weight divided by the square of the error, levels limited by the square root of the ion count, tiles limited by wire resistance, and a write that must be hot. Within those limits, and in simulation only, one die holds a 70-billion-weight model and reads it about 8,600 times a second per conversation. Whether the cell at the centre of the design works at 60 nm, holds at 85 °C and reads quietly is unknown, and section 5 gives the experiments that would show it.

**An invitation.** This is one person's design study, made with simulation and an AI assistant, in a field built by decades of device and circuit work that it only samples. We do not assume it is right. Checking sources for this paper already overturned or weakened several of its first claims, among them the size of the converter, the meaning of the published retention figure and the maturity of the attention circuit; every such correction is [logged in public](https://dual-charge-compute.vercel.app/contribute/#corrections). The aim is to put a concrete, checkable design in front of people who know more, and to learn which parts survive. Counter-arguments, corrections, measurements and better ideas are welcome at the [project repository](https://github.com/fallmarcus3-maker/dual-charge-compute).

**Code and data.** Every number in this paper is computed by scripts that run on a laptop. They are in the repository and on the [companion site](https://dual-charge-compute.vercel.app/) with their output and an interactive 3D model of the chip. Text, figures and data are released under CC BY 4.0, and the code under the MIT licence. The author directed the design; the simulations were written and run, and this text was drafted, with an AI assistant (Claude). Sources were checked against publishers' records; each reference notes when only the abstract could be read.
