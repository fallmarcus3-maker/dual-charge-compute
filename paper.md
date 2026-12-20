# Dual charge compute: an inference chip that reads its weights in place

**Marcus A. Fall** · 19 December 2026 · a design study offered for criticism at [github.com/fallmarcus3-maker/dual-charge-compute](https://github.com/fallmarcus3-maker/dual-charge-compute)

## Abstract

Running a large language model is mostly reading: every token reads every weight once. Conventional memory makes a read expensive. Working memory drains a capacitor to read it and must then refill it, and every value must travel to a separate arithmetic unit. This paper describes a chip in which each weight is the number of oxygen ions in a 60 nm oxide cell and is read by passing a small current through the cell. The ions do not move, so nothing is refilled, and the current that comes out is already the weight multiplied by the input. A second array stores the conversation as electrons and computes attention the same way. In simulation built on published device measurements, one 95.5 mm² die holds 70.9 billion weights and runs a 70-billion-weight model at about 8,600 tokens per second per conversation, for about 0.1 mJ per token in its analog parts and an estimated 0.2 to 0.96 mJ for the whole chip. Each matrix result is off by 7% to 9% of its typical size, a level set by thermal noise and by the counting of ions. Three small trained language models were run with the chip's errors and no retraining. As first drawn, the chip destroys all three, because its ranges assumed values that follow a bell curve. With the model stored in a rotated form, the first token computed digitally, each cell written to its weight's own value and a read four times longer, which lowers the speed to about 4,700 tokens per second, the weight arrays alone raise perplexity by 16% to 59% across the three. With the conversation band added, two of them run at 1.8 to 2.0 times the exact model's perplexity, and the third fails on the bound the design puts on attention scores. Writing needs 400 °C and hours, so this is an inference chip, and how long a written weight then holds at 85 °C is not known. Nothing has been built, and the design rests on extrapolations that may not hold. The paper derives the limits that physics sets, lists what only a physical build can settle, and is offered for criticism: every number comes from a script that anyone can rerun and change, and corrections are logged in public.

## 1 Overview

**Digital chips gave up exactness and kept repeatability.** Chips for language models no longer compute exactly. Weights and intermediate values have gone from 32 bits to 8 and then 4, because models are found to tolerate the rounding [@frantar2023; @lin2024; @xiao2023]. What these chips still guarantee is that the same multiplication gives the same rounded answer every time. The guarantee has a price: every bit sits in a cell that must be refilled, is carried to a separate arithmetic unit, and is rounded identically on every use.

**This design trades away two things.** The first is fast writing, which inference does not need, because weights change only when a new model is loaded. The second is the repeatable read: each multiplication is done by the physics of a resistive cell, and its answer carries fresh noise every time. Whether inference can do without repeatability is a question to be tested, not a fact to build on. Rounding is a fixed error that a model can be calibrated around; noise that is new on every read is a different kind of error. Section 4 tests it on small trained models, and the result is mixed. What the trade buys, where it holds, is a constant factor in energy and time per token. It does not grow with the depth of the model. Its use may still compound, because cheap tokens can be spent on search, on checking and on many models working at once.

**A conventional read empties the store.** Working memory (DRAM) keeps each bit as charge on a tiny capacitor behind one transistor: in effect a battery. In one published circuit model the capacitor is 24 fF charged to 1.2 V, a signal of about 90,000 electrons [@lee2017]. To read the bit the transistor opens and the charge spills onto a wire. A sense amplifier detects the small voltage step and must then push the charge back, because the read emptied the cell [@zhang2016]. The charge also leaks, so every cell is rewritten every 64 ms whether it is used or not [@liu2012]. The value then travels to a separate arithmetic unit, and the trip costs more than the arithmetic: at 45 nm an 8-bit multiplication takes 0.2 pJ, while fetching one word takes 100 pJ from a 1 MB cache and 1,300 to 2,600 pJ from DRAM [@horowitz2014]. A language model reads all of its weights for every token it produces, so memory traffic, not arithmetic, sets its speed [@pope2023].

**This design reads through the store.** Each weight is the number of oxygen ions in a pillar of tantalum oxide, and that number sets how well the pillar conducts [@li2025]. The cell is an electrochemical memory: a thin-film battery whose state of charge is read as the resistance of one electrode [@fuller2017; @talin2023]. To read it, 0.2 V is put across the pillar and the current that comes out is measured. By Ohm's law that current is the stored conductance times the applied voltage, which is the weight times the input, so the read is the multiplication. The currents of all cells on one column wire add by Kirchhoff's law, so one wire delivers a whole row of a matrix product [@burr2017; @sebastian2020]. The ions sit in the oxide and are frozen at the operating temperature of 85 °C. The read moves none of the stored charge, so there is nothing to restore and nothing to refresh.

The conversation is held the same way in a second array. Each number is a packet of electrons on the gate of a transistor, and reading it passes a current through that transistor without touching the gate [@somasekhar2009]. Attention is computed inside these arrays, following a circuit proposed by Leroux et al. [@leroux2025].

**The price is the write.** Moving ions needs the cell heated to 400 °C and takes 0.8 ms per step; reloading a whole chip takes hours. In the simplest picture, the energy barrier that makes the write slow is the same one that keeps the weights in place; section 3 explains why that picture is not established. A chip that reads in 100 ns and writes in hours is of no use for training, where weights change constantly. It fits inference, where weights change only when a new model is loaded. The design optimises for the read and gives up the write: it is an inference chip.

**What is new here, and what is not.** Computing inside resistive memory arrays, electrochemical cells as analog memory and attention computed in memory are established lines of work by others, cited throughout. This paper combines them into one concrete design with numbers attached, so that the combination can be checked and attacked. It reports no result beyond simulation.

::figure read | A conventional memory cell is read by emptying it and must then be refilled. The ion cell is read by passing a current through it, and the stored ions stay where they are. Values for the conventional cell from [@lee2017; @liu2012].

| | Working memory (DRAM) | Ion cell: weights | Electron cell: conversation |
|---|---|---|---|
| What is stored | about 90,000 electrons on a capacitor | about 12,000 mobile ions in an oxide pillar | about 1,600 electrons on a transistor gate |
| How it is read | the charge spills onto a wire | current passes through the pillar | current passes through the transistor |
| After a read | must be written back | nothing | nothing |
| Holds for | 64 ms between refreshes | not known at 85 °C; hours shown at 400 °C (section 3) | about 1 s; refreshed every 0.34 s |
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

**Digital band and life cycle.** A 2 mm band of ordinary logic holds a small processor core, normalisation, sampling, link ports and control. A copy of each conversation in ordinary memory (0.84 GB per 8,192 tokens) refreshes the electron cells every 0.34 s. To load a model, heaters bring a few thousand stacks at a time to 400 °C within a 200 W budget, and each cell is stepped and checked until it reads its target level. The chip then runs at 85 °C. A three-dimensional heat model (section 4) finds the stacks unevenly hot under a single flat heater, so the heater has to be redesigned before the reload time means anything.

**Many chips.** A model is cut only between its layers, so one list of numbers per token crosses from chip to chip: 65,664 bits for a model 8,192 wide. Each chip has four ports of 2,048 Gbit/s, each one advanced-package link module of 64 lanes at 32 Gbit/s [@dassharma2024]. Chips sit in two facing rows, or stay joined on an uncut slab of wafer as in wafer-scale processors [@lie2022; @rocki2020]; longer hops use a serial link at 4.63 pJ per bit [@park2023].

**What testing changed.** This section describes the chip as first drawn. The test on trained models in section 4 keeps every part and changes how a model is stored and read on them: the model is stored in a rotated form, its first token is held digitally, each output line has its own weight scale, and each cell is written to its weight's own value instead of the nearest of 16 levels. [architecture.py](https://dual-charge-compute.vercel.app/files/architecture.py.html) computes both versions, and section 4 gives what the revision costs.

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

**Electrons, not ions, set the slow noise.** A resistor also fluctuates slowly, and by Hooge's empirical rule the power of that fluctuation, relative to the signal, is α/(N·f), where N is the number of electrons that carry the current and α is near 0.002 in ordinary conductors [@hooge1969]. The pillar holds 12,000 mobile ions, but the electrons that carry the read current are far fewer. Their number depends on how fast they move, which is not known for this oxide at this size: about 1,150 at the middle level if the mobility is 0.01 cm²/V·s, 115 at 0.1 and 12 at 1. Summed from the read time to a month, slow noise then adds 0.7%, 2.3% or 7% to one cell, and 3%, 9% or 29% to a matrix result ([noise.py](https://dual-charge-compute.vercel.app/files/noise.py.html)). A single trapped electron shifts a middle-level cell by 0.09%, 0.9% or 9% in the same three cases. Reference columns and recalibration do not remove this, because each cell wanders on its own. The 8.4% of section 4 stands only in the first case. No noise measurement was found for any cell of this family. Phase-change cells, at their measured noise [@petropoulos2020], would put 12 to 55% on a result of this design.

**One barrier sets both write time and holding time.** Ions hop at a rate proportional to exp(−E/kT), so

```math
\frac{\tau(T_{\text{hold}})}{\tau(T_{\text{write}})} \;=\; \exp\!\left[\frac{E}{k}\left(\frac{1}{T_{\text{hold}}}-\frac{1}{T_{\text{write}}}\right)\right]
```

Oxygen-ion conduction in this zirconia has a barrier of about 1.1 to 1.2 eV below 570 °C [@ahamer2017], and 1.2 eV was measured for the gate current of a similar cell [@kim2023]. With 1.1 eV, ions move 17 million times slower at 85 °C than at 400 °C. The worst loss published at 400 °C, 10% of an end state in 24 hours [@li2025], then becomes half a level in about 15,000 years. The exponent is steep: 0.8 eV would give 160 years and 0.6 eV only 8. A cell cannot both write fast when cool and hold for years. Lithium and fast proton cells, with lower barriers, write in nanoseconds and lose their state in seconds to hours at 85 °C (section 4).

**That holding time is an illustration, not a prediction.** [retention.py](https://dual-charge-compute.vercel.app/files/retention.py.html) tests the extrapolation three ways, and none of them supports it. First, the published loss does not behave as a 1.1 eV process. Such a process would run 77 times faster at 600 °C than at 400 °C and erase the cell within a day, while 12% is reported after 24 hours at 600 °C [@li2025]. The authors credit the stability to tantalum and its oxide separating into two phases, and they report no barrier for retention. Second, a faster path that is invisible at 400 °C would dominate at 85 °C. A barrier of 0.38 eV was measured for retention in a tantalum oxide memory of another kind [@lin2017]. If a path like that carried 3% of the loss seen at 400 °C, the weights would last under ten years, and at 10% under three. Third, the stability may not survive the shrink. In theory the tendency of a particle to separate into two phases weakens as it nears the width of the boundary between them, and survives above about 2.5 such widths [@burch2009]. The 16 nm pillar therefore separates only if that boundary is narrower than about 6 nm in tantalum oxide; the width has not been measured there, and is 4 nm in the battery material the theory was written for. The measured channel was four billion times larger in area, and the smallest devices with any retention data for this oxide are 20 µm across [@lee2026]. If the phases no longer separate, the cell is a solid solution. A titanium oxide cell of that kind is quoted as relaxing in about a day at 25 °C and 100 s at 70 °C [@kim2023], which is seconds at 85 °C. Ten years needs a single barrier above 0.62 eV. That is plausible and has not been shown. The builders of a related tungsten oxide cell project 15 to 35 years at 85 °C by the same kind of scaling, from 24 hours at 200 °C [@kim2023].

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

**The analog-digital edge.** [boundary.py](https://dual-charge-compute.vercel.app/files/boundary.py.html) takes the converters and the digital logic beside them together. Every token sends 6.9 million results out of the weight arrays and 21.8 million out of the conversation band, so the band, not the weights, is the converters' main load. Two gaps in the design come out of that count. First, the band's budget puts four converters under each electron stack, and only the stacks holding the layer being read can use them: 96 converters for 24,768 results per layer, 2.6 µs of conversion against 0.35 µs of analog attention, and 3,400 tokens per second instead of 8,600. Switching every converter of a block onto the block's value lines removes the gap; that switch is untested. Second, the gain and offset kept for each result, 35 MB in all, sit in table cells that read a row in 26 µs, while a token needs them at 2.6 TB/s. They need 7 mm² of fast memory beside the converters, or they must be folded into the write and the calibration column, which leaves drift uncorrected.

A physical floor for a converter with 8-bit steps at this node, set by kT/C noise on its capacitors and comparator and by the count of its transistors, is about 2 µm², 40 fJ and under 1 ns: 70 times smaller and 50 times cheaper than the design's assumption, and nearly 800 times smaller than the smallest published 8-bit converter [@murmannsurvey]. The comparison flatters the floor. Sized that way its own noise is 0.7 of a step, which leaves it 6.6 effective bits, the measure by which published converters are listed; for 7.8 effective bits its capacitors and comparator must be 19 times larger, and the comparator alone then takes about 0.4 pJ. Converters of 35 µm² are built by the million in image sensors, one per pixel, though they convert thousands of times more slowly [@sakakibara2025]. With the published 1,600 µm² converter shared by a whole group, the calibration memory beside it and 25 ns for each digital hand-over, one conversation runs at 7,100 tokens per second with the 100 ns read and 4,200 with the 400 ns read, against 2,100 reported for a 70B model on wafer-scale digital chips [@cerebras2024]; the chip then takes 0.49 to 0.66 mJ per token, 8 to 11 times less than 7 nm digital arithmetic alone, and converters are a fifth to a quarter of it. The table above gives 11,243 tokens per second for the same converter because it counts less: the conversion alone, two converters to a group with no memory beside them, no time for the hand-overs, the band's conversions taken as free, and the first design's error. For the revised chip this count replaces it. At an engineered target of 30 µm² and 5 ns the 400 ns read gives 5,900 tokens per second and 0.35 mJ; at the floor, 6,300 and 0.21 mJ, with the error of a result at 6.8% and 7.3% in place of 6.6% because neither reaches 8 effective bits. In every case the integration time that the noise needs sets the speed, the conversion comes second and the digital hand-overs third. That integration time is a lower bound: the error of a result is taken from the arrays' own thermal noise, and the buffers and amplifiers that sit between the arrays and the converters add noise that has not been sized. The array's speed survives its converters; the largest unknown in the energy is still the digital logic between matrices.

**Stored charge.** A capacitor C holds a voltage only to within √(kT/C): 3.1 mV on 0.5 fF at 85 °C, 0.63% of the 0.5 V swing. That allows 39 levels at four standard deviations; the design uses 32. The assumed leak of 3 × 10⁻¹⁸ A removes 19 electrons per second, half a level in 1.3 s.

**Speed.** A layer needs four matrix reads in sequence, 270 ns each (100 ns of integration, 170 ns of conversion), and 368 ns of attention: 1.45 µs per layer and 116 µs per token for 80 layers. With a converter on every line the layer would take 0.81 µs, 15,500 tokens per second. The integration time cannot shrink without raising the thermal error.

**Links.** One hop moves 65,664 bits in 32 ns for about 20 nJ at the 0.3 pJ per bit assumed here; 0.25 pJ per bit and under 2 ns of latency are published for these links [@dassharma2024]. That is thousands of times less than the time and energy of a token. Links begin to matter only when a model's layers are so wide that one matrix needs many passes.

**Against digital chips.** A 70-billion-weight model needs 70.9 billion multiply-adds per token. Digital arithmetic alone, at 8 bits, costs 16 mJ per token at 45 nm [@horowitz2014] and about 5.5 mJ at 7 nm [@jouppi2021], before any memory is touched. The analog arrays of this design take 0.10 mJ: 0.056 mJ in the ion arrays, which is 0.8 fJ per multiply-add and in line with what mixed-signal circuits reach at 4 bits [@murmann2021], and 0.046 mJ in the conversation band. Built analog chips with millions of cells report 9.8 and 12.4 trillion operations per joule [@legallo2023; @ambrogio2023], and another runs several kinds of network on resistive cells [@wan2022].

The arrays are not the chip. [power.py](https://dual-charge-compute.vercel.app/files/power.py.html) adds what the first figure left out, each item as a low, middle and high estimate: the input drivers; the digital arithmetic between matrices, about 56 million operations per token for calibration, normalisation, activation, sampling, and the rotation and digital first token that section 4 finds necessary, with its registers, control and clock; data moved across the die; leakage; the 27 GB/s stream that refreshes the conversations from outside memory [@oconnor2017]; and losses in power delivery.

| Part of the chip, per token | Low | Middle | High |
|---|---|---|---|
| Ion arrays and conversation band (the earlier figure) | 0.10 mJ | 0.10 mJ | 0.10 mJ |
| Digital arithmetic, control and clock | 0.08 mJ | 0.20 mJ | 0.59 mJ |
| Refreshing conversations from outside memory | 0.01 mJ | 0.02 mJ | 0.05 mJ |
| Leakage and always-on circuits | 0.01 mJ | 0.02 mJ | 0.06 mJ |
| Input drivers, data movement, references and links | 0.01 mJ | 0.02 mJ | 0.04 mJ |
| Loss in power delivery | 0.01 mJ | 0.04 mJ | 0.13 mJ |
| **Whole chip** | **0.21 mJ, 20 W** | **0.39 mJ, 37 W** | **0.96 mJ, 91 W** |

The spread is wide because the digital side has not been designed. In a built digital accelerator the arithmetic was 3 to 9% of chip power and the clock 33 to 45% [@chen2017], and in a built analog chip a whole layer cost 3 to 9 times its arrays and converters [@legallo2023]. On these estimates the chip uses 6 to 26 times less energy per token than 7 nm digital arithmetic alone, where the arrays alone suggested 160 times against 45 nm. With the 400 ns read that section 4 finds a trained model wants, the chip takes 0.35 to 1.2 mJ per token, 5 to 15 times less than that arithmetic, and produces 45% fewer tokens. Measured servers sit far above both, because they also move every weight: about 150 to 210 mJ per token for a 32-billion-weight model on one current graphics processor serving hundreds of requests at once [@chung2026], and 3 to 4 J for a 65-billion-weight model on older ones [@samsi2023]. Setting an unbuilt estimate against a measurement flatters the estimate, and this comparison is no exception. Reloading the weights costs about 0.9 MJ of heater energy, which is 0.4 W averaged over a month and 11 W if done daily.

## 4 What simulation shows

All results come from the scripts on the [companion site](https://dual-charge-compute.vercel.app/files/). They model cells, wires, thermal noise, converters and write scatter; they are not circuit-level. Every result is a simulation of a model we chose, not a measurement.

**The error of one matrix result is 8.4%.** Its parts are thermal noise 6.5%, scatter in the stored ions 4.8%, wire resistance left after calibration 1.5% and the 8-bit converter 1.2%, which combine to 8.3%. Rounding the weights themselves to 16 levels changes a result by a further 9.6%; that belongs to any 4-bit model. With careful methods, large language models rounded to 4 bits lose little [@frantar2023; @lin2024]. The test on trained models below finds that the plain rounding first assumed here loses far more on small models, and that writing each cell to the weight's own value avoids most of it.

::chart error | Joining currents before converting leaves the error unchanged while cutting conversions 41-fold. Eight reference columns, and then a longer read, lower it.

**Small networks keep their accuracy.** A 1,024 → 512 → 10 classifier scores 98.2% in software and 97.9 to 98.3% on the simulated chip in every variant; the test is too easy to tell the variants apart. A four-tile chip of 136,192 weights, with its wires solved as a resistor network, scores 96.2% when fresh and 96.3% after ten simulated years at 85 °C without a refresh; a second model loaded over the first scores 96.5%. The same area of 2 nm memory holds fewer weights and scores 93.6%.

**Error grows slowly with depth.** In stacks of random layers, the output drifts from the exact one by 8.5% after 20 layers, 13.8% after 80 and 15.8% after 126, about 2.7 points per doubling. A 320-layer model would need 6% per result, a 400 ns read, to end where 80 layers end today. Random layers are not a trained model; the next test uses trained ones.

::chart depth | How far the output of a stack of random layers ends from the exact output, for two levels of error per matrix result. Dashed lines mark the depth of three models.

**A trained model does not survive the chip as first drawn, and survives a revised one only in part.** Random layers say how error adds up. They do not say what a trained model does with it, and a review before publication raised the objection that language models are known to be sensitive to a few very large values. [llm_test.py](https://dual-charge-compute.vercel.app/files/llm_test.py.html) runs three small open language models [@allal2025; @yang2024] on the WikiText-2 test text [@merity2017], with every matrix product and every attention read replaced by the chip's model of it. Nothing is retrained. The measure is perplexity, roughly the number of words the model is choosing between at each step, divided by that of the exact model: 1.00 is no loss, and 2 is a model twice as unsure. The models have 135, 362 and 494 million weights, 150 to 500 times fewer than the 70 billion the chip is drawn for.

*The two errors apart, then together.* Weights are exact here, and only the named error is applied.

| | SmolLM2, 135 million weights | SmolLM2, 362 million | Qwen2.5, 494 million |
|---|---|---|---|
| A. Every matrix result off by 8.4% of a typical result, attention exact | 1.42 | 1.33 | 1.18 |
| B. Attention scores clipped to ±16 nats, nothing else | 1.00 | 1.01 | 77 |
| B. Attention as the chip reads it: keys and values at 32 levels, noisy scores, 16 nats | 1.18 | 1.20 | 89 |
| C. Both together | 1.80 | 1.65 | 82 |

Matrix error of 8.4% raises perplexity by 18% to 42%, and on the smallest model the loss steepens quickly beyond it: 4% costs 8%, 12% costs a factor of 2.2 and 17% a factor of 6. Error that is new on every read costs no more than the same error fixed for the life of the chip (1.38 against 1.46 on the smallest model), so the unrepeatable part of the read is not what hurts.

The bound on attention scores splits the models. In the two SmolLM2 models 1.1% of scores lie beyond 16 nats, and clipping them costs nothing. In Qwen2.5, 15% lie beyond it, the largest by more than a thousand nats, and clipping alone multiplies perplexity by 77. A bound of 128 nats would still cost it 44%. Storing keys and values at 32 levels costs 17% on SmolLM2 and a factor of 30 on Qwen2.5, where 256 levels still cost a factor of 7. The conversation band as drawn therefore runs one family of models and not the other, and no choice of range repairs that. Replacing the scores with 16 times a cosine, the form the design assumed a model would be trained with [@henry2020; @loshchilov2025], fails on all three when applied without retraining (a factor of 13 to 94).

*Outliers do the damage.* The design set every range as if values followed a bell curve: inputs to 3.3 times their typical size, weights to 2.5 standard deviations. Trained models are nothing like that. The inputs of a typical matrix have a kurtosis of 53 to 112, where a bell curve has 3. Leaving the first token aside, the largest input to a typical matrix is 21 to 31 times its typical size. On the first token of a text a few values are thousands of times larger still, as others have reported [@sun2024]. As first drawn, the chip turns every model into noise.

| | SmolLM2, 135 million weights | SmolLM2, 362 million | Qwen2.5, 494 million |
|---|---|---|---|
| Chip as designed, with its noise | over 100,000 | 40,731 | 10,968 |
| Inputs alone, as 8-bit pulses at the designed range, no noise | 9,849 | 10,172 | 4,120 |
| … with the first token computed digitally | 1,252 | 4,720 | 8,521 |
| … and the top 1% of input channels computed exactly | 7.09 | 6.74 | 5.93 |
| … or input channels rescaled to share the range | 64 | 272 | 21 |
| … or the rotated layout | 1.20 | 1.13 | 1.05 |
| Weights alone at 16 levels, one scale per matrix, as designed | over 100,000 | 43,973 | 303 |
| … one scale per output, range at the largest weight | 8.48 | 217 | 3.04 |
| … and the top 1% of weights kept exact | 1.94 | 1.93 | 1.39 |
| … or the rotated layout, clipped at 2.5 standard deviations | 2.27 | 2.47 | 1.37 |
| Plain layout with noise, ranges tuned, first token digital | 4,634 | 15,485 | 676 |
| … and the top 1% of input channels computed exactly | 33 | 28 | 17 |
| … or the top 1% of weights kept exact | 268 | 166 | 47 |

Clamping the top 1% of values does not help, because the large values carry information: on the smallest model it leaves the inputs alone at a factor of 7,716. Computing the top 1% exactly is the observation behind a rounding method in wide use, and rescaling channels is the method itself [@lin2024]. The first recovers most of the collapse at each step, the second less, and neither brings the noisy chip near usable. The cause is the range: one wide enough for the large values makes the thermal noise large against the typical ones.

What works is to rotate the model [@ashkboos2024; @liu2025]. The list of numbers passed between layers, and the hidden values of each feed-forward block, are multiplied by a fixed rotation, and the weights are stored in the rotated form. The rotated model computes the same function exactly. Its values are close to a bell curve, no channel is special, and the designed ranges apply. Most of the rotation folds into the stored weights at no cost. The part inside the feed-forward blocks needs a digital transform for every token, which the power estimate of section 3 includes; without it the revised chip below is at a factor of 11 to 64. The first token still carries the largest values, and with it left on the chip the factor is 7 to 180. Where every text begins with the same start token, its results can be computed once and kept; otherwise it is computed digitally, one token in thousands.

*The revised chip.* It has the rotated layout, the first token digital, one scale per output and ranges chosen on held-out text. The matrix model is complete: rounding, write scatter, thermal noise, wires, 8-bit inputs and results.

| | SmolLM2, 135 million weights | SmolLM2, 362 million | Qwen2.5, 494 million |
|---|---|---|---|
| Revised chip, 16 levels per cell | 3.52 | 2.77 | 1.68 |
| … with a 400 ns read | 2.71 | 2.25 | 1.48 |
| Cells written to the weight's own value instead of the nearest of 16 levels | 1.96 | 1.69 | 1.32 |
| … with a 400 ns read | 1.59 | 1.46 | 1.16 |
| … with thermal noise switched off | 1.50 | 1.40 | 1.12 |
| Everything: matrices, attention as the chip reads it, the list between layers at 8 bits | 4.82 | 4.38 | 80 |
| Everything, written to analog targets, 400 ns read | 2.01 | 1.80 | 36 |
| … with attention over the model's own score range | 2.01 | 1.84 | 33 |

Qwen2.5 takes the revised matrices better than the two smaller models; the conversation band is what fails it. Two simulated chips of the smallest model differ by up to 8% on these rows, and a different random draw of calibration text moved them by up to 9%. Rounding to 16 levels is the largest single loss. The write already steps each cell and checks it against a target; aiming at the weight's own value asks nothing new of the cell and removes much of that loss. Thermal noise comes next. A 400 ns read halves it and costs 45% of the speed (section 3).

*What the revision costs.* [architecture.py](https://dual-charge-compute.vercel.app/files/architecture.py.html) now computes the revised chip beside the first design. The rotation inside the feed-forward blocks is 34 million additions per token. Sized as ten units of 28,672 adders, it takes about 1.1 mm² of the digital band and adds 3.75 ns to each layer, which lowers the speed by 0.3%, to 8,612 tokens per second. The first token's keys and values, 163,840 numbers, are held as digital numbers, and every attention query scores them and mixes them in digitally: 1.3 million multiply-adds per token. They are a fixed table if every conversation opens with the same start token; otherwise a host computer must work them out once per conversation. Writing a cell to its own value uses the same write steps, about 1% of the range each, and the same time. Landing within half a step is a further error of 1.4% of a typical result, small beside the 4.8% from ion counting. The wider input range raises thermal noise from 6.5% to 7.7% of a typical result. By the same formulas as before, the error of a result on the revised chip is 9.4%, against 13.5% if its cells were rounded to 16 levels, and 6.6% with the 400 ns read, at 4,714 tokens per second. The rotation and the first-token path are counted in the power estimate of section 3. Neither has been designed, and the figures for many chips below are still those of the first design.

*What this shows, and what it does not.* The objection was right: the random-layer test missed what breaks a trained model, which is the shape of its values and not the size of the error. Read noise that differs on every read is no worse than fixed error of the same size. The result does not show that a 70-billion-weight model would run. In its favour, rotation is the published way to round language models for digital chips, and it holds at the target size: a rotated 70-billion-weight model with weights, intermediate values and stored keys and values all at 4 bits has a perplexity of 3.79 against 3.32 exact, or 4.14 with plain rounding of the weights [@ashkboos2024]. The same work finds the fast rotations a chip would use better than the random ones used here. That is rounding, a fixed error; no published test puts fresh noise on every read at that size. Retraining with noise also helps. A model of 3.8 billion weights lost 8.0 points of average benchmark accuracy under the noise of a phase-change memory chip, and 3.8 after retraining [@buchel2025], a method established on smaller networks [@joshi2020; @spoon2021; @rasch2023]. Against it, nothing here was retrained, one of the three models fails outright on the attention bound, and perplexity on one text is a narrow measure. The best version tested leaves the two models it can run at 1.8 to 2.0 times the exact perplexity. No one has tested a 70-billion-weight model.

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

**The write in three dimensions.** The first heat model was one-dimensional. It took a hot stack to be evenly hot, every line contact to land on metal at 85 °C, and the neighbours to stay cool. [thermal3d.py](https://dual-charge-compute.vercel.app/files/thermal3d.py.html) solves heat conduction for one stack held at an average of 400 °C among 80 cool ones, with the silicon back at 85 °C. It is a conduction model on a coarse grid, not a measurement, and it changes three things.

| | One-dimensional model | Three-dimensional model |
|---|---|---|
| Cells in the hot stack | 400 °C throughout | 237 to 482 °C; a third within 25 °C of 400 °C |
| Cells within 1 µm of the stack edge | 400 °C | 346 °C on average |
| Top of the logic wiring | 145 °C | 162 °C under the cells, 164 °C under the staircases; 206 °C if the wiring conducts three times worse across its layers |
| Transistors under the hot stack | 85 °C | 100 °C |
| Cells of the neighbouring stacks | 85 °C | up to 145 °C |
| Heater power per hot stack | 112 mW | 75 mW |

*The stack is not evenly hot.* The tungsten lines carry heat out to the staircases, so the edges run cool and the middle runs hot. At a 1.1 eV barrier the coolest cell writes about 400 times slower than intended and the hottest 8 times faster. Heating the staircases as well narrows the range only to 264 to 474 °C. One flat heater cannot write a stack evenly. The design needs heaters in zones, or thermal breaks in the lines, and has neither, so the reload time of section 2 is not established.

*The logic survives, by a smaller margin.* The wiring peaks 20 to 60 °C hotter than first estimated, still far below the 450 °C held for processing above copper [@ku2016], and for 90 s per reload. The neighbours' exposure over a whole reload ages their weights as much as 3 hours at 85 °C would if the barrier is 0.6 eV, or 33 hours if it is 1.1 eV. Neither disturbs them.

*Cooling sets the reload.* At 200 W the ion area dissipates 350 W/cm², beyond the roughly 100 W/cm² of air cooling. Water in channels etched into silicon has removed 790 W/cm² [@tuckerman1981]. Held to air cooling, a reload takes 4.5 hours. Hot stacks must be scattered: side by side they would dissipate 22 kW/cm².

*Stress was estimated by hand from these temperatures, not simulated.* The hot stack wants to grow 0.1% more than the silicon beneath it. Held in place, that puts about 550 MPa in the tungsten lines, which is assumed here to be within what thin tungsten bears, and 30 MPa of shear in the porous barrier at the stack edge, whose strength is poorly known. The energy available to peel the stack off is 0.12 J/m², well under the 6 J/m² taken for porous dielectrics in packaging studies [@li2025beol]. The copper under the staircases reaches 250 to 320 MPa, above the 150 to 230 MPa at which fine-grained copper yields [@liu2025tsv], so it would deform a little on every reload. A stack is heated once per reload, so the number of cycles is small. The copper under the staircases and the barrier edge are the places to look first.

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
| Do weights hold for years at 85 °C? | Measured for hours at 400 °C in a device four billion times larger. The published loss does not follow a single barrier, its authors credit phase separation, and whether the phases still separate in a 16 nm pillar is unknown (section 3). The outcome ranges from seconds to millennia [@li2025; @kim2023; @burch2009] | Bake programmed cells of 100 nm and below at 150 to 300 °C and fit the barrier |
| How noisy is a read beyond thermal noise? | Slow noise depends on how many electrons carry the read current, which is unknown to within a factor of 100 (section 3). The estimate runs from under 1% per cell, which leaves the 8.4% standing, to more than the whole error budget. No measurement for this cell family was found. Phase-change cells show about 3% of their conductance [@nandakumar2018] | Noise spectrum and carrier mobility of one scaled cell at 0.2 V |
| Do billions of reads move the ions? | The estimate says no, but nothing has been measured at this number of reads | Read one cell continuously for a week |
| How alike are cells, and how many steps does a write take? | Scatter is modelled as counting noise only | Program a 32 × 32 array to 16 levels |
| Can 400 °C sit above logic? | In the three-dimensional conduction model the wiring reaches 160 to 210 °C and the transistors 100 °C, which is tolerable. The same model finds the hot stack uneven by 250 °C and, by hand estimate, the copper under the staircases stressed past yield (section 4). No stress simulation has been run. A cell that heats itself during the write has been reported and may remove the problem [@gross2025] | One heated stack over a wiring test chip, cycled, with the temperature mapped across it |
| Can eight layers of this cell be built? | Shells of zirconia and tantalum 5 nm thick must line a hole etched through all layers, as in flash memory [@tanaka2007] | Two layers first |
| Does the 4 nm barrier keep cells apart while their stack is hot? | A stack is hot for 90 s. Without the barrier a cell is estimated to lose half a level in 0.1 s; with it, in five weeks | Program one cell beside a monitored one |
| Is there a converter small enough? | 150 µm² is below anything published; a floor for 8-bit steps is about 2 µm² (6.6 effective bits), and a published 1,600 µm² converter shared by a group still leaves the chip twice as fast as the fastest digital result (section 3) | Build the hold-and-switch circuit with a published converter, and the switch that pools a block's converters in the conversation band |
| How well matched are the column buffers? | They are the largest energy item (0.034 mJ per token) and assumed ideal apart from noise | Buffer array test chip |
| Do electron cells hold 32 levels at 85 °C? | 8 levels have been shown [@hu2022]; the attention circuit exists only in simulation [@leroux2025] | A 64 × 64 array with the ramp circuit |

Three further questions need no hardware and have not been done. The first is to retrain a language model for this chip's noise and for bounded attention scores, and to repeat the test of section 4 at sizes nearer the target; the test here stops at half a billion weights and retrains nothing. The second is a circuit-level simulation of the adder bus and the ramp. The third is a mechanical simulation of the heated stack, with the heater redesigned to heat it evenly.

## 6 Conclusion

Reading a stored number by passing current through it, instead of by emptying it, removes the refill, the refresh and the trip to the arithmetic unit at once, because the read is the multiplication. Ions make that store dense; electrons make a second store that is fast to write. The cost is fixed by physics and stated here: about 15 kT per weight divided by the square of the error, levels limited by the square root of the ion count, tiles limited by wire resistance, and a write that must be hot. Within those limits, and in simulation only, one die holds a 70-billion-weight model and reads it about 8,600 times a second per conversation. Review before publication changed four things. The whole chip draws two to ten times what its arrays draw. The heated stack is uneven, and its stress has only been estimated by hand. How long a weight holds is unknown, not extrapolated. A trained model must be stored in a rotated form before this chip can run it at all, and then small models run at 1.8 to 2.0 times the exact perplexity without retraining, at a little over half the speed, where their attention fits the design. Whether the cell at the centre of the design works at 60 nm, holds at 85 °C and reads quietly is still unknown, and section 5 gives the experiments that would show it.

**An invitation.** This is one person's design study, made with simulation and an AI assistant, in a field built by decades of device and circuit work that it only samples. We do not assume it is right. Checking sources for this paper already overturned or weakened several of its first claims, among them the size of the converter, the meaning of the published retention figure and the maturity of the attention circuit; every such correction is [logged in public](https://dual-charge-compute.vercel.app/contribute/#corrections). The aim is to put a concrete, checkable design in front of people who know more, and to learn which parts survive. Counter-arguments, corrections, measurements and better ideas are welcome at the [project repository](https://github.com/fallmarcus3-maker/dual-charge-compute).

**Code and data.** Every number in this paper is computed by scripts that run on a laptop. They are in the repository and on the [companion site](https://dual-charge-compute.vercel.app/) with their output and an interactive 3D model of the chip. Text, figures and data are released under CC BY 4.0, and the code under the MIT licence. The author directed the design; the simulations were written and run, and this text was drafted, with an AI assistant (Claude). Sources were checked against publishers' records; each reference notes when only the abstract could be read.
