# A more forgiving operating point

The design puts a 16 nm pillar on a 60 nm pitch and stores 16 levels in it. Most of the hard questions from review get harder at that size. `operating_point.py` asks what is bought, and what is paid, by backing off: a cell pitch of 120 to 250 nm, fewer levels per cell with each weight split over several cells, and more cell layers or more dies to hold the same 70-billion-weight model. Everything is arithmetic on the formulas `architecture.py`, `noise.py` and `retention.py` already use. Nothing is measured, and `architecture.py` is unchanged. The full output is in `operating_point_run.log`.

Errors below are for one matrix result at the revised chip's 400 ns read, with cells written to their weight's own value, and include the month of slow (1/f) noise from `noise.py`. `architecture.py` reports 6.6% for the design at this read, and the paper gives the slow noise beside it as a separate estimate, because it rests on an electron mobility nobody has measured. This file adds the two: the design as drawn then comes to 11.1% (7 to 29% across that mobility). No figure in the paper changes.

## What the sweep found

**1. A wider pillar alone buys almost nothing for noise.** Slow noise is set by the number of conduction electrons in a cell. At a fixed conductance that number grows with the pillar's height squared and with its conductance, not with its width. Widening the cell from 60 to 250 nm while keeping its height ("planar") cuts ion-counting scatter from 0.9% to 0.1%, but leaves the electron count at about 115 and the error at about 10%.

**2. Taller cells with more current are what help.** If heights and the top conductance grow with the pitch ("scaled"), wire losses stay the same and the error falls:

| Pitch | Pillar | Electrons | Slow noise per cell | Matrix error (mobility 0.01 to 1 cm²/V/s) |
|---|---|---|---|---|
| 60 nm (design) | 16 × 60 nm | 115 | 2.2% | 11.1% (7.2 to 29.0%) |
| 120 nm | 52 × 120 nm | 921 | 0.8% | 4.9% (3.9 to 10.7%) |
| 160 nm | 75 × 160 nm | 2,184 | 0.5% | 4.0% (3.5 to 7.3%) |
| 250 nm | 129 × 250 nm | 8,331 | 0.3% | 3.3% (3.1 to 4.5%) |

The bad case, where slow noise alone broke the budget, mostly goes away from 160 nm. The cost is read energy. Each column carries 2.7 times the current at 160 nm, and the buffer that holds a column still must carry it: with the buffers' standing current grown in step (an assumption; the design's 2 µA would be below the column's peak), the arrays go from 0.17 to about 0.43 mJ per token at 160 nm and 0.67 at 250 nm.

**3. Published converters fit under a stack from 120 nm.** The design needs a converter of about 150 µm², smaller than any published (the smallest 8-bit one is about 1,600 µm²). The room under one stack grows with the footprint: 205 µm² at 60 nm, 1,820 µm² at 120 nm, 3,400 µm² at 160 nm. This removes one of the biggest open assumptions, and it ties in with the digital and converter study.

**4. Retention: the pitch helps through phase separation, fewer levels help less than hoped.** The weight holds by phase separation only if the oxide's phase boundary is narrower than the pillar's width divided by about 2.5. That limit goes from under 6 nm at 16 nm to under 30 nm at 160 nm and 51 nm at 250 nm, a much easier condition. Fewer levels per cell lengthen the time until a cell can no longer be read back to its level, from 15,000 years at 16 levels to 228,000 at 2 levels at one 1.1 eV barrier. They also lower the barrier needed for 10 years from 0.62 to 0.44 eV, and tolerate a hidden low-barrier leak 15 times larger. But an analog read does not snap to levels, so what limits a computing chip is drift that spoils the answer, and that is set by the error budget, not by the level count: about 1,700 to 2,900 years at 1.1 eV for every scheme, and 0.73 to 0.76 eV needed for 10 years.

**5. Fewer levels per cell only works with slices, and slices are expensive.** One cell per weight with 4 levels gives a 49% error, and 2 levels give 145%. Splitting each weight over 3 four-level cells or 6 two-level cells gets 64 steps and a slightly lower error than one 16-level cell (9.1% and 7.0% at 60 nm). It costs 2.6 to 4.9 times the silicon, about the same factor in array energy (0.5 to 1.0 mJ per token at 60 nm), and the same factor in reload time. At 160 nm "scaled", slicing buys nothing over one analog cell (4.0% either way). Fewer levels are worth it mainly if the cells turn out unable to hold 16 levels at all. Reading two-level cells as whole counts would round the analog noise away, but only if each cell holds within 0.6% (256 rows a read) to 2.6% (16 rows), at 32 to 512 reads where the analog chip does one.

**6. Size is bought back with layers, not dies.** The model fits one die in almost every case once layers are added (dies capped at 800 mm²):

| Pitch | 8 layers | 16 layers | 32 layers |
|---|---|---|---|
| 60 nm (design) | 74 mm² | 53 mm² * | 44 mm² * |
| 120 nm | 205 mm² | 125 mm² | 83 mm² |
| 160 nm | 328 mm² | 196 mm² | 121 mm² |
| 250 nm | 716 mm² | 408 mm² | 235 mm² |

\* Every line needs one select switch per layer under the stack. At 60 nm those switches outgrow the footprint from 16 layers (106% of it at 16 layers, 117% at 32), so the stacks have to be set further apart; the areas marked include that. From 120 nm the circuits fit at every layer count tried.

A die must also fit one 26 × 33 mm lithography field, so the largest dies here are drawn longer than square. Several dies are needed only with slices at 120 nm and above and few layers (for example 3 dies of 628 mm² for 6 two-level cells at 160 nm and 8 layers). The link between dies adds about 34 ns per die per token against 212 µs, so the speed for one conversation stays at about 4,700 tokens per second. From 32 layers a stack serves fewer conversations at once (10 at 32 layers, 5 at 64), since a stack reads one layer at a time.

## What it costs that the sweep cannot settle

- **Reload time grows with the ion area.** At a fixed 200 W heater budget, reload time scales with the footprint: 1.3 hours at 60 nm, about 7 hours at 160 nm and 27 hours at 250 nm (scaled from the three-dimensional heat model). Several dies with their own budgets divide it.
- **Taller stacks are untested for heat.** `thermal3d.py` already found one flat heater unable to write a 1.6 µm stack evenly (237 to 482 °C). A 160 nm "scaled" stack is 4 µm tall at 8 layers and 8 µm at 16. The heat model has not been run for these.
- **A wide pillar may write slowly.** Ions enter the pillar from the side. If a write step is limited by ions crossing it, a 75 nm pillar writes 22 times slower than a 16 nm one, and a 129 nm pillar 65 times slower. The measured device does not answer this. A "tall" variant keeps the pillar 16 nm wide and grows only its height and conductance: it gets most of the noise gain (4.9% at 160 nm), keeps the write speed, but gains nothing on phase separation. It also asks the same 16 nm channel to conduct (pitch / 60)² times better than the design does: 2.1 S/cm at its top level at 160 nm, against 0.30. Nothing here shows the oxide can do that. The "scaled" cell asks less than the design (0.10 S/cm).

## A candidate

**160 nm pitch, pillar 75 nm wide and 160 nm tall, top conductance 267 nS, one cell per weight written to its own value, 8 layers.** In arithmetic, this gives one 328 mm² die (196 mm² at 16 layers), a 4.0% matrix error (7.3% at the worst mobility), room for published converters, and a phase boundary that only needs to be under 30 nm. Speed is unchanged. It costs about 7 hours per reload and about 0.43 mJ per token in the arrays (2.5 times the design's, if the column buffers grow with the current), and its write speed depends on how fast ions cross a 75 nm pillar. If that proves slow, the "tall" 16 nm pillar at the same pitch is the fallback, at 4.9%, but only if that pillar can conduct 7 times better than the design assumes.

None of this is tested on a trained model. `llm_test.py` measured 1.2 to 1.6 times the exact perplexity at 6.6% without slow noise. A 4% error should do better, but that is an expectation, not a result.
