# Corrections

Every claim in this project that has been withdrawn, weakened or fixed, newest first. A design that is never corrected has not been read, so this list is meant to grow.

So far every entry was found by the project's own checks. None has come from outside yet. The first could be yours: see [CONTRIBUTING.md](CONTRIBUTING.md).

| Date | What it said | What it says now | Found by |
|---|---|---|---|
| 2026-12-19 | Once currents are added before conversion, the converters can be about the size of today's. | The assumed 150 µm² converter is smaller than any published one: the smallest are 313 µm² at 6.2 effective bits and 1,600 µm² at 8.0. With published converters shared between lines the model still works, but it needs a hold-and-switch circuit that nobody has tested. | Our source check, against the converter survey |
| 2026-12-19 | The worst published loss of the oxygen cell, 10% in 24 hours at 400 °C, was used as the loss of a stored weight. | That figure is the worse of two end states in a device 500 µm wide, and its authors credit phase separation rather than slow ion motion. The step from there to "years at 85 °C" is an extrapolation that may not apply, in either direction. | Our source check, re-reading the paper |
| 2026-12-19 | The error budget of a matrix result listed thermal noise, ion counting, wires and the converter, and was silent about slow noise in the cell. | Slow and step-like noise is not modelled and no measurement for this cell family was found. If each cell wandered by 1% of its conductance the error of a result would be 8.9% instead of 8.4%; at 3% it would be 12.2%. | Our source check |
| 2026-12-19 | Attention computed inside memory arrays was described as an existing circuit. | It exists only as a published simulation, with 3-bit cells and 1,024 tokens. This design asks for 32 levels and 8,192 tokens. | Our source check, re-reading the paper |
| 2026-12-19 | In earlier chips the converters take 58% of the chip's power. | 58% of the power of one tile, in one published design. | Our source check |
| 2026-12-19 | The adder bus was compared with an earlier design that, on re-reading, does not add currents before converting. | The closest earlier work is CASCADE and TIMELY, which the paper now cites. | Our source check |
| 2026-12-19 | The retention of the electron cell cited a paper that does not report it. | It now cites the two device papers that do: more than 400 s, and 7,000 s at 85 °C with 3 bits per cell. | Our source check |
| 2026-12-19 | Two titanium oxide cells were part of the cell comparison in the paper. | Their papers could not be re-read, and a later paper reports much shorter retention for one of them. The paper leaves both out; the findings page says so. | Our source check |
| 2026-12-19 | Output error levels off as models get deeper. | It keeps growing, by about 2.7 points for each doubling of depth, in stacks of random layers. | Our simulation (`network.py`) |
| 2026-12-18 | The analog error of one matrix result is about 1%. | It is about 8% of a typical result (11% before the reference columns). The 1% figure was one cell measured against its full range. | Our simulation (`modules.py`) |

## Known loose ends

Things we know are shaky and have not fixed.

- `sim.py` and `architecture.py` take 0.0175 µm² per bit for 2 nm memory and mark it as published. We could not confirm that figure, and 0.021 µm² is also quoted. The paper uses only the published array density, 38.1 Mbit/mm².
- `cells.py` still contains the two titanium oxide cells whose papers were not re-read.
- The 3D model in `chip3d/index.html` repeats the dimensions of `architecture.py` by hand. Where they disagree, `architecture.py` is right.
- No trained language model has been run with this level of error. The depth result uses random layers.
- The heat model of the write is one-dimensional.
- 18 of the 66 references were checked from the abstract or the citation record only. `references.json` marks which.
