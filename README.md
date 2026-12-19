# Dual charge compute

**An inference chip that reads its weights in place.** A design study by Marcus A. Fall, offered for criticism.

[Read the paper](https://dual-charge-compute.vercel.app/paper/) · [Explore the 3D model](https://dual-charge-compute.vercel.app/model/) · [See the findings](https://dual-charge-compute.vercel.app/findings/) · [Tell us where it is wrong](https://dual-charge-compute.vercel.app/contribute/)

> **Status: a proposal, not a result.** Nothing has been built or measured. Every number comes from simulation and arithmetic on published device measurements, and parts of the design are probably wrong. It is published to find out which.

## The idea

Running a large language model is mostly reading: every token reads every weight once. Ordinary working memory is read by draining a capacitor, which must then be refilled, and the value must travel to a separate arithmetic unit.

In this design each weight is a number of oxygen ions in a 60 nm oxide cell. Reading it passes a small current through the cell. The ions do not move, nothing is refilled, and the current that comes out is already the weight multiplied by the input. A second array holds the conversation as electrons and computes attention the same way. Writing needs 400 °C and hours, so this is an inference chip.

In simulation, one 95.5 mm² die holds 70.9 billion weights and runs a 70-billion-weight model at about 8,600 tokens per second per conversation, with each matrix result off by about 8%.

Computing inside resistive memory arrays, electrochemical cells as analog memory and attention computed in memory are other people's work, cited in the paper. What is offered here is one concrete combination with numbers attached, so that it can be checked and attacked.

## Where it is most likely wrong

| Question | Why it is open |
|---|---|
| Does the cell work at 60 nm? | The published device is 500 µm wide and conducts thousands of times more. |
| Do weights hold for years at 85 °C? | Measured for hours at 400 °C. The rest is a formula stretched over seven orders of magnitude. |
| How noisy is a read beyond thermal noise? | Not modelled, and no measurement for this cell family was found. |
| Is there a converter small enough? | The design assumes one smaller than any published. |
| Can 400 °C sit above logic? | The heat model is one-dimensional. |
| Does a real language model survive 8% error in every matrix result? | Not tested. |

Section 5 of the paper lists every open question with the first experiment that would answer it. [CORRECTIONS.md](CORRECTIONS.md) lists what has already been found wrong.

## Contribute

Challenge a claim, correct a number, share a measurement, break a simulation or propose a better design. [CONTRIBUTING.md](CONTRIBUTING.md) says how, and what happens next. You do not need to be polite about the ideas.

## What is here

| Path | What it is |
|---|---|
| `paper.md`, `references.json`, `figures/` | The paper's source, its 66 sources with what was checked for each, and its drawings. The readable version is [on the site](https://dual-charge-compute.vercel.app/paper/). |
| `architecture.py` | The whole chip from one set of dimensions: cell, tile, stack, block, die, speed, energy, heat. Writes `architecture.json`. |
| `modules.py`, `network.py`, `context.py`, `limits.py` | Tests of the cell arrangements, many chips for one model, the conversation memory, and the limits set by physics. |
| `sim.py`, `inference.py`, `stress.py`, `cells.py`, `chip.py`, `levels.py`, `shrink.py` | Earlier steps, kept so the path to the design can be checked. |
| `*.json`, `*_run.log` | What each script wrote, committed so the numbers can be checked without running anything. |
| `chip3d/index.html` | The interactive 3D model. |
| `site_build.py` | Builds the companion site from the files above. Standard library only. |

## Run it

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python architecture.py
.venv/bin/python modules.py
.venv/bin/python network.py
.venv/bin/python limits.py
.venv/bin/python site_build.py
```

The scripts run on a laptop. Each one says at its top what it tests and which files it writes, and marks every input as simulated, published or assumed.

## Licence

Text, figures and data (`paper.md`, `references.json`, `figures/`, the result and log files, and the `.md` files) are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Code (`*.py`, `chip3d/`) is released under the [MIT licence](LICENSE). © 2026 Marcus A. Fall.

## Cite

Marcus A. Fall. *Dual charge compute: an inference chip that reads its weights in place.* Design study, 19 December 2026. https://dual-charge-compute.vercel.app/paper/

## How this was made

The author directed the design. The simulations were written and run, and the paper was drafted, with an AI assistant (Claude). Sources were checked against publishers' records, and `references.json` says which were read in full.
