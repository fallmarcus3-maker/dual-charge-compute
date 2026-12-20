# Dual charge compute

**An inference chip that reads its weights in place.** A design study by Marcus A. Fall, offered for criticism.

[Read the paper](https://dual-charge-compute.vercel.app/paper/) · [Explore the 3D model](https://dual-charge-compute.vercel.app/model/) · [See the findings](https://dual-charge-compute.vercel.app/findings/) · [Tell us where it is wrong](https://dual-charge-compute.vercel.app/contribute/)

> **Status: a proposal, not a result.** Nothing has been built or measured. Every number comes from simulation and arithmetic on published device measurements, and parts of the design are probably wrong. It is published to find out which.

## The idea

Running a large language model is mostly reading: every token reads every weight once. Ordinary working memory is read by draining a capacitor, which must then be refilled, and the value must travel to a separate arithmetic unit.

In this design each weight is a number of oxygen ions in a 60 nm oxide cell. Reading it passes a small current through the cell. The ions do not move, nothing is refilled, and the current that comes out is already the weight multiplied by the input. A second array holds the conversation as electrons and computes attention the same way. Writing needs 400 °C and hours, so this is an inference chip.

In simulation, one 95.5 mm² die holds 70.9 billion weights and runs a 70-billion-weight model at about 8,600 tokens per second per conversation (if the converters of its conversation memory are pooled, which the drawing does not yet do), with each matrix result off by about 8%. Three small trained language models were run with that error and no retraining. They fail on the chip as first drawn. After changes to how the model is stored and read, two of them run at 1.8 to 2.0 times the exact model's perplexity, and the third fails on the attention design.

Computing inside resistive memory arrays, electrochemical cells as analog memory and attention computed in memory are other people's work, cited in the paper. What is offered here is one concrete combination with numbers attached, so that it can be checked and attacked.

## Where it is most likely wrong

| Question | Why it is open |
|---|---|
| Does the cell work at 60 nm? | The published device is 500 µm wide and conducts thousands of times more. |
| Do weights hold for years at 85 °C? | Measured for hours at 400 °C in a device four billion times larger. The outcome ranges from seconds to millennia. |
| How noisy is a read beyond thermal noise? | Estimated only to within a factor of 30. At the bad end, slow noise alone exceeds the whole error budget. |
| Is there a converter small enough? | The design assumes one smaller than any published. A floor for 8-bit steps is about 2 µm², though its own noise leaves it 6.6 effective bits; the smallest published 8-bit converter, 1,600 µm², still fits if a group of stacks shares it, and leaves one conversation at 4,200 to 7,100 tokens per second. |
| Can 400 °C sit above logic? | The logic stays cool enough in a three-dimensional heat model, but each stack heats unevenly and stress is only a hand estimate. |
| What does the digital side cost? | The whole chip is estimated at 20 to 91 W, against 9.6 W for the arrays alone. With published converters it is about 0.5 to 0.7 mJ per token, and the digital logic between matrices is the largest part. That logic has not been designed. |
| Does a real language model survive the chip's errors? | Three small models were tested without retraining. None survives the chip as first drawn. Revised, two run at 1.8 to 2.0 times the exact perplexity and one fails on bounded attention. Untested with retraining, or above half a billion weights. |

Section 5 of the paper lists every open question with the first experiment that would answer it. [CORRECTIONS.md](CORRECTIONS.md) lists what has already been found wrong.

## Contribute

Challenge a claim, correct a number, share a measurement, break a simulation or propose a better design. [CONTRIBUTING.md](CONTRIBUTING.md) says how, and what happens next. You do not need to be polite about the ideas.

## What is here

| Path | What it is |
|---|---|
| `paper.md`, `references.json`, `figures/` | The paper's source, its 88 sources with what was checked for each, and its drawings. The readable version is [on the site](https://dual-charge-compute.vercel.app/paper/). |
| `architecture.py` | The whole chip from one set of dimensions: cell, tile, stack, block, die, speed, energy, heat. It computes the first design and, beside it, the chip as revised after the trained-model test. Writes `architecture.json`. |
| `modules.py`, `network.py`, `context.py`, `limits.py` | Tests of the cell arrangements, many chips for one model, the conversation memory, and the limits set by physics. |
| `llm_test.py`, `thermal3d.py`, `retention.py`, `noise.py`, `power.py` | Tests added in answer to review: trained language models run with the chip's error, the write in three dimensions, how long a weight holds, slow noise, and the power of the whole chip. |
| `boundary.py`, `adc_survey_extract.csv` | The analog-digital edge: what crosses it per token, published converters (from Murmann's survey, BSD licence in `LICENSE-ADC-SURVEY.txt`) against a physical floor, where they fit, and the speed and energy of the whole chip with each. |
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

The scripts run on a laptop. Each one says at its top what it tests and which files it writes, and marks every input as simulated, published or assumed. `architecture.py` reports the three-dimensional heat figures and the trained-model results when `thermal3d_results.json` and `llm_results.json` are present, as they are here.

`thermal3d.py`, `retention.py`, `noise.py`, `power.py` and `boundary.py` run the same way. `llm_test.py` needs more, and nothing is downloaded for you:

```bash
.venv/bin/pip install torch transformers
```

It expects three open models from Hugging Face, each in its own folder (`config.json`, `model.safetensors` and the tokenizer files): `llm/models/SmolLM2-135M` from `HuggingFaceTB/SmolLM2-135M`, `llm/models/SmolLM2-360M` from `HuggingFaceTB/SmolLM2-360M` and `llm/models/Qwen2.5-0.5B` from `Qwen/Qwen2.5-0.5B`. It also expects the WikiText-2 raw text as `llm/data/wikitext/wiki.train.raw` and `wiki.test.raw`. Together they take about 1.9 GB, and the full run takes over an hour on a laptop. Then:

```bash
.venv/bin/python -I llm_test.py --model SmolLM2-135M --suite full
```

## Licence

Text, figures and data (`paper.md`, `references.json`, `figures/`, the result and log files, and the `.md` files) are released under [CC BY 4.0](LICENSE-CC-BY-4.0.md). Code (`*.py`, `chip3d/`) is released under the [MIT licence](LICENSE). © 2026 Marcus A. Fall.

## Cite

Marcus A. Fall. *Dual charge compute: an inference chip that reads its weights in place.* Design study, 19 December 2026. https://dual-charge-compute.vercel.app/paper/

## How this was made

The author directed the design. The simulations were written and run, and the paper was drafted, with an AI assistant (Claude). Sources were checked against publishers' records, and `references.json` says which were read in full.
