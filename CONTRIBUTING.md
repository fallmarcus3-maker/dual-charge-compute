# Contributing

This project is a proposal, not a result. It is one person's design study of an inference chip, made from published measurements and simulation. Nothing has been built or measured. Parts of it are probably wrong, and we would rather learn that in public than defend it. If you know this field better than we do, that is the reason your view is wanted.

You do not need to be polite about the ideas, and you do not need to fix what you find. "This number is wrong, and here is why" is a full contribution.

## What helps most

1. **Show that a claim fails.** Pick any claim in the paper or on the site and say why it is wrong, overstated or already known. The weakest points we know of are in section 5 of the paper and on the [Contribute page](https://dual-charge-compute.vercel.app/contribute/).
2. **Point to work we missed or misread.** The paper cites 86 sources, and 22 of them were checked only from an abstract, a citation record or a summary of the page.
3. **Share a measurement.** Read noise, retention, cell-to-cell scatter or write behaviour of electrochemical cells at small sizes would settle questions that simulation cannot.
4. **Run the simulations and break them.** Every number comes from a script in this repository. Change an assumption and see what happens to the result.
5. **Propose a better design.** A different cell, a different read-out, a different way to hold the conversation.

## Where to post

| You want to | Use |
|---|---|
| Challenge a claim | [New issue: Challenge a claim](https://github.com/fallmarcus3-maker/dual-charge-compute/issues/new?template=challenge.yml) |
| Correct a number, a unit or a citation | [New issue: Correction](https://github.com/fallmarcus3-maker/dual-charge-compute/issues/new?template=correction.yml) |
| Share a measurement or a paper | [New issue: Evidence](https://github.com/fallmarcus3-maker/dual-charge-compute/issues/new?template=evidence.yml) |
| Talk through an idea or a different design | [Discussions](https://github.com/fallmarcus3-maker/dual-charge-compute/discussions) |
| Change a script, the paper or the site | A pull request |

## Changing code or text

```bash
python3 -m venv .venv
.venv/bin/pip install -r requirements.txt
.venv/bin/python architecture.py
```

- Run `architecture.py` first. `modules.py`, `network.py`, `context.py`, `limits.py`, `thermal3d.py`, `retention.py`, `noise.py`, `power.py` and `site_build.py` read what it writes. `llm_test.py` also needs PyTorch, the transformers library and model files; the README says which. Each script says at its top what it tests, how to run it and which files it writes.
- Every input is a named constant near the top of its script, marked as simulated, published or assumed. Keep it that way, and give a source for anything marked published.
- If a change moves a number in the paper, say so in the pull request: old value, new value, and why.
- Commit the regenerated result files together with the script, so the code and the numbers never disagree.
- `paper.md` is the source of the paper. `[@key]` is a citation whose key is in `references.json`, and `::figure` and `::chart` lines are drawn by `site_build.py`.

## What happens to a contribution

- We aim to answer every one in the open, with reasons.
- If it holds, the scripts, the paper and the site are changed, and the change is recorded in [CORRECTIONS.md](CORRECTIONS.md) with your name, unless you ask to be left out.
- If we disagree, we say why and the thread stays open. Nothing is closed or removed for being critical.
- If nobody can tell who is right, it joins the list of open questions.

## Ground rules

- Criticise the work as hard as you like. Be decent to people.
- Evidence decides: a citation, a calculation or a measurement. Reputation does not.
- Do not post anything confidential, or anything you have no right to share.
- By contributing you agree that your contribution is released under this repository's licences: MIT for code, CC BY 4.0 for text, figures and data.
