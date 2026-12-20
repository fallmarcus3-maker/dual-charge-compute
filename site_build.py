"""site_build.py: builds the companion site into site/ from the files in this folder.

Standard library only. Everything on the site is generated from the paper (paper.md, references.json,
figures/), the 3D model (chip3d/index.html) and the scripts, logs and result files of the simulations.

Run:  .venv/bin/python site_build.py                 builds site/
      .venv/bin/python site_build.py --doc DIR       also writes each paper section as markdown into DIR
"""
import html, io, json, keyword, re, shutil, sys, tokenize
from urllib.parse import quote
from pathlib import Path

ROOT = Path(__file__).parent
OUT = ROOT / "site"
E = html.escape
J = lambda name: json.loads((ROOT / name).read_text())

NAV = [("home", "/", "Overview"), ("paper", "/paper/", "Paper"), ("model", "/model/", "3D model"),
       ("findings", "/findings/", "Findings"), ("files", "/files/", "Files"), ("contribute", "/contribute/", "Contribute")]

# file -> what it is. Order is the order of the work.
FILES = [
    ("Paper", [
        ("paper.md", "The paper as plain text, with citation keys."),
        ("references.json", "Every source the paper cites, with its link and what was checked."),
        ("limits.py", "The limits set by physics, worked out from the design's own numbers."),
        ("limits_run.log", "Output of limits.py."),
        ("limits_results.json", "The limits as data."),
    ]),
    ("The chip", [
        ("architecture.py", "The whole chip from one set of dimensions: cell, tile, stack, block, die, speed, energy, heat. It computes the first design and, beside it, the chip as revised after the trained-model test. Every input is marked as simulated, published or assumed."),
        ("architecture.json", "Every number the 3D model and the paper show."),
        ("modules.py", "Cells arranged for one job each: the adder bus, reference columns and table stacks that were kept, and five ideas that were dropped."),
        ("modules_run.log", "Output of modules.py."),
        ("modules_results.json", "Module tests as data."),
        ("network.py", "Many chips, one model: what crosses a link, link ports, layouts, models from 70 billion to 100 trillion weights, and how error grows with depth."),
        ("network_run.log", "Output of network.py."),
        ("network_results.json", "Networking results as data."),
        ("context.py", "The conversation memory: attention computed inside arrays of charge-storing cells, tested on three small attention tasks."),
        ("context_run.log", "Output of context.py."),
        ("context_results.json", "Conversation memory tests as data."),
    ]),
    ("Answers to review", [
        ("llm_test.py", "Three small trained language models run with the chip's error: matrix error and bounded attention apart and together, the outliers, and what rescues them. Needs PyTorch, the transformers library and the model files."),
        ("llm_run.log", "Output of llm_test.py."),
        ("llm_results.json", "Trained-model tests as data."),
        ("thermal3d.py", "The write in three dimensions: one stack at 400 °C among cool neighbours, the heat reaching the logic, and hand estimates of stress."),
        ("thermal3d_run.log", "Output of thermal3d.py."),
        ("thermal3d_results.json", "Heat model results as data."),
        ("retention.py", "How long a weight holds, if the loss does not follow one barrier."),
        ("retention_run.log", "Output of retention.py."),
        ("retention_results.json", "Retention tests as data."),
        ("noise.py", "Slow and step-like noise of one cell, from the number of electrons that carry its current."),
        ("noise_run.log", "Output of noise.py."),
        ("noise_results.json", "Noise estimates as data."),
        ("power.py", "Power of the whole chip: drivers, digital logic, clock, static draw and the refresh of conversations from outside memory, as low, middle and high estimates."),
        ("power_run.log", "Output of power.py."),
        ("power_results.json", "The power budget as data."),
        ("boundary.py", "The analog-digital edge: what crosses it per token, published converters against a physical floor, where they fit, and the speed and energy of the whole chip under each."),
        ("boundary_run.log", "Output of boundary.py."),
        ("boundary_results.json", "The converter and edge study as data."),
        ("adc_survey_extract.csv", "The rows of Murmann's converter survey that boundary.py reads, under the survey's BSD licence (LICENSE-ADC-SURVEY.txt)."),
    ]),
    ("Earlier steps", [
        ("sim.py", "First comparison: candidate ion chips against a conventional memory chip in the same area."),
        ("results.json", "Results of sim.py."),
        ("inference.py", "Inference-only chip with lithium cells: how long weights hold, from the electrolyte's leakage."),
        ("inference_results.json", "Results of inference.py."),
        ("stress.py", "Stress tests: a stronger conventional baseline, area per weight, wire resistance, full-size arithmetic."),
        ("stress_results.json", "Results of stress.py."),
        ("cells.py", "Cell bake-off: six published ion cells in the same architecture."),
        ("cells_results.json", "Results of cells.py."),
        ("chip.py", "A small working chip in simulation: program, run, age ten years, refresh, swap the model."),
        ("chip_oxide.json", "Life cycle with the oxide cell."),
        ("chip_proton.json", "Life cycle with a proton cell."),
        ("levels.py", "What if a cell holds only a few levels? Also the comparison with flash memory."),
        ("levels_results.json", "Results of levels.py."),
        ("shrink.py", "Shrinking: charge stored on a surface against ions stored in a volume."),
        ("shrink_results.json", "Results of shrink.py."),
    ]),
    ("Project", [
        ("README.md", "What the project is, how to run it, licence and citation."),
        ("CONTRIBUTING.md", "How to challenge, correct or extend the work, and what happens to a contribution."),
        ("CORRECTIONS.md", "Every claim withdrawn, weakened or fixed so far, and the loose ends we know of."),
        ("site_build.py", "Builds this site from the files above."),
    ]),
]


def personal_details(text):
    """Things that must never reach the public site: this machine's user name and home folder, and mail addresses."""
    home = Path.home()
    roots = ["/" + d + "/" for d in ("home", "Users")]          # spelled in pieces so this file does not trip its own check
    found = [w for w in [home.name, str(home)] + roots if w in text]
    found += [m for m in re.findall(r"[\w.+-]+@[\w-]+\.[a-z]{2,}", text) if not m.endswith(("@2x.png", "@3x.png"))]
    return found

CSS = r"""
:root{
  color-scheme:light dark;
  --bg:#f5f2ea; --panel:#fffdf8; --ink:#14181d; --mute:#55606b; --line:#d8d2c4;
  --ion:#a6500a; --electron:#1a5fbf; --good:#1c7446; --bad:#b0271f;
  --sans:"IBM Plex Sans",system-ui,-apple-system,"Segoe UI",sans-serif;
  --serif:"IBM Plex Serif",Georgia,"Times New Roman",serif;
  --mono:"IBM Plex Mono",ui-monospace,Menlo,monospace;
  --cds-text-primary:var(--ink); --cds-text-secondary:var(--mute);
  --cds-chart-axis:#7f8994; --cds-chart-grid:#e2ddd0; --cds-chart-muted:#a9b0b8; --cds-chart-reference:#55606b;
  --cds-chart-reference-tint:#ebe6d9;
  --cds-chart-categorical-1:var(--electron); --cds-chart-categorical-2:var(--ion);
  --cds-chart-status-good:var(--good); --cds-chart-status-critical:var(--bad); --cds-chart-status-warning:var(--ion);
}
@media (prefers-color-scheme:dark){:root{
  --bg:#0a0e13; --panel:#111922; --ink:#e7edf3; --mute:#93a4b5; --line:#263442;
  --ion:#ffb454; --electron:#5aa9ff; --good:#58c38b; --bad:#ff8078;
  --cds-chart-axis:#5d6c7b; --cds-chart-grid:#1c2732; --cds-chart-muted:#44525f; --cds-chart-reference:#93a4b5;
  --cds-chart-reference-tint:#151e28;
}}
*{box-sizing:border-box;min-width:0}
html{-webkit-text-size-adjust:100%;scroll-behavior:smooth}
body{margin:0;background:var(--bg);color:var(--ink);font:17px/1.6 var(--sans)}
a{color:var(--electron);text-underline-offset:.15em}
a:focus-visible,button:focus-visible,summary:focus-visible{outline:2px solid var(--electron);outline-offset:2px;border-radius:3px}
.top{display:flex;flex-wrap:wrap;align-items:center;gap:4px 22px;padding:14px clamp(16px,4vw,40px);border-bottom:1px solid var(--line);position:sticky;top:0;background:color-mix(in srgb,var(--bg) 92%,transparent);backdrop-filter:blur(8px);z-index:5}
.brand{font:600 16px var(--sans);color:var(--ink);text-decoration:none;margin-right:auto;display:flex;align-items:center;gap:9px}
.brand i{display:inline-flex;gap:3px}.brand i b{width:9px;height:9px;border-radius:50%;background:var(--ion)}.brand i b+b{background:var(--electron)}
.top nav{display:flex;flex-wrap:wrap;gap:2px 16px}
.top nav a{color:var(--mute);text-decoration:none;font-size:15px;padding:4px 0;border-bottom:2px solid transparent}
.top nav a:hover{color:var(--ink)}.top nav a[aria-current]{color:var(--ink);border-color:var(--ion)}
main{max-width:68rem;margin:0 auto;padding:clamp(24px,5vw,56px) clamp(16px,4vw,40px) 72px}
h1,h2,h3{line-height:1.2;text-wrap:balance;margin:0}
.kicker{font:600 12.5px var(--sans);letter-spacing:.09em;text-transform:uppercase;color:var(--mute);margin:0 0 14px}
.hero h1{font:600 clamp(34px,5.4vw,58px)/1.08 var(--serif);letter-spacing:-.01em;max-width:17ch}
.hero .lede{font-size:clamp(18px,2vw,21px);max-width:44rem;margin:20px 0 0;color:var(--ink)}
.hero .lede b{font-weight:600}.ion{color:var(--ion)}.electron{color:var(--electron)}
.cta{display:flex;flex-wrap:wrap;gap:12px;margin:28px 0 0}
.btn{display:inline-block;font:600 16px var(--sans);text-decoration:none;padding:11px 20px;border-radius:9px;border:1px solid var(--ink);color:var(--ink)}
.btn.solid{background:var(--ink);color:var(--bg)}.btn:hover{border-color:var(--ion)}
.status{display:inline-block;margin:26px 0 0;font-size:14.5px;color:var(--mute);border:1px solid var(--line);border-radius:999px;padding:4px 14px;background:var(--panel)}
.status b{color:var(--ink);font-weight:600}
.stats{display:grid;grid-template-columns:repeat(auto-fit,minmax(210px,1fr));gap:0;margin:48px 0 0;border:1px solid var(--line);border-radius:14px;background:var(--panel);overflow:hidden}
.stat{padding:20px 22px;border-right:1px solid var(--line);border-bottom:1px solid var(--line);margin:0 -1px -1px 0}
.stat b{display:block;font:600 30px/1.1 var(--serif);font-variant-numeric:tabular-nums}
.stat span{display:block;color:var(--mute);font-size:14.5px;margin-top:6px}
section{margin:64px 0 0}
section>h2{font:600 clamp(24px,3vw,31px) var(--serif);margin:0 0 10px}
section>p.lead{max-width:46rem;color:var(--mute);margin:0 0 22px}
figure{margin:22px 0;padding:18px;border:1px solid var(--line);border-radius:14px;background:var(--panel)}
figure svg{display:block;width:100%;height:auto}
figcaption{font-size:14.5px;color:var(--mute);margin-top:12px;max-width:52rem}
figcaption b{color:var(--ink);font-weight:600}
.cards{display:grid;grid-template-columns:repeat(auto-fit,minmax(260px,1fr));gap:16px}
.card{border:1px solid var(--line);border-radius:14px;padding:20px 22px;background:var(--panel)}
.card h3{font:600 19px var(--sans);margin:0 0 8px}.card p{margin:0;color:var(--mute);font-size:15.5px}
.card.i{border-top:3px solid var(--ion)}.card.e{border-top:3px solid var(--electron)}
.frame{border:1px solid var(--line);border-radius:14px;overflow:hidden;background:#0a0e13;aspect-ratio:16/10;position:relative}
.frame iframe{border:0;width:100%;height:100%;display:block}
.two{display:grid;grid-template-columns:repeat(auto-fit,minmax(300px,1fr));gap:16px}
.two ul{margin:0;padding-left:20px}.two li{margin:6px 0;color:var(--mute);font-size:15.5px}.two li b{color:var(--ink);font-weight:600}
table{border-collapse:collapse;width:100%;font-size:15px;font-variant-numeric:tabular-nums}
.scroll{overflow-x:auto;border:1px solid var(--line);border-radius:12px;background:var(--panel);margin:16px 0}
th,td{padding:9px 14px;text-align:left;border-bottom:1px solid var(--line);vertical-align:top}
th{font:600 13px var(--sans);letter-spacing:.03em;color:var(--mute);background:color-mix(in srgb,var(--line) 30%,transparent);vertical-align:bottom}
tr:last-child td{border-bottom:0}
td.n,th.n{text-align:right}td.n{white-space:nowrap}
@media (max-width:640px){.scroll td:first-child,.scroll th:first-child{min-width:11.5em}}
tr.pick td{font-weight:600}
code,pre{font-family:var(--mono);font-size:.88em}
pre{overflow-x:auto;background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:14px 16px;line-height:1.5;margin:14px 0}
details{border:1px solid var(--line);border-radius:12px;background:var(--panel);margin:12px 0}
summary{cursor:pointer;padding:11px 16px;font-weight:600;font-size:15px}
details pre{border:0;border-top:1px solid var(--line);border-radius:0 0 12px 12px;margin:0;font-size:12.5px}
.src{font-size:14px;color:var(--mute);margin:8px 0 0}
footer{border-top:1px solid var(--line);padding:22px clamp(16px,4vw,40px) 40px;color:var(--mute);font-size:14px}
footer p{max-width:68rem;margin:0 auto 6px}
.by b{color:var(--ink);font-weight:600}
.card a.more{display:inline-block;margin-top:12px;font:600 15px var(--sans)}
.plain{max-width:46rem;padding-left:22px}.plain li{margin:8px 0}
td a.go{white-space:nowrap;font-weight:600}

/* paper */
.paper{max-width:46rem;margin:0 auto;font:18px/1.68 var(--serif)}
.paper h1{font:600 clamp(30px,4.6vw,44px)/1.12 var(--serif);margin:0 0 14px}
.paper .by{font:15px var(--sans);color:var(--mute);margin:0 0 8px;display:flex;flex-wrap:wrap;gap:6px 14px;align-items:center}
.paper h2{font:600 25px var(--serif);margin:46px 0 12px;padding-top:6px}
.paper h3{font:600 17px var(--sans);margin:28px 0 6px}
.paper p{margin:0 0 15px}.paper li{margin:5px 0}
.paper .abstract{font-size:17px;line-height:1.6;border-left:3px solid var(--ion);padding:2px 0 2px 20px;margin:24px 0 8px}
.paper table{font:14.5px/1.45 var(--sans)}
.paper figure{margin:26px -10px}
.paper sup.c{font:600 12.5px var(--sans);line-height:0;white-space:nowrap}.paper sup.c a{text-decoration:none}
.paper .math{margin:16px 0;padding:6px 0;overflow-x:auto;text-align:center;font-size:17px}
.paper ol.refs{font:14.5px/1.5 var(--sans);padding-left:30px;color:var(--mute)}
.paper ol.refs li{margin:9px 0;scroll-margin-top:80px}.paper ol.refs li:target{color:var(--ink)}
.paper ol.refs i{color:var(--ink);font-style:normal;font-weight:500}
.toc{font:15px var(--sans);border:1px solid var(--line);border-radius:12px;background:var(--panel);padding:14px 20px;margin:26px 0}
.toc ol{margin:6px 0 0;padding-left:20px;columns:2;column-gap:32px}.toc li{margin:3px 0}
@media (max-width:640px){.toc ol{columns:1}.paper{font-size:17px}.paper figure{margin:22px 0}}

/* files */
.filelist td:first-child{font-family:var(--mono);font-size:14px;white-space:nowrap}
.code{counter-reset:ln;font:13px/1.55 var(--mono);background:var(--panel);border:1px solid var(--line);border-radius:12px;padding:12px 0;overflow-x:auto;margin:14px 0}
.code span.l{display:block;padding:0 16px 0 0;white-space:pre}
.code span.l::before{counter-increment:ln;content:counter(ln);display:inline-block;width:4.2em;padding-right:1.2em;text-align:right;color:var(--mute);opacity:.6;user-select:none}
.code .c{color:var(--good)}.code .s{color:var(--ion)}.code .k{color:var(--electron);font-weight:600}.code .n{color:var(--mute)}
.crumb{font-size:14.5px;color:var(--mute);margin:0 0 10px}
h1.page{font:600 clamp(28px,4vw,40px) var(--serif);margin:0 0 10px}
p.intro{max-width:46rem;color:var(--mute);margin:0 0 8px}
@media print{
  :root{--bg:#fff;--panel:#fff;--ink:#000;--mute:#333;--line:#bbb;--ion:#8a4000;--electron:#0b3f8f}
  .top,footer,.toc,.cta{display:none} main{padding:0;max-width:none} .paper{font-size:11pt;max-width:none}
  a{color:inherit;text-decoration:none} figure,table,.scroll{break-inside:avoid} .paper h2{break-after:avoid}
}
@media (prefers-reduced-motion:reduce){html{scroll-behavior:auto}}
"""

FONTS = ('<link rel="preconnect" href="https://fonts.googleapis.com"><link rel="preconnect" href="https://fonts.gstatic.com" crossorigin>'
         '<link href="https://fonts.googleapis.com/css2?family=IBM+Plex+Mono:wght@400;600&family=IBM+Plex+Sans:wght@400;500;600;700'
         '&family=IBM+Plex+Serif:ital,wght@0,400;0,600;1,400&display=swap" rel="stylesheet">')


def page(title, body, active, desc, head=""):
    nav = "".join(f'<a href="{h}"{" aria-current=" + chr(34) + "page" + chr(34) if k == active else ""}>{t}</a>' for k, h, t in NAV)
    return f"""<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>{E(title)}</title>
<meta name="description" content="{E(desc)}">
<meta name="author" content="{E(META['author'])}">
<meta property="og:title" content="{E(title)}">
<meta property="og:description" content="{E(desc)}">
{FONTS}
<link rel="stylesheet" href="/assets/site.css">
{head}
</head>
<body>
<header class="top"><a class="brand" href="/"><i><b></b><b></b></i>Dual charge compute</a><nav aria-label="Sections">{nav}</nav></header>
<main>
{body}
</main>
<footer><p>A proposal, not a result. No chip has been built and nothing here was measured in a lab. Every number comes from the scripts on the <a href="/files/">Files</a> page or from the papers in the <a href="/paper/#references">references</a>. If something is wrong, <a href="/contribute/">tell us</a>.</p>
<p>© 2026 {E(META['author'])}. Text, figures and data: <a href="https://creativecommons.org/licenses/by/4.0/">CC BY 4.0</a>. Code: MIT. <a href="{META['repo']}">Repository</a>.</p></footer>
</body>
</html>
"""


# ---------------------------------------------------------------- figures and charts
KEBAB = ("strokeWidth strokeDasharray strokeLinecap strokeLinejoin strokeOpacity textAnchor fontSize fontWeight fontFamily fontStyle "
         "fillOpacity markerEnd markerStart letterSpacing dominantBaseline").split()


def figure_svg(name):
    """figures/<name>.svg holds static SVG written with JSX attribute names (so the same text draws in the shared doc)."""
    s = (ROOT / "figures" / f"{name}.svg").read_text().strip()
    for k in KEBAB:
        s = s.replace(f" {k}=", " " + re.sub(r"([A-Z])", lambda m: "-" + m.group(1).lower(), k) + "=")
    return re.sub(r"\s+data-claude-[a-z-]+='[^']*'", "", s)


def bars(rows, unit="%", pick=None, width=760, label_w=330, fmt="{:.1f}", note=None):
    """Horizontal bars. rows: (label, value). pick: label drawn in the accent colour."""
    top, h, gap = 12, 22, 10
    vmax = max(v for _, v in rows) * 1.08
    x0, x1 = label_w, width - 70
    out = []
    for i, (lab, v) in enumerate(rows):
        y = top + i * (h + gap); w = (x1 - x0) * v / vmax
        col = "var(--cds-chart-categorical-1)" if lab == pick else "var(--cds-chart-muted)"
        out.append(f"<text x='{x0 - 12}' y='{y + 15}' text-anchor='end' font-size='13.5' font-weight='{600 if lab == pick else 400}' fill='var(--cds-text-primary)'>{E(lab)}</text>"
                   f"<rect x='{x0}' y='{y}' width='{w:.1f}' height='{h}' rx='3' fill='{col}'><title>{E(lab)}: {fmt.format(v)}{unit}</title></rect>"
                   f"<text x='{x0 + w + 8:.1f}' y='{y + 15}' font-size='13.5' font-weight='{600 if lab == pick else 400}' fill='var(--cds-text-primary)'>{fmt.format(v)}{unit}</text>")
    H = top + len(rows) * (h + gap) + (22 if note else 2)
    if note: out.append(f"<text x='16' y='{H - 6}' font-size='12.5' fill='var(--cds-text-secondary)'>{E(note)}</text>")
    return f"<svg viewBox='0 0 {width} {H}' role='img' aria-label='{E(note or 'bar chart')}' font-family='IBM Plex Sans, sans-serif'><line x1='{x0}' x2='{x0}' y1='{top - 4}' y2='{top + len(rows) * (h + gap) - gap + 4}' stroke='var(--cds-chart-axis)'/>{''.join(out)}</svg>"


def lines(series, xs, xlabel, ylabel, width=760, height=330, ymax=None, marks=None):
    """series: (name, [y...], colour, bold). xs on a log axis."""
    import math
    l, r, t, b = 62, 210, 18, 46
    ymax = ymax or max(max(y) for _, y, *_ in series) * 1.12
    X = lambda x: l + (math.log(x) - math.log(xs[0])) / (math.log(xs[-1]) - math.log(xs[0])) * (width - l - r)
    Y = lambda y: height - b - y / ymax * (height - t - b)
    out = []
    step = 5 if ymax <= 40 else 10
    for g in range(0, int(ymax) + 1, step):
        out.append(f"<line x1='{l}' x2='{width - r}' y1='{Y(g):.1f}' y2='{Y(g):.1f}' stroke='var(--cds-chart-grid)'/><text x='{l - 8}' y='{Y(g) + 4:.1f}' text-anchor='end' font-size='12.5' fill='var(--cds-text-secondary)'>{g}%</text>")
    for x in xs:
        out.append(f"<text x='{X(x):.1f}' y='{height - b + 18}' text-anchor='middle' font-size='12.5' fill='var(--cds-text-secondary)'>{x}</text>")
    for x, lab in (marks or []):
        out.append(f"<line x1='{X(x):.1f}' x2='{X(x):.1f}' y1='{t}' y2='{height - b}' stroke='var(--cds-chart-reference)' stroke-dasharray='3 4'/><text x='{X(x) + 5:.1f}' y='{t + 11}' font-size='12' fill='var(--cds-text-secondary)'>{E(lab)}</text>")
    for name, ys, col, bold in series:
        pts = " ".join(f"{X(x):.1f},{Y(y):.1f}" for x, y in zip(xs, ys))
        out.append(f"<polyline points='{pts}' fill='none' stroke='{col}' stroke-width='{2.5 if bold else 1.75}'/>")
        for x, y in zip(xs, ys):
            out.append(f"<circle cx='{X(x):.1f}' cy='{Y(y):.1f}' r='{4 if bold else 3}' fill='{col}'><title>{E(name)}, {x} layers: {y:.1f}%</title></circle>")
        out.append(f"<text x='{X(xs[-1]) + 10:.1f}' y='{Y(ys[-1]) + 4:.1f}' font-size='13' font-weight='{600 if bold else 400}' fill='var(--cds-text-primary)'>{E(name)}</text>")
        if bold:
            for x, y in zip(xs, ys):
                if Y(y) + 20 > height - b - 4: continue          # would sit on the axis
                out.append(f"<text x='{X(x):.1f}' y='{Y(y) + 20:.1f}' text-anchor='middle' font-size='12' fill='var(--cds-text-primary)'>{y:.1f}</text>")
    out.append(f"<text x='{(l + width - r) / 2}' y='{height - 6}' text-anchor='middle' font-size='13' fill='var(--cds-text-secondary)'>{E(xlabel)}</text>")
    out.append(f"<text x='{l - 46}' y='{t + 2}' font-size='13' fill='var(--cds-text-secondary)'>{E(ylabel)}</text>")
    return f"<svg viewBox='0 0 {width} {height}' role='img' aria-label='{E(ylabel)} against {E(xlabel)}' font-family='IBM Plex Sans, sans-serif'><line x1='{l}' x2='{width - r}' y1='{height - b}' y2='{height - b}' stroke='var(--cds-chart-axis)'/>{''.join(out)}</svg>"


def chart(name):
    if name == "error":
        r = J("modules_results.json")["bus"]["rows"]
        rows = [("One converter per tile column (first design)", r["as built: every tile converted (8 bits), added digitally"]),
                ("Adder bus, 1 reference column", r["adder bus: currents added first, one 8-bit conversion"]),
                ("Adder bus, 2 reference columns", r["adder bus, 2 reference columns"]),
                ("Adder bus, 4 reference columns", r["adder bus, 4 reference columns"]),
                ("Adder bus, 8 reference columns (design)", r["adder bus, 8 reference columns"]),
                ("Same, read for 200 ns", r["adder bus, 200 ns and 8 reference columns"]),
                ("Same, read for 400 ns", r["adder bus, 400 ns and 8 reference columns"])]
        return bars(rows, pick="Adder bus, 8 reference columns (design)", note="Error of one matrix result, as a share of a typical result. Read time 100 ns unless stated.")
    if name == "depth":
        d = J("network_results.json")["depth"]
        ks = sorted(d, key=float)
        xs = [int(x) for x in d[ks[0]]]
        ser = [(f"The design, {float(k) * 100:.1f}% per result" if i == 0 else f"One reference, {float(k) * 100:.1f}%", [d[k][str(x)] * 100 for x in xs],
                "var(--cds-chart-categorical-1)" if i == 0 else "var(--cds-chart-muted)", i == 0) for i, k in enumerate(ks)]
        return lines(ser, xs, "layers in the model (log scale)", "how far the output ends from the exact one", marks=[(80, "70B"), (126, "405B"), (320, "10 T")])
    raise KeyError(name)


# ---------------------------------------------------------------- the paper
def load_paper():
    text = (ROOT / "paper.md").read_text()
    refs = {r["key"]: r for r in J("references.json")}
    order = []
    for m in re.finditer(r"\[@([^\]]+)\]", text):
        for k in re.split(r"[;,]\s*", m.group(1)):
            k = k.strip().lstrip("@")
            if k not in refs: raise SystemExit(f"paper.md cites unknown source: {k}")
            if k not in order: order.append(k)
    unused = [k for k in refs if k not in order]
    if unused: print("   not cited:", ", ".join(unused))
    return text, refs, order


def ranges(ns):
    ns = sorted(set(ns)); out = []; i = 0
    while i < len(ns):
        j = i
        while j + 1 < len(ns) and ns[j + 1] == ns[j] + 1: j += 1
        out.append((ns[i], ns[j])); i = j + 1
    return out


def inline(s, order, refs, mode):
    def cite(m):
        ns = sorted(order.index(k.strip().lstrip("@")) + 1 for k in re.split(r"[;,]\s*", m.group(1)))
        if mode == "html":
            return '<sup class="c">[' + ", ".join(f'<a href="#ref-{n}">{n}</a>' for n in ns) + "]</sup>"
        return " " + ", ".join(f"[\\[{n}\\]]({refs[order[n - 1]]['url']})" for n in ns)
    if mode == "doc":
        return re.sub(r"\s?\[@([^\]]+)\]", cite, s)
    s = E(s, quote=False)
    s = re.sub(r"`([^`]+)`", r"<code>\1</code>", s)
    s = re.sub(r"\s?\[@([^\]]+)\]", cite, s)
    s = re.sub(r"\[([^\]]+)\]\(([^)\s]+)\)", r'<a href="\2">\1</a>', s)
    s = re.sub(r"\*\*([^*]+)\*\*", r"<strong>\1</strong>", s)
    s = re.sub(r"(?<![*\w])\*([^*\n]+)\*(?![*\w])", r"<em>\1</em>", s)
    return s


def md_html(text, order, refs):
    """A small markdown reader: headings, paragraphs, lists, pipe tables, fenced blocks, ::figure and ::chart lines."""
    il = lambda s: inline(s, order, refs, "html")
    out, toc, lines_, i, fig = [], [], text.split("\n"), 0, 0
    while i < len(lines_):
        ln = lines_[i]
        if not ln.strip(): i += 1; continue
        if ln.startswith("```"):
            lang, buf = ln[3:].strip(), []
            i += 1
            while not lines_[i].startswith("```"): buf.append(lines_[i]); i += 1
            i += 1
            body = "\n".join(buf)
            out.append(f'<div class="math" data-tex="{E(body)}">{E(body)}</div>' if lang in ("latex", "math") else f"<pre><code>{E(body)}</code></pre>")
            continue
        m = re.match(r"(#{1,3}) (.*)", ln)
        if m:
            lvl, t = len(m.group(1)), m.group(2)
            sid = re.sub(r"[^a-z0-9]+", "-", t.lower()).strip("-")
            if lvl == 2: toc.append((sid, t))
            out.append(f'<h{lvl} id="{sid}">{il(t)}</h{lvl}>'); i += 1; continue
        m = re.match(r"::(figure|chart) (\S+) \| (.*)", ln)
        if m:
            fig += 1
            svg = figure_svg(m.group(2)) if m.group(1) == "figure" else chart(m.group(2))
            out.append(f"<figure>{svg}<figcaption><b>Figure {fig}.</b> {il(m.group(3))}</figcaption></figure>"); i += 1; continue
        if ln.startswith("|"):
            rows = []
            while i < len(lines_) and lines_[i].startswith("|"):
                rows.append([c.strip() for c in lines_[i].strip().strip("|").split("|")]); i += 1
            num = [all(re.fullmatch(r"[~<>≈]?\s?[\d.,]+\s?(%|[a-zA-Zµ°/²³ ]{0,12})?", r[c]) or r[c] in ("", "-") for r in rows[2:]) for c in range(len(rows[0]))]
            cls = lambda c: ' class="n"' if num[c] and c else ""
            head = "".join(f"<th{cls(c)}>{il(x)}</th>" for c, x in enumerate(rows[0]))
            body = "".join("<tr>" + "".join(f"<td{cls(c)}>{il(x)}</td>" for c, x in enumerate(r)) + "</tr>" for r in rows[2:])
            out.append(f'<div class="scroll"><table><thead><tr>{head}</tr></thead><tbody>{body}</tbody></table></div>'); continue
        m = re.match(r"(- |\d+\. )", ln)
        if m:
            tag, items = ("ul" if m.group(1) == "- " else "ol"), []
            while i < len(lines_) and re.match(r"(- |\d+\. )", lines_[i]):
                items.append(re.sub(r"^(- |\d+\. )", "", lines_[i])); i += 1
            out.append(f"<{tag}>" + "".join(f"<li>{il(x)}</li>" for x in items) + f"</{tag}>"); continue
        buf = []
        while i < len(lines_) and lines_[i].strip() and not re.match(r"(#{1,3} |```|\||- |\d+\. |::)", lines_[i]):
            buf.append(lines_[i]); i += 1
        out.append(f"<p>{il(' '.join(buf))}</p>")
    return "\n".join(out), toc


def ref_html(r):
    note = f" {E(r['note'])}" if r.get("note") else ""
    return f"{E(r['authors'].rstrip('.'))}. <i>{E(r['title'])}</i>. {E(r['venue'])}. <a href=\"{E(r['url'])}\">{E(r.get('link_text') or 'link')}</a>.{note}"


def build_paper(doc_dir=None):
    text, refs, order = load_paper()
    title = re.match(r"# (.*)", text).group(1)
    body_md = "## " + text.split("\n## ", 1)[1]                # what sits between the title and the abstract is the author line
    body, toc = md_html(body_md.replace(META["site"] + "/", "/"), order, refs)
    body = body.replace('<h2 id="abstract">Abstract</h2>\n<p>', '<h2 id="abstract" hidden>Abstract</h2>\n<p class="abstract">', 1)
    reflist = "".join(f'<li id="ref-{n}">{ref_html(refs[k])}</li>' for n, k in enumerate(order, 1))
    toc_html = "".join(f'<li><a href="#{sid}">{E(re.sub(r"^[0-9]+ ", "", t))}</a></li>' for sid, t in toc if sid != "abstract") + '<li><a href="#references">References</a></li>'
    katex = ('<link rel="stylesheet" href="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.css">'
             '<script defer src="https://cdn.jsdelivr.net/npm/katex@0.16.11/dist/katex.min.js"></script>'
             "<script>addEventListener('DOMContentLoaded',()=>{if(!window.katex)return;document.querySelectorAll('.math').forEach(e=>{try{katex.render(e.dataset.tex,e,{displayMode:true,throwOnError:false})}catch(x){}})})</script>")
    html_ = f"""<article class="paper">
<p class="kicker">Design study · {META['date']}</p>
<h1>{E(title)}</h1>
<p class="by"><span><b>{E(META['author'])}</b></span><span>A proposal from simulation and arithmetic. Nothing described here has been built.</span></p>
<p class="by"><a href="/model/">3D model</a><a href="/findings/">Findings</a><a href="/files/">Code and results</a><a href="/contribute/">Tell us where it is wrong</a></p>
{body}
<h2 id="references">References</h2>
<ol class="refs">{reflist}</ol>
</article>"""
    html_ = html_.replace('<h2 id="1-overview"', f'<nav class="toc" aria-label="Contents"><b>Contents</b><ol>{toc_html}</ol></nav>\n<h2 id="1-overview"', 1)
    write("paper/index.html", page(title, html_, "paper", META["desc"], katex))
    if doc_dir:
        d = Path(doc_dir); d.mkdir(parents=True, exist_ok=True)
        parts = re.split(r"\n(?=## )", body_md.replace("```math", "```latex").strip())
        for n, part in enumerate(parts):
            (d / f"s{n}.md").write_text(inline(part, order, refs, "doc") + "\n")
        rl = "\n".join(f"{n}. {refs[k]['authors'].rstrip('.')}. {refs[k]['title']}. {refs[k]['venue']}. [{refs[k].get('link_text') or 'link'}]({refs[k]['url']})." + (f" {refs[k]['note']}" if refs[k].get("note") else "")
                       for n, k in enumerate(order, 1))
        (d / f"s{len(parts)}.md").write_text("## References\n\n" + rl + "\n")
        print(f"   doc sections written to {d} ({len(parts) + 1} files, {len(order)} references)")
    return len(order)


# ---------------------------------------------------------------- findings
def table(head, rows, pick=None, num=None):
    num = num or [i > 0 for i in range(len(head))]
    th = "".join(f'<th{" class=n" if num[i] else ""}>{E(h)}</th>' for i, h in enumerate(head))
    tr = "".join(f'<tr{" class=pick" if pick is not None and i == pick else ""}>' + "".join(f'<td{" class=n" if num[j] else ""}>{c if isinstance(c, str) and c.startswith("<") else E(str(c))}</td>' for j, c in enumerate(r)) + "</tr>" for i, r in enumerate(rows))
    return f'<div class="scroll"><table><thead><tr>{th}</tr></thead><tbody>{tr}</tbody></table></div>'


def revision_cost(A):
    """The revised chip beside the first design, from architecture.json."""
    rv = A["revised"]; fast, slow = rv["reads"]["100 ns"], rv["reads"]["400 ns"]; ro, ft, wr = rv["rotation"], rv["first_token"], rv["write"]
    first = fast["tokens_per_s_first_design"]; n = fast["conversations"]
    row = lambda name, e, tok, all_, mj: [name, f"{e['total_pct']:.1f}%", f"{e['thermal_pct']:.1f}%", f"{e['rounding_pct']:.1f}%" if e["rounding_pct"] else "none", f"{tok:,.0f}", f"{all_:,.0f}", f"{mj:.2f} mJ"]
    rows = [row("First design, rounding to 16 levels counted", rv["error_first_design_with_rounding"], first, first * n, fast["analog_mj_per_token"]),
            row("Revised, 16 levels, 100 ns read", fast["error_16_levels"], fast["tokens_per_s_one_stream"], fast["tokens_per_s_all_streams"], fast["analog_mj_per_token"]),
            row("Revised, cells at their own value, 100 ns read", fast["error_own_value"], fast["tokens_per_s_one_stream"], fast["tokens_per_s_all_streams"], fast["analog_mj_per_token"]),
            row("Revised, cells at their own value, 400 ns read", slow["error_own_value"], slow["tokens_per_s_one_stream"], slow["tokens_per_s_all_streams"], slow["analog_mj_per_token"])]
    pub = rv["error_first_design_as_published"]["total_pct"]
    return (table(["Version", "Error of one result", "of which thermal noise", "of which rounding", "Tokens per second, one conversation", f"All {n} conversations", "Arrays, per token"], rows, pick=3, num=[False] + [True] * 6)
            + f"<p class='src'>The first design's published error, {pub:.1f}% by these formulas, left rounding out as a property of the model. "
            f"<b>Rotation:</b> {ro['additions_per_token'] / 1e6:.0f} million additions per token inside the feed-forward blocks; sized as {ro['units']} units of {ro['adders_per_unit']:,} adders it takes {ro['mm2']:.1f} mm² of the digital band and adds {ro['delay_ns_per_layer']:.2f} ns to each layer, {rv['speed_lost_to_rotation_pct']:.1f}% of the speed. "
            f"<b>First token:</b> its {ft['numbers_held']:,} keys and values are held digitally, and every query scores and mixes them in with {ft['multiply_adds_per_token'] / 1e6:.1f} million multiply-adds per token. They are a fixed table if every conversation opens with the same start token; otherwise a host computer must work them out. "
            f"<b>Writing:</b> the same steps of about {wr['step_pct_of_range']:.0f}% of the range and the same time; only the targets change. "
            f"<b>Longer read:</b> halves thermal noise and costs {rv['speed_lost_to_longer_read_pct']:.0f}% of the speed. None of the digital circuits has been designed.</p>"
            + src("architecture.py", "architecture.json"))


def log_block(name, label=None):
    return f'<details><summary>{E(label or "Full output: " + name)}</summary><pre>{E((ROOT / name).read_text().rstrip())}</pre></details>'


def src(*names):
    return '<p class="src">From ' + ", ".join(f'<a href="/files/{n}.html">{n}</a>' for n in names) + "</p>"


def big(n):
    for v, s in ((1e12, "trillion"), (1e9, "billion"), (1e6, "million")):
        if n >= v: return f"{n / v:.3g} {s}"
    return f"{n:,.0f}"


def secs(s):
    for v, u in ((3.156e7, "years"), (86400, "days"), (3600, "hours"), (60, "minutes")):
        if s >= v: return f"{s / v:,.3g} {u}"
    for v, u in ((1, "s"), (1e-3, "ms"), (1e-6, "µs"), (1e-9, "ns")):
        if s >= v: return f"{s / v:.3g} {u}"
    return "0 s"


def cond(lo, hi):
    """A conductance range in siemens, in the unit that keeps the numbers short."""
    v, u = (1e-6, "µS") if hi >= 1e-6 else (1e-9, "nS")
    return f"{lo / v:,.3g} to {hi / v:,.3g} {u}"


def llm_numbers():
    """The few trained-model figures quoted outside the findings tables, read from llm_results.json."""
    LM = J("llm_results.json"); t = lambda m, n: LM[m]["results"][n]["times_exact"]
    best = sorted(t(m, "everything, analog targets and a 400 ns read") for m in ("SmolLM2-135M", "SmolLM2-360M"))
    return dict(best=f"{best[0]:.1f} to {best[-1]:.1f}", clip=f"{t('Qwen2.5-0.5B', 'B. attention scores clipped to +-16 nats, nothing else'):.0f}")


def build_findings():
    A, M, N, L, C = J("architecture.json"), J("modules_results.json"), J("network_results.json"), J("limits_results.json"), J("context_results.json")
    S = []
    add = lambda h, lead, *body: S.append(f'<section id="{re.sub(r"[^a-z0-9]+", "-", h.lower()).strip("-")}"><h2>{E(h)}</h2><p class="lead">{lead}</p>{"".join(body)}</section>')

    b = L["budget"]; th = L["thermal"]
    add("What limits one matrix result",
        f"One result is off by about {b['simulated_pct']:.1f}% of a typical result. Thermal noise in the cells and the counting of ions account for almost all of it; converters and wires do not.",
        f"<figure>{chart('error')}<figcaption>Averaging eight reference columns removes most of the reference's own noise. Reading for longer lowers thermal noise at the cost of speed.</figcaption></figure>",
        table(["Source of error", "Share of a typical result", "What sets it"],
              [["Thermal noise in the cells", f"{b['parts_pct']['thermal']:.1f}%", f"4kT per hertz times conductance; {th['energy_per_weight_kt']:,.0f} kT spent per weight per read"],
               ["Scatter in the stored ion count", f"{b['parts_pct']['stored']:.1f}%", f"{L['counting']['mobile_ions']:,.0f} mobile ions per cell, scatter of one over the square root"],
               ["Wire resistance left after calibration", f"{b['parts_pct']['wires']:.1f}%", "30 nm tungsten lines, 256 cells long"],
               ["8-bit converter", f"{b['parts_pct']['converter']:.1f}%", "rounding to 256 steps"],
               ["All four together", f"{b['root_sum_square_pct']:.1f}%", f"simulated: {b['simulated_pct']:.1f}%"]], pick=4, num=[False, True, False]),
        "<p class='src'>Not in this budget: slow noise inside the cells, estimated separately <a href='#slow-and-step-like-noise'>below</a>. If each cell's conductance wandered by a share of itself, a result would be off by: "
        + "; ".join(f"{k.split(' of ')[0]} → {v['result_error_pct']:.1f}%" for k, v in b["slow_noise_what_if"].items()) + ".</p>",
        f"<p class='src'>Rounding the weights themselves to 16 levels changes a result by {M['bus']['level_step_error_pct']:.1f}%; that is a property of the model as stored, and the same on any chip that keeps 4-bit weights.</p>",
        src("modules.py", "limits.py"), log_block("limits_run.log"), log_block("modules_run.log"))


    # ---- trained language models on the simulated chip
    LM = J("llm_results.json"); order = ("SmolLM2-135M", "SmolLM2-360M", "Qwen2.5-0.5B"); models = [m for m in order if m in LM] + [m for m in LM if m not in order]
    short = {"SmolLM2-135M": "SmolLM2, 135 million weights", "SmolLM2-360M": "SmolLM2, 362 million", "Qwen2.5-0.5B": "Qwen2.5, 494 million"}
    def times(m, name):
        r = LM[m]["results"].get(name)
        if r is None: return "not run"
        t = r["times_exact"]
        return "over 100,000" if t > 1e5 else f"{t:,.0f}" if t >= 100 else f"{t:.1f}" if t >= 10 else f"{t:.2f}"
    mhead = [short.get(m, m) for m in models]
    def mtable(first, rows, pick=None): return table([first] + mhead, [[label] + [times(m, name) for m in models] for label, name in rows], pick=pick)
    f = {m: LM[m]["facts"] for m in models}
    pc = lambda v: f"{v * 100:.0f}%" if v >= 0.095 else f"{v * 100:.1f}%"
    facts = table(["Measured on the exact model"] + mhead,
        [["Layers, width"] + [f"{f[m]['layers']}, {f[m]['width']}" for m in models],
         ["Perplexity on the test text"] + [f"{LM[m]['results']['exact model']['perplexity']:.1f}" for m in models],
         ["Tokens of test text scored"] + [f"{LM[m]['tokens']:,}" for m in models],
         ["Attention heads whose scores go beyond 16 nats"] + [pc(f[m]["score_size_nats_per_head"]["share_of_heads_over_16"]) for m in models],
         ["Share of all attention scores beyond 16 nats"] + [pc(f[m]["share_of_scores_beyond_16_nats"]) for m in models],
         ["The same, leaving out the first token"] + [pc(f[m]["share_of_scores_beyond_16_nats_without_first_token"]) for m in models],
         ["Largest input to a matrix over a typical one: median matrix, worst matrix"] + [f"{f[m]['input_peak_over_typical']['median']:,.0f}, {f[m]['input_peak_over_typical']['max']:,.0f}" for m in models],
         ["The same, leaving out the first token"] + [f"{f[m]['input_peak_over_typical_without_first_token']['median']:,.0f}, {f[m]['input_peak_over_typical_without_first_token']['max']:,.0f}" for m in models],
         ["Kurtosis of matrix inputs (3 for a bell curve)"] + [f"{f[m]['input_kurtosis_median']:.0f}" for m in models],
         ["Largest value in the list between layers over a typical one"] + [f"{f[m]['list_peak_over_typical']['median']:,.0f}" for m in models],
         ["The same, rotated and leaving out the first token"] + [f"{f[m]['list_peak_over_typical_rotated_without_first_token']['median']:.1f}" for m in models]])
    groups = []
    for r in LM[models[0]]["results"].values():
        if r["group"] not in groups: groups.append(r["group"])
    def group_table(g):
        names = [n for n, r in LM[models[0]]["results"].items() if r["group"] == g]
        return "<details><summary>" + E(g if g != "Reference" else "Reference") + f" ({len(names)} settings)</summary>" + mtable("Setting", [(n + (" (on held-out text)" if LM[models[0]]["results"][n].get("on_tuning_text") else ""), n) for n in names]) + "</details>"
    n0 = LM[models[0]]
    add("Trained language models on the simulated chip",
        f"Three small open language models were run with the chip's errors in place of exact arithmetic, and nothing was retrained. As first drawn, the chip turns all three into noise. Revised, it leaves the two SmolLM2 models at {llm_numbers()['best']} times the exact perplexity. The third, Qwen2.5, fails on the bound the chip puts on attention scores: {llm_numbers()['clip']} times the exact perplexity from that bound alone.",
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>The two variables apart, then together</h3><p class='lead'>Weights are exact here; the only errors are the ones named. Every figure on this page is perplexity divided by that of the exact model: 1.00 is no loss, 2 means the model is as unsure as if it were choosing among twice as many words.</p>",
        mtable("Error applied", [("A. Every matrix result off by 8.4% of a typical result, attention exact", "A. matrix error 8.4% on every matrix, attention exact"),
                                 ("B. Attention scores clipped to ±16 nats, nothing else", "B. attention scores clipped to +-16 nats, nothing else"),
                                 ("B. Attention as the chip reads it: 32-level keys and values, noisy scores, 16 nats", "B. attention as the chip reads it, scores bounded to 16 nats"),
                                 ("C. Both together", "C. both: matrix error 8.4% and attention as the chip reads it")]),
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>Outliers, and what rescues them</h3><p class='lead'>One step of the chip at a time, with no noise. The design set its ranges as if every value followed a bell curve. Trained models do not: a few values, most of them on the first token, are thousands of times larger than the rest.</p>",
        mtable("Step", [("Inputs as 8-bit pulses, full scale 3.3 times typical (as designed)", "8-bit inputs, full scale 3.3 x typical (as designed)"),
                        ("  full scale at the largest value seen", "8-bit inputs, full scale at the largest value seen"),
                        ("  as designed, with the first token computed digitally", "8-bit inputs as designed, first token exact"),
                        ("  and the top 1% of input channels computed exactly", "8-bit inputs, first token exact, top 1% of input channels computed exactly"),
                        ("  and input channels rescaled to share the range", "8-bit inputs, first token exact, input channels rescaled to share the range"),
                        ("  and the rotated layout", "8-bit inputs, first token exact, rotated layout"),
                        ("Weights at 16 levels, one scale per matrix, clipped at 2.5 sd (as designed)", "16 levels, one scale per matrix, clipped at 2.5 sd (as designed)"),
                        ("  one scale per output, range at the largest weight", "16 levels, one scale per output, range at the largest weight"),
                        ("  and the top 1% of weights kept exact", "16 levels per output, top 1% of weights kept exact"),
                        ("  rotated layout, clipped at 2.5 sd", "16 levels per output, rotated layout, clipped at 2.5 sd"),
                        ("List between layers at 8 bits, range at the largest value", "list between layers at 8 bits, range at the largest value"),
                        ("  rotated layout, first token digital", "list at 8 bits, first token exact, rotated layout")]),
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>The chip with its noise</h3><p class='lead'>Rounding, write scatter, thermal noise, wires and converters together. Ranges for the tuned rows were picked on held-out training text, never on the test text.</p>",
        mtable("Chip", [("As designed", "chip as designed"),
                        ("As designed, first token computed digitally", "chip as designed, first token exact"),
                        ("Same layout, ranges tuned to the model", "plain layout, ranges tuned to the model, first token exact"),
                        ("  and the top 1% of input channels computed exactly", "plain layout tuned, top 1% of input channels computed exactly"),
                        ("  and the top 1% of weights kept exact", "plain layout tuned, top 1% of weights kept exact"),
                        ("Revised: rotated layout, first token digital, ranges tuned, 16 levels", "revised chip: rotated layout, first token exact, ranges tuned, 16 levels"),
                        ("  with a 400 ns read", "revised chip, 400 ns read"),
                        ("Revised, cells written to analog targets instead of 16 levels", "revised chip, cells written to analog targets"),
                        ("  with a 400 ns read", "revised chip, analog targets, 400 ns read"),
                        ("Everything: revised chip, attention as the chip reads it, 8-bit list", "everything: revised chip, attention as the chip reads it, 8-bit list"),
                        ("Everything, analog targets and a 400 ns read", "everything, analog targets and a 400 ns read"),
                        ("  with attention over the model's own score range", "everything, analog targets, 400 ns, attention over the model's own score range")], pick=5),
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>What the revision costs</h3>"
        "<p class='lead'>The revised chip keeps every part and changes how a model is stored and read. The error of one result is worked out with the same formulas for both versions; what trained models made of each is in the table above.</p>",
        revision_cost(A),
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>What the models look like inside</h3>", facts,
        f"<p class='src'>No model was retrained. The first model ran every setting on {n0['tokens']:,} tokens with {n0['chips_per_noisy_setting']} simulated chips per noisy setting; the other two ran the main settings on fewer tokens with one chip. "
        "These models are 150 to 500 times smaller than the 70-billion-weight target, and nothing here says how a model of that size would behave. The rotated layout follows published methods for rounding language models, which find a fast structured rotation better than the random one used here.</p>",
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>Every setting</h3>" + "".join(group_table(g) for g in groups),
        src("llm_test.py", "llm_results.json"), log_block("llm_run.log"))

    # ---- answers to review: heat, holding, slow noise, whole-chip power
    T3, RT, NZ, PW = J("thermal3d_results.json"), J("retention_results.json"), J("noise_results.json"), J("power_results.json")
    c0 = T3["cases"][0]; hc = c0["hot_cells_c"]; st = c0["stress"]; die = T3["die"]
    case_name = {"as designed": "As designed", "heater also under the staircases": "Heater also under the staircases"}
    def case_label(c):
        n = c["case"]
        if n.startswith("logic wiring conducts"): return "Logic wiring conducts three times worse across its layers"
        if n.startswith("line contacts end"): return "Line contacts end on top of the wiring"
        if n.startswith("barrier at 0.3"): return "Heat barrier conducts 0.3 W/m/K instead of 0.2"
        return case_name.get(n, n)
    add("The write in three dimensions",
        f"A conduction model of one stack held at an average of 400 °C among 80 cool ones. The logic underneath survives, by a smaller margin than first estimated. The stack itself is far from evenly hot: its cells span {hc['coolest']:.0f} to {hc['hottest']:.0f} °C, so one flat heater cannot write it evenly.",
        table(["Case", "Heater power", "Cells in the hot stack", "Within 25 °C of 400 °C", "Coolest cell writes", "Top of the logic wiring", "Hottest neighbour cell"],
              [[case_label(c), f"{c['heater_w'] * 1e3:.0f} mW", f"{c['hot_cells_c']['coolest']:.0f} to {c['hot_cells_c']['hottest']:.0f} °C", f"{c['hot_cells_c']['share_within_25c_of_400'] * 100:.0f}%",
                f"{c['hot_cells_c']['coolest_cell_writes_times_slower']:.0f} times slower", f"{max(c['wiring_top_c']['under_cells_max'], c['wiring_top_c']['under_staircases_max']):.0f} °C",
                f"{max(v['hottest'] for v in c['neighbour_cells_c'].values()):.0f} °C"] for c in T3["cases"]], pick=0),
        f"<p class='src'>The one-dimensional model used before gave {c0['heater_w_1d'] * 1e3:.0f} mW per stack, {c0['wiring_top_c']['one_d_model']:.0f} °C at the wiring and an evenly hot stack. "
        f"In the three-dimensional model the tungsten lines carry heat out to the staircases: cells within 1 µm of the edge average {hc['mean_by_distance_from_edge_um']['0-1']:.0f} °C and cells more than 4 µm in average {hc['mean_by_distance_from_edge_um']['over 4']:.0f} °C. "
        f"The transistors under the hot stack reach {c0['silicon_top_c']['under_hot_stack_max']:.0f} °C. Slower writing is worked out for a 1.1 eV barrier.</p>",
        table(["Stress, estimated by hand from these temperatures", "Estimate", "Compare with"],
              [["Tungsten lines, if the stack is held in place", f"{st['tungsten_line_stress_mpa']:.0f} MPa", "The strength of thin tungsten lines, which we did not check against a source"],
               ["Shear in the porous barrier at the stack edge", f"{st['barrier_shear_at_edge_mpa']:.0f} MPa", "Tens of MPa, poorly known"],
               ["Energy available to peel the stack off", f"{st['peel_energy_j_per_m2']:.2f} J/m²", "6 J/m² taken for porous dielectrics in a packaging study"],
               ["Copper wiring under the staircases", f"{st['copper_stress_if_held_mpa']:.0f} MPa", "146 to 234 MPa, calculated for fine-grained copper in vias: past yield"],
               ["Zirconia shell of a cell", f"{st['zirconia_shell_stress_mpa']:.0f} MPa", "Stiffness and expansion are those of the bulk ceramic, not of a 5 nm film"]], num=[False, True, False]),
        f"<p class='src'>Whole die: {die['w_per_cm2_over_ion_area']:.0f} W/cm² over the ion area during a reload at 200 W, beyond air cooling. Held to 100 W/cm², a reload takes {die['reload_hours_if_held_to_100_w_per_cm2']:.1f} hours. "
        f"Hot stacks must be scattered: side by side they would dissipate {die['if_hot_stacks_were_side_by_side_w_per_cm2'] / 1e3:.0f} kW/cm². No stress simulation has been run, and the model is steady conduction on a coarse grid.</p>",
        src("thermal3d.py", "thermal3d_results.json"), log_block("thermal3d_run.log"))

    yrs = RT["years_single_barrier"]; slow = RT["times_slower_at_85c_by_barrier_ev"]; B_, C_ = RT["B"], RT["C"]
    fmt_y = lambda y: f"{y * 365:.0f} days" if y < 1 else f"{y:,.0f} years" if y >= 10 else f"{y:.1f} years"
    add("How long a weight holds",
        f"The first draft gave about 15,000 years at 85 °C. That came from one assumption: a single 1.1 eV barrier, scaled from hours at 400 °C. Three tests show the assumption is not supported, in either direction. Ten years needs a barrier of {RT['barrier_needed_for_10_years_ev']:.2f} eV or more.",
        table(["If the loss follows one barrier of", "Ions move slower at 85 °C than at 400 °C by", "Time to lose half a level at 85 °C"],
              [[f"{k} eV", f"{slow[k]:,.0f} times", fmt_y(yrs[k])] for k in yrs], pick=list(yrs).index("1.1")),
        table(["If a second, easier path exists with a barrier of", "and carries one millionth of the 400 °C loss", "one ten-thousandth", "one hundredth", "one tenth", "Ten years needs its share under"],
              [[f"{k} eV"] + [fmt_y(v["by_share_at_400c"][x]) for x in ("1e-06", "0.0001", "0.01", "0.1")] + [("any share" if v["largest_share_for_10_years"] > 0.99 else f"{v['largest_share_for_10_years'] * 100:.0f}%")] for k, v in RT["A_two_paths_years"].items()]),
        f"<p class='src'><b>The measured loss is not a 1.1 eV process.</b> Such a process would run {B_['times_faster_at_600c_if_1p1_ev']:.0f} times faster at 600 °C than at 400 °C and erase the cell within a day; the same paper reports {B_['loss_in_24h_at_600c_reported_pct']:.0f}% lost. "
        f"So that loss cannot be scaled to 85 °C with any barrier. <b>The authors credit phase separation,</b> which holds a level without any barrier, in principle for longer than 15,000 years. "
        f"<b>It may not survive the shrink.</b> Theory has the tendency to separate survive only above about {C_['separation_survives_above_widths']} boundary widths; the {C_['pillar_nm']:.0f} nm pillar separates if that boundary is narrower than {C_['widest_boundary_that_still_separates_nm']:.1f} nm in tantalum oxide, which has not been measured. "
        f"The measured channel had {C_['measured_channel_area_over_pillar_area'] / 1e9:.1f} billion times the pillar's area. If the phases do not separate, a comparable cell holds for about {C_['solid_solution_hold_s_at_85c']:.0f} s at 85 °C.</p>",
        src("retention.py", "retention_results.json"), log_block("retention_run.log"))

    hg = NZ["hooge"]["0.002"]; tg = NZ["telegraph"]; month = "since the weights were written a month ago"
    add("Slow and step-like noise",
        "Not modelled in the first draft. The slow noise of a cell is set by the electrons that carry its current, perhaps a few hundred, and not by its 12,000 ions. How many electrons there are depends on a mobility nobody has measured for this oxide, so the answer spans a factor of about 30.",
        table(["Electron mobility, cm²/V·s", "Electrons in a mid-level cell", "Slow noise of one cell over a month", "Added to the error of a result", "One trapped electron shifts a mid-level cell by"],
              [[m, f"{hg[m]['electrons_mid_level']:,.0f}", f"{hg[m]['cell_noise'][month] * 100:.1f}%", f"{hg[m]['result_error'][month] * 100:.0f}%" if hg[m]['result_error'][month] >= 0.095 else f"{hg[m]['result_error'][month] * 100:.1f}%", f"{tg[m]['step_mid_level'] * 100:.2g}%"] for m in hg]),
        table(["Extra noise per cell", "Error of one matrix result"], [[f"{float(k) * 100:g}%", f"{v:.1f}%"] for k, v in NZ["matrix_error_with_extra_cell_noise_pct"].items()]),
        "<p class='src'>The slow noise uses the usual constant for 1/f noise in metals and semiconductors, 0.002, which is confirmed here only second-hand and varies by orders of magnitude between materials. "
        "Noise measured on phase-change memory, a different kind of cell, would be worse: "
        + ", ".join(f"{v * 100:.0f}%" for v in NZ["phase_change_memory_measured"]["result_error"].values()) + " on a result across its measured range. "
        "The 8.4% holds only at the favourable end. A noise spectrum measured on one scaled cell would settle it. If it is bad, the levers are a larger pillar, several cells per weight, or storing each weight as the difference of two cells.</p>",
        src("noise.py", "noise_results.json"), log_block("noise_run.log"))

    tw, tm, cmp_ = PW["total_w"], PW["total_mj_per_token"], PW["comparison"]
    rows = [[r["name"]] + [f"{r['mj_per_token'][k]:.3f}" for k in ("low", "mid", "high")] for r in PW["rows"]]
    rows.append(["Whole chip, mJ per token"] + [f"{tm[k]:.2f}" for k in ("low", "mid", "high")])
    rows.append(["Whole chip, watts"] + [f"{tw[k]:.0f}" for k in ("low", "mid", "high")])
    lr = PW["longer_read"]
    add("Power of the whole chip",
        f"The first draft quoted the analog arrays alone: {PW['analog_mj_per_token']:.2f} mJ per token, {PW['analog_mj_per_token'] * PW['tokens_per_s'] / 1e3:.1f} W. With digital logic, clock, drivers, static draw, the refresh of conversations from outside memory and delivery loss, the chip uses {tw['low']:.0f} to {tw['high']:.0f} W. The spread is wide because the digital side has not been designed.",
        table(["Energy per token, mJ", "Low", "Middle", "High"], rows, pick=len(rows) - 2),
        table(["Read time", "Thermal noise", "Tokens per second, one conversation", "Analog energy per token", "Whole chip, mJ per token", "Whole chip, watts"],
              [["100 ns (as designed)", "as designed", f"{PW['tokens_per_s_one_conversation']:,.0f}", f"{PW['analog_mj_per_token']:.2f} mJ", f"{tm['low']:.2f} to {tm['high']:.2f}", f"{tw['low']:.0f} to {tw['high']:.0f}"]] +
              [[k, f"× {v['thermal_error_times']:.2f}", f"{v['tokens_per_s_one_conversation']:,.0f}", f"{v['analog_mj_per_token']:.2f} mJ", f"{v['total_mj_per_token']['low']:.2f} to {v['total_mj_per_token']['high']:.2f}", f"{v['total_w']['low']:.0f} to {v['total_w']['high']:.0f}"] for k, v in lr.items()]),
        f"<p class='src'>Against digital arithmetic alone for the same model ({cmp_['digital_arithmetic_only_45nm_mj']:.0f} mJ per token at 45 nm, {cmp_['digital_arithmetic_only_7nm_mj']:.1f} mJ at 7 nm), the arrays alone looked {cmp_['ratios']['analog_only_vs_45nm_arithmetic']:.0f} times better. "
        f"The whole chip is {cmp_['ratios']['whole_chip_vs_7nm_arithmetic']['high']:.0f} to {cmp_['ratios']['whole_chip_vs_7nm_arithmetic']['low']:.0f} times better than 7 nm arithmetic alone. Measured servers use far more because they also move every weight; setting an unbuilt estimate against a measurement flatters the estimate. "
        f"Reloading the weights costs {PW['reload']['joules'] / 1e6:.1f} MJ of heater energy, {PW['reload']['average_w']['monthly']:.1f} W averaged over a month or {PW['reload']['average_w']['daily']:.0f} W if done daily; that is not in the totals.</p>",
        src("power.py", "power_results.json"), log_block("power_run.log"))

    BD = J("boundary_results.json"); bc = BD["cases"]; fl = BD["floor"]; sv = BD["survey"]
    order = ["as drawn, pooled", "as drawn", "published today", "published 6-bit", "engineered target", "physical floor"]
    label = {"as drawn, pooled": "As drawn, as the project reported it", "as drawn": "As drawn, electron converters counted where they sit",
             "published today": "Smallest published 8-bit converter, shared", "published 6-bit": "Smallest published 6-bit converter, shared",
             "engineered target": "Engineered target, 30 µm², 5 ns (assumed)", "physical floor": "Physical floor, 2 µm², under 1 ns (8-bit steps, 6.6 effective bits)"}
    rows = []
    for k in order:
        a, b = bc[f"{k}, 100 ns read"], bc[f"{k}, 400 ns read"]
        rows.append([label[k], f"{a['placement']['ion_conversion_ns_per_read']:.0f} ns", f"{a['tokens_per_s_one_conversation']:,.0f} / {b['tokens_per_s_one_conversation']:,.0f}",
                     f"{a['times_cerebras_70b']:.1f} / {b['times_cerebras_70b']:.1f}", f"{a['error_pct']:.1f}% / {b['error_pct']:.1f}%", f"{a['mj_per_token']['total']:.2f} / {b['mj_per_token']['total']:.2f}"])
    pub = bc["published today, 400 ns read"]
    add("The analog-digital edge",
        f"Every token sends {BD['crossings']['ion_results_per_token'] / 1e6:.1f} million results out of the weight arrays and {BD['crossings']['electron_results_per_token'] / 1e6:.1f} million out of the conversation band through converters. "
        f"The smallest published 8-bit converter is {sv['smallest_8b']['area_um2']:,.0f} µm²; a physical floor worked out here is about {fl['area_um2']:.0f} µm² and {fl['energy_pj'] * 1000:.0f} fJ, with 8-bit steps but only {fl['effective_bits']:.1f} effective bits once its own noise is counted. "
        f"With today's converter shared in turn, one conversation still runs at {pub['tokens_per_s_one_conversation']:,.0f} tokens per second with the 400 ns read, {pub['times_cerebras_70b']:.1f} times the fastest published digital result for a 70B model. "
        "The design as drawn has too few converters in the conversation band, and its calibration constants sit in memory far too slow to read every token.",
        table(["Converter", "Conversion per read", "Tokens/s, one conversation (100 / 400 ns read)", "Times Cerebras", "Error of a result", "mJ per token"], rows, pick=2),
        f"<p class='src'>Cerebras reported 2,100 tokens per second for a 70B model in October 2024, measured by Artificial Analysis, on a system of wafer-scale chips; its release does not say whether that is for one user. "
        f"The converter table further up this page counts the conversion time alone, which is why it gives higher speeds for the same converters. "
        f"The error of a result here holds the arrays' own noise only: the buffers and amplifiers in front of the converters have not been sized. "
        f"The engineered target and the floor are estimates, not circuits; the target's area has a precedent in image-sensor converters of 35 µm², which convert thousands of times more slowly. "
        f"The digital logic between matrices is still the largest share of the energy, and its cost per operation is an assumption.</p>",
        src("boundary.py", "boundary_results.json"), log_block("boundary_run.log"))

    toy = M["toy"]
    add("Accuracy on a small test network",
        f"A 1,024 → 512 → 10 classifier scores {toy['software'] * 100:.1f}% in software and within half a point of that on the simulated chip. The test is too easy to tell the designs apart; it shows only that nothing is broken.",
        table(["Top conductance", "Read time", "One converter per column", "Adder bus", "Adder bus, 8 references"],
              [[f"{r['g_top_ns']:.0f} nS", f"{r['t_read_ns']:.0f} ns", f"{r['as_built'] * 100:.1f}%", f"{r['bus'] * 100:.1f}%", f"{r['bus_8_references'] * 100:.1f}%"] for r in toy["rows"]], pick=1),
        src("modules.py", "modules_results.json"))

    g, x, p, k, t = M["gates"], M["exact"]["rows"][0], M["pair"], M["checksum"], M["table"]
    add("Module ideas: three kept, five dropped",
        "Arranging cells into modules that each do one precise job was tested idea by idea. Sums and look-up tables suit the cells; logic and exact arithmetic do not.",
        table(["Idea", "Verdict", "Why"],
              [["Adder bus: join the column currents of up to 128 stacks, convert once", "Kept", f"{A['speed']['times_fewer_conversions']:.1f} times fewer conversions per token, with the same error"],
               ["Eight averaged reference columns", "Kept", "Error of a result falls from 11.2% to 8.4% for 3% more cells"],
               ["Table stacks: cells as 8-level read-only memory", "Kept", f"{t['stacks']} stacks hold {t['calibration_mb'] + t['trim_mb']:.0f} MB of correction tables in {t['mm2']:.2f} mm²; as 2 nm memory that is {t['sram_mm2_at_38_mbit']:.0f} mm²"],
               ["Logic gates and adders made of cells", "Dropped", f"A 3-input majority gate needs a {g['rows'][0]['read_ns']:.1f} ns read; a logic gate takes about {g['logic_gate_ps']:.0f} ps"],
               ["Exact sums, one bit at a time", "Dropped", f"{x['time_vs_analog']:.0f} times slower and {M['exact']['cells_per_weight']} cells per weight"],
               ["Residue arithmetic", "Dropped", "Errors of a few percent wrap around the modulus and become large errors"],
               ["Two cells per weight, coarse and fine", "Dropped", f"Halves the weights on the die to {p['weights_on_die_billion']:.1f} billion; the test network does not need it"],
               ["A checksum column per tile", "Dropped", f"A direct self-test takes {k['direct_self_test_ms_per_stack']:.1f} ms per stack and finds the same faults"]], num=[False, False, False]),
        src("modules.py", "modules_results.json"))

    rows = []
    for m in N["models"]:
        a = m["at"]["8192"]
        rows.append([m["name"] + ("" if m["source"] == "paper" else " (assumed shape)"), big(m["weights"]), f"{m['chips']:,}", str(m["layers"]), f"{m['tokens_per_s_one_conversation']:,.0f}",
                     f"{a['conversations']}", f"{a['tokens_per_s_all']:,.0f}", f"{a['total_mj']:.2f}", f"{a['watts']:,.0f}", f"{m['hops_share_of_time_pct']:.2f}%"])
    c = N["chip"]
    add("Many chips, one model",
        f"A model is cut only between layers, so one list of numbers per token crosses each link: {N['models'][0]['bits_per_hop']:,} bits for an 8,192-wide model, against billions of bits for a layer of weights. Links cost under 1% of the time up to about a trillion weights.",
        table(["Model", "Weights", "Chips", "Layers", "Tokens/s, one conversation", "Conversations of 8,192 tokens", "Tokens/s, all", "mJ per token", "Watts", "Time spent in links"], rows),
        f"<p class='src'>One chip holds {big(c['usable_weights_per_chip'])} weights beside its own tables. Each link port is one advanced-package module: {N['link']['port_gbps']:,.0f} Gbit/s, {N['link']['short_pj_bit']} pJ per bit, {N['link']['port_edge_mm']} mm of die edge. A {N['slab']['side_mm']:.0f} mm square of uncut wafer holds {N['slab']['chips']} chips, {big(N['slab']['weights'])} weights. The 100-trillion row is the limit case: reads take many passes and links take over a third of the time.</p>",
        src("network.py", "network_results.json"), log_block("network_run.log"))

    add("Error grows slowly with depth",
        "In a stack of random layers with every matrix result off by a fixed share, the output drifts further from the exact one as layers are added, by about 2.7 points per doubling. These are random layers, not a trained model.",
        f"<figure>{chart('depth')}<figcaption>A 320-layer model would need about 6% per result (a 400 ns read) to end where an 80-layer model ends today.</figcaption></figure>",
        src("network.py", "network_results.json"))

    h, w, q = L["holding"], L["wires"], L["charge"]
    add("Limits set by physics",
        "Each limit is a formula evaluated with the design's own numbers.",
        table(["Limit", "Formula", "For this design"],
              [["Thermal noise against energy", "energy per weight per read ≥ 15.5 kT ÷ error²", f"{th['energy_per_weight_j']:.2e} J per weight buys {th['thermal_error_pct']:.1f}%; 1% would cost {th['bound_j']['1%']:.1e} J"],
               ["Ion counting", "levels ≤ √N ÷ margin + 1", f"{L['counting']['mobile_ions']:,.0f} ions → 16 levels, {L['counting']['margin_sigmas']:.1f} sigma apart"],
               ["Wires", "signal lost ≈ ⅔ × segment resistance × mean conductance × rows × columns", f"{w['by_tile']['256 x 256']:.1f}% at 256 × 256; {w['by_tile']['1024 x 1024']:.0f}% at 1,024 × 1,024"],
               ["Holding against writing", "rate ∝ exp(−E ÷ kT), one barrier for both", f"ions move {h['slower_at_85c_than_400c']:.1e} times slower at 85 °C than at 400 °C"],
               ["Converters", "thermal floor 8 kT × signal-to-noise", f"{L['converters']['walden_fj_per_step']:.1f} fJ per step assumed; the floor is {L['converters']['times_above_floor']:.0f} times lower"],
               ["Charge storage", "noise voltage = √(kT ÷ C)", f"{q['capacitor_ff']} fF, {q['electrons']:.0f} electrons → {q['levels_at_4_sigma']} levels possible, {q['levels_used']} used"]], num=[False, False, False]),
        "<h3 style='font:600 18px var(--sans);margin:26px 0 4px'>Would a published converter do?</h3><p class='lead'>The design assumes a converter smaller than any published one. Substituting two published converters, each serving many lines in turn, keeps the design working. That needs a circuit that holds every line's value and switches it to a converter, which is untested.</p>",
        table(["Converter", "Area", "Fit under 32 stacks", "Conversion time per read", "Tokens per second", "Converter energy per token", "Error of one result"],
              [[k[0].upper() + k[1:], f"{o['um2']:,.0f} µm²", str(o["fit_under_32_stacks"]), f"{o['conversion_ns_per_read']:.0f} ns", f"{o['tokens_per_s']:,.0f}", f"{o['converter_mj_per_token']:.3f} mJ", f"{o['result_error_pct']:.1f}%"] for k, o in L["converters"]["options"].items()]),
        src("limits.py", "limits_results.json"))

    cells = J("cells_results.json")
    rows = []
    for name, v in cells.items():
        c_ = v["cell"]; t85 = v["temps"]["85"]
        rows.append([name, str(c_["levels"]), cond(c_["g_min"], c_["g_max"]), secs(t85["hold_s"]) + (" or more" if t85["capped"] else ""), f"{v['signal_lost'] * 100:.1f}%", secs(v["reload_s"])])
    add("Which ion cell",
        "Six published cells were put into the same architecture. Lithium and fast proton cells lose their weights within hours at 85 °C. Oxygen cells on zirconia hold them, but at their published conductance nearly all the signal is lost in the wires, so the design scales the cell down until it conducts nanosiemens.",
        table(["Cell (as published)", "Levels", "Conductance", "Holds at 85 °C", "Signal lost in wires, 256 × 256", "Time to reload a small chip"], rows, num=[False, True, False, False, True, False]),
        "<p class='src'>The cell values were entered from each paper during the study. The source check for the paper re-read four of them; the two titanium oxide rows could not be re-read and a later paper reports much shorter retention for one of them, so the paper does not use them.</p>",
        src("cells.py", "cells_results.json"))

    lv, sh = J("levels_results.json"), J("shrink_results.json")
    add("How many levels, and how small",
        f"A network trained for 8 to 16 levels per weight runs within a point of full precision (software {lv['software_full_precision'] * 100:.1f}%). Ions fill a volume while stored electrons sit on a surface, so the ion cell keeps more levels as it shrinks.",
        table(["Levels per cell", "Bits", "Software, trained for it", "Simulated chip"], [[r["levels"], f"{r['bits']:.1f}", f"{r['software'] * 100:.1f}%", f"{r['chip'] * 100:.1f}%"] for r in lv["rows"]]),
        table(["Cell side", "Cell type", "Carriers", "Noise, share of window", "Levels possible", "Simulated chip"],
              [[f"{r['side_nm']} nm", r["cell"], f"{r['carriers']:,.0f}", f"{r['noise'] * 100:.2f}%", r["levels_possible"], f"{r['chip_acc'] * 100:.1f}%"] for r in sh["rows"]], num=[False, False, True, True, True, True]),
        src("levels.py", "shrink.py"))

    ox = J("chip_oxide.json")
    add("A small chip through its life",
        f"Four tiles holding {ox['weights']:,} weights were programmed, run, aged and reprogrammed in simulation, with wire resistance solved as a resistor network.",
        table(["Step", "Accuracy", "Time", "Heater energy"], [[s["label"], f"{s['acc'] * 100:.1f}%" if s.get("acc") else "", s.get("time", ""), s.get("heater", "")] for s in ox["steps"]], num=[False, True, True, True]),
        src("chip.py", "chip_oxide.json", "chip_proton.json"))

    hd = C["headline"]
    rows = []
    for mode, tasks in hd.items():
        for task, v in tasks.items():
            rows.append([mode.capitalize(), task.capitalize(), f"{v['software'] * 100:.1f}%", f"{v['chip'] * 100:.1f}%", f"{v['score_span_nats']:.0f}", f"{v['score_noise_nats']:.2f}"])
    add("The conversation memory",
        "Attention computed inside arrays of charge-storing cells matches software on three small tasks at 8,192 tokens, provided the model keeps its attention scores within a fixed range. A model whose scores grow freely fails when it must weigh many tokens evenly.",
        table(["Model", "Task", "Software", "Simulated chip", "Score range, nats", "Score noise, nats"], rows, num=[False, False, True, True, True, True]),
        src("context.py", "context_results.json"), log_block("context_run.log"))

    r0 = J("results.json")
    add("First comparison: ions against conventional memory in the same area",
        f"The work began with one question: in a fixed {r0['budget_um2']:.0f} µm² of weight array, which chip classifies best? Storing the weight as an ion count beat 2 nm conventional memory because each cell holds several bits.",
        table(["Chip", "Weights that fit", "Accuracy, fresh", "Accuracy after 1 year"], [[c_["name"], f"{c_['weights']:,}", f"{c_['acc']['fresh'] * 100:.1f}%", f"{c_['acc']['1 year'] * 100:.1f}%"] for c_ in r0["chips"]]),
        src("sim.py", "results.json", "stress.py", "inference.py"))

    body = ('<p class="kicker">Test findings</p><h1 class="page">What the simulations show</h1>'
            '<p class="intro">Every table and chart on this page is drawn from the result files when the site is built. The scripts that made them are on the <a href="/files/">Files</a> page. Each result is a simulation of a model we chose, not a measurement: if the model is wrong, so is the result. <a href="/contribute/">Tell us where</a>.</p>' + "".join(S))
    write("findings/index.html", page("Findings · Dual charge compute", body, "findings", "Simulation results for the dual charge inference chip: error budget, module tests, networking, limits, cell choice."))


# ---------------------------------------------------------------- files
def highlight_py(src_):
    lines_ = src_.split("\n")
    marks = [[] for _ in lines_]
    fs = {getattr(tokenize, n, -1) for n in ("FSTRING_START", "FSTRING_MIDDLE", "FSTRING_END")}
    try:
        for tok in tokenize.generate_tokens(io.StringIO(src_).readline):
            cls = ("c" if tok.type == tokenize.COMMENT else "s" if tok.type == tokenize.STRING or tok.type in fs else "n" if tok.type == tokenize.NUMBER
                   else "k" if tok.type == tokenize.NAME and keyword.iskeyword(tok.string) else None)
            if not cls: continue
            (r0, c0), (r1, c1) = tok.start, tok.end
            for r in range(r0, r1 + 1):
                a, b_ = (c0 if r == r0 else 0), (c1 if r == r1 else len(lines_[r - 1]))
                if b_ > a: marks[r - 1].append((a, b_, cls))
    except (tokenize.TokenError, IndentationError, SyntaxError):
        pass
    out = []
    for line, ms in zip(lines_, marks):
        pos, buf = 0, []
        for a, b_, cls in sorted(ms):
            if a < pos: continue
            buf += [E(line[pos:a]), f'<span class="{cls}">{E(line[a:b_])}</span>']; pos = b_
        out.append("".join(buf) + E(line[pos:]))
    return out


def build_files():
    groups = []
    for gname, files in FILES:
        rows = []
        for name, what in files:
            p = ROOT / name
            if not p.exists(): continue
            text = p.read_text()
            (OUT / "raw" / name).write_text(text)
            body_lines = highlight_py(text.rstrip("\n")) if name.endswith(".py") else [E(x) for x in text.rstrip("\n").split("\n")]
            code = "".join(f'<span class="l">{x}</span>' for x in body_lines)
            n = len(body_lines)
            body = (f'<p class="crumb"><a href="/files/">Files</a> / {E(name)}</p><h1 class="page">{E(name)}</h1><p class="intro">{E(what)}</p>'
                    f'<p class="src">{n:,} lines · <a href="/raw/{name}" download>download</a></p><div class="code">{code}</div>')
            write(f"files/{name}.html", page(f"{name} · Dual charge compute", body, "files", what))
            rows.append([f'<a href="/files/{name}.html">{E(name)}</a>', what, f"{n:,}"])
        groups.append(f"<section><h2>{E(gname)}</h2>" + table(["File", "What it is", "Lines"], rows, num=[False, False, True]).replace("<table>", '<table class="filelist">') + "</section>")
    body = ('<p class="kicker">Code and results</p><h1 class="page">Every script, log and result file</h1>'
            '<p class="intro">The scripts need Python with numpy and scipy and run on a laptop. Each one states at its top what it tests and how to run it; inputs are marked as simulated, published or assumed. '
            'Run <code>architecture.py</code> first, then <code>modules.py</code>, <code>network.py</code> and <code>limits.py</code>. '
            'One script needs more: <code>llm_test.py</code> uses PyTorch and the transformers library, and expects three small open models and a test text in a folder beside it, which it does not download itself; its first lines say which. '
            f'The same files are in the <a href="{META["repo"]}">repository</a>, where you can change them and send the change back.</p>' + "".join(groups))
    write("files/index.html", page("Files · Dual charge compute", body, "files", "Source code, run logs and result files for the dual charge inference chip design study."))


# ---------------------------------------------------------------- model and home
def build_model():
    s = (ROOT / "chip3d" / "index.html").read_text()
    s = re.sub(r'<meta name="claude:[^>]*>\n?', "", s)
    back = ('<a href="/" style="position:fixed;right:18px;top:40px;z-index:7;font:600 13px \'IBM Plex Sans\',sans-serif;color:#e7edf3;background:#111922;'
            'border:1px solid #263442;border-radius:8px;padding:6px 12px;text-decoration:none">← Paper and findings</a>')
    s = s.replace("<body>", "<body>\n" + back, 1) if "<body>" in s else re.sub(r"(<body[^>]*>)", r"\1\n" + back, s, count=1)
    write("model/index.html", s)


def build_home(nrefs):
    A, N = J("architecture.json"), J("network_results.json")
    g, e = A["geometry"], A["electron"]
    rv = A["revised"]["reads"]; fast, slow = rv["100 ns"], rv["400 ns"]
    tok = fast["tokens_per_s_one_stream"]
    e_lo, e_hi = slow["error_own_value"]["total_pct"], fast["error_own_value"]["total_pct"]
    mj = A["speed"]["analog_mj_per_token"] + e["energy"]["total_uj"] / 1e3
    err = J("modules_results.json")["bus"]["rows"]["adder bus, 8 reference columns"]
    PW, T3 = J("power_results.json"), J("thermal3d_results.json")
    tm, hot = PW["total_mj_per_token"], T3["cases"][0]["hot_cells_c"]
    body = f"""<div class="hero">
<p class="kicker">Design study · {META['date']} · {E(META['author'])}</p>
<h1>An inference chip that reads its weights in place</h1>
<p class="lede"><b class="ion">Ions</b> store what rarely changes: the weights of the model. <b class="electron">Electrons</b> store what changes with every token: the conversation. Reading a weight passes a small current through it and moves nothing, so the read is also the multiplication. Writing is slow and hot. That trade makes it an inference chip.</p>
<div class="cta"><a class="btn solid" href="/paper/">Read the paper</a><a class="btn" href="/model/">Open the 3D model</a><a class="btn" href="/findings/">See the findings</a><a class="btn" href="/contribute/">Tell us where it is wrong</a></div>
<p class="status"><b>Status:</b> a proposal, from simulation and arithmetic on published device measurements. Nothing has been built, and parts of it are probably wrong.</p>
</div>
<div class="stats">
<div class="stat"><b>{g['weights_die'] / 1e9:.1f} billion</b><span>weights on one {e['geometry']['die_with_memory_mm2']:.1f} mm² die, in 8-layer stacks of 60 nm cells</span></div>
<div class="stat"><b>{tok:,.0f}</b><span>tokens per second for one conversation with a 70-billion-weight model, or {slow['tokens_per_s_one_stream']:,.0f} with the longer read that trained models wanted</span></div>
<div class="stat"><b>{tm['low']:.1f} to {tm['high']:.2f} mJ</b><span>per token for the whole chip, estimated; the analog parts alone use {mj:.2f} mJ</span></div>
<div class="stat"><b>{e_lo:.0f} to {e_hi:.0f}%</b><span>error in one matrix result, set by thermal noise and by counting ions; the first design's figure was {err:.1f}%</span></div>
</div>
<section><h2>Two ways to read a stored number</h2>
<p class="lead">Ordinary working memory keeps a bit as charge on a tiny capacitor. Reading it drains the capacitor, so every read is followed by a write, and the charge leaks away unless it is topped up many times a second. Here the stored ions set how easily current passes, and the read only measures that.</p>
<figure>{figure_svg('read')}<figcaption>{E(META['fig_read'])}</figcaption></figure></section>
<section><h2>From a 60 nm cell to a rack of chips</h2>
<p class="lead">The same block repeats at every scale. Add ion blocks for a larger model, electron blocks for longer conversations, and chips for models that do not fit on one.</p>
<figure>{figure_svg('scale')}<figcaption>{E(META['fig_scale'])}</figcaption></figure>
<div class="cards">
<div class="card i"><h3>Ions hold the weights</h3><p>Each weight is the number of oxygen ions in a 16 nm oxide pillar, written to within about 1% of its range. Ions are frozen at 85 °C and move only when a stack is heated to 400 °C for a rewrite. A full reload takes hours, and the heater must be redesigned first: in a three-dimensional heat model the cells of one hot stack span {hot['coolest']:.0f} to {hot['hottest']:.0f} °C.</p></div>
<div class="card e"><h3>Electrons hold the conversation</h3><p>Keys and values of the last {e['capacity']['tokens_on_die']:,} tokens sit as charge in two-transistor cells, written in 10 ns. Attention is computed inside those arrays, with a falling ramp doing the work of the exponential.</p></div>
<div class="card"><h3>Many chips, one model</h3><p>Models are cut between layers, so only one short list of numbers per token crosses a link. Six chips hold a 405-billion-weight model; {N['slab']['chips']} chips on one uncut slab hold {N['slab']['weights'] / 1e12:.0f} trillion weights.</p></div>
</div></section>
<section><h2>Inspect the chip</h2>
<p class="lead">Every dimension in the model is computed by <a href="/files/architecture.py.html">architecture.py</a>. Zoom from the whole die down to one cell, pull the layers apart, or switch to the six-chip system.</p>
<div class="frame"><iframe src="/model/" title="Interactive 3D model of the chip" loading="lazy"></iframe></div>
<p class="src"><a href="/model/">Open the model full screen</a></p></section>
<section><h2>What is known and what is not</h2>
<div class="two">
<div class="card"><h3>Worked out in simulation</h3><ul>
<li><b>Error budget:</b> thermal noise and ion counting dominate; converters and wires do not.</li>
<li><b>Speed and energy:</b> from read time, conversions and attention, layer by layer. The whole-chip figure is an estimate with a wide range, because the digital side is not designed.</li>
<li><b>Modules:</b> three arrangements of cells kept, five dropped after testing.</li>
<li><b>Scaling:</b> from one chip to hundreds, with what links cost.</li>
<li><b>Trained models:</b> three small language models run with the chip's errors and no retraining. As first drawn they fail. Revised, two of three run at {llm_numbers()['best']} times the exact perplexity, and the third fails on bounded attention.</li>
</ul></div>
<div class="card"><h3>Only a build can answer</h3><ul>
<li><b>The cell at 60 nm:</b> the published device is thousands of times larger and more conductive.</li>
<li><b>Holding at 85 °C:</b> the first figure, 15,000 years, rested on one assumption. The outcome ranges from seconds to millennia.</li>
<li><b>Noise beyond thermal:</b> slow noise is estimated only to within a factor of 30.</li>
<li><b>400 °C above logic:</b> a three-dimensional model keeps the logic cool enough but finds each stack unevenly hot, and stress is a hand estimate.</li>
</ul></div>
</div>
<p class="src">The paper lists all of them, with {nrefs} references. <a href="/paper/#5-what-only-a-physical-build-can-answer">Go to that section</a>.</p></section>
<section><h2>Prove it wrong</h2>
<p class="lead">We do not assume this design is right. It is one person's study in a field built by many, published so that people who know more can say which parts fail. Every number comes from a script you can run and change, and every correction is logged in public with credit.</p>
<div class="cta" style="margin-top:0"><a class="btn solid" href="/contribute/">How to contribute</a><a class="btn" href="/contribute/#corrections">Corrections so far</a><a class="btn" href="{META['repo']}">Repository</a></div></section>
"""
    write("index.html", page("Dual charge compute: an inference chip that reads its weights in place", body, "home", META["desc"]))


def build_contribute():
    R = META["repo"]
    new = lambda form, title="": f"{R}/issues/new?template={form}.yml" + (f"&amp;title={quote(title)}" if title else "")
    text = (ROOT / "CORRECTIONS.md").read_text()
    rows_md = [l for l in text.split("\n") if l.startswith("|")]
    corrections, _ = md_html("\n".join(rows_md), [], {})
    loose, _ = md_html("\n".join(l for l in text.split("## Known loose ends", 1)[1].split("\n") if l.startswith("- ")), [], {})
    n = len(rows_md) - 2
    go = lambda q: f'<a class="go" href="{new("challenge", "Open question: " + q)}">Answer this</a>'
    questions = [
        ("Does the cell work at 60 nm?", "The published device is 500 µm wide and conducts thousands of times more. A 16 nm pillar holding 12,000 mobile ions is an extrapolation."),
        ("Do weights hold for years at 85 °C?", "Measured for hours at 400 °C in a device four billion times larger. The loss reported there does not follow one barrier, its authors credit phase separation, and nobody knows whether the phases still separate in a 16 nm pillar. The outcome ranges from seconds to millennia."),
        ("How noisy is a read beyond thermal noise?", "Our estimate spans a factor of 30, because the number of conduction electrons in a cell depends on a mobility nobody has measured for this oxide. At the bad end, slow noise alone exceeds the whole error budget."),
        ("Is there a converter small enough?", "The design assumes 150 µm². The smallest published ones are 313 µm² and 1,600 µm²; a floor for 8-bit steps is about 2 µm², at 6.6 effective bits. Shared in turn, the published 1,600 µm² converter keeps the chip about twice as fast as the fastest digital result, but nobody has built the hold-and-switch circuit it needs, and the conversation band needs its converters pooled per block."),
        ("Can 400 °C sit above logic?", "A three-dimensional heat model keeps the logic cool enough, but finds the cells of one hot stack spread over about 250 °C and, on a hand estimate, the copper under the staircases stressed past yield. No stress simulation has been run."),
        ("What does the digital side cost?", f"The whole chip is estimated at {J('power_results.json')['total_w']['low']:.0f} to {J('power_results.json')['total_w']['high']:.0f} W, against 9.6 W for the arrays alone. The digital logic, the clock and the control have not been designed."),
        ("Does the attention circuit work at this size?", "It exists only as a published simulation with 3-bit cells and 1,024 tokens. The design asks for 32 levels and 8,192 tokens."),
        ("Does a real language model survive the chip's errors?", f"Three small models were tested without retraining. As first drawn, none survives. With the model stored in a rotated form, its first token computed digitally, cells written to analog targets and a longer read, two run at {llm_numbers()['best']} times the exact perplexity, and the third fails on the bound on attention scores. Nobody has retrained a model for this chip's noise, or tried one above half a billion weights."),
    ]
    refs_ = J("references.json")
    thin = sum(1 for r in refs_ if any(w in r.get("note", "") for w in ("Abstract only", "Citation details only", "page summary")))
    ways = [
        ("Challenge a claim", "Pick any claim in the paper or on this site and say why it is wrong, overstated or already known. You do not need a fix.", new("challenge"), "Open a challenge"),
        ("Correct a number or a source", "A wrong figure, unit, formula or citation. " + f"{thin} of the {len(refs_)} references were checked only from an abstract, a citation record or a summary of the page.", new("correction"), "Send a correction"),
        ("Share a measurement or a paper", "Read noise, retention, scatter or write behaviour of small electrochemical cells would settle what simulation cannot. So would work we missed.", new("evidence"), "Share evidence"),
        ("Run the simulations and break them", "Every number comes from a script. Change an assumption, see what moves, and send the change back as a pull request.", R, "Open the repository"),
        ("Propose a better design", "A different cell, a different read-out, a different way to hold the conversation. Open-ended ideas go in the discussions.", R + "/discussions", "Start a discussion"),
    ]
    body = f"""<p class="kicker">Contribute</p><h1 class="page">Tell us where this is wrong</h1>
<p class="intro">This is a proposal, not a result. One person made it with simulation tools and an AI assistant, from other people's published measurements. Nobody has built the chip, and parts of the design are probably wrong. We would rather find that out in public than defend it.</p>
<div class="cta"><a class="btn solid" href="{new('challenge')}">Challenge a claim</a><a class="btn" href="{R}/discussions">Start a discussion</a><a class="btn" href="{R}">Open the repository</a></div>
<section><h2>What this is, and what it is not</h2>
<div class="two">
<div class="card"><h3>It is</h3><ul>
<li><b>A concrete design with numbers.</b> Every figure comes from a script you can run and change.</li>
<li><b>A list of its own weak points,</b> each with the experiment that would settle it.</li>
<li><b>Open.</b> Text, figures and data under CC BY 4.0, code under the MIT licence.</li>
</ul></div>
<div class="card"><h3>It is not</h3><ul>
<li><b>A result.</b> Nothing has been built or measured.</li>
<li><b>A claim to the parts.</b> Computing in memory arrays, electrochemical cells and attention computed in memory are other people's work, cited in the paper.</li>
<li><b>Settled.</b> Checks so far have overturned or weakened {n} of its first claims.</li>
</ul></div>
</div></section>
<section><h2>Where we think it is most likely wrong</h2>
<p class="lead">The result leans hardest on these assumptions. A solid answer to any of them, for or against, is worth more than anything else you could send.</p>
{table(["Open question", "Why we are unsure", ""], [[q, why, go(q)] for q, why in questions], num=[False, False, False])}
<p class="src"><a href="/paper/#5-what-only-a-physical-build-can-answer">Section 5 of the paper</a> lists all of them with the first experiment that would answer each.</p></section>
<section><h2>Ways to contribute</h2>
<p class="lead">Issues and discussions are on GitHub and need a free account there.</p>
<div class="cards">{"".join(f'<div class="card"><h3>{E(t)}</h3><p>{E(d)}</p><a class="more" href="{h}">{E(l)} →</a></div>' for t, d, h, l in ways)}</div></section>
<section><h2>What happens to a contribution</h2>
<ol class="plain">
<li>We aim to answer every one in the open, with reasons.</li>
<li>If it holds, the scripts, the paper and this site are changed, and the change is recorded below with your name, unless you ask to be left out.</li>
<li>If we disagree, we say why and the thread stays open. Nothing is closed or removed for being critical.</li>
<li>If nobody can tell who is right, it joins the open questions.</li>
</ol>
<p class="lead">Criticise the work as hard as you like, and be decent to people. Evidence decides: a citation, a calculation or a measurement.</p></section>
<section id="corrections"><h2>Corrections so far</h2>
<p class="lead">Every claim that has been withdrawn, weakened or fixed, newest first. There are {n}. The newest answer review notes passed on by the author; the rest came from our own checks. None has come from a reader yet. The next should be yours.</p>
{corrections}
<h3 style="font:600 18px var(--sans);margin:26px 0 4px">Known loose ends</h3>
<p class="lead">Things we know are shaky and have not fixed.</p>
<div class="plain" style="padding-left:0">{loose}</div>
<p class="src">From <a href="/files/CORRECTIONS.md.html">CORRECTIONS.md</a>, <a href="/files/CONTRIBUTING.md.html">CONTRIBUTING.md</a></p></section>
"""
    write("contribute/index.html", page("Contribute · Dual charge compute", body, "contribute",
          "A design study offered for criticism: where it is most likely wrong, how to challenge or correct it, and every correction made so far."))


def write(rel, text):
    p = OUT / rel
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(text)


META = dict(date="19 December 2026",
            author="Marcus A. Fall",
            repo="https://github.com/fallmarcus3-maker/dual-charge-compute",
            desc="A design study of an inference chip that stores weights as ions and the conversation as electrons, and reads both without disturbing them. Paper, interactive 3D model, simulation code and results.",
            site="https://dual-charge-compute.vercel.app",
            fig_read="A conventional memory cell is read by emptying it and must then be refilled. The ion cell is read by passing a current through it, and the stored ions stay where they are.",
            fig_scale="Dimensions and counts are computed by architecture.py; the drawing is not to scale.")


def main():
    OUT.mkdir(exist_ok=True)
    for child in OUT.iterdir():                      # keep .vercel (the link to the hosting project) across rebuilds
        if child.name == ".vercel": continue
        shutil.rmtree(child) if child.is_dir() else child.unlink()
    (OUT / "assets").mkdir(parents=True); (OUT / "raw").mkdir()
    write("assets/site.css", CSS.strip() + "\n")
    doc_dir = sys.argv[sys.argv.index("--doc") + 1] if "--doc" in sys.argv else None
    n = build_paper(doc_dir)
    build_findings(); build_files(); build_model(); build_home(n); build_contribute()
    write("vercel.json", json.dumps({"cleanUrls": False, "trailingSlash": True}, indent=1) + "\n")
    bad = [(str(p.relative_to(OUT)), w) for p in OUT.rglob("*") if p.is_file() and ".vercel" not in p.parts for w in personal_details(p.read_text(errors="ignore"))]
    if bad: raise SystemExit(f"personal detail found in the built site: {bad}")
    files = [p for p in OUT.rglob("*") if p.is_file() and ".vercel" not in p.parts]
    print(f"   site/: {len(files)} files, {sum(p.stat().st_size for p in files) / 1e6:.2f} MB")


if __name__ == "__main__":
    main()
