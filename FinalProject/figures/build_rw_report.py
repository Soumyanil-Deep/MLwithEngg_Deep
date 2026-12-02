#!/usr/bin/env python3
"""Build the N5 (RoundedWedge LF pre-training) configuration report as one HTML page."""
import html
import json

S = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics"
CFG = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_lf.yaml"
CFG_HF = "/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_hf.yaml"
d = json.load(open(f"{S}/rw_data.json"))
cfg_text = open(CFG).read()
cfg_hf_text = open(CFG_HF).read()
E = html.escape


def n(x, p=4):
    return f"{x:,.{p}g}" if abs(x) < 1e4 else f"{x:,.0f}"


# ---------------------------------------------------------------- flowchart helpers
def box(x, y, w, h, title, sub="", cls="dg-in"):
    s = f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="6" class="dg-box {cls}"/>'
    ty = y + h / 2 + (-4 if sub else 4)
    s += f'<text x="{x + w / 2}" y="{ty}" class="dg-t" text-anchor="middle">{E(title)}</text>'
    if sub:
        s += f'<text x="{x + w / 2}" y="{ty + 17}" class="dg-s" text-anchor="middle">{E(sub)}</text>'
    return s


def inner(x, y, w, h, label):
    return (f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="4" class="dg-inner"/>'
            f'<text x="{x + w / 2}" y="{y + h / 2 + 4}" class="dg-s" text-anchor="middle">{E(label)}</text>')


def arrow(path, mid, label="", lx=None, ly=None, train=False):
    c, h = ("dg-line-t", "t") if train else ("dg-line", "a")
    s = f'<path d="{path}" class="{c}" marker-end="url(#{mid}-{h})"/>'
    if label:
        s += f'<text x="{lx}" y="{ly}" class="{"dg-l-t" if train else "dg-l"}" text-anchor="middle">{E(label)}</text>'
    return s


def svg(mid, w, h, aria, body):
    defs = (f'<defs><marker id="{mid}-a" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="dg-head"/></marker>'
            f'<marker id="{mid}-t" viewBox="0 0 10 10" refX="9" refY="5" markerWidth="7" markerHeight="7" '
            f'orient="auto-start-reverse"><path d="M0,0 L10,5 L0,10 z" class="dg-head-t"/></marker></defs>')
    return f'<svg viewBox="0 0 {w} {h}" role="img" aria-label="{E(aria)}" class="dg">{defs}{body}</svg>'


# 1. Data pipeline
b = ""
b += box(20, 20, 210, 56, "LF_vtu/<id>.vtu", "710 runs · 13,244 points")
b += box(20, 96, 210, 56, "samplesMarked_LF.csv", "T0, P0, M (+ Ts, Ps, altitude)")
b += box(20, 172, 210, 56, "HF_vtu/0000.vtu", "wall traced once (finer)")
b += box(300, 20, 250, 208, "", "", "dg-model")
b += '<text x="425" y="44" class="dg-t" text-anchor="middle">prep_rw.py + reader plugin</text>'
b += inner(316, 60, 218, 32, "p, T, |V| → dimensionless + physical")
b += inner(316, 104, 218, 32, "keep valid rows (Status = 1)")
b += inner(316, 148, 218, 32, "closed wedge body → STL geometry")
b += inner(316, 192, 218, 26, "HF-first split, seed 42")
b += arrow("M230,48 H298", "p1") + arrow("M230,124 H298", "p1") + arrow("M230,200 H298", "p1")
b += box(620, 20, 250, 96, "", "", "dg-out")
b += '<text x="745" y="44" class="dg-t" text-anchor="middle">rw_lf_&lt;id&gt;.zarr (DomainMesh)</text>'
b += '<text x="745" y="64" class="dg-s" text-anchor="middle">interior: 13,244 points + tets</text>'
b += '<text x="745" y="82" class="dg-s" text-anchor="middle">6 point fields (3 scaled, 3 physical)</text>'
b += '<text x="745" y="100" class="dg-s" text-anchor="middle">wall + STL (556 vertices) · globals</text>'
b += box(620, 136, 250, 92, "", "")
b += '<text x="745" y="160" class="dg-t" text-anchor="middle">RoundedWedge_DM/LF</text>'
b += '<text x="745" y="180" class="dg-s" text-anchor="middle">train 501 · val 109 · test 100</text>'
b += '<text x="745" y="198" class="dg-s" text-anchor="middle">split.json · data_stats.pt</text>'
b += '<text x="745" y="216" class="dg-s" text-anchor="middle">HF: same layout, 328 / 70 / 71</text>'
b += arrow("M550,68 H618", "p1") + arrow("M745,116 V134", "p1")
b += box(20, 262, 850, 60, "", "")
b += ('<text x="445" y="286" class="dg-t" text-anchor="middle">Emmet&#39;s DoMINO pipeline, every step</text>'
      '<text x="445" y="305" class="dg-s" text-anchor="middle">fixed FPS subset: 3,973 of 13,244 points (30 %) · SDF of wedge body on 8 × 128 × 96 grid · '
      'coordinates scaled to the domain box · fields scaled by train mean/std · T0, P0, M ÷ train mean</text>')
b += arrow("M745,228 V260", "p1")
FLOW_DATA = svg("p1", 890, 340, "Raw LF VTUs and the parameter CSV pass through PreprocessRoundedWedge.py into one zarr per run, "
                "split into train, validation and test; the DoMINO datapipe samples points from them each step.", b)

# 2. Model inputs and outputs
b = ""
b += box(20, 20, 230, 56, "Flight condition", "T0 (K), P0 (Pa), Mach")
b += box(20, 104, 230, 56, "Wedge body", "556 vertices, closed, from HF wall")
b += box(20, 188, 230, 56, "Query points", "3,973 FPS points (30 %)")
b += arrow("M250,48 H398", "p2", "÷ training-set mean", 324, 40)
b += arrow("M250,132 H398", "p2", "SDF on 8×128×96 grid", 324, 124)
b += arrow("M250,216 H398", "p2", "scaled to domain box", 324, 208)
b += '<rect x="400" y="14" width="230" height="262" rx="6" class="dg-box dg-model"/>'
b += '<text x="515" y="38" class="dg-t" text-anchor="middle">DoMINO backbone · 857,704</text>'
b += inner(416, 52, 198, 30, "parameter encoder · 68,816")
b += inner(416, 90, 198, 30, "geometry U-Net · 180,737")
b += inner(416, 128, 198, 30, "local geometry · 62,488")
b += inner(416, 166, 198, 30, "point encoder · 6 neighbours")
b += inner(416, 204, 198, 30, "basis nets 3× · 112,143")
b += inner(416, 242, 198, 26, "aggregation 3× · 349,059")
b += box(700, 20, 220, 56, "p / (γ Ps M²)", "pressure_nd", "dg-out")
b += box(700, 104, 220, 56, "T / T0", "temperature_nd", "dg-out")
b += box(700, 188, 220, 56, "|V| / V∞", "velocity_magnitude_nd", "dg-out")
b += arrow("M630,60 C665,60 665,48 698,48", "p2") + arrow("M630,132 H698", "p2") + arrow("M630,210 C665,210 665,216 698,216", "p2")
b += box(700, 290, 220, 56, "Fluent LF fields", "same three, dimensionless", "dg-train")
b += arrow("M810,288 V246", "p2", "", train=True)
b += '<text x="560" y="322" class="dg-l-t" text-anchor="middle">loss: MSE on mean/std-scaled fields,</text>'
b += '<text x="560" y="338" class="dg-l-t" text-anchor="middle">all three outputs, equal weight per point</text>'
FLOW_MODEL = svg("p2", 940, 360, "T0, P0 and Mach, the wedge body and the query points go into the DoMINO backbone, which outputs "
                 "three dimensionless fields at every point; training compares them with the Fluent LF fields.", b)

# 3. Two-stage plan
b = ""
b += box(20, 30, 260, 70, "Stage 1 · LF pre-training", "501 runs · 3,973 FPS points · 200 epochs", "dg-model")
b += box(380, 30, 260, 70, "Stage 2 · HF fine-tuning", "328 runs · 26,855 FPS points · 100 epochs", "dg-new")
b += box(740, 30, 170, 70, "N5", "857,704 parameters", "dg-out")
b += arrow("M280,65 H378", "p3", "best/ weights", 329, 57) + arrow("M640,65 H738", "p3")
b += box(20, 130, 260, 60, "Kept from stage 1", "field mean/std, param means, box, body", "dg-in")
b += arrow("M280,160 C340,160 340,100 378,100", "p3", "", train=True)
b += '<text x="510" y="135" class="dg-s" text-anchor="middle">all weights trainable, nothing frozen</text>'
b += '<text x="510" y="153" class="dg-s" text-anchor="middle">AdamW, LR 3e-5 → 1e-6</text>'
b += '<text x="510" y="171" class="dg-s" text-anchor="middle">same split, geometry and normalisation</text>'
b += box(660, 130, 250, 60, "Held out in both stages", "HF val 70 · HF test 71", "dg-train")
FLOW_PLAN = svg("p3", 930, 210, "Stage 1 pre-trains on LF; stage 2 starts from its best weights and trains all of them on HF, "
                "keeping the stage-1 normalisation and geometry.", b)

# ---------------------------------------------------------------- geometry figure
dom, wedge = d["domain"], d["wedge"]
# yz in mm: y -44.1..44.1 (horizontal), z -33.6..23.6 (vertical, up)
x0, x1, z0, z1 = -50, 50, -38, 28
W, H, pad = 640, 0, 30
sc = (W - 2 * pad) / (x1 - x0)
H = int((z1 - z0) * sc + 2 * pad)


def P(y, z):
    return f"{pad + (y - x0) * sc:.1f},{pad + (z1 - z) * sc:.1f}"


dom_pts = " ".join(P(y, z) for y, z in dom)
wed_pts = " ".join(P(y, z) for y, z in wedge)
bx = [-48.5, 48.5, -36.5, 26.5]
geo = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Cross-section of the flow domain (y, z) with the wedge body and the DoMINO grid box." class="geo">'
# grid box
gx0, gy0 = P(bx[0], bx[3]).split(","); gx1, gy1 = P(bx[1], bx[2]).split(",")
geo += f'<rect x="{gx0}" y="{gy0}" width="{float(gx1) - float(gx0):.1f}" height="{float(gy1) - float(gy0):.1f}" class="g-box"/>'
for i in range(1, 8):
    yy = bx[0] + (bx[1] - bx[0]) * i / 8
    a, b0 = P(yy, bx[3]), P(yy, bx[2])
    geo += f'<line x1="{a.split(",")[0]}" y1="{a.split(",")[1]}" x2="{b0.split(",")[0]}" y2="{b0.split(",")[1]}" class="g-grid"/>'
for i in range(1, 6):
    zz = bx[2] + (bx[3] - bx[2]) * i / 6
    a, b0 = P(bx[0], zz), P(bx[1], zz)
    geo += f'<line x1="{a.split(",")[0]}" y1="{a.split(",")[1]}" x2="{b0.split(",")[0]}" y2="{b0.split(",")[1]}" class="g-grid"/>'
geo += f'<polygon points="{dom_pts}" class="g-dom"/>'
geo += f'<polygon points="{wed_pts}" class="g-wedge"/>'
lx, ly = P(-44, 25.2).split(",")
geo += f'<text x="{lx}" y="{ly}" class="g-l">SDF grid box, 128 × 96 cells in (y, z) · lines every 16 cells</text>'
lx, ly = P(0, -15).split(",")
geo += f'<text x="{lx}" y="{ly}" class="g-l g-lw" text-anchor="middle">wedge</text>'
lx, ly = P(0, -19).split(",")
geo += f'<text x="{lx}" y="{ly}" class="g-l g-lw" text-anchor="middle">body</text>'
lx, ly = P(-30, -8).split(",")
geo += f'<text x="{lx}" y="{ly}" class="g-l" text-anchor="middle">flow domain</text>'
# axis ticks
for yv in (-40, -20, 0, 20, 40):
    a = P(yv, z0).split(",")
    geo += f'<text x="{a[0]}" y="{H - 8}" class="g-t" text-anchor="middle">{yv}</text>'
for zv in (-30, -15, 0, 15):
    a = P(x0, zv).split(",")
    geo += f'<text x="{float(a[0]) - 4}" y="{float(a[1]) + 4}" class="g-t" text-anchor="end">{zv}</text>'
geo += f'<text x="{W - 6}" y="{H - 8}" class="g-t" text-anchor="end">y (mm)</text>'
geo += f'<text x="6" y="14" class="g-t">z (mm)</text>'
geo += "</svg>"

# ---------------------------------------------------------------- scatter data
import csv as _csv
def _pts(fid, key):
    rows = list(_csv.reader(open(f"/projects/bhsv/sdeep/Rounded_Wedge/samplesMarked_{fid}.csv")))[1:]
    t = {int(float(r[0])): (float(r[2]), float(r[3])) for r in rows}
    return [[p[0], p[1], t[p[0]][0], p[3], t[p[0]][1]] for p in d[key]]
scatter_data = json.dumps({"LF": _pts("LF", "lf_points"), "HF": _pts("HF", "hf_points")})

# ---------------------------------------------------------------- tables
F = d["fields"]
units = ["–", "–", "–", "Pa", "K", "m/s"]
defs = ["p / (γ·Ps·M²) = p / (2 q∞)", "T / T0", "|V| / V∞, V∞ = M·√(γ R Ts)", "static pressure", "static temperature", "velocity magnitude"]
role = ["target", "target", "target", "stored", "stored", "stored"]
st = d["stats"]["field_factors"]
mu, sd = st["means"]["volume_fields"], st["stds"]["volume_fields"]
rows = ""
for j, f in enumerate(F):
    r = d["ranges"]
    rows += (f'<tr{" class=best" if role[j] == "target" else ""}><th>{f}</th><td class="note">{E(defs[j])}</td><td>{units[j]}</td>'
             f'<td>{n(mu[j])}</td><td>{n(sd[j])}</td>'
             + "".join(f'<td>{n(r[s]["min"][j])} – {n(r[s]["max"][j])}</td>' for s in ("train", "val", "test"))
             + f'<td class="note">{role[j]}</td></tr>')
FIELD_TABLE = rows

pr = ""
labels = {"M": ("Mach", "–"), "Alt": ("Altitude", "km"), "T0": ("T0", "K"), "P0": ("P0", "Pa"), "Ts": ("Ts", "K"), "Ps": ("Ps", "Pa")}
used = {"M": "input", "T0": "input", "P0": "input"}
for k in ("T0", "P0", "M", "Ts", "Ps", "Alt"):
    a, b2 = d["lf_param_ranges"][k], d["hf_param_ranges"][k]
    pr += (f'<tr{" class=best" if k in used else ""}><th>{labels[k][0]}</th><td>{labels[k][1]}</td>'
           f'<td>{n(a[0])} – {n(a[1])}</td><td>{n(a[2])}</td><td>{n(b2[0])} – {n(b2[1])}</td><td>{n(b2[2])}</td>'
           f'<td class="note">{used.get(k, "not used")}</td></tr>')
PARAM_TABLE = pr


def ids(lst):
    return " ".join(f"{i:04d}" for i in lst)


SPLIT_IDS = "".join(
    f'<details><summary>{fid} {s} · {len(d["split_" + fid.lower()][s])} runs</summary><p class="ids">{ids(d["split_" + fid.lower()][s])}</p></details>'
    for fid in ("LF", "HF") for s in ("train", "val", "test"))


# ---------------------------------------------------------------- stage-1 results
import math
res = json.load(open(f"{S}/lf_results.json"))


def _lx(v, lo, hi, a, b):
    return a + (math.log10(v) - math.log10(lo)) / (math.log10(hi) - math.log10(lo)) * (b - a)


W, H, L, R, T, B = 900, 300, 64, 20, 16, 44
lo, hi = 1e-5, 1.0
lc = f'<svg viewBox="0 0 {W} {H}" role="img" aria-label="Training and validation loss per epoch on a log scale; validation falls from 0.029 to 3.8e-5 over 200 epochs." class="lc">'
for e in range(-5, 1):
    y = _lx(10 ** e, lo, hi, H - B, T)
    lc += f'<line x1="{L}" x2="{W - R}" y1="{y:.1f}" y2="{y:.1f}" class="grid"/><text x="{L - 8}" y="{y + 4:.1f}" class="tick" text-anchor="end">1e{e}</text>'
for ep in (1, 50, 100, 150, 200):
    x = L + (ep - 1) / 199 * (W - L - R)
    lc += f'<text x="{x:.1f}" y="{H - B + 18}" class="tick" text-anchor="middle">{ep}</text>'
lc += f'<text x="{(L + W - R) / 2}" y="{H - 6}" class="tick" text-anchor="middle">epoch</text>'
for k, cls in ((1, "tr"), (2, "va")):
    pts = " ".join(f"{L + (e - 1) / 199 * (W - L - R):.1f},{_lx(r[k], lo, hi, H - B, T):.1f}" for r in res["epochs"] for e in [r[0]])
    lc += f'<polyline points="{pts}" class="{cls}"/>'
last = res["epochs"][-1]
xe = W - R
lc += f'<text x="{xe - 4}" y="{_lx(last[1], lo, hi, H - B, T) - 8:.1f}" class="lab tr-t" text-anchor="end">train 5.0e-5</text>'
lc += f'<text x="{xe - 4}" y="{_lx(last[2], lo, hi, H - B, T) + 16:.1f}" class="lab va-t" text-anchor="end">validation 3.8e-5 (best, epoch 198)</text>'
lc += '</svg>'
LOSS_SVG = lc

# per-run relative L2 strips
W2, rowh, L2, R2 = 900, 56, 120, 30
lo2, hi2 = 3e-3, 0.2
H2 = 3 * rowh + 40
st = f'<svg viewBox="0 0 {W2} {H2}" role="img" aria-label="Relative L2 error of each of the 100 test runs for pressure, temperature and velocity; all lie between 0.4 and 3.3 percent except run 1376." class="lc">'
for v in (0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
    x = _lx(v, lo2, hi2, L2, W2 - R2)
    st += f'<line x1="{x:.1f}" x2="{x:.1f}" y1="8" y2="{3 * rowh + 8}" class="grid"/><text x="{x:.1f}" y="{3 * rowh + 26}" class="tick" text-anchor="middle">{v * 100:g} %</text>'
for j, (k, lab) in enumerate((("p", "pressure"), ("T", "temperature"), ("V", "|V|"))):
    yc = 8 + j * rowh + rowh / 2
    st += f'<text x="{L2 - 12}" y="{yc + 4}" class="lab" text-anchor="end">{lab}</text>'
    vals = sorted(r[k] for r in res["runs"])
    med = vals[len(vals) // 2 - 1] / 2 + vals[len(vals) // 2] / 2
    xm = _lx(med, lo2, hi2, L2, W2 - R2)
    st += f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{yc - 16}" y2="{yc + 16}" class="med"/>'
    for i, r in enumerate(res["runs"]):
        x = _lx(r[k], lo2, hi2, L2, W2 - R2)
        jit = ((i * 37) % 17 - 8) * 1.1
        cls = "out" if r["id"] == "1376" else "run"
        st += f'<circle cx="{x:.1f}" cy="{yc + jit:.1f}" r="{5 if cls == "out" else 3.4}" class="{cls}"><title>run {r["id"]}: {r[k] * 100:.2f} %</title></circle>'
    o = next(r for r in res["runs"] if r["id"] == "1376")
    st += f'<text x="{_lx(o[k], lo2, hi2, L2, W2 - R2):.1f}" y="{yc - 12}" class="lab out-t" text-anchor="middle">1376</text>'
st += '</svg>'
STRIP_SVG = st

# sampling comparison: per-run relative L2 of the three LF models, one band per field
cmp = json.load(open(f"{S}/lf_compare.json"))
MODS = (("v1", "fixed FPS 30 %", "c1"), ("fpsep", "FPS 30 %, new each epoch", "c2"),
        ("mix", "FPS 30 % + volume-weight 30 %", "c3"), ("full", "every point, 1.31M params", "c4"),
        ("mixw", "FPS + volume-weight, 1.31M params", "c5"))
W3, band, sub, L3, R3 = 900, 170, 30, 250, 30
lo3, hi3 = 1e-3, 0.2
H3 = 3 * band + 40
cs = (f'<svg viewBox="0 0 {W3} {H3}" role="img" aria-label="Relative L2 error of each of the 100 test runs for the five '
      f'LF models; the two 1.31M-parameter models sit lowest, every point and 60 % sampling close together." class="lc">')
for v in (0.002, 0.005, 0.01, 0.02, 0.05, 0.1, 0.2):
    x = _lx(v, lo3, hi3, L3, W3 - R3)
    cs += f'<line x1="{x:.1f}" x2="{x:.1f}" y1="6" y2="{3 * band + 4}" class="grid"/><text x="{x:.1f}" y="{3 * band + 22}" class="tick" text-anchor="middle">{v * 100:g} %</text>'
for j, (k, lab) in enumerate((("p", "pressure"), ("T", "temperature"), ("V", "|V|"))):
    y0 = 6 + j * band
    cs += f'<text x="8" y="{y0 + 14}" class="lab" font-weight="600">{lab}</text>'
    for i, (m, mlab, cls) in enumerate(MODS):
        yc = y0 + 20 + i * sub + sub / 2 - 6
        cs += f'<text x="{L3 - 12}" y="{yc + 4}" class="tick" text-anchor="end">{mlab}</text>'
        vals = sorted(r[k] for r in cmp[m]["runs"])
        med = vals[len(vals) // 2 - 1] / 2 + vals[len(vals) // 2] / 2
        for q, r in enumerate(cmp[m]["runs"]):
            x = _lx(r[k], lo3, hi3, L3, W3 - R3)
            jit = ((q * 37) % 13 - 6) * 1.0
            c = "ring" if r["id"] == "1376" else cls
            cs += f'<circle cx="{x:.1f}" cy="{yc + jit:.1f}" r="{4.5 if c == "ring" else 2.8}" class="{c}"><title>{mlab}, run {r["id"]}: {r[k] * 100:.2f} %</title></circle>'
        xm = _lx(med, lo3, hi3, L3, W3 - R3)
        cs += f'<line x1="{xm:.1f}" x2="{xm:.1f}" y1="{yc - 11}" y2="{yc + 11}" class="med"><title>median {med * 100:.2f} %</title></line>'
cs += '</svg>'
CMP_SVG = cs
ver = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/verify_metrics.json"))
VMODS = (("rw_lf_v1", "fixed FPS"), ("rw_lf_fpsep_s42", "FPS per epoch"), ("rw_lf_mix_s42", "FPS + volume-weight"),
         ("rw_lf_full_s42", "every point, 1.31M"), ("rw_lf_mixw_s42", "FPS + volume-weight, 1.31M"))
VF = (("pressure_nd", "Pressure", "Pa", 0), ("temperature_nd", "Temperature", "K", 1), ("velocity_magnitude_nd", "|V|", "m/s", 1))
rt = ""
for f, lab, unit, dp in VF:
    for j, (run, mlab) in enumerate(VMODS):
        w = ver[run][f]["all"]
        fmt = lambda x: f"{x:,.{dp}f} {unit}"
        cls = ' class="best"' if run == "rw_lf_full_s42" else ""
        head = f'<th rowspan="5">{lab}</th>' if j == 0 else ""
        rt += (f"<tr{cls}>{head}<td>{mlab}</td><td>{fmt(w['pooled_rmse'])}</td><td>{fmt(w['rmse_median'])}</td>"
               f"<td>{w['pct_rms_median'] * 100:.2f} %</td><td>{w['pct_range_median'] * 100:.2f} %</td>"
               f"<td>{w['pct_mean_median'] * 100:.2f} %</td><td>{fmt(w['pooled_rmse_vol'])}</td></tr>")
RMSE_TABLE = rt
CHK = ver["rw_lf_mix_s42"]["checks"]

# per-model relative L2 table (every test run, 1376 included) and dense / rest table
import statistics as _st
MLAB = {"v1": "fixed FPS", "fpsep": "FPS per epoch", "mix": "FPS + volume-weight", "full": "every point, 1.31M", "mixw": "FPS + volume-weight, 1.31M"}
def _rows(title, fn, best="full"):
    out = ""
    for j, m in enumerate(MLAB):
        head = f'<th rowspan="5">{title}</th>' if j == 0 else ""
        vals = fn(m)
        cls, td = (' class="best"', ' class="win"') if m == best else ("", "")
        out += f'<tr{cls}>{head}<td>{MLAB[m]}</td>' + "".join(f"<td{td}>{v}</td>" for v in vals) + "</tr>"
    return out
FK = ("p", "T", "V")
SAMPLE_TABLE = (_rows("Relative L2 error, median run", lambda m: [f'{_st.median(r[k] for r in cmp[m]["runs"]) * 100:.2f} %' for k in FK])
    + _rows("Relative L2 error, mean of all 100 runs", lambda m: [f'{_st.mean(r[k] for r in cmp[m]["runs"]) * 100:.2f} %' for k in FK])
    + _rows("Run 1376", lambda m: [f'{next(r for r in cmp[m]["runs"] if r["id"] == "1376")[k] * 100:.1f} %' for k in FK], best=None))
reg = json.load(open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/metrics/region_err.json"))
RUNOF = {"v1": "rw_lf_v1", "fpsep": "rw_lf_fpsep_s42", "mix": "rw_lf_mix_s42", "full": "rw_lf_full_s42", "mixw": "rw_lf_mixw_s42"}
VFK = ("pressure_nd", "temperature_nd", "velocity_magnitude_nd")
REGION_TABLE = (_rows("Densest 10 % of points (wall layer, shock)", lambda m: [f'{reg[RUNOF[m]][f]["dense"] * 100:.2f} %' for f in VFK])
    + _rows("The other 90 %", lambda m: [f'{reg[RUNOF[m]][f]["rest"] * 100:.2f} %' for f in VFK]))
cfg_mix_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_lf_mix.yaml").read()
cfg_hfmix_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_hf_mix.yaml").read()
cfg_full_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_lf_full.yaml").read()
cfg_hffull_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_hf_full.yaml").read()
cfg_wide_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/rw_lf_wide.yaml").read()
cfg_wd_text = open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/src/wd_lf.yaml").read()

page = open(f"{S}/rw_report_template.html").read()
for k, v in {"%%FLOW_DATA%%": FLOW_DATA, "%%FLOW_MODEL%%": FLOW_MODEL, "%%FLOW_PLAN%%": FLOW_PLAN, "%%GEO%%": geo,
             "%%SCATTER%%": scatter_data, "%%FIELD_TABLE%%": FIELD_TABLE, "%%PARAM_TABLE%%": PARAM_TABLE,
             "%%SPLIT_IDS%%": SPLIT_IDS, "%%CFG%%": E(cfg_text), "%%CFG_HF%%": E(cfg_hf_text),
             "%%LOSS%%": LOSS_SVG, "%%STRIP%%": STRIP_SVG, "%%CMP%%": CMP_SVG,
             "%%RMSE_TABLE%%": RMSE_TABLE, "%%CFG_MIX%%": E(cfg_mix_text), "%%CFG_HFMIX%%": E(cfg_hfmix_text),
             "%%CFG_FULL%%": E(cfg_full_text), "%%CFG_HFFULL%%": E(cfg_hffull_text), "%%CFG_WIDE%%": E(cfg_wide_text), "%%CFG_WD%%": E(cfg_wd_text),
             "%%SAMPLE_TABLE%%": SAMPLE_TABLE, "%%REGION_TABLE%%": REGION_TABLE, "%%NPTS_TRAIN%%": f'{d["ranges"]["train"]["n_points"]:,}'}.items():
    assert k in page, k
    page = page.replace(k, v)
open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/N5_rounded_wedge_config.html", "w").write(page)
print("ok", len(page))
