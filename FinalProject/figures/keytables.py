import json, re
B = "/projects/bhsv/sdeep/PHYSICS_NEMO_DATA"
hs = json.load(open(f"{B}/plugins/checks/hf_size.json"))["clean71"]
pd = json.load(open(f"{B}/reports/paper_figs/paper_data.json"))
F = ["pressure_nd", "temperature_nd", "velocity_magnitude_nd"]
ROWS = [("LF only", "0", "lf"), ("LF + HF fine-tuning", "5", "m5"), ("LF + HF fine-tuning", "10", "m10"),
        ("LF + HF fine-tuning", "20", "m20"), ("LF + HF fine-tuning", "50", "m50"), ("LF + HF, continued*", "50", "m50c"), ("LF + HF fine-tuning", "100", "m100"),
        ("LF + HF, continued*", "100", "m100c"), ("HF only", "5", "only_n5"), ("HF only", "10", "only_n10"),
        ("HF only", "50", "only_n50"), ("HF only, continued*", "50", "only_n50c"), ("HF only", "100", "only_n100"), ("HF only, continued*", "100", "only_n100c")]
def get(k, f, stat):
    if k == "lf":
        d = pd["lf"][f]; return {"median": d["median"], "mean": d["mean"], "max": d["max"], "rm": (d["rmse_mean"], d["rmse_std"]), "pooled": d["pooled"]}[stat]
    if k not in hs: return None
    d = hs[k][f]; return {"median": d["rel_median"], "mean": d["rel_mean"], "max": d["rel_max"], "rm": (d["rmse_mean"], d["rmse_std"]), "pooled": d["pooled"]}[stat]
def fmt_rm(v, f):
    m, s = v
    return f"{m:,.0f} ± {s:,.0f}" if f == "pressure_nd" else f"{m:.1f} ± {s:.1f}"
def fmt_p(v, f): return f"{v:,.0f}" if f == "pressure_nd" else f"{v:.1f}"
TABLES = [("Relative L2 error, median run (%)", "median", ("Pressure", "Temperature", "|V|"), lambda v, f: f"{v*100:.2f}", lambda v: v),
          ("Relative L2 error, mean over runs (%)", "mean", ("Pressure", "Temperature", "|V|"), lambda v, f: f"{v*100:.2f}", lambda v: v),
          ("Relative L2 error, worst run (%)", "max", ("Pressure", "Temperature", "|V|"), lambda v, f: f"{v*100:.2f}", lambda v: v),
          ("RMSE per run, mean ± std", "rm", ("Pressure (Pa)", "Temperature (K)", "|V| (m/s)"), fmt_rm, lambda v: v[0]),
          ("Pooled RMSE", "pooled", ("Pressure (Pa)", "Temperature (K)", "|V| (m/s)"), fmt_p, lambda v: v)]
out = []
for title, stat, heads, fm, key in TABLES:
    best = {f: min(key(get(k, f, stat)) for _, _, k in ROWS[1:] if get(k, f, stat) is not None) for f in F}
    h = f'<div class="scroll"><table>\n    <thead><tr><th style="text-align:left">{title}</th><th>HF training runs</th>' + "".join(f"<th>{x}</th>" for x in heads) + "</tr></thead>\n    <tbody>"
    for lab, n, k in ROWS:
        cls = " class=ref" if k == "lf" else (" class=pending" if get(k, F[0], stat) is None else "")
        h += f"<tr{cls}><th>{lab}</th><td>{n}</td>"
        for f in F:
            v = get(k, f, stat)
            if v is None: h += "<td>—</td>"
            else: h += f"<td{' class=win' if k != 'lf' and key(v) == best[f] else ''}>{fm(v, f)}</td>"
        h += "</tr>"
    out.append(h + "</tbody></table></div>")
open("/projects/bhsv/sdeep/MLwithEngg_Deep/FinalProject/results/keytables.html", "w").write("".join(out))
print("ok", [k for _, _, k in ROWS if k in hs or k == "lf"])
