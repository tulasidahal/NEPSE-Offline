"""Controlled evaluation of export forensics.
Take clean month partitions from the store, write them in the raw export format, apply one
spreadsheet-style corruption per file, and check that the right detector fires (and that
clean control files stay silent)."""
import sys, os, io, json, numpy as np
sys.path.insert(0, sys.argv[1]); from store import Store; from forensics import analyse
st = Store(sys.argv[2]); out = sys.argv[3]
sym = np.array(st.symbols); brk = np.array(st.brokers)
rng = np.random.default_rng(3)
months = [m for m in st.months if m >= "2021-01"]
picks = rng.choice(months, 36, replace=False)
KINDS = ["clean", "precision_loss", "sci_notation", "row_cap", "date_reformat", "sparse_days"]
EXPECT = {"precision_loss": "F1_id_precision_loss", "sci_notation": "F2_id_sci_notation",
          "row_cap": "F3_row_cap_truncation", "date_reformat": "F4_date_reformatted", "sparse_days": "F6_sparse_days"}

def render(m, d, kind):
    sn = d["sn"].astype(np.int64); n = len(sn)
    day = d["day"]; rate = d["rate_c"] / 100; amt = d["amt_c"] / 100
    keep = np.ones(n, bool)
    if kind == "row_cap": keep[1048576:] = False
    if kind == "sparse_days":
        days = np.unique(day); hit = rng.choice(days, max(2, len(days) // 10), replace=False)
        drop = np.isin(day, hit) & (rng.random(n) < 0.9); keep &= ~drop
    buf = io.StringIO()
    for i in np.flatnonzero(keep):
        s = str(sn[i])
        if kind == "precision_loss": s = f"{float(f'{sn[i]:.15g}'):.2f}"           # 15 sig digits, "…0.00"
        if kind == "sci_notation": s = f"{float(sn[i]):.5E}".replace("E+0", "E+")    # 2.02608E+15
        dt = f"{m}-{int(day[i]):02d}"
        if kind == "date_reformat": y, mo, dd = dt.split("-"); dt = f"{int(mo)}/{int(dd)}/{y}"
        buf.write(f'{s},"{sym[d["sym"][i]]}","{brk[d["buy"][i]]}","{brk[d["sell"][i]]}",{d["qty"][i]},{rate[i]:g},{amt[i]:g},"{dt}",\\N\n')
    buf.seek(0); return buf

res = []
for j, m in enumerate(picks):
    kind = KINDS[j % len(KINDS)]
    d = st.load(m)
    if kind == "row_cap" and len(d["sn"]) <= 1048576:
        kind = "clean"
    r = analyse(render(m, d, kind), f"{m}:{kind}")
    fired = [f["check"] for f in r["findings"]]
    res.append({"month": m, "kind": kind, "fired": fired,
                "detected": (EXPECT.get(kind) in fired) if kind != "clean" else None,
                "false_alarm": [f for f in fired if f != EXPECT.get(kind)]})
    print(m, kind, fired, flush=True)
summary = {}
for k in KINDS:
    rows = [r for r in res if r["kind"] == k]
    if not rows: continue
    summary[k] = {"files": len(rows),
                  "detected": sum(bool(r["detected"]) for r in rows) if k != "clean" else None,
                  "files_with_false_alarm": sum(bool(r["false_alarm"]) for r in rows),
                  "false_alarm_types": sorted({x for r in rows for x in r["false_alarm"]})}
json.dump({"summary": summary, "files": res}, open(out, "w"), indent=1)
print(json.dumps(summary, indent=1))
