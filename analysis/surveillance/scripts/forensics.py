"""Export forensics: detect spreadsheet / export damage in a floorsheet file.

Checks (each returns a finding with evidence):
  F1 id_precision_loss   16-digit ids with trailing ".00" or a last digit that is almost always 0
  F2 id_sci_notation     ids like 2.02608E+15 (information destroyed)
  F3 row_cap_truncation  data rows == 1,048,575 / 1,048,576 (Excel sheet limit) or 65,535/65,536
  F4 date_reformatted    m/d/yyyy dates (spreadsheet re-save)
  F5 id_date_mismatch    id prefix (yyyymmdd) disagrees with trade_date
  F6 sparse_days         days whose row count < 25% of the file's median day
"""
import re, io, csv, json, sys, zipfile
from pathlib import Path
from collections import Counter

CAPS = {65535, 65536, 1048575, 1048576}
SCI = re.compile(r"^\d(\.\d+)?[eE]\+\d+$")
MDY = re.compile(r"^\d{1,2}/\d{1,2}/\d{4}")

def iter_rows(fh):
    first = fh.readline(); fh.seek(0)
    rd = csv.reader(fh)
    header = first.lower().startswith("trade_date")
    if header: next(rd)
    for r in rd:
        if not r: continue
        if header: yield r[1], r[0]                      # sn, date
        else: yield r[0], r[7]

def analyse(fh, name):
    n = 0; dot00 = sci = mdy = 0; last0 = 0; long_ids = 0; mism = 0; per_day = Counter()
    for sn, date in iter_rows(fh):
        n += 1; sn = sn.strip(); date = date.strip()
        if SCI.match(sn): sci += 1
        if sn.endswith(".00"): dot00 += 1; sn = sn[:-3]
        if sn.isdigit() and len(sn) == 16:
            long_ids += 1; last0 += sn[-1] == "0"
        if MDY.match(date):
            mdy += 1
            m, d, y = date.split()[0].split("/"); date = f"{y}-{int(m):02d}-{int(d):02d}"
        if sn.isdigit() and len(sn) >= 8 and sn[:8] != date.replace("-", "")[:8]: mism += 1
        per_day[date[:10]] += 1
    f = []
    if dot00 or (long_ids > 1000 and last0 / long_ids > 0.5):
        f.append({"check": "F1_id_precision_loss", "rows": dot00 or last0,
                  "evidence": f"{last0}/{long_ids} 16-digit ids end in 0 (expected ~10%)"})
    if sci: f.append({"check": "F2_id_sci_notation", "rows": sci})
    if n in CAPS: f.append({"check": "F3_row_cap_truncation", "rows": n, "evidence": "row count equals a spreadsheet sheet limit"})
    if mdy: f.append({"check": "F4_date_reformatted", "rows": mdy})
    if mism: f.append({"check": "F5_id_date_mismatch", "rows": mism})
    if per_day:
        counts = sorted(per_day.values()); med = counts[len(counts) // 2]
        sparse = sorted(d for d, c in per_day.items() if c < 0.25 * med)
        if sparse and len(per_day) >= 5:
            f.append({"check": "F6_sparse_days", "days": len(sparse), "of_days": len(per_day), "examples": sparse[:3]})
    return {"file": name, "rows": n, "days": len(per_day), "findings": f}

def scan_path(path):
    out = []
    if path.endswith(".zip"):
        with zipfile.ZipFile(path) as z:
            for info in z.infolist():
                if info.filename.endswith(".csv"):
                    with z.open(info) as raw:
                        out.append(analyse(io.TextIOWrapper(raw, encoding="utf-8", errors="replace", newline=""), info.filename))
    else:
        with open(path, newline="", encoding="utf-8", errors="replace") as fh:
            out.append(analyse(fh, Path(path).name))
    return out

if __name__ == "__main__":
    res = []
    for p in sys.argv[2:]:
        for r in scan_path(p):
            res.append(r); print(r["file"], r["rows"], [x["check"] for x in r["findings"]], flush=True)
    json.dump(res, open(sys.argv[1], "w"), indent=1)
