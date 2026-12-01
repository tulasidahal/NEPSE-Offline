"""Normalize every input CSV into stage/<date>/<source>.tsv
Columns: sn, symbol, buyer, seller, quantity, rate, amount, trade_date, trade_time, sn_ok
"""
import sys, os, csv, glob, json, re
from datetime import datetime

root, stage = sys.argv[1], sys.argv[2]
os.makedirs(stage, exist_ok=True)
stats = {}
mdy = re.compile(r"^(\d{1,2})/(\d{1,2})/(\d{4})$")

def norm_date(s):
    s = s.strip()
    m = mdy.match(s)
    if m:
        return f"{m.group(3)}-{int(m.group(1)):02d}-{int(m.group(2)):02d}"
    if re.match(r"^\d{4}-\d{2}-\d{2}$", s):
        return s
    return None

def norm_time(s, date):
    s = s.strip()
    if s in ("", "\\N", "NULL"):
        return ""
    if re.match(r"^\d{4}-\d{2}-\d{2} \d{2}:\d{2}:\d{2}$", s):
        return s[11:]
    m = re.match(r"^(\d{1,2})/(\d{1,2})/(\d{4}) (\d{1,2}):(\d{2})(?::(\d{2}))?$", s)
    if m:
        return f"{int(m.group(4)):02d}:{m.group(5)}" + (f":{m.group(6)}" if m.group(6) else "")
    return "?" + s

def num(s):
    s = s.strip().replace(",", "")
    if s in ("", "\\N", "NULL"):
        return None
    try:
        return float(s)
    except ValueError:
        return None

def fmt(x):
    if x is None:
        return ""
    return str(int(x)) if x == int(x) else repr(round(x, 4))

for path in sorted(glob.glob(os.path.join(root, "**", "*.csv"), recursive=True)):
    src = os.path.relpath(path, root).replace("/", "__")[:-4]
    st = {"rows": 0, "bad": 0, "bad_examples": [], "sn_bad": 0, "days": {}}
    handles = {}
    with open(path, newline="", encoding="utf-8", errors="replace") as fh:
        first = fh.readline()
        fh.seek(0)
        rdr = csv.reader(fh)
        header = first.lower().startswith("trade_date")
        if header:
            next(rdr)
        for r in rdr:
            if not r or all(not c.strip() for c in r):
                continue
            st["rows"] += 1
            try:
                if header:
                    d, sn, sym, b, s, q, rt, amt = r[:8]; t = ""
                else:
                    sn, sym, b, s, q, rt, amt, d = r[:8]; t = r[8] if len(r) > 8 else ""
                date = norm_date(d)
                sn = sn.strip()
                sn_ok = 1
                if re.match(r"^\d+\.0+$", sn):
                    sn = sn.split(".")[0]; sn_ok = 0      # Excel-rounded: last digit lost
                elif not re.match(r"^\d+$", sn):
                    sn = ""; sn_ok = 0                    # scientific notation / garbage
                sym = sym.strip().upper(); b = b.strip().upper(); s = s.strip().upper()
                qv, rv, av = num(q), num(rt), num(amt)
                tm = norm_time(t, date)
                if not date or not sym or not b or not s or qv is None or rv is None or qv <= 0 or rv <= 0:
                    raise ValueError("missing/invalid")
                if av is None or av <= 0:
                    av = round(qv * rv, 4)
                if not sn_ok: st["sn_bad"] += 1
            except Exception as e:
                st["bad"] += 1
                if len(st["bad_examples"]) < 5: st["bad_examples"].append(r)
                continue
            if date not in handles:
                os.makedirs(os.path.join(stage, date), exist_ok=True)
                handles[date] = open(os.path.join(stage, date, src + ".tsv"), "a")
            handles[date].write("\t".join([sn, sym, b, s, fmt(qv), fmt(rv), fmt(av), date, tm, str(sn_ok)]) + "\n")
            st["days"][date] = st["days"].get(date, 0) + 1
    for h in handles.values(): h.close()
    stats[src] = st
    print(src, st["rows"], "bad", st["bad"], "sn_bad", st["sn_bad"], "days", len(st["days"]), min(st["days"]), max(st["days"]), flush=True)

json.dump(stats, open(os.path.join(stage, "_stats.json"), "w"))
