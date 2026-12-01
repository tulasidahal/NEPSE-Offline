import sys, os, glob, json, statistics
stage, outdir = sys.argv[1], sys.argv[2]
LIMIT = 99 * 1000 * 1000   # 99 MB (decimal); also < 99 MiB
os.makedirs(outdir, exist_ok=True)
HEADER = "trade_date,trade_time,sn,symbol,buyer,seller,quantity,rate,amount\n"

days = sorted(d for d in os.listdir(stage) if not d.startswith("_"))
report = {"days": {}, "conflicts": 0, "conflict_examples": [], "dup_removed": 0,
          "damaged_used_days": [], "damaged_skipped_rows": 0, "amount_fixed": 0}

part, part_size, part_fh, part_first, part_rows = 0, 0, None, None, 0
parts = []
def open_part():
    global part, part_size, part_fh, part_rows
    part += 1
    part_fh = open(os.path.join(outdir, f"_tmp_part{part}.csv"), "w")
    part_fh.write(HEADER); part_size = len(HEADER); part_rows = 0
def close_part(first, last):
    part_fh.close()
    name = f"floorsheet_part{part:02d}_{first}_to_{last}.csv"
    os.rename(os.path.join(outdir, f"_tmp_part{part}.csv"), os.path.join(outdir, name))
    parts.append((name, part_rows, os.path.getsize(os.path.join(outdir, name))))

open_part(); first_day = None; last_day = None
for d in days:
    files = glob.glob(os.path.join(stage, d, "*.tsv"))
    clean, damaged = [], []
    for f in files:
        rows = [l.rstrip("\n").split("\t") for l in open(f)]
        (damaged if rows and rows[0][9] == "0" else clean).append((os.path.basename(f), rows))
    out = []
    srcs = []
    if clean:
        by_sn = {}
        # prefer sources that carry a trade_time, then larger sources
        clean.sort(key=lambda x: (-sum(1 for r in x[1] if r[8]), -len(x[1])))
        for name, rows in clean:
            srcs.append(name)
            for r in rows:
                key = r[0]
                if key in by_sn:
                    o = by_sn[key]
                    if o[1:7] != r[1:7]:
                        report["conflicts"] += 1
                        if len(report["conflict_examples"]) < 10:
                            report["conflict_examples"].append([d, o[:9], r[:9]])
                    elif not o[8] and r[8]:
                        by_sn[key] = r
                    report["dup_removed"] += 1
                else:
                    by_sn[key] = r
        for name, rows in damaged:
            report["damaged_skipped_rows"] += len(rows)
        out = sorted(by_sn.values(), key=lambda r: (len(r[0]), r[0]))
    else:
        # only Excel-damaged sources: serial numbers unrecoverable -> keep rows, sn blank
        for name, rows in damaged:
            srcs.append(name)
            for r in rows:
                r[0] = ""
                out.append(r)
        out.sort(key=lambda r: (r[8], r[1]))
        report["damaged_used_days"].append(d)
    lines = []
    for r in out:
        q, rt, a = float(r[4]), float(r[5]), float(r[6])
        if abs(q * rt - a) > max(1.0, 0.001 * a):
            report["amount_fixed"] += 1
        lines.append(f"{r[7]},{r[8]},{r[0]},{r[1]},{r[2]},{r[3]},{r[4]},{r[5]},{r[6]}\n")
    block = "".join(lines)
    if part_rows and part_size + len(block) > LIMIT:
        close_part(first_day, last_day); open_part(); first_day = None
    part_fh.write(block); part_size += len(block); part_rows += len(lines)
    first_day = first_day or d; last_day = d
    report["days"][d] = {"rows": len(lines), "sources": srcs}
close_part(first_day, last_day)
report["parts"] = parts
json.dump(report, open(os.path.join(outdir, "..", "merge_report.json"), "w"), indent=1)
tot = sum(p[1] for p in parts)
print("days", len(days), "rows", tot, "parts", len(parts), "max MB", max(p[2] for p in parts) / 1e6)
for k in ["conflicts", "dup_removed", "damaged_skipped_rows", "amount_fixed"]:
    print(k, report[k])
print("damaged-only days", len(report["damaged_used_days"]), report["damaged_used_days"][:3], report["damaged_used_days"][-3:])
print(report["conflict_examples"][:3])
