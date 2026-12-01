"""Reader for the columnar store. load(month) -> dict of decoded numpy columns."""
import numpy as np, json, glob, os

class Store:
    def __init__(self, root):
        self.root = root
        self.symbols = json.load(open(f"{root}/dict/symbols.json"))
        self.brokers = json.load(open(f"{root}/dict/brokers.json"))
        self.months = sorted(os.path.basename(p)[:-4] for p in glob.glob(f"{root}/parts/*.npz"))

    def load(self, month, cols=None):
        z = np.load(f"{self.root}/parts/{month}.npz")
        want = cols or ["day", "sn", "sym", "buy", "sell", "qty", "rate_c", "amt_c", "tsec"]
        out = {}
        for c in want:
            if c == "sn":
                out["sn"] = np.cumsum(z["sn_d"])
            elif c == "amt_c":
                out["amt_c"] = z["qty"].astype(np.int64) * z["rate_c"] + z["amt_r"]
            else:
                out[c] = z[c]
        return out

    def days(self, month, cols=None):
        """Yield (date_str, columns) per trading day within a month."""
        d = self.load(month, list(set((cols or []) + ["day"])) if cols else None)
        day = d["day"]
        bounds = np.flatnonzero(np.diff(day)) + 1
        starts = np.r_[0, bounds]; ends = np.r_[bounds, len(day)]
        for s, e in zip(starts, ends):
            yield f"{month}-{int(day[s]):02d}", {k: v[s:e] for k, v in d.items()}
