"""Thesis, Chapter 4 (extension): sensitivity of the fault detectors to choices that Paper 3 fixed.

    python 41_thesis_ch4.py <part> <parts>      # runs are split over processes; then: python 41_thesis_ch4.py summary

Written down 30 Dec 2026, after all results of Paper 3 were known and before any run of this script. As 33_load_rq2.py with the
response model of 38_response_dt23.py (protocol B, evaluation with real Alibaba profiles of the confirmation half, augmentation with
generated profiles of the development half), nothing else changed, except one factor at a time:
  A  alarm threshold    quantile of the calibration scores 0.95, 0.975, 0.99 (main), 0.995, 1 (maximum)
  B  smoothing          causal mean of the score over 10 min, 1 h (main), 6 h
  C  copies             1, 3 (main), 6 augmentation copies per normal segment
  D  held-out response  augmentation with the response model refitted without L1 (xL1) or without L2 (xL2), while the evaluation load
                        is imposed with the full model (the unit differs from the model used for augmentation)
  E  limited history    seeds 3 and 4 are added to the seeds 0-2 of 40_limited_history.py, all six detectors
Seeds 0-4. No choice of the main analysis will be changed after these runs. A main conclusion is called robust if the mean gain of
augmentation (T1 minus T0, balance) stays positive for the five detectors other than the isolation forest.
Output: results/thesis_ch4/runs_<part>.csv, limited_<part>.csv, summary_thesis_ch4.txt
"""
import importlib.util, os, sys, glob, time
os.environ["P3_RESPONSE"] = "dt23"
import numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__))
def _imp(n, f):
    s = importlib.util.spec_from_file_location(n, os.path.join(HERE, f)); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m40 = _imp("m40", "40_limited_history.py"); m33 = m40.m33; base = m33.base; m38 = _imp("m38", "38_response_dt23.py")
OUT = os.path.join("results", "thesis_ch4"); QS = [.95, .975, .99, .995, 1.0]; WS = [1, 6, 36]
smooth0 = base.smooth


def evaluate(d, tag):
    F = base.features(d); A = base.ar_features(d); rows = []
    ev = (d.part == "eval").to_numpy(); span = d.groupby("orig_block").time.agg(["min", "max"])
    for seg in d.loc[ev, "block"].unique():
        prior = [k for k in span.index if span.loc[k, "max"] < span.loc[seg, "min"] and "/Normal" in k]
        hist = d.orig_block.isin(prior).to_numpy(); cut = d.loc[hist, "time"].quantile(0.8)
        cal = hist & (d.time >= cut).to_numpy(); fit = hist & ~cal; m = (d.block == seg).to_numpy(); g = d[m].iloc[0]
        base.smooth = lambda d_, s: np.asarray(s)
        raw = base.detectors(d, F, A, fit, cal); base.smooth = smooth0
        for name, s in raw.items():
            for w in WS:
                sm = pd.Series(s, index=d.index).groupby(d["block"]).transform(lambda v: v.rolling(w, min_periods=1).mean()).to_numpy()
                for q in (QS if w == 6 else [.99]):
                    rows.append({"detector": name, "segment": g.segment, "kind": g.kind, "alarm_rate": (sm[m] > np.quantile(sm[cal], q)).mean(), "window": w, "q": q, **tag})
    return rows


def build2(d0, prof, full, aug, seed, ta, copies):
    d = m33.build(d0, prof, full, seed, True, False, 1.0)              # the same evaluation load as in the main run
    if not ta: return d
    if aug is full and copies == 3: return m33.build(d0, prof, full, seed, True, True, 1.0)
    n = m33.N_AUG; m33.N_AUG = copies
    e = m33.build(d0, prof, aug, seed, True, True, 1.0); m33.N_AUG = n
    return pd.concat([d, e[e.block.str.contains("#aug")]], ignore_index=True)


def main(part, parts):
    os.makedirs(OUT, exist_ok=True); path = os.path.join("DC-HVAC-12", "dc", "streams.csv.gz")
    full, _ = m33.fit_response(pd.read_csv(path, parse_dates=["time"])); d0 = base.load(path)
    d0 = d0[[c for c in d0.columns if c in ["time", "part", "segment", "kind", "role", "block"] + m33.X + m33.Y]]; prof = dict(np.load(os.path.join("data", "load_profiles.npz")))
    held = {}
    for key, ex in (("xL1", ("2025-08-21 00:00", "2025-08-29 23:59")), ("xL2", ("2025-11-21 19:00", "2025-11-28 11:00"))):
        c, keep, fold = m38.prepare(ex); held[key] = m38.fit_model(c, keep, fold)[0]
    plan = [("main", s, c) for s in range(5) for c in ("T0", "T1", "T1-1copy", "T1-6copies", "T1-xL1", "T1-xL2")] + [("lim", s, c) for s in (3, 4) for c in ("T0", "T1")]
    rows, lim = [], []
    for k, (what, s, c) in enumerate(plan):
        if k % parts != part: continue
        t = time.time()
        if what == "main":
            d = build2(d0, prof, full, held.get(c[3:], full), s, c != "T0", {"T1-1copy": 1, "T1-6copies": 6}.get(c, 3))
            rows += evaluate(d, {"cond": c, "seed": s}); pd.DataFrame(rows).to_csv(os.path.join(OUT, f"runs_{part}.csv"), index=False)
        else:
            d = m33.build(d0, prof, full, s, True, c == "T1", 1.0)
            lim += m40.evaluate_h(d, {"train": c, "seed": s}); pd.DataFrame(lim).to_csv(os.path.join(OUT, f"limited_{part}.csv"), index=False)
        print(part, what, s, c, f"{time.time() - t:.0f} s", flush=True)


def summary():
    R = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "runs_*.csv"))]); L = pd.concat([pd.read_csv(f) for f in glob.glob(os.path.join(OUT, "limited_*.csv")) + [os.path.join("results", "limited_history", "runs.csv")]])
    def bal(Q, by):
        t = Q.groupby(by + ["detector", "kind"]).alarm_rate.mean().unstack("kind"); t["balance"] = t.fault - t.normal; return t
    pd.set_option("display.width", 200); o = []
    o.append("A threshold (1 h)\n" + bal(R[(R.window == 6) & R.cond.isin(["T0", "T1"])], ["q", "cond"]).round(3).unstack("detector").to_string())
    o.append("B smoothing (q 0.99)\n" + bal(R[(R.q == .99) & R.cond.isin(["T0", "T1"])], ["window", "cond"]).round(3).unstack("detector").to_string())
    o.append("C, D conditions\n" + bal(R[(R.q == .99) & (R.window == 6)], ["cond"]).round(3).unstack("detector").to_string())
    o.append("E limited history, seeds " + str(sorted(L.seed.unique())) + "\n" + bal(L, ["H", "train"]).round(3).unstack("detector").to_string())
    s = "\n\n".join(o); open(os.path.join(OUT, "summary_thesis_ch4.txt"), "w").write(s); print(s)


if __name__ == "__main__":
    summary() if sys.argv[1] == "summary" else main(int(sys.argv[1]), int(sys.argv[2]))
