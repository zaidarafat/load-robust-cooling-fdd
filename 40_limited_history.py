"""Paper 3, step 10: limited real data -- how much real normal history do the detectors need, with and without
augmentation by traffic-driven synthetic load?

    python 40_limited_history.py [streams.csv.gz] [data/load_profiles.npz]

Pre-specified 17 Dec 2026, before this script was run. As 33_load_rq2.py with the response model of
38_response_dt23.py (P3_RESPONSE=dt23 is set by this script), evaluation under realistic load (E1: real Alibaba
profiles of the confirmation half), protocol B, except that the normal history of each evaluation segment is
truncated to its last H days of real normal data (H = 7, 14, 28, 56 days, and all), with
  T0  the truncated real history only;
  T1  the truncated real history plus 3 augmentation copies of it with generated profiles (development half).
The calibration part is the last 20 % (in time) of the truncated history. If less than H days exist, all of them
are used (the realised history is reported). Seeds 0-2 (profile assignments).
Metric: balance = mean detection over the 5 fault segments - mean false-alarm rate over the 6 normal segments.
Output: results/limited_history/runs.csv, summary_limited_history.txt
"""
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

os.environ["P3_RESPONSE"] = "dt23"
HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m33", os.path.join(HERE, "33_load_rq2.py"))
m33 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m33)
base = m33.base
OUT = os.path.join("results", "limited_history")
HS = [7, 14, 28, 56, None]
SEEDS = [0, 1, 2]


def evaluate_h(d, tag):
    F = base.features(d); A = base.ar_features(d)
    ev = (d.part == "eval").to_numpy(); rows = []
    span = d.groupby("orig_block").time.agg(["min", "max"])
    for seg in sorted(d.loc[ev, "block"].unique(), key=lambda k: span.loc[k, "min"]):
        t0 = span.loc[seg, "min"]
        prior = [k for k in span.index if span.loc[k, "max"] < t0 and "/Normal" in k]
        real = d.block.isin(prior).to_numpy()
        for H in HS:
            tr = np.sort(d.loc[real, "time"].to_numpy())
            keep_t = d.time >= tr[-min(len(tr), H * 144)] if H else pd.Series(True, index=d.index)
            hist = d.orig_block.isin(prior).to_numpy() & keep_t.to_numpy()
            cut = d.loc[hist, "time"].quantile(0.8)
            cal = hist & (d.time >= cut).to_numpy(); fit = hist & ~cal
            for name, sm in base.detectors(d, F, A, fit, cal).items():
                thr = np.quantile(sm[cal], 0.99)
                r = base.seg_rows(d, sm, thr, (d.block == seg).to_numpy(), "B-expanding", name, tag)
                r["H"] = H if H else 0; r["real_history_days"] = (real & keep_t.to_numpy()).sum() / 144
                rows.append(r)
    return rows


def main():
    a = sys.argv[1:]
    path = a[0] if a else os.path.join("DC-HVAC-12", "dc", "streams.csv.gz")
    ppath = a[1] if len(a) > 1 else os.path.join("data", "load_profiles.npz")
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(path, parse_dates=["time"])
    model, _ = m33.fit_response(raw)
    d0 = base.load(path)
    d0 = d0[[c for c in d0.columns if c in ["time", "part", "segment", "kind", "role", "block"] + m33.X + m33.Y]]
    prof = dict(np.load(ppath))
    f = os.path.join(OUT, "runs.csv")
    rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []
    done = {(r["train"], r["seed"]) for r in rows}
    for s in SEEDS:
        for tr in ("T0", "T1"):
            if (tr, s) in done:
                continue
            d = m33.build(d0, prof, model, s, True, tr == "T1", 1.0)
            rows += evaluate_h(d, {"train": tr, "seed": s})
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"done {tr} seed {s}", flush=True)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    t = R.groupby(["detector", "train", "H", "seed", "kind"]).alarm_rate.mean().unstack("kind")
    t["balance"] = t["fault"] - t["normal"]
    m = t.groupby(level=[0, 1, 2]).mean()
    with open(os.path.join(OUT, "summary_limited_history.txt"), "w", encoding="utf-8") as fo:
        fo.write("Realistic load (E1), protocol B with the real normal history truncated to its last H days (0 = all);\n"
                 "mean over seeds 0-2\n")
        for col in ("balance", "fault", "normal"):
            fo.write(f"\n-- {col}\n" + m[col].unstack("H").round(3).to_string() + "\n")
        fo.write("\nrealised real history (days) per segment and H:\n")
        fo.write(R[(R.train == "T0") & (R.seed == SEEDS[0]) & (R.detector == "PCA")].pivot_table(index="segment", columns="H", values="real_history_days").round(1).to_string() + "\n")
    print(open(os.path.join(OUT, "summary_limited_history.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
