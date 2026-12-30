"""Paper 3, step 9: false alarms on REAL periods of reduced IT load (DC-HVAC-DT23).

    python 39_real_lowload.py [streams.csv.gz] [data/load_profiles.npz]

Pre-specified 17 Dec 2026, before this script was run. DC-HVAC-DT23 contains two periods of the same test bed with a
sustained reduced IT load that are not in DC-HVAC-S12; both are fault-free. They give a test of RQ2/RQ3 on real
load changes instead of imposed ones.
  segments  converted to the S12 channels and units as in 37/38 (time shift -15 min), interpolated in time to the
            10-min grid of S12 (linear), each treated as a normal evaluation segment:
              DT23-L1  2025-08-21 15:00 - 08-29 10:00   IT load about 3.2 kW (2 h after the start excluded)
              DT23-L2  2025-11-21 21:00 - 11-28 10:00   IT load about 2.5 kW (2 h after the step excluded)
              DT23-C   2025-11-28 18:30 - 12-08 15:00   nominal load; the same period as S12 Normal7, a control
                                                        for the conversion and interpolation (DT23-C vs Normal7)
  protocol  B (expanding history): detectors are fitted on all S12 normal data that ended before the segment (with
            its augmentation copies under T1), last 20 % in time = calibration, threshold = 99th percentile.
            The DT23 segments are never used for fitting. S12 Normal7 is scored in the same way as a reference.
  conditions T0: recorded training data (constant load);
            T1-dt23: 3 augmentation copies with generated rack profiles (development half), response model of
                     38_response_dt23.py; seeds 0-4;
            T1-s12:  the same with the old S12 response model of 33_load_rq2.py (the unit stop of 19 Nov 2025);
                     seeds 0-4. Shows whether the suitability of the synthetic training data depends on the
                     response model.
  held out  (added 17 Dec 2026 after the first run, before its results were written up; reason: the response model
            of T1-dt23 was fitted on DT23 including L1 and L2, the only real low-load data, so T1-dt23 is not an
            out-of-sample test.) T1-held-out: for DT23-L1 the response model is refitted by 38_response_dt23 without
            the period L1 (2025-08-21 - 08-29), for DT23-L2, DT23-C and Normal7 without L2 (2025-11-21 19:00 -
            11-28 11:00); seeds 0-4. Each segment is scored only with its own held-out model.
  metric    false-alarm rate (share of steps in alarm) per segment and detector, mean over seeds.
Output: results/real_lowload/runs.csv, summary_real_lowload.txt
"""
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))


def _imp(name, file):
    spec = importlib.util.spec_from_file_location(name, os.path.join(HERE, file))
    m = importlib.util.module_from_spec(spec); spec.loader.exec_module(m); return m


m33 = _imp("m33", "33_load_rq2.py"); m38 = _imp("m38", "38_response_dt23.py")
base, Y, X = m33.base, m33.Y, m33.X
OUT = os.path.join("results", "real_lowload")
SEGS = {"DT23-L1": ("2025-08-21 15:00", "2025-08-29 10:00"), "DT23-L2": ("2025-11-21 21:00", "2025-11-28 10:00"),
        "DT23-C": ("2025-11-28 18:30", "2025-12-08 15:00")}


def dt23_segments():
    c = m38.load_dt23(); parts = []
    for name, (a, b) in SEGS.items():
        g = c.loc[a:b, X + Y]
        idx = pd.date_range(pd.Timestamp(a).ceil("10min"), pd.Timestamp(b).floor("10min"), freq="10min")
        g = g.reindex(g.index.union(idx)).interpolate("time").reindex(idx).reset_index().rename(columns={"index": "time"})
        g["part"], g["segment"], g["kind"], g["role"] = "dt23", name, "normal", np.nan
        g["block"] = f"dt23/{name}/eval"; g["orig_block"] = g["block"]
        parts.append(g)
    return pd.concat(parts, ignore_index=True)


def evaluate(d, segs, tag):
    F = base.features(d); A = base.ar_features(d); rows = []
    span = d.groupby("orig_block").time.agg(["min", "max"])
    for seg in segs:
        m = (d.block == seg).to_numpy(); t0 = d.loc[m, "time"].min()
        prior = [k for k in span.index if span.loc[k, "max"] < t0 and "/Normal" in k and not k.startswith("dt23")]
        hist = d.orig_block.isin(prior).to_numpy()
        cut = d.loc[hist, "time"].quantile(0.8)
        cal = hist & (d.time >= cut).to_numpy(); fit = hist & ~cal
        for name, sm in base.detectors(d, F, A, fit, cal).items():
            thr = np.quantile(sm[cal], 0.99)
            r = base.seg_rows(d, sm, thr, m, "B-expanding", name, tag); r["history_days"] = hist.sum() / 144
            rows.append(r)
    return rows


def main():
    a = sys.argv[1:]
    path = a[0] if a else os.path.join("DC-HVAC-12", "dc", "streams.csv.gz")
    ppath = a[1] if len(a) > 1 else os.path.join("data", "load_profiles.npz")
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(path, parse_dates=["time"])
    m33.RESP = "s12"; old, _ = m33.fit_response(raw)
    m33.RESP = "dt23"; new, _ = m33.fit_response(raw)
    d0 = base.load(path)
    d0 = d0[[c for c in d0.columns if c in ["time", "part", "segment", "kind", "role", "block"] + X + Y]]
    prof = dict(np.load(ppath)); m33.TRAIN_KEY = "gen_dev"
    E = dt23_segments()
    ref = [k for k in d0.block.unique() if "/Normal7" in k]
    segs = list(E.block.unique()) + ref
    f = os.path.join(OUT, "runs.csv")
    rows = pd.read_csv(f).to_dict("records") if os.path.exists(f) else []
    done = {(r["cond"], r["seed"]) for r in rows}
    held = {}
    for key, ex in (("xL1", ("2025-08-21 00:00", "2025-08-29 23:59")), ("xL2", ("2025-11-21 19:00", "2025-11-28 11:00"))):
        c, keep, fold = m38.prepare(ex)
        held[key] = m38.fit_model(c, keep, fold)[0]
    plan = [("T0", 0)] + [(c, s) for c in ("T1-dt23", "T1-s12", "T1-held-out") for s in m33.SEEDS]
    for cond, s in plan:
        if (cond, s) in done:
            continue
        if cond == "T1-held-out":
            for key, ss in (("xL1", [b for b in segs if "DT23-L1" in b]), ("xL2", [b for b in segs if "DT23-L1" not in b])):
                d = m33.build(d0, prof, held[key], s, False, True, 1.0)
                d = pd.concat([d, E], ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True)
                rows += evaluate(d, ss, {"cond": cond, "seed": s})
        else:
            model = old if cond == "T1-s12" else new
            d = m33.build(d0, prof, model, s, False, cond != "T0", 1.0)
            d = pd.concat([d, E], ignore_index=True).sort_values("time", kind="stable").reset_index(drop=True)
            rows += evaluate(d, segs, {"cond": cond, "seed": s})
        pd.DataFrame(rows).to_csv(f, index=False)
        print(f"done {cond} seed {s}", flush=True)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    t = R.groupby(["detector", "segment", "cond"]).alarm_rate.mean().unstack("cond")[["T0", "T1-dt23", "T1-held-out", "T1-s12"]]
    with open(os.path.join(OUT, "summary_real_lowload.txt"), "w", encoding="utf-8") as fo:
        fo.write("False-alarm rate on real reduced-load periods (DT23-L1 3.2 kW, DT23-L2 2.5 kW), the control DT23-C and\n"
                 "S12 Normal7 (same period as DT23-C), protocol B, mean over seeds\n")
        fo.write(t.round(3).to_string() + "\n\nhistory (days):\n")
        fo.write(R[R.cond == "T0"].groupby("segment").history_days.first().round(1).to_string() + "\n")
        fo.write("\nheld-out response models (dY at 4.0 / 3.0 / 2.3 kW vs 4.9 kW):\n")
        for key, mdl in held.items():
            for ch, (tau, coef) in mdl.items():
                fo.write(f"  {key} {ch:12s} " + " ".join(f"{np.polyval(coef, p) - np.polyval(coef, 4.9):9.3f}" for p in (4.0, 3.0, 2.3)) + "\n")
    print(open(os.path.join(OUT, "summary_real_lowload.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
