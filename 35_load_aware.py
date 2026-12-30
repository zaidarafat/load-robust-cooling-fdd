"""Paper 3, step 4: load-aware detection by model-based compensation, robustness to a wrong load-response model,
and the time course of detection on the fault segments.

    python 35_load_aware.py [streams.csv.gz] [data/load_profiles.npz]

Pre-specified 26 Nov 2026, before this script was run. As 33_load_rq2.py (detectors, protocol B, evaluation
with real Alibaba profiles of the confirmation half, augmentation with hybrid-generated profiles of the
development half, seeds 0-4), with:
  compensation (C)  before detection, the load effect predicted by the response model from the MEASURED IT load,
                    g(lag(P)) - g(P_nom), is subtracted from every cooling channel (a load-aware detector that
                    needs no synthetic data, only the response model);
  conditions        T0 (as recorded), T1 (augmentation), C-T0 (compensation), C-T1 (both);
  model error       the evaluation load is applied with gain 0.5, 1 or 1.5 times the fitted response, while
                    augmentation and compensation always use gain 1 (the model a practitioner would have);
  E0 + C-T0         compensation on the recorded data (constant load except the real change of 19 Nov 2025).
  time course       for gain 1, the share of steps in alarm per day since the start of each fault segment.
Output: results/load_aware/runs.csv, daily.csv, summary_load_aware.txt
"""
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m33", os.path.join(HERE, "33_load_rq2.py"))
m33 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m33)
base, Y = m33.base, m33.Y
OUT = os.path.join("results", "load_aware" + m33.SUF)


def build2(d0, prof, model, seed, eval_gain, aug):
    """Evaluation load with eval_gain, augmentation with gain 1 (same random stream layout as m33.build)."""
    rng = np.random.default_rng(seed)
    parts = []
    for blk, g in d0.groupby("block", sort=False):
        if g.part.iloc[0] == "eval" and eval_gain is not None:
            g = m33.superpose(g, prof["real_conf"][rng.integers(len(prof["real_conf"]))], model, eval_gain, rng)
        parts.append(g)
    d = pd.concat(parts)
    if aug:
        extra = []
        for blk, g in d0[d0.kind == "normal"].groupby("block", sort=False):
            for k in range(m33.N_AUG):
                a = m33.superpose(g, prof["gen_dev"][rng.integers(len(prof["gen_dev"]))], model, 1.0, rng)
                a["orig_block"] = blk; a["block"] = f"{blk}#aug{k}"
                a["part"] = "aug" if g.part.iloc[0] == "eval" else g.part.iloc[0]
                extra.append(a)
        d = pd.concat([d] + extra)
    d["orig_block"] = d.get("orig_block", pd.Series(index=d.index, dtype=object)).fillna(d["block"])
    return d.reset_index(drop=True)


def compensate(d, model, Pref):
    """Correction (26 Nov 2026, after the first run): the load effect is removed relative to one reference load,
    the median IT load of the training part (the first version used the median of each segment, which leaves a
    constant offset when the load of a segment varies and made compensation fail even with an exact model)."""
    d = d.copy()
    for blk, idx in d.groupby("block").groups.items():
        P = d.loc[idx, "pdu_power"].to_numpy(); Pn = Pref
        for c in Y:
            tau, coef = model[c]
            d.loc[idx, c] = d.loc[idx, c].to_numpy() - (np.polyval(coef, m33.lag(P, tau)) - np.polyval(coef, Pn))
    return d


def evaluate_b(d, tag, daily):
    F = base.features(d); A = base.ar_features(d)
    ev = (d.part == "eval").to_numpy(); rows = []
    span = d.groupby("orig_block").time.agg(["min", "max"])
    for seg in sorted(d.loc[ev, "block"].unique(), key=lambda k: span.loc[k, "min"]):
        prior = [k for k in span.index if span.loc[k, "max"] < span.loc[seg, "min"] and "/Normal" in k]
        hist = d.orig_block.isin(prior).to_numpy()
        cut = d.loc[hist, "time"].quantile(0.8)
        cal = hist & (d.time >= cut).to_numpy(); fit = hist & ~cal
        m = (d.block == seg).to_numpy()
        for name, sm in base.detectors(d, F, A, fit, cal).items():
            thr = np.quantile(sm[cal], 0.99)
            rows.append(base.seg_rows(d, sm, thr, m, "B-expanding", name, tag))
            if daily is not None and d.loc[m, "kind"].iloc[0] == "fault":
                t = d.loc[m, "time"]; day = ((t - t.min()).dt.total_seconds() // 86400).astype(int)
                a = pd.Series(sm[m] > thr, index=t.index).groupby(day).mean()
                daily += [{**tag, "detector": name, "segment": d.loc[m, "segment"].iloc[0], "day": k, "alarm_rate": v} for k, v in a.items()]
    return rows


def main():
    a = sys.argv[1:]
    path = a[0] if a else "DC-HVAC-12/dc/streams.csv.gz"
    ppath = a[1] if len(a) > 1 else os.path.join("data", "load_profiles.npz")
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(path, parse_dates=["time"])
    model, _ = m33.fit_response(raw)
    d0 = base.load(path)
    d0 = d0[[c for c in d0.columns if c in ["time", "part", "segment", "kind", "role", "block"] + m33.X + Y]]
    prof = dict(np.load(ppath))
    Pref = float(d0.loc[d0.part == "train", "pdu_power"].median())
    print(f"reference IT load for compensation: {Pref:.3f} kW")
    f_runs, f_daily = os.path.join(OUT, "runs.csv"), os.path.join(OUT, "daily.csv")
    rows = pd.read_csv(f_runs).to_dict("records") if os.path.exists(f_runs) else []
    daily = pd.read_csv(f_daily).to_dict("records") if os.path.exists(f_daily) else []
    done = {(r["cond"], r["eval_gain"], r["seed"]) for r in rows}
    plan = [("E0:C-T0", None, 0)]
    for g in (1.0, 0.5, 1.5):
        for s in m33.SEEDS:
            for cond in ("T0", "T1", "C-T0", "C-T1"):
                plan.append((cond, g, s))
    for cond, g, s in plan:
        key = (cond, -1.0 if g is None else g, s)
        if key in done:
            continue
        d = build2(d0, prof, model, s, g, aug=cond.endswith("T1"))
        if "C-" in cond:
            d = compensate(d, model, Pref)
        tag = {"cond": cond, "eval_gain": key[1], "seed": s}
        rows += evaluate_b(d, tag, daily if g in (1.0, None) else None)
        pd.DataFrame(rows).to_csv(f_runs, index=False); pd.DataFrame(daily).to_csv(f_daily, index=False)
        print(f"done {cond} gain {g} seed {s}", flush=True)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    with open(os.path.join(OUT, "summary_load_aware.txt"), "w", encoding="utf-8") as fo:
        t = R.groupby(["detector", "eval_gain", "cond", "seed", "kind"]).alarm_rate.mean().unstack("kind")
        t["balance"] = t["fault"] - t["normal"]
        m = t.groupby(level=[0, 1, 2]).mean()
        for col in ("balance", "fault", "normal"):
            fo.write(f"== {col} (protocol B, mean over seeds; eval_gain -1 = recorded data)\n")
            fo.write(m[col].unstack("cond").round(3).to_string() + "\n\n")
        D = pd.DataFrame(daily)
        D = D[D.eval_gain == 1.0]
        D["week"] = D.day // 7
        fo.write("== share of steps in alarm per week since fault start (gain 1, mean over seeds)\n")
        fo.write(D.groupby(["segment", "detector", "cond", "week"]).alarm_rate.mean().unstack("week").round(2).to_string() + "\n")
    print(open(os.path.join(OUT, "summary_load_aware.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
