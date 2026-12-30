"""Paper 3, step 1 (RQ1): baseline fault detection on DC-HVAC-S12 under (almost) constant IT load.

    python 31_baseline_fdd.py [path to streams.csv.gz]

Pre-specified 25 Nov 2026, before any detector was run on the evaluation part:
  data      DC-HVAC-S12, stream 0, 10-minute steps; responses Y = suction and discharge pressure, compressor
            power, hot-gas-bypass position, CRAC power, fan speed; exogenous X = outdoor temperature, PDU (IT) power;
            logging dropouts (PDU power exactly 0, HVAC channels frozen or interpolated) and rows with missing
            responses are removed;
  split     the official split of the dataset: train/fit (10 days, normal) fits the detectors, train/cal (5 days,
            normal) sets the threshold, eval = 6 normal and 5 fault segments (refrigerant leak x3, dirty x2);
  detectors NBM-ridge: ridge regression of each response on causal means of X over 0, 1, 3, 6 and 12 hours and
            on quadratic outdoor temperature; score = Mahalanobis norm of the residual vector;
            NBM-MLP: the same with a multilayer perceptron (2 x 64, early stopping);
            PCA: T^2 + SPE of standardised [X, Y] (components explaining 95 % of variance), each divided by its
            calibration 99th percentile and summed;
            IForest: isolation forest on standardised [X, Y] (300 trees);
  alarm     score averaged over the last hour (6 steps, within a segment); threshold = 99th percentile on cal,
            i.e. a nominal false-alarm rate of 1 % of steps;
  metrics   per segment: share of steps in alarm (false-alarm rate on normal, detection rate on fault segments),
            time to the first alarm held for one hour; pooled ROC-AUC of the smoothed score, fault vs normal eval.
Added 25 Nov 2026 after the first run (all four detectors raised alarms on most normal evaluation segments, which
cover outdoor temperatures far outside the 15 days of May used for training), following the lag specification
shipped with the dataset (meta.json: lags 1, 6, 18, 36, 72, 144 steps):
            AR-ridge / AR-MLP: each response predicted from the lagged values of all eight channels at these lags
            and the current X; score = Mahalanobis norm of the one-step residual vector.
Protocol B (added 25 Nov 2026 after the official-split run, before it was run): deployment-style expanding history.
            Each evaluation segment is scored by detectors fitted on all normal data that ended before the segment
            started (train part plus earlier normal evaluation segments); the last 20 % of that history (in time)
            is the calibration part. Fault segments are never used for fitting.
Output: results/baseline/segments.csv, summary_baseline.txt, scores.csv.gz
"""
import os
import sys
import numpy as np
import pandas as pd
from sklearn.decomposition import PCA
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import Ridge
from sklearn.metrics import roc_auc_score
from sklearn.neural_network import MLPRegressor
from sklearn.preprocessing import StandardScaler

Y = ["p_suction", "p_discharge", "comp_power", "hgbp_pos", "crac_power", "fan_speed"]
X = ["t_outdoor", "pdu_power"]
WIN = [1, 6, 18, 36, 72]           # causal means over 10 min, 1, 3, 6 and 12 hours
SMOOTH = 6
OUT = os.path.join("results", "baseline")


def load(path):
    d = pd.read_csv(path, parse_dates=["time"])
    n0 = len(d)
    d = d[(d.pdu_power != 0) & d[Y].notna().all(axis=1)].copy()
    d["block"] = d["part"] + "/" + d["segment"] + "/" + d["role"].fillna("eval")
    print(f"rows {n0}, removed (dropouts or missing) {n0 - len(d)}")
    return d.sort_values("time").reset_index(drop=True)


def features(d):
    cols = []
    for c in X:
        for w in WIN:
            n = f"{c}_m{w}"
            d[n] = d.groupby("block")[c].transform(lambda s, w=w: s.rolling(w, min_periods=1).mean())
            cols.append(n)
    d["t2"] = d["t_outdoor"] ** 2
    return cols + ["t2"]


LAGS = [1, 6, 18, 36, 72, 144]


def ar_features(d):
    cols = []
    for c in X + Y:
        for L in LAGS:
            n = f"{c}_l{L}"
            d[n] = d.groupby("block")[c].shift(L)
            d[n] = d[n].fillna(d.groupby("block")[c].transform("first"))
            cols.append(n)
    return cols + X


def smooth(d, s):
    return pd.Series(s, index=d.index).groupby(d["block"]).transform(lambda v: v.rolling(SMOOTH, min_periods=1).mean()).to_numpy()


def nbm(model_fn, d, F, fit, cal):
    sx = StandardScaler().fit(d.loc[fit, F]); sy = StandardScaler().fit(d.loc[fit, Y])
    m = model_fn().fit(sx.transform(d.loc[fit, F]), sy.transform(d.loc[fit, Y]))
    r = sy.transform(d[Y]) - m.predict(sx.transform(d[F]))
    ci = np.linalg.pinv(np.cov(r[cal].T))
    return np.sqrt(np.einsum("ij,jk,ik->i", r, ci, r))


def detectors(d, F, A, fit, cal):
    sc = {}
    mlp = lambda: MLPRegressor(hidden_layer_sizes=(64, 64), early_stopping=True, max_iter=2000, random_state=0)
    sc["NBM-ridge"] = nbm(lambda: Ridge(alpha=1.0), d, F, fit, cal)
    sc["NBM-MLP"] = nbm(mlp, d, F, fit, cal)
    sc["AR-ridge"] = nbm(lambda: Ridge(alpha=1.0), d, A, fit, cal)
    sc["AR-MLP"] = nbm(mlp, d, A, fit, cal)
    s = StandardScaler().fit(d.loc[fit, X + Y]); Z = s.transform(d[X + Y])
    p = PCA(0.95, random_state=0).fit(Z[fit])
    T = p.transform(Z); t2 = (T ** 2 / p.explained_variance_).sum(1)
    spe = ((Z - p.inverse_transform(T)) ** 2).sum(1)
    sc["PCA"] = t2 / np.quantile(t2[cal], 0.99) + spe / np.quantile(spe[cal], 0.99)
    f = IsolationForest(n_estimators=300, random_state=0).fit(Z[fit])
    sc["IForest"] = -f.score_samples(Z)
    return {k: smooth(d, v) for k, v in sc.items()}


def seg_rows(d, sm, thr, seg_mask, protocol, name, extra):
    g = d[seg_mask]
    a = sm[seg_mask] > thr
    held = pd.Series(a).rolling(SMOOTH).sum().to_numpy() >= SMOOTH
    first = np.argmax(held) if held.any() else None
    return {"protocol": protocol, "detector": name, "segment": g.segment.iloc[0], "kind": g.kind.iloc[0],
            "days": len(g) / 144, "alarm_rate": a.mean(),
            "hours_to_alarm": None if first is None else (first - SMOOTH + 1) / 6, **extra}


def main():
    path = sys.argv[1] if len(sys.argv) > 1 else "DC-HVAC-12/dc/streams.csv.gz"
    os.makedirs(OUT, exist_ok=True)
    d = load(path)
    F = features(d); A = ar_features(d)
    ev = (d.part == "eval").to_numpy()
    rows, keep = [], d[["time", "segment", "kind", "part", "block"]].copy()
    # protocol A: official split
    fit = (d.role == "fit").to_numpy(); cal = (d.role == "cal").to_numpy()
    for name, sm in detectors(d, F, A, fit, cal).items():
        keep[name] = sm
        thr = np.quantile(sm[cal], 0.99)
        for seg in d.loc[ev, "block"].unique():
            rows.append(seg_rows(d, sm, thr, (d.block == seg).to_numpy(), "A-official", name, {"history_days": fit.sum() / 144 + cal.sum() / 144}))
    # protocol B: expanding history of normal data
    span = d.groupby("block").time.agg(["min", "max"])
    for seg in sorted(d.loc[ev, "block"].unique(), key=lambda k: span.loc[k, "min"]):
        prior = [k for k in span.index if span.loc[k, "max"] < span.loc[seg, "min"] and "/Normal" in k]
        hist = d.block.isin(prior).to_numpy()
        cut = d.loc[hist, "time"].quantile(0.8)
        cal = hist & (d.time >= cut).to_numpy(); fit = hist & ~cal
        for name, sm in detectors(d, F, A, fit, cal).items():
            thr = np.quantile(sm[cal], 0.99)
            rows.append(seg_rows(d, sm, thr, (d.block == seg).to_numpy(), "B-expanding", name, {"history_days": hist.sum() / 144}))
        print(f"protocol B: {seg} done ({hist.sum() / 144:.1f} days of normal history)", flush=True)
    R = pd.DataFrame(rows)
    R.to_csv(os.path.join(OUT, "segments.csv"), index=False)
    keep.to_csv(os.path.join(OUT, "scores_official.csv.gz"), index=False)
    pd.set_option("display.width", 220)
    with open(os.path.join(OUT, "summary_baseline.txt"), "w", encoding="utf-8") as fo:
        for prot in ("A-official", "B-expanding"):
            Q = R[R.protocol == prot]
            fo.write(f"===== protocol {prot}\nShare of steps in alarm (normal: false alarms; fault: detection); nominal 0.01\n")
            t = Q.pivot(index=["kind", "segment"], columns="detector", values="alarm_rate")
            t["history_days"] = Q.groupby(["kind", "segment"]).history_days.first()
            fo.write(t.round(3).to_string() + "\n\nHours to the first alarm held for one hour\n")
            fo.write(Q.pivot(index=["kind", "segment"], columns="detector", values="hours_to_alarm").round(1).to_string() + "\n\n")
            fo.write("Mean over segments\n" + Q.groupby(["detector", "kind"]).alarm_rate.mean().unstack().round(3).to_string() + "\n\n")
    print(open(os.path.join(OUT, "summary_baseline.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
