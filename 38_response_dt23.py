"""Paper 3, step 8: load-response model of the cooling unit fitted on DC-HVAC-DT23.

    python 38_response_dt23.py

Pre-specified 17 Dec 2026, after 37_dt23_response_check.py showed that the change of 19 Nov 2025 used by
33_load_rq2.py was a stop of the cooling unit (discharge pressure ~900 kPa, cooling capacity 0, bypass closed in
DT23), not a response to IT load, and before this model was used in any detector run:
  data      DC-HVAC-DT23 (train/val/test), converted to the S12 channels and units as in 37 (W -> kW, time shift
            -15 min). Excluded: steps with compressor power < 1 kW or CRAC power < 1 kW (unit stopped) and the
            2 hours after them, and steps with IT load < 2.2 kW (the stop of 19 Nov 2025). Remaining IT load
            2.3-5.5 kW, which covers the range of the rack profiles (0.45-1 of the 5-kW design load).
  model     for each cooling channel, ordinary least squares on all remaining steps:
            y = b0 + b1 T + b2 T^2 + b3 sin(2 pi h/24) + b4 cos(2 pi h/24) + sum_k c_k (lag(P, tau) - 5)^k,
            T outdoor temperature, h hour of day, P IT load (kW), lag = first-order lag with time constant tau.
            tau in {0, 10, 20, 30, 60} min and degree k in {1, 2} are chosen by 10-fold cross-validation with
            folds formed by calendar days. The load term g(P) = sum_k c_k (P - 5)^k is the response model; it
            is stored in the format of 33_load_rq2.fit_response (tau, polynomial coefficients in P, kW).
  checks    effect of the load at 4.0, 3.0 and 2.3 kW relative to 4.9 kW, compared with the old S12 model and
            with the direct estimates of 37 for the periods L1 (3.2 kW) and L2 (2.5 kW); and a one-step
            simulation of the load step of 21 Nov 2025 19:00 (4.87 -> 2.50 kW).
Output: results/response_dt23/model.json, response_model.csv, summary_response_dt23.txt
"""
import importlib.util
import json
import os
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("chk", os.path.join(HERE, "37_dt23_response_check.py"))
chk = importlib.util.module_from_spec(spec); spec.loader.exec_module(chk)
rq2 = chk.rq2
OUT = os.path.join("results", "response_dt23")
STEP = 15


def lag15(P, tau):
    if tau == 0:
        return P.copy()
    a = 1 - np.exp(-STEP / tau); o = np.empty_like(P); o[0] = P[0]
    for t in range(1, len(P)):
        o[t] = o[t - 1] + a * (P[t] - o[t - 1])
    return o


def load_dt23():
    d = pd.concat([pd.read_csv(os.path.join("DC-HVAC-DT23", "trainig_dataset", f + ".csv"), parse_dates=["Time"])
                   for f in ("train", "val", "test")]).drop_duplicates("Time").set_index("Time").sort_index()
    d.index = d.index - pd.Timedelta(minutes=15)
    c = pd.DataFrame(index=d.index)
    for k, v in chk.MAP.items():
        c[k] = d[v] * (1e-3 if v.endswith("_W") else 1.0)
    c["block"] = (c.index.to_series().diff() > pd.Timedelta("15min")).cumsum()
    return c


def design(c, tau, deg):
    h = 2 * np.pi * (c.index.hour + c.index.minute / 60) / 24
    L = np.concatenate([lag15(g.pdu_power.to_numpy(), tau) for _, g in c.groupby("block", sort=False)])
    Z = [np.ones(len(c)), c.t_outdoor, c.t_outdoor ** 2, np.sin(h), np.cos(h)]
    Z += [(L - 5.0) ** k for k in range(1, deg + 1)]
    return np.column_stack(Z)


def fit_model(c, keep, fold, old=None):
    """Select tau and degree by day-blocked CV and fit the response model on the steps in keep."""
    model, rows = {}, []
    for ch in rq2.Y:
        y = c[ch].to_numpy(); best = None
        for tau in (0, 10, 20, 30, 60):
            for deg in (1, 2):
                Z = design(c, tau, deg); e = []
                for f in range(10):
                    tr = keep.to_numpy() & (fold != f); te = keep.to_numpy() & (fold == f)
                    b = np.linalg.lstsq(Z[tr], y[tr], rcond=None)[0]; e.append(y[te] - Z[te] @ b)
                r = np.sqrt(np.mean(np.square(np.concatenate(e))))
                if best is None or r < best[0]:
                    best = (r, tau, deg)
        r, tau, deg = best
        Z = design(c, tau, deg); b = np.linalg.lstsq(Z[keep.to_numpy()], y[keep.to_numpy()], rcond=None)[0]
        pc = np.zeros(1)
        for k, cc in enumerate(b[5:], start=1):
            pc = np.polynomial.polynomial.polyadd(pc, cc * np.polynomial.polynomial.polypow([-5.0, 1.0], k))
        coef = pc[::-1]
        model[ch] = (tau, coef)
        res = y[keep.to_numpy()] - Z[keep.to_numpy()] @ b
        row = {"channel": ch, "tau_min": tau, "degree": deg, "cv_rmse": r, "sd_resid": res.std(),
               **{f"dY_at_{p}kW": np.polyval(coef, p) - np.polyval(coef, 4.9) for p in (4.0, 3.0, 2.3)}}
        if old is not None:
            row.update({f"old_dY_at_{p}kW": np.polyval(old[ch][1], p) - np.polyval(old[ch][1], 4.9) for p in (4.0, 3.0, 2.3)})
        rows.append(row)
    return model, rows


def prepare(exclude=None):
    """DT23 in S12 units, the mask of usable steps (optionally without one period) and day-blocked folds."""
    c = load_dt23()
    off = (c.comp_power < 1) | (c.crac_power < 1)
    after = off.copy()
    for k in range(1, 9):
        after |= off.shift(k, fill_value=False)
    keep = ~after & (c.pdu_power >= 2.2)
    if exclude is not None:
        keep &= ~((c.index >= exclude[0]) & (c.index <= exclude[1]))
    days = pd.Series(c.index.date, index=c.index)
    ud = np.array(sorted(set(days[keep]))); rng = np.random.default_rng(0)
    fold_of = dict(zip(ud, rng.permutation(len(ud)) % 10))
    fold = days.map(fold_of).fillna(-1).to_numpy()
    return c, keep, fold


def main():
    os.makedirs(OUT, exist_ok=True)
    c, keep, fold = prepare()
    lines = [f"steps kept {keep.sum()} of {len(c)}; IT load {c.pdu_power[keep].min():.2f}-{c.pdu_power[keep].max():.2f} kW", ""]
    old, _ = rq2.fit_response(pd.read_csv(os.path.join("DC-HVAC-12", "dc", "streams.csv.gz"), parse_dates=["time"]))
    model, rows = fit_model(c, keep, fold, old)
    M = pd.DataFrame(rows); M.to_csv(os.path.join(OUT, "response_model.csv"), index=False)
    json.dump({k: [v[0], list(map(float, v[1]))] for k, v in model.items()}, open(os.path.join(OUT, "model.json"), "w"), indent=1)
    pd.set_option("display.width", 220)
    lines += ["Response model fitted on DT23 (dY relative to 4.9 kW; old = S12 model of 33_load_rq2.py):",
              M.round(3).to_string(index=False), ""]
    E = pd.read_csv(os.path.join("results", "dt23_check", "effects.csv"))
    lines.append("Check against the direct estimates of 37 (mean over the period, observed vs new model):")
    for _, e in E.iterrows():
        tau, coef = model[e.channel]
        pr = np.polyval(coef, e.P_mean) - np.polyval(coef, e.P_nom)
        lines.append(f"  {e.period} {e.channel:12s} observed {e.observed:9.3f} [{e.ci_low:8.3f}, {e.ci_high:8.3f}]  new {pr:9.3f}  old {e.predicted:9.3f}")
    w = c.loc["2025-11-21 16:00":"2025-11-22 04:00"]
    lines += ["", "Step of 21 Nov 2025 19:00: change of each channel vs the mean of 16:00-18:45 (observed / new model)"]
    P = w.pdu_power.to_numpy()
    for ch in rq2.Y:
        tau, coef = model[ch]
        pr = np.polyval(coef, lag15(P, tau)); pr = pr - pr[:12].mean(); ob = w[ch].to_numpy() - w[ch].to_numpy()[:12].mean()
        idx = [12, 13, 14, 16, 20, 28, 40]
        lines.append(f"  {ch:12s} " + "  ".join(f"{w.index[i].strftime('%H:%M')} {ob[i]:7.2f}/{pr[i]:7.2f}" for i in idx))
    txt = "\n".join(lines); print(txt)
    open(os.path.join(OUT, "summary_response_dt23.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
