"""Paper 3, step 7: external check of the load-response model on DC-HVAC-DT23.

    python 37_dt23_response_check.py

Pre-specified 17 Dec 2026, before this script was run:
  data      DC-HVAC-DT23 (train/val/test files, 15-min steps) is recorded on the same test bed as DC-HVAC-S12. It
            contains two periods with a sustained reduced IT load that are not in S12:
            L1 2025-08-21 13:00 - 08-29 10:00 (about 3.2 kW) and L2 2025-11-21 19:15 - 11-28 11:00 (about 2.5 kW).
            The first 2 hours after each load change are excluded (transient).
  mapping   DT23 channels are mapped to the S12 channels (suction / discharge pressure, compressor power, hot-gas
            bypass, CRAC power = AC_Cooling_Capacity_W, fan speed, IT load, outdoor temperature) by a linear
            calibration y_S12 = a + b y_DT23 fitted on the steps that both datasets contain (S12 averaged to 15 min,
            DT23 time shifted by the lag of maximum outdoor-temperature correlation).
  observed  effect of the reduced load on each channel = mean over the period of (observed - nominal baseline).
            Nominal baseline: ridge regression of the channel on outdoor temperature (and its square) and hour of
            day (sin, cos), fitted on DT23 steps with IT load > 4.5 kW
            L2: within 8 days before and 10 days after the period (same season, same weeks);
            L1: all nominal-load steps with outdoor temperature in the range of L1 (no nominal data within weeks
            of L1; secondary result, season and the repair after the leak Leaky2 are confounded).
            Uncertainty: 95 % interval of the mean over daily means of (observed - baseline).
  predicted the load-response model of 33_load_rq2.py (fitted on the 2-hour load change of 19 Nov 2025 in S12),
            mean over the period of g(lag(P)) - g(P_nom), P = calibrated DT23 IT load, P_nom = median nominal load.
  output    ratio observed / predicted per channel and period; the sensitivity range of the paper (gain x0.5 -
            x1.5) is supported for a channel if the ratio lies in [0.5, 1.5].
Changed 17 Dec 2026 after the first run: the linear calibration was replaced by unit conversion (W -> kW for
            compressor power, CRAC power and IT load; identity otherwise). Reason: the channels are the same quantities
            in both datasets (median ratio S12/DT23 = 1.000 for CRAC power, equal means for the pressures, bypass and fan
            speed), and a regression on the overlap, where IT load and powers are almost constant, attenuated the slope
            (regression dilution; IT load b = 0.46 instead of 1.0), so the load of L1 appeared as 4.2 instead of 3.2 kW.
Output: results/dt23_check/summary_dt23_check.txt, effects.csv
"""
import importlib.util
import os
import numpy as np
import pandas as pd
from sklearn.linear_model import Ridge

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("rq2", os.path.join(HERE, "33_load_rq2.py"))
rq2 = importlib.util.module_from_spec(spec); spec.loader.exec_module(rq2)
OUT = os.path.join("results", "dt23_check")
MAP = {"p_suction": "Suction_Pressure_kPa", "p_discharge": "Discharge_Pressure_kPa", "comp_power": "Compressor_Active_Power_W",
       "hgbp_pos": "HGBP_Valve_Position_pct", "crac_power": "AC_Cooling_Capacity_W", "fan_speed": "Evaporator_Fan_Speed_Avg_pct",
       "pdu_power": "IT_Load_W", "t_outdoor": "Outdoor_Temperature_C"}
PER = {"L1": ("2025-08-21 13:00", "2025-08-29 10:00"), "L2": ("2025-11-21 19:15", "2025-11-28 11:00")}
L2REF = ("2025-11-13 00:00", "2025-12-08 23:59")


def main():
    os.makedirs(OUT, exist_ok=True)
    s = pd.read_csv(os.path.join("DC-HVAC-12", "dc", "streams.csv.gz"), parse_dates=["time"]).set_index("time")
    d = pd.concat([pd.read_csv(os.path.join("DC-HVAC-DT23", "trainig_dataset", f + ".csv"), parse_dates=["Time"])
                   for f in ("train", "val", "test")]).drop_duplicates("Time").set_index("Time").sort_index()
    s15 = s[list(MAP)].resample("15min").mean()
    best = max(range(-4, 5), key=lambda k: s15.t_outdoor.corr(d.Outdoor_Temperature_C.shift(-k).reindex(s15.index)))
    dd = d.copy(); dd.index = dd.index + pd.Timedelta(minutes=15 * best)
    j = s15.join(dd, how="inner").dropna()
    lines = [f"time shift of DT23: {15*best:+d} min; overlapping steps: {len(j)}", "", "unit conversion; check on the overlap (mean S12, mean converted DT23, r):"]
    c = pd.DataFrame(index=dd.index)
    for k, v in MAP.items():
        f = 1e-3 if v.endswith("_W") else 1.0
        c[k] = f * dd[v]; jj = j[v] * f
        lines.append(f"  {k:12s} {j[k].mean():10.3f} {jj.mean():10.3f}  r={j[k].corr(jj):.3f}")
    c["hour"] = c.index.hour + c.index.minute / 60
    rawS = s.reset_index().rename(columns={"time": "time"})
    model, _ = rq2.fit_response(rawS)
    rows = []
    for name, (t0, t1) in PER.items():
        per = c[(c.index >= pd.Timestamp(t0) + pd.Timedelta("2h")) & (c.index <= t1)]
        nom = c[c.pdu_power > 4.5]
        if name == "L2":
            nom = nom[(nom.index >= L2REF[0]) & (nom.index <= L2REF[1])]
        else:
            nom = nom[(nom.t_outdoor >= per.t_outdoor.min()) & (nom.t_outdoor <= per.t_outdoor.max())]
        Pn = nom.pdu_power.median()
        def F(x):
            h = 2 * np.pi * x.hour / 24
            return np.c_[x.t_outdoor, x.t_outdoor ** 2, np.sin(h), np.cos(h)]
        full = c[(c.index >= t0) & (c.index <= t1)]
        for ch in rq2.Y:
            m = Ridge(alpha=1.0).fit(F(nom), nom[ch]); res = nom[ch] - m.predict(F(nom))
            dev = per[ch] - m.predict(F(per))
            daily = dev.groupby(dev.index.date).mean(); n = len(daily)
            se = daily.std(ddof=1) / np.sqrt(n)
            tau, coef = model[ch]
            P = full.pdu_power.to_numpy()
            pr = pd.Series(np.polyval(coef, rq2.lag(P, tau)) - np.polyval(coef, Pn), index=full.index).loc[per.index].mean()
            rows.append({"period": name, "channel": ch, "P_nom": Pn, "P_mean": per.pdu_power.mean(), "n_nominal": len(nom),
                         "observed": dev.mean(), "ci_low": dev.mean() - 2.0 * se, "ci_high": dev.mean() + 2.0 * se,
                         "predicted": pr, "ratio": dev.mean() / pr if abs(pr) > 1e-9 else np.nan,
                         "sd_nominal": res.std(), "observed_sd": dev.mean() / res.std()})
    E = pd.DataFrame(rows); E.to_csv(os.path.join(OUT, "effects.csv"), index=False)
    for name in PER:
        e = E[E.period == name]
        lines += ["", f"{name}: P_mean {e.P_mean.iloc[0]:.2f} kW vs nominal {e.P_nom.iloc[0]:.2f} kW ({e.n_nominal.iloc[0]} nominal steps)",
                  f"  {'channel':12s} {'observed [95% CI]':>28s} {'predicted':>10s} {'ratio':>6s} {'obs/sd':>7s}"]
        for _, r in e.iterrows():
            lines.append(f"  {r.channel:12s} {r.observed:9.3f} [{r.ci_low:8.3f}, {r.ci_high:8.3f}] {r.predicted:10.3f} {r.ratio:6.2f} {r.observed_sd:7.2f}")
    txt = "\n".join(lines); print(txt)
    open(os.path.join(OUT, "summary_dt23_check.txt"), "w").write(txt)


if __name__ == "__main__":
    main()
