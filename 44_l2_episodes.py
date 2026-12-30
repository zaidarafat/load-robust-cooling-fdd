"""Thesis, Chapter 4 (extension), written down 30 Dec 2026 after 43_cases.py had shown for seed 0 that the remaining alarms in DT23-L2 coincide
with hours in which the discharge pressure drops. Check over seeds 0-4 and six detectors: false-alarm rate in L2 inside and outside the episodes.
Episode: discharge pressure below 2400 kPa (normal level about 2500 kPa) at any time in the last hour. T0 and T1 as in 39_real_lowload.py."""
import importlib.util, os; os.environ["P3_RESPONSE"]="dt23"
import numpy as np, pandas as pd
s=importlib.util.spec_from_file_location("m39","39_real_lowload.py"); m39=importlib.util.module_from_spec(s); s.loader.exec_module(m39); m33=m39.m33; base=m33.base
raw=pd.read_csv("DC-HVAC-12/dc/streams.csv.gz",parse_dates=["time"]); full,_=m33.fit_response(raw); d0=base.load("DC-HVAC-12/dc/streams.csv.gz")
d0=d0[[c for c in d0.columns if c in ["time","part","segment","kind","role","block"]+m33.X+m33.Y]]; prof=dict(np.load("data/load_profiles.npz")); E=m39.dt23_segments(); out=[]; sg="dt23/DT23-L2/eval"
for tr,sd in [("T0",0)]+[("T1",k) for k in range(5)]:
    d=m33.build(d0,prof,full,sd,False,tr=="T1",1.0); d=pd.concat([d,E[E.segment=="DT23-L2"]],ignore_index=True).sort_values("time",kind="stable").reset_index(drop=True)
    F=base.features(d); A=base.ar_features(d); span=d.groupby("orig_block").time.agg(["min","max"]); m=(d.block==sg).to_numpy(); t0=d.loc[m,"time"].min()
    prior=[k for k in span.index if span.loc[k,"max"]<t0 and "/Normal" in k and not k.startswith("dt23")]; hist=d.orig_block.isin(prior).to_numpy(); cut=d.loc[hist,"time"].quantile(.8); cal=hist&(d.time>=cut).to_numpy(); fit=hist&~cal
    e=(d.loc[m,"p_discharge"].rolling(6,min_periods=1).min()<2400).to_numpy()
    for n,sm in base.detectors(d,F,A,fit,cal).items():
        al=sm[m]>np.quantile(sm[cal],.99); out.append({"train":tr,"seed":sd,"detector":n,"all":al.mean(),"inside":al[e].mean(),"outside":al[~e].mean(),"share":e.mean()})
R=pd.DataFrame(out); R.to_csv("results/thesis_ch4/l2_episodes.csv",index=False); print(R.groupby(["detector","train"])[["all","inside","outside","share"]].mean().round(3))
