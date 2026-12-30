"""Thesis, Chapter 4 (extension), written down 30 Dec 2026 before it was run; illustration only (seed 0).
Score / threshold of PCA and AR-ridge without (T0) and with (T1) synthetic load, protocol B: (a) DT23-L2, real load 2.5 kW, no fault;
(b) Leaky2 under imposed realistic load. Also: detection by fault type from results/load_dt23."""
import importlib.util, os, sys; os.environ["P3_RESPONSE"]="dt23"
import numpy as np, pandas as pd
def imp(n,f):
    s=importlib.util.spec_from_file_location(n,f); m=importlib.util.module_from_spec(s); s.loader.exec_module(m); return m
m39=imp("m39","39_real_lowload.py"); m33=m39.m33; base=m33.base
from sklearn.linear_model import Ridge
from sklearn.decomposition import PCA
from sklearn.preprocessing import StandardScaler
def det(d,F,A,fit,cal):
    s=StandardScaler().fit(d.loc[fit,base.X+base.Y]); Z=s.transform(d[base.X+base.Y]); p=PCA(0.95,random_state=0).fit(Z[fit]); T=p.transform(Z)
    t2=(T**2/p.explained_variance_).sum(1); spe=((Z-p.inverse_transform(T))**2).sum(1)
    return {k:base.smooth(d,v) for k,v in {"PCA":t2/np.quantile(t2[cal],.99)+spe/np.quantile(spe[cal],.99),"AR-ridge":base.nbm(lambda:Ridge(alpha=1.0),d,A,fit,cal)}.items()}
raw=pd.read_csv("DC-HVAC-12/dc/streams.csv.gz",parse_dates=["time"]); full,_=m33.fit_response(raw); d0=base.load("DC-HVAC-12/dc/streams.csv.gz")
d0=d0[[c for c in d0.columns if c in ["time","part","segment","kind","role","block"]+m33.X+m33.Y]]; prof=dict(np.load("data/load_profiles.npz")); E=m39.dt23_segments(); out=[]
for case,seg in (("L2","dt23/DT23-L2/eval"),("Leaky2",None)):
    for tr in ("T0","T1"):
        d=m33.build(d0,prof,full,0,case=="Leaky2",tr=="T1",1.0); d=pd.concat([d,E],ignore_index=True).sort_values("time",kind="stable").reset_index(drop=True)
        sg=seg or [b for b in d.block.unique() if "/Leaky2/" in b][0]
        F=base.features(d); A=base.ar_features(d); span=d.groupby("orig_block").time.agg(["min","max"]); m=(d.block==sg).to_numpy(); t0=d.loc[m,"time"].min()
        prior=[k for k in span.index if span.loc[k,"max"]<t0 and "/Normal" in k and not k.startswith("dt23")]; hist=d.orig_block.isin(prior).to_numpy(); cut=d.loc[hist,"time"].quantile(.8); cal=hist&(d.time>=cut).to_numpy(); fit=hist&~cal
        for n,sm in det(d,F,A,fit,cal).items(): out.append(pd.DataFrame({"time":d.loc[m,"time"],"ratio":sm[m]/np.quantile(sm[cal],.99),"load":d.loc[m,"pdu_power"],"detector":n,"train":tr,"case":case}))
R=pd.concat(out); R.to_csv("results/thesis_ch4/cases.csv",index=False); print(R.groupby(["case","detector","train"]).ratio.agg(lambda v:(v>1).mean()).unstack().round(3))
Q=pd.read_csv("results/load_dt23/runs.csv"); Q=Q[Q.protocol.str.startswith("B")&(Q.gain==1)&(Q.kind=="fault")]; Q["type"]=Q.segment.str[:5]
t=Q.groupby(["detector","type","eval","train","segment"]).alarm_rate.mean().groupby(["detector","type","eval","train"]).mean().unstack(["eval","train"]); t.to_csv("results/thesis_ch4/by_type.csv"); print(t.round(2))
