"""Thesis, Chapter 4 (extension): how large are the real faults compared with real load changes, channel by channel?
Written down 30 Dec 2026 before it was run; descriptive, no detector involved.
Baseline of every cooling channel: ridge regression on T, T^2 (outdoor temperature) and hour of day fitted on all normal S12 segments
(IT load constant); scale = standard deviation of its residuals on the normal segments. Shift of a period = mean residual / scale.
Faults: first, middle and last third of every fault segment. Load: observed effects of L1 and L2 from 37 (results/dt23_check), divided by
the same scale. Also descriptive statistics of all segments and the leave-one-segment-out range of the main comparisons."""
import importlib.util, os, numpy as np, pandas as pd
from sklearn.linear_model import Ridge
s=importlib.util.spec_from_file_location("base","31_baseline_fdd.py"); base=importlib.util.module_from_spec(s); s.loader.exec_module(base); Y=base.Y
O="results/thesis_ch4"; os.makedirs(O,exist_ok=True); pd.set_option("display.width",220)
d=base.load("DC-HVAC-12/dc/streams.csv.gz"); stop=(d.time>="2025-11-19 11:00")&(d.time<="2025-11-21 16:00")
h=d.time.dt.hour+d.time.dt.minute/60; V=np.c_[d.t_outdoor,d.t_outdoor**2,np.sin(2*np.pi*h/24),np.cos(2*np.pi*h/24)]; n=((d.kind=="normal")&~stop).to_numpy()
mu,sd=V[n].mean(0),V[n].std(0); V=(V-mu)/sd; r=pd.DataFrame({c:d[c]-Ridge(1.0).fit(V[n],d.loc[n,c]).predict(V) for c in Y}); sc=r[n].std(); rows={}
for seg,i in d[d.kind=="fault"].groupby("segment").groups.items():
    for k,j in enumerate(np.array_split(np.array(i),3)): rows[(seg,["first","middle","last"][k])]=r.loc[j].mean()/sc
E=pd.read_csv("results/dt23_check/effects.csv").pivot(index="period",columns="channel",values="observed")[Y]
for p in E.index: rows[(p,"load")]=E.loc[p]/sc
S=pd.DataFrame(rows).T; S.to_csv(O+"/signatures.csv"); print(S.round(1)); print("scale",sc.round(3).to_dict())
q=d.groupby(["kind","segment"])[["t_outdoor","pdu_power"]+Y].agg(["mean","std"]).round(2); q.to_csv(O+"/segment_stats.csv"); print(q.to_string())
R=pd.read_csv("results/load_dt23/runs.csv"); R=R[R.protocol.str.startswith("B")&(R.gain==1)]; m=R.groupby(["detector","eval","train","kind","segment"]).alarm_rate.mean()
def B(D,e,t,drop=None):
    f=m[D,e,t,"fault"]; o=m[D,e,t,"normal"]; return f[f.index!=drop].mean()-o[o.index!=drop].mean()
out=[]
for D in R.detector.unique():
    for lab,(a,b) in {"RQ2":(("E1","T0"),("E0","T0")),"RQ3":(("E1","T1"),("E1","T0"))}.items():
        x={s:B(D,*a,s)-B(D,*b,s) for s in m.index.get_level_values("segment").unique()}; out.append({"detector":D,"comparison":lab,"all":B(D,*a)-B(D,*b),"min":min(x.values()),"min_without":min(x,key=x.get),"max":max(x.values()),"max_without":max(x,key=x.get)})
J=pd.DataFrame(out); J.to_csv(O+"/jackknife.csv",index=False); print(J.round(3).to_string())
