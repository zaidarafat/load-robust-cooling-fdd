"""Paper 3: all figures of the paper, drawn from the files in results/. Output: figures/Fig1-6 (.png, .eps)."""
import numpy as np, pandas as pd, matplotlib, os, importlib.util, json, sys
matplotlib.use("Agg")
import matplotlib.pyplot as plt, matplotlib.ticker, matplotlib.dates
from matplotlib.patches import FancyBboxPatch
plt.rcParams.update({"pdf.fonttype":42,"ps.fonttype":42,"axes.axisbelow":True,"font.family": ["Liberation Sans","DejaVu Sans"], "font.size": 8.5, "axes.spines.top": False, "axes.spines.right": False})
C1, C2, C3, INK, GRID, RED = "#257de0", "#f47230", "#00b894", "#191919", "#e6e6e6", "#dc3c3d"
D = os.path.dirname(os.path.abspath(__file__))
os.chdir(D); OUTF = os.path.join(D, "figures"); os.makedirs(OUTF, exist_ok=True)
DETS = ["AR-ridge", "AR-MLP", "PCA", "NBM-ridge", "NBM-MLP", "IForest"]
def imp(n, f):
    s = importlib.util.spec_from_file_location(n, f); m = importlib.util.module_from_spec(s); s.loader.exec_module(m); return m


fig=plt.figure(figsize=(7.2,3.3)); ax=fig.add_axes([0,0,1,1]); ax.axis("off"); ax.set_xlim(0,10); ax.set_ylim(0,4.58); BX=[]
def box(x,y,w,h,t,c):
    ax.add_patch(FancyBboxPatch((x,y),w,h,boxstyle="round,pad=0.03,rounding_size=0.07",fc=c,ec="#333333",lw=.8)); BX.append((x,y,w,h,ax.text(x+w/2,y+h/2,t,ha="center",va="center",fontsize=7.6,linespacing=1.3)))
def arr(x1,y1,x2,y2): ax.annotate("",xy=(x2,y2),xytext=(x1,y1),arrowprops=dict(arrowstyle="-|>",lw=.9,color="#333333",shrinkA=0,shrinkB=0,mutation_scale=9))
y1,h1=3.2,1.2
box(.1,y1,1.75,h1,"Request traffic\n(Alibaba trace 2022)","#e7eef6"); box(2.3,y1,2.2,h1,"Rack load profiles q(t),\nmeasured or generated\n(heat-load generators)","#fbe5d6")
box(4.95,y1,2.5,h1,"Load-response model of\nthe cooling unit, fitted on\nreal load levels\n(DC-HVAC-DT23)","#fbe5d6"); box(7.9,y1,2.0,h1,"Cooling records with\nfive real faults\n(DC-HVAC-S12)","#e2efda")
y2,h2=1.55,1.1
box(.7,y2,4.1,h2,"Synthetic training data: normal records\nwith generated load (one half of the services)","#e2efda"); box(5.25,y2,4.65,h2,"Evaluation: real faults under measured load\n(other half of the services) and real periods\nof reduced load (DC-HVAC-DT23)","#e2efda")
box(.7,.12,9.2,.95,"Six detectors (NBM, AR, PCA, isolation forest), real history of seven days to all available data:\nfalse alarms, detection, and bootstrap intervals over segments","#f2f2f2")
arr(1.88,y1+h1/2,2.27,y1+h1/2); arr(4.53,y1+h1/2,4.92,y1+h1/2); arr(5.7,y1-.03,3.6,y2+h2+.04); arr(6.6,y1-.03,7.1,y2+h2+.04); arr(8.9,y1-.03,8.5,y2+h2+.04); arr(2.75,y2-.03,2.75,1.11); arr(7.6,y2-.03,7.6,1.11)
fig.canvas.draw(); rr=fig.canvas.get_renderer()
for x,y,w,h,t in BX:
    b_=t.get_window_extent(rr).transformed(ax.transData.inverted()); assert b_.x0>x+.02 and b_.x1<x+w-.02 and b_.y0>y and b_.y1<y+h,(t.get_text(),b_)
fig.savefig(f"{OUTF}/Fig1.png",dpi=600); fig.savefig(f"{OUTF}/Fig1.eps"); plt.close(fig)
# Fig 2 data
S12=pd.read_csv("DC-HVAC-12/dc/streams.csv.gz",parse_dates=["time"]); S12=S12[(S12.pdu_power!=0)]
fig,axs=plt.subplots(4,1,figsize=(7.2,5.0),sharex=True,gridspec_kw={"height_ratios":[1.35,1,1,1]})
for a,(c_,l_) in zip(axs,(("t_outdoor","outdoor\ntemperature (°C)"),("pdu_power","IT load (kW)"),("hgbp_pos","hot-gas\nbypass (%)"),("fan_speed","fan speed (%)"))):
    a.plot(S12.time,S12[c_],".",ms=.9,color=INK,rasterized=True); a.set_ylabel(l_); a.grid(axis="y",color=GRID,lw=.5)
    for (p_,s_),g_ in S12.groupby(["part","segment"]):
        col="#dcebfb" if p_=="train" else ("#fbe3e3" if g_.kind.iloc[0]=="fault" else "#ededed"); a.axvspan(g_.time.min(),g_.time.max(),color=col,lw=0,zorder=0)
axs[0].set_ylim(-35,88); axs[0].set_yticks([-20,0,20,40])
for (p_,s_),g_ in S12[S12.part=="eval"].groupby(["part","segment"]): axs[0].text(g_.time.min()+(g_.time.max()-g_.time.min())/2,84,s_,rotation=90,ha="center",va="top",fontsize=6.8)
axs[-1].xaxis.set_major_formatter(matplotlib.dates.DateFormatter("%b %Y")); axs[0].text(pd.Timestamp("2025-05-14"),84,"training",rotation=90,ha="center",va="top",fontsize=6.8)
fig.tight_layout(h_pad=.4); fig.savefig(f"{OUTF}/Fig2.png",dpi=600); fig.savefig(f"{OUTF}/Fig2.eps",dpi=600); plt.close(fig)
# ---- Fig 3 real load step in DT23: measured vs new and old response model
m37 = imp("m37", "37_dt23_response_check.py"); m38 = imp("m38", "38_response_dt23.py"); m33 = m37.rq2
raw = pd.read_csv("DC-HVAC-12/dc/streams.csv.gz", parse_dates=["time"])
m33.RESP = "s12"; old, _ = m33.fit_response(raw)
new = {k: (v[0], np.array(v[1])) for k, v in json.load(open("results/response_dt23/model.json")).items()}
c = m38.load_dt23(); w = c.loc["2025-11-21 15:00":"2025-11-22 09:00"]
h = (w.index - pd.Timestamp("2025-11-21 00:00")).total_seconds() / 3600
P = w.pdu_power.to_numpy(); pre = slice(0, 16)
fig, ax = plt.subplots(2, 2, figsize=(7.2, 4.6))
ax[0, 0].plot(h, P, "-o", ms=2.5, color=INK, lw=1); ax[0, 0].set_ylabel("IT load (kW)"); ax[0, 0].set_title("(a) real load step, 21 Nov 2025 (DT23)", fontsize=8.5, loc="left")
for a, ch, lab, t in ((ax[0, 1], "hgbp_pos", "Δ hot-gas bypass (%)", "(b)"), (ax[1, 0], "crac_power", "Δ CRAC cooling power (kW)", "(c)"), (ax[1, 1], "p_discharge", "Δ discharge pressure (kPa)", "(d)")):
    y = w[ch].to_numpy(); a.plot(h, y - y[pre].mean(), "o", ms=2.5, color=INK, label="measured")
    tau, coef = new[ch]; p = np.polyval(coef, m38.lag15(P, tau)); a.plot(h, p - p[pre].mean(), "-", color=C3, lw=2, label="DT23 model")
    tau, coef = old[ch]; p = np.polyval(coef, m38.lag15(P, tau)); a.plot(h, p - p[pre].mean(), "--", color=C2, lw=1.6, label="S12 model (unit stop)")
    a.set_ylabel(lab); a.set_title(f"{t} {lab[2:].split(' (')[0]}", fontsize=8.5, loc="left")
for a in ax.flat: a.set_xlabel("hours from 21 Nov 2025, 00:00"); a.grid(color=GRID, lw=0.5)
ax[0, 1].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUTF}/Fig3.png", dpi=600); fig.savefig(f"{OUTF}/Fig3.eps"); plt.close(fig)

# ---- Fig 4 balance with intervals
C = pd.read_csv("results/bootstrap_dt23/comparisons.csv")
def get(comp, which):
    q = C[C.comparison == comp].set_index("detector"); return q[f"{which}_bal"], q[f"{which}_lo"], q[f"{which}_hi"]
conds = [("RQ2 realistic load vs constant (no augmentation)", "b", "constant load (as recorded)", C1),
         ("RQ2 realistic load vs constant (no augmentation)", "a", "realistic load, no augmentation", C2),
         ("RQ3 augmentation under realistic load", "a", "realistic load, augmented training", C3)]
fig, ax = plt.subplots(figsize=(7.2, 3.0)); x = np.arange(len(DETS)); wdt = 0.26
for k, (comp, wh, lab, col) in enumerate(conds):
    v, lo, hi = (s.reindex(DETS) for s in get(comp, wh))
    ax.bar(x + (k - 1) * wdt, v, wdt * 0.92, color=col, label=lab)
    ax.errorbar(x + (k - 1) * wdt, v, yerr=[v - lo, hi - v], fmt="none", ecolor=INK, lw=0.8, capsize=2)
ax.axhline(0, color=INK, lw=0.6); ax.set_xticks(x); ax.set_xticklabels(DETS); ax.grid(axis="y", color=GRID, lw=0.5)
ax.set_ylabel("detection − false-alarm rate"); ax.legend(frameon=False, fontsize=7.5, ncol=3, loc="upper center", bbox_to_anchor=(0.5, 1.15))
fig.tight_layout(); fig.savefig(f"{OUTF}/Fig4.png", dpi=600); fig.savefig(f"{OUTF}/Fig4.eps"); plt.close(fig)

# ---- Fig 5 limited real history (replaces the RQ4 heat map; RQ4 is reported in the text)
L = pd.read_csv("results/limited_history/runs.csv")
t = L.groupby(["detector", "train", "H", "seed", "kind"]).alarm_rate.mean().unstack("kind"); t["bal"] = t.fault - t.normal
m = t.groupby(level=[0, 1, 2]).bal.mean()
HS = [7, 14, 28, 56, 0]; xl = ["7", "14", "28", "56", "all"]
fig, ax = plt.subplots(1, 5, figsize=(7.2, 2.6), sharey=True)
for a, det in zip(ax, ["AR-ridge", "AR-MLP", "PCA", "NBM-ridge", "NBM-MLP"]):
    for tr, col, lab in (("T0", C2, "real history only"), ("T1", C3, "+ synthetic load")):
        a.plot(range(5), [m[(det, tr, H)] for H in HS], "-o", color=col, lw=2, ms=4, label=lab)
    a.set_xticks(range(5)); a.set_xticklabels(xl, fontsize=7.5); a.set_title(det, fontsize=8.5, loc="left"); a.grid(color=GRID, lw=0.5); a.axhline(0, color=INK, lw=0.5)
    a.set_xlabel("real history (days)", fontsize=7.5)
ax[0].set_ylabel("detection − false alarms"); ax[0].set_ylim(-0.02,0.5); ax[0].legend(frameon=False, fontsize=6.8, loc="upper left")
fig.tight_layout(); fig.savefig(f"{OUTF}/Fig5.png", dpi=600); fig.savefig(f"{OUTF}/Fig5.eps"); plt.close(fig)

# ---- Fig 6 weekly detection of leaks
Dd = pd.read_csv("results/load_aware_dt23/daily.csv"); Dd = Dd[Dd.eval_gain == 1.0]; Dd["week"] = Dd.day // 7
fig, ax = plt.subplots(2, 3, figsize=(7.2, 4.0), sharey=True)
for i, det in enumerate(["AR-ridge", "PCA"]):
    for j, seg in enumerate(["Leaky1", "Leaky2", "Leaky4"]):
        a = ax[i, j]
        for cond, col, lab in (("T0", C2, "no augmentation"), ("T1", C3, "augmented")):
            q = Dd[(Dd.detector == det) & (Dd.segment == seg) & (Dd.cond == cond)].groupby("week").alarm_rate.mean()
            a.plot(q.index + 1, q.values, "-o", color=col, lw=2, ms=4, label=lab)
        a.xaxis.set_major_locator(matplotlib.ticker.MaxNLocator(integer=True)); a.set_ylim(-0.03, 1.05); a.grid(color=GRID, lw=0.5); a.set_title(f"{det}, {seg}", fontsize=8.5, loc="left")
        if i == 1: a.set_xlabel("week since fault start")
    ax[i, 0].set_ylabel("share of steps in alarm")
ax[0, 0].legend(frameon=False, fontsize=7)
fig.tight_layout(); fig.savefig(f"{OUTF}/Fig6.png", dpi=600); fig.savefig(f"{OUTF}/Fig6.eps"); plt.close(fig)
print("ok")
