"""Paper 3, step 5: bootstrap intervals for all comparisons (protocol B).

    python 36_bootstrap.py

Pre-specified 26 Nov 2026. Unit of inference: the evaluation segment (5 fault, 6 normal), after averaging the
seeds. Balance = mean detection over fault segments minus mean false-alarm rate over normal segments.
Cluster bootstrap with 5000 resamples, fault and normal segments resampled separately; a paired difference
between two conditions uses the same resampled segments for both. Note the small number of segments: the
intervals are wide by construction.
Output: results/bootstrap/comparisons.csv, summary_bootstrap.txt
"""
import os
import numpy as np
import pandas as pd

B = 5000
SUF = "" if os.environ.get("P3_RESPONSE", "s12") == "s12" else "_" + os.environ["P3_RESPONSE"]
OUT = os.path.join("results", "bootstrap" + SUF)


def seg_table(R, cond_cols):
    R = R[R.protocol == "B-expanding"].copy()
    R["cond"] = R[cond_cols].astype(str).agg("|".join, axis=1)
    return R.groupby(["detector", "cond", "kind", "segment"]).alarm_rate.mean()


def compare(T, det, a, b, rng, label):
    """balance of a, of b and of a - b with intervals."""
    out = {"comparison": label, "detector": det, "a": a, "b": b}
    fa = T.loc[(det, a, "fault")]; na = T.loc[(det, a, "normal")]
    fsegs, nsegs = fa.index.to_numpy(), na.index.to_numpy()
    ib = rng.integers(0, len(fsegs), (B, len(fsegs))); jb = rng.integers(0, len(nsegs), (B, len(nsegs)))

    def bal(c):
        F = T.loc[(det, c, "fault")].reindex(fsegs).to_numpy(); N = T.loc[(det, c, "normal")].reindex(nsegs).to_numpy()
        return F.mean() - N.mean(), F[ib].mean(1) - N[jb].mean(1)
    va, ba = bal(a); vb, bb = bal(b)
    for k, v, bs in (("a", va, ba), ("b", vb, bb), ("diff", va - vb, ba - bb)):
        out[f"{k}_bal"] = v; out[f"{k}_lo"], out[f"{k}_hi"] = np.percentile(bs, [2.5, 97.5])
    return out


def main():
    os.makedirs(OUT, exist_ok=True)
    rng = np.random.default_rng(2031)
    rows = []
    dets = ["AR-ridge", "AR-MLP", "PCA", "NBM-ridge", "NBM-MLP", "IForest"]
    R = pd.read_csv(f"results/load{SUF}/runs.csv"); R = R[R.gain == 1.0]
    T = seg_table(R, ["eval", "train"])
    for det in dets:
        rows.append(compare(T, det, "E1|T0", "E0|T0", rng, "RQ2 realistic load vs constant (no augmentation)"))
        rows.append(compare(T, det, "E1|T1", "E1|T0", rng, "RQ3 augmentation under realistic load"))
        rows.append(compare(T, det, "E1|T1", "E0|T0", rng, "RQ3 augmented under load vs constant-load baseline"))
    R = pd.read_csv(f"results/load_swap{SUF}/runs.csv")
    T = seg_table(R, ["eval", "train"])
    for det in dets:
        rows.append(compare(T, det, "E1|T1", "E1|T0", rng, "RQ3 augmentation, swapped halves"))
    R = pd.read_csv(f"results/rq4{SUF}/runs.csv")
    T = seg_table(R, ["source"])
    for det in dets:
        for s in ["REG-fGn", "REG-IID", "REG", "SCHED", "CDDPM", "CDeepAR", "REAL-td", "IID-shuffle"]:
            rows.append(compare(T, det, s, "HYBRID", rng, f"RQ4 source {s} vs HYBRID"))
    f = f"results/load_aware{SUF}/runs.csv"
    if os.path.exists(f):
        R = pd.read_csv(f)
        T = seg_table(R, ["cond", "eval_gain"])
        conds = set(T.index.get_level_values(1))
        for det in dets:
            for g in ("1.0", "0.5", "1.5"):
                for a, b in (("C-T0", "T0"), ("T1", "C-T0"), ("C-T1", "T1"), ("T1", "T0")):
                    ka, kb = f"{a}|{g}", f"{b}|{g}"
                    if ka in conds and kb in conds:
                        rows.append(compare(T, det, ka, kb, rng, f"load-aware gain {g}: {a} vs {b}"))
    C = pd.DataFrame(rows)
    C.to_csv(os.path.join(OUT, "comparisons.csv"), index=False)
    pd.set_option("display.width", 250); pd.set_option("display.max_rows", 500)
    C["diff [95% CI]"] = C.apply(lambda r: f"{r.diff_bal:+.2f} [{r.diff_lo:+.2f}, {r.diff_hi:+.2f}]", axis=1)
    C["a [CI]"] = C.apply(lambda r: f"{r.a_bal:.2f} [{r.a_lo:.2f}, {r.a_hi:.2f}]", axis=1)
    with open(os.path.join(OUT, "summary_bootstrap.txt"), "w", encoding="utf-8") as fo:
        fo.write(C.pivot(index="comparison", columns="detector", values="diff [95% CI]").to_string() + "\n\n")
        fo.write(C.pivot(index="comparison", columns="detector", values="a [CI]").to_string() + "\n")
    print(open(os.path.join(OUT, "summary_bootstrap.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
