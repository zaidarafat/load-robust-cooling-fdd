"""Paper 3, step 3 (RQ4): does the adequacy of the load generator matter for augmentation?

    python 34_rq4_generators.py [streams.csv.gz] [data/load_profiles.npz] [data/load_profiles_rq4.npz]

Pre-specified 26 Nov 2026, before this script was run. Everything is as in 33_load_rq2.py (load-response model,
detectors, protocols A and B, evaluation E1 with real Alibaba profiles of the confirmation half, 3 augmentation
copies, seeds 0-4, gain 1), except the source of the augmentation profiles, which are all taken from the
DEVELOPMENT half and normalised by the real test-day rack peak (32_load_profiles.py, load_profiles_rq4.npz):
  SCHED, REG, REG-IID, REG-fGn, CDeepAR, CDDPM, HYBRID   the Paper-2 generators (test-day samples)
  REAL-td                                                the real test day of the same racks (oracle)
  IID-shuffle                                            REAL-td with its 10-minute values permuted
                                                         (right marginal, no daily cycle, no memory)
Output: results/rq4/runs.csv, summary_rq4.txt
"""
import importlib.util
import os
import sys
import numpy as np
import pandas as pd

HERE = os.path.dirname(os.path.abspath(__file__))
spec = importlib.util.spec_from_file_location("m33", os.path.join(HERE, "33_load_rq2.py"))
m33 = importlib.util.module_from_spec(spec); spec.loader.exec_module(m33)
OUT = os.path.join("results", "rq4" + m33.SUF)
SOURCES = ["HYBRID", "REG-fGn", "REG-IID", "REG", "SCHED", "CDDPM", "CDeepAR", "REAL-td", "IID-shuffle"]


def main():
    a = sys.argv[1:]
    path = a[0] if a else "DC-HVAC-12/dc/streams.csv.gz"
    p1 = a[1] if len(a) > 1 else os.path.join("data", "load_profiles.npz")
    p4 = a[2] if len(a) > 2 else os.path.join("data", "load_profiles_rq4.npz")
    os.makedirs(OUT, exist_ok=True)
    raw = pd.read_csv(path, parse_dates=["time"])
    model, _ = m33.fit_response(raw)
    d0 = m33.base.load(path)
    d0 = d0[[c for c in d0.columns if c in ["time", "part", "segment", "kind", "role", "block"] + m33.X + m33.Y]]
    prof = dict(np.load(p1)); prof.update(dict(np.load(p4)))
    rng = np.random.default_rng(7)
    prof["src_REAL-td"] = prof["real_td_dev"]
    prof["src_IID-shuffle"] = np.stack([rng.permutation(q) for q in prof["real_td_dev"]])
    for G in SOURCES[:7]:
        prof[f"src_{G}"] = prof[f"g_{G}_dev"]
    m33.EVAL_KEY = "real_conf"
    rows = []
    done = set()
    f = os.path.join(OUT, "runs.csv")
    if os.path.exists(f):
        old = pd.read_csv(f); rows = old.to_dict("records"); done = set(zip(old.source, old.seed))
    for G in SOURCES:
        m33.TRAIN_KEY = f"src_{G}"
        for s in m33.SEEDS:
            if (G, s) in done:
                continue
            d = m33.build(d0, prof, model, s, True, True, 1.0)
            rows += m33.evaluate(d, {"source": G, "seed": s})
            pd.DataFrame(rows).to_csv(f, index=False)
            print(f"done {G} seed {s}", flush=True)
    R = pd.DataFrame(rows)
    pd.set_option("display.width", 220)
    with open(os.path.join(OUT, "summary_rq4.txt"), "w", encoding="utf-8") as fo:
        for prot in ("B-expanding", "A-official"):
            Q = R[R.protocol == prot]
            t = Q.groupby(["detector", "source", "seed", "kind"]).alarm_rate.mean().unstack("kind")
            t["balance"] = t["fault"] - t["normal"]
            m = t.groupby(level=[0, 1]).mean()
            fo.write(f"== {prot}: detection (fault), false alarms (normal) and balance, mean over seeds\n")
            for col in ("balance", "fault", "normal"):
                fo.write(f"-- {col}\n" + m[col].unstack("source")[SOURCES].round(3).to_string() + "\n")
            fo.write("\n")
    print(open(os.path.join(OUT, "summary_rq4.txt"), encoding="utf-8").read())


if __name__ == "__main__":
    main()
