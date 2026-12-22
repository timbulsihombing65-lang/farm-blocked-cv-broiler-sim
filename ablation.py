"""Ablation (farm-constant attributes): same data and seeds as Experiment 1, ICC = 0.75,
with and without the three farm-constant attributes."""
import sys, os
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import numpy as np, pandas as pd
from joblib import Parallel, delayed
import simulate as s
FULL = list(s.FEATURES)
CONST = ["closed_house", "capacity", "experience"]
def one(rep, feats, tag):
    s.FEATURES = feats
    return [dict(r, features=tag) for r in s.run_rep(rep, 0.75, 10, 4, 3000)]
if __name__ == "__main__":
    jobs = [(r, f, t) for r in range(50) for f, t in
            ((FULL, "all 13"), ([x for x in FULL if x not in CONST], "without 3 farm constants"))]
    out = Parallel(n_jobs=-1)(delayed(one)(*j) for j in jobs)
    pd.DataFrame([x for o in out for x in o]).to_csv(os.path.join("results", "ablation_results.csv"), index=False)
