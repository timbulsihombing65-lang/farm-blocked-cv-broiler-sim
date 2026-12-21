"""
Simulation study: random vs farm-blocked vs leave-one-region-out cross-validation
for ML models trained on hierarchical broiler contract-farming records.

All data are SYNTHETIC. The generator mimics the planned TropiBroiler design
(5 lowland tropical regions, farms nested in regions, repeated cycles per farm)
but no value comes from a real farm.

Usage:
    python simulate.py --reps 30 --out results
"""
import argparse
import json
import os
import time
import warnings

# Spurious matmul RuntimeWarnings from macOS Accelerate BLAS (numpy issue);
# results are finite and unaffected.
warnings.filterwarnings("ignore", category=RuntimeWarning)

import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from sklearn.compose import TransformedTargetRegressor
from sklearn.ensemble import GradientBoostingRegressor, RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, r2_score
from sklearn.model_selection import GroupKFold, KFold, LeaveOneGroupOut
from sklearn.neural_network import MLPRegressor
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVR

# ---------------------------------------------------------------------------
# Data-generating process
# ---------------------------------------------------------------------------
# Region climate: mean in-house broiler THI (Tao & Xin form, deg C scale).
# Values are plausible lowland-tropical levels, not measurements.
REGIONS = {
    "R1": 28.0,  # e.g. West Java-like
    "R2": 28.6,  # e.g. Lampung-like
    "R3": 28.9,  # e.g. East Java-like
    "R4": 28.3,  # e.g. North Sumatra-like
    "R5": 29.4,  # e.g. South Sulawesi-like
}
THI_CRIT = 27.5      # assumed critical broiler THI for the heat-load feature
SD_REGION = 0.04     # SD of unobserved region intercept on FCR
SD_RESID_TOTAL = 0.08  # total SD of unexplained FCR variation (farm + cycle)

FEATURES = [
    "thi", "heat_load", "diurnal_range", "density", "harvest_age", "doc_weight",
    "strain", "parent_age", "litter_reuse", "season_dry",
    "closed_house", "capacity", "experience",
]


def make_farms(rng, n_farms_per_region, sd_farm, region_means, region_effects):
    rows = []
    fid = 0
    for r, thi_mean in region_means.items():
        for _ in range(n_farms_per_region):
            closed = rng.random() < 0.3
            experience = rng.gamma(3.0, 3.0)                     # years
            capacity = float(np.exp(rng.normal(np.log(12 if closed else 6), 0.35)))  # x1000 birds
            # latent management quality: mostly unobserved, weakly tied to experience
            u = rng.normal(0, sd_farm) - 0.004 * (experience - 9) * (sd_farm > 0)
            rows.append(dict(farm=f"{r}-F{fid}", region=r, closed_house=int(closed),
                             experience=experience, capacity=capacity, u_farm=u,
                             thi_region=thi_mean, d_region=region_effects[r]))
            fid += 1
    return pd.DataFrame(rows)


def make_cycles(rng, farms, n_cycles):
    out = []
    for _, f in farms.iterrows():
        for c in range(n_cycles):
            season_dry = int(rng.random() < 0.5)
            thi = (f.thi_region + 0.5 * season_dry - 1.4 * f.closed_house
                   + rng.normal(0, 0.7))
            diurnal = rng.normal(7.0 - 2.0 * f.closed_house + 1.0 * season_dry, 1.0)
            age = int(rng.integers(28, 37))
            # degree-days of THI above the critical level during finisher (day 22 to harvest)
            daily_max = thi + diurnal / 2 + rng.normal(0, 0.8, size=age - 21)
            heat_load = float(np.clip(daily_max - THI_CRIT, 0, None).sum())
            density = rng.normal(15.5 if f.closed_house else 10.0, 1.0)
            doc = rng.normal(41.0, 1.8)
            strain = int(rng.random() < 0.5)
            parent_age = rng.uniform(25, 65)
            litter = int(rng.random() < 0.35)
            out.append(dict(farm=f.farm, region=f.region, cycle=c,
                            closed_house=f.closed_house, experience=f.experience,
                            capacity=f.capacity, u_farm=f.u_farm, d_region=f.d_region,
                            thi=thi, heat_load=heat_load, diurnal_range=diurnal,
                            density=density, harvest_age=age, doc_weight=doc,
                            strain=strain, parent_age=parent_age, litter_reuse=litter,
                            season_dry=season_dry))
    return pd.DataFrame(out)


def fcr_signal(d):
    """Known part of FCR: nonlinear heat response, density x heat interaction."""
    excess = np.clip(d.thi - THI_CRIT, 0, None)
    return (1.52
            + 0.018 * (d.harvest_age - 32)
            + 0.055 * excess ** 1.3
            + 0.0018 * d.heat_load
            + 0.012 * (d.density - 12) * excess
            - 0.006 * (d.doc_weight - 41)
            + 0.015 * d.strain
            + 0.00008 * (d.parent_age - 42) ** 2
            + 0.025 * d.litter_reuse)


def simulate(rng, n_farms_per_region, n_cycles, icc, region_means=REGIONS,
             region_effects=None):
    sd_farm = SD_RESID_TOTAL * np.sqrt(icc)
    sd_cycle = SD_RESID_TOTAL * np.sqrt(1 - icc)
    if region_effects is None:
        region_effects = {r: rng.normal(0, SD_REGION) for r in region_means}
    farms = make_farms(rng, n_farms_per_region, sd_farm, region_means, region_effects)
    d = make_cycles(rng, farms, n_cycles)
    d["fcr"] = fcr_signal(d) + d.u_farm + d.d_region + rng.normal(0, sd_cycle, len(d))
    return d, region_effects


# ---------------------------------------------------------------------------
# Models
# ---------------------------------------------------------------------------
def models(seed):
    return {
        "OLS": make_pipeline(StandardScaler(), LinearRegression()),
        "RF": RandomForestRegressor(n_estimators=300, min_samples_leaf=2,
                                    max_features=0.5, random_state=seed, n_jobs=1),
        "GBM": GradientBoostingRegressor(n_estimators=300, learning_rate=0.05,
                                         max_depth=3, subsample=0.8, random_state=seed),
        "SVR": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), SVR(C=3.0, epsilon=0.05)),
            transformer=StandardScaler()),
        "MLP": TransformedTargetRegressor(
            regressor=make_pipeline(StandardScaler(), MLPRegressor(
                hidden_layer_sizes=(32, 16), alpha=1e-2, solver="lbfgs",
                max_iter=3000, random_state=seed)),
            transformer=StandardScaler()),
    }


def oof_predict(model, X, y, splitter, groups=None):
    pred = np.empty_like(y)
    for tr, te in splitter.split(X, y, groups):
        model.fit(X[tr], y[tr])
        pred[te] = model.predict(X[te])
    return pred


def metrics(y, p):
    return float(np.sqrt(mean_squared_error(y, p))), float(r2_score(y, p))


# ---------------------------------------------------------------------------
# One replicate
# ---------------------------------------------------------------------------
def run_rep(rep, icc, n_farms_per_region, n_cycles, base_seed):
    seed = base_seed + rep
    rng = np.random.default_rng(seed)
    train, reg_eff = simulate(rng, n_farms_per_region, n_cycles, icc)
    # truth 1: new farms, same regions (what farm-blocked CV should estimate)
    test_farm, _ = simulate(rng, 100, 4, icc, region_effects=reg_eff)
    # truth 2: new farms in new, unseen regions (what LORO should estimate)
    new_regions = {f"N{k}": rng.uniform(28.0, 29.4) for k in range(10)}
    test_reg, _ = simulate(rng, 20, 4, icc, region_means=new_regions)

    X = train[FEATURES].to_numpy(float)
    y = train.fcr.to_numpy(float)
    farm = train.farm.to_numpy()
    region = train.region.to_numpy()
    rows = []
    for name, m in models(seed).items():
        schemes = {
            "Random 5-fold": (KFold(5, shuffle=True, random_state=seed), None),
            "Farm-blocked 5-fold": (GroupKFold(5), farm),
            "LORO": (LeaveOneGroupOut(), region),
        }
        for sname, (spl, grp) in schemes.items():
            p = oof_predict(m, X, y, spl, grp)
            rmse, r2 = metrics(y, p)
            rows.append(dict(rep=rep, icc=icc, farms=n_farms_per_region * 5,
                             cycles=n_cycles, model=name, scheme=sname,
                             rmse=rmse, r2=r2))
        m.fit(X, y)
        for tname, td in [("Truth: new farms", test_farm), ("Truth: new regions", test_reg)]:
            rmse, r2 = metrics(td.fcr.to_numpy(float), m.predict(td[FEATURES].to_numpy(float)))
            rows.append(dict(rep=rep, icc=icc, farms=n_farms_per_region * 5,
                             cycles=n_cycles, model=name, scheme=tname,
                             rmse=rmse, r2=r2))
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reps", type=int, default=30)
    ap.add_argument("--out", default="results")
    ap.add_argument("--jobs", type=int, default=-1)
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)

    # Experiment 1: farm-level ICC, fixed design 5 regions x 10 farms x 4 cycles = 200
    # Experiment 2: same total (200 cycles), different nesting (farms x cycles/farm), ICC 0.5
    configs = [(icc, 10, 4) for icc in (0.0, 0.25, 0.5, 0.75)]
    configs += [(0.5, fpr, cyc) for fpr, cyc in ((20, 2), (5, 8))]

    t0 = time.time()
    tasks = [(r, icc, fpr, cyc, 1000 * i) for i, (icc, fpr, cyc) in enumerate(configs)
             for r in range(a.reps)]
    res = Parallel(n_jobs=a.jobs, verbose=5)(delayed(run_rep)(*t) for t in tasks)
    df = pd.DataFrame([row for rows in res for row in rows])
    df.to_csv(os.path.join(a.out, "raw_results.csv"), index=False)
    meta = dict(reps=a.reps, configs=configs, regions=REGIONS, thi_crit=THI_CRIT,
                sd_region=SD_REGION, sd_resid_total=SD_RESID_TOTAL,
                features=FEATURES, seconds=round(time.time() - t0, 1))
    with open(os.path.join(a.out, "meta.json"), "w") as fh:
        json.dump(meta, fh, indent=2)
    print(f"done in {meta['seconds']} s, {len(df)} rows")


if __name__ == "__main__":
    main()
