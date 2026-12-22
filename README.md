# Farm-blocked cross-validation for ML on hierarchical livestock records

Simulation code for the paper:

> T. Sihombing and N. Hidayat, "Farm-Blocked Cross-Validation for Machine Learning on Hierarchical
> Livestock Production Records: A Simulation Study for Tropical Broiler Decision Support,"
> manuscript in preparation for IDEA HCI 2027.

**All data in this repository are synthetic.** No value comes from a real farm or company.

## What it does

Broiler production records are hierarchical: flock cycles are nested in farms, and farms in
regions. This code generates synthetic feed conversion ratio (FCR) records with that
structure and asks how well three cross-validation (CV) schemes estimate the accuracy a
model will actually have on farms or regions it has never seen:

- random 5-fold CV
- farm-blocked 5-fold CV (all cycles of a farm in the same fold)
- leave-one-region-out (LORO) CV

Five learners are compared: OLS, random forest, gradient boosting, SVR, and MLP.

### Data-generating process

FCR = g(x) + region effect + farm effect + cycle noise, where g contains a convex response
to broiler THI above 27.5, finisher heat load, a density × heat interaction, and effects of
harvest age, chick weight, strain, parent-flock age, and litter reuse. The share of
unexplained variance due to the farm (ICC) is the main experimental factor. When ICC > 0 the
farm effect also contains −0.004 × (experience − 9). Experience is a recorded predictor, so the
nominal ICC (0.25, 0.50, 0.75) is conditional on it; counting that term as farm variance gives
0.30, 0.53, and 0.77. See
`simulate.py` for every coefficient. The coefficients are illustrative and were not
estimated from field data.

### Experiments

| Experiment | Design | Factor |
|---|---|---|
| 1 | 5 regions × 10 farms × 4 cycles = 200 cycles | farm ICC = 0, 0.25, 0.50, 0.75 |
| 2 | ICC = 0.50, 200 cycles | 100 farms × 2, 50 × 4, 25 × 8 cycles |

Each scenario: 50 replicates. True accuracy is measured on 2,000 cycles from 500 new farms
in the same regions (reference for random and farm-blocked CV) and on 800 cycles from 200
farms in 10 new regions (reference for LORO).

## How to run

Tested with Python 3.9 on macOS.

```bash
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python simulate.py --reps 50 --out results   # about 9 minutes on 10 CPU cores
python analyze.py                            # tables and figures in results/
python ablation.py                           # ICC 0.75 with and without farm-constant attributes
```

## Outputs (`results/`)

| File | Content |
|---|---|
| `raw_results.csv` | one row per replicate × learner × scheme (R², RMSE) |
| `table1_r2_icc05.csv` | mean and SD of R² by learner and scheme, ICC = 0.50 |
| `table2_optimism_by_icc.csv` | optimism (CV R² − true R²) by ICC |
| `table3_selection.csv` | selection accuracy, regret, false pass of R² ≥ 0.60 |
| `table3b_selected_models.csv` | which learner each scheme selected |
| `table4_design.csv` | optimism by farms × cycles design |
| `ablation_results.csv` | ICC = 0.75 with all 13 predictors and without house type, capacity, experience |
| `fig1_optimism_icc.*`, `fig2_gbm_scatter.*` | figures in the paper |
| `summary.txt`, `meta.json` | printed summary and run settings |

## License

MIT. See `LICENSE`.
