"""Summaries and figures from results/raw_results.csv (synthetic data only)."""
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = "results"
df = pd.read_csv(os.path.join(OUT, "raw_results.csv"))
MODELS = ["OLS", "RF", "GBM", "SVR", "MLP"]
CV = ["Random 5-fold", "Farm-blocked 5-fold", "LORO"]
TRUTH = {"Random 5-fold": "Truth: new farms", "Farm-blocked 5-fold": "Truth: new farms",
         "LORO": "Truth: new regions"}

w = df.pivot_table(index=["icc", "farms", "cycles", "rep", "model"], columns="scheme",
                   values=["r2", "rmse"]).reset_index()
w.columns = [" ".join(c).strip() if isinstance(c, tuple) else c for c in w.columns]
for s in CV:
    w[f"opt_r2 {s}"] = w[f"r2 {s}"] - w[f"r2 {TRUTH[s]}"]
    w[f"opt_rmse% {s}"] = 100 * (w[f"rmse {s}"] - w[f"rmse {TRUTH[s]}"]) / w[f"rmse {TRUTH[s]}"]

exp1 = w[(w.farms == 50) & (w.cycles == 4)]
exp2 = w[w.icc == 0.5]

# ---- Table 1: R2 by model x scheme at ICC 0.5 (main design) -----------------
t1 = (exp1[exp1.icc == 0.5]
      .groupby("model")[[f"r2 {s}" for s in CV] + ["r2 Truth: new farms", "r2 Truth: new regions"]]
      .agg(["mean", "std"]).reindex(MODELS))
t1.round(3).to_csv(os.path.join(OUT, "table1_r2_icc05.csv"))

# ---- Table 2: optimism in R2 by ICC (mean over reps), per model & scheme -----
t2 = (exp1.groupby(["icc", "model"])[[f"opt_r2 {s}" for s in CV]].mean()
      .unstack("model").round(3))
t2.to_csv(os.path.join(OUT, "table2_optimism_by_icc.csv"))

# ---- Model selection agreement & false H3 pass ------------------------------
rows = []
for (icc, farms, cyc), g in w.groupby(["icc", "farms", "cycles"]):
    for rep, gr in g.groupby("rep"):
        gr = gr.set_index("model")
        best_true_f = gr["r2 Truth: new farms"].idxmax()
        best_true_r = gr["r2 Truth: new regions"].idxmax()
        for s in CV:
            best_cv = gr[f"r2 {s}"].idxmax()
            truth_best = best_true_r if s == "LORO" else best_true_f
            tcol = f"r2 {TRUTH[s]}"
            # regret: true R2 lost by deploying the CV-selected model
            regret = gr.loc[truth_best, tcol] - gr.loc[best_cv, tcol]
            false_pass = (gr.loc[best_cv, f"r2 {s}"] >= 0.60) and (gr.loc[best_cv, tcol] < 0.60)
            rows.append(dict(icc=icc, farms=farms, cycles=cyc, rep=rep, scheme=s,
                             selected=best_cv, correct=best_cv == truth_best,
                             regret=regret, false_pass=false_pass,
                             cv_r2_best=gr.loc[best_cv, f"r2 {s}"],
                             true_r2_best=gr.loc[best_cv, tcol]))
sel = pd.DataFrame(rows)
t3 = sel.groupby(["farms", "cycles", "icc", "scheme"]).agg(
    correct=("correct", "mean"), regret=("regret", "mean"),
    false_pass=("false_pass", "mean"), cv_r2_best=("cv_r2_best", "mean"),
    true_r2_best=("true_r2_best", "mean")).round(3)
t3.to_csv(os.path.join(OUT, "table3_selection.csv"))
sel_counts = (sel.groupby(["farms", "cycles", "icc", "scheme"]).selected
              .value_counts().unstack(fill_value=0))
sel_counts.to_csv(os.path.join(OUT, "table3b_selected_models.csv"))

# ---- Table 4: design (farms x cycles) at ICC 0.5 ----------------------------
t4 = (exp2.groupby(["farms", "cycles"])[[f"opt_r2 {s}" for s in CV]].mean().round(3))
t4.to_csv(os.path.join(OUT, "table4_design.csv"))

# ---- Figures ----------------------------------------------------------------
plt.rcParams.update({"font.size": 8, "font.family": "serif", "axes.spines.top": False,
                     "axes.spines.right": False})
colors = {"Random 5-fold": "#c0392b", "Farm-blocked 5-fold": "#2471a3", "LORO": "#239b56"}
markers = {"Random 5-fold": "o", "Farm-blocked 5-fold": "s", "LORO": "^"}

# Fig 1: optimism vs ICC, one panel per model (single IEEE column, 2 x 3 grid)
fig, axes = plt.subplots(2, 3, figsize=(3.45, 2.9), sharey=True, sharex=True)
axes = axes.ravel()
for ax, m in zip(axes, MODELS):
    g = exp1[exp1.model == m].groupby("icc")
    for s in CV:
        mu = g[f"opt_r2 {s}"].mean()
        se = g[f"opt_r2 {s}"].std() / np.sqrt(g.size())
        ax.errorbar(mu.index, mu.values, yerr=1.96 * se.values, color=colors[s],
                    marker=markers[s], ms=2.5, lw=0.9, capsize=1.2, label=s)
    ax.axhline(0, color="grey", lw=0.5, ls="--")
    ax.set_title(m, fontsize=7.5, pad=2)
    ax.set_xticks([0, 0.25, 0.5, 0.75]); ax.set_xticklabels(["0", ".25", ".5", ".75"])
    ax.tick_params(labelsize=6.5)
for ax in axes[3:5]:
    ax.set_xlabel("Farm ICC", fontsize=7)
for ax in (axes[0], axes[3]):
    ax.set_ylabel(r"$R^2_{CV} - R^2_{true}$", fontsize=7)
axes[5].axis("off")
h, l = axes[0].get_legend_handles_labels()
axes[5].legend(h, l, frameon=False, fontsize=6, loc="center left", bbox_to_anchor=(-0.12, 0.5), handlelength=1.5)
fig.tight_layout(pad=0.3, h_pad=0.6, w_pad=0.4)
fig.savefig(os.path.join(OUT, "fig1_optimism_icc.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig1_optimism_icc.pdf"))

# Fig 2: CV R2 vs true R2 for GBM, ICC 0.75 (scatter per rep)
fig, ax = plt.subplots(figsize=(3.4, 2.6))
g = exp1[(exp1.icc == 0.75) & (exp1.model == "GBM")]
for s in CV:
    ax.scatter(g[f"r2 {TRUTH[s]}"], g[f"r2 {s}"], s=9, alpha=0.7, color=colors[s],
               marker=markers[s], label=s)
lo, hi = 0.15, 0.8
ax.plot([lo, hi], [lo, hi], color="grey", lw=0.7, ls="--")
ax.axhline(0.60, color="black", lw=0.6, ls=":")
ax.text(lo + 0.01, 0.61, r"Target $R^2 \geq 0.60$", fontsize=6.5)
ax.set_xlim(lo, hi); ax.set_ylim(lo, hi)
ax.set_xlabel(r"True $R^2$ (independent farms/regions)")
ax.set_ylabel(r"Cross-validated $R^2$")
ax.set_title("GBM, farm ICC = 0.75")
ax.legend(frameon=True, framealpha=0.95, edgecolor="none", fontsize=6.5, loc="upper right", bbox_to_anchor=(1.0, 0.30), markerscale=1.5)
fig.tight_layout()
fig.savefig(os.path.join(OUT, "fig2_gbm_scatter.png"), dpi=300)
fig.savefig(os.path.join(OUT, "fig2_gbm_scatter.pdf"))

pd.set_option("display.width", 220)
print("TABLE 1 (ICC 0.5, R2 mean/std)\n", t1.round(3).to_string())
print("\nTABLE 2 (optimism R2 by ICC)\n", t2.to_string())
print("\nTABLE 3 (selection)\n", t3.to_string())
print("\nTABLE 3b (selected models)\n", sel_counts.to_string())
print("\nTABLE 4 (design, ICC 0.5)\n", t4.to_string())
print("\nRMSE optimism % (main design)\n",
      exp1.groupby(["icc", "model"])[[f"opt_rmse% {s}" for s in CV]].mean().round(1).to_string())
