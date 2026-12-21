"""
farm-blocked-cv-broiler-sim
===========================

Simulasi koefisien variasi (CV) bobot badan broiler dalam Rancangan Acak
Kelompok (RAK), dengan farm sebagai blok (kelompok).

Alur:
1. Bangkitkan bobot badan individu ayam per kandang (house) di tiap farm.
2. Hitung statistik per kandang: rataan BB, SD, CV (%), dan keseragaman
   (% ayam dalam rentang ±10% dari rataan).
3. Uji pengaruh perlakuan terhadap CV dengan ANOVA RAK:
       CV ~ perlakuan + farm
4. (Opsional) Hitung daya uji (power) dengan mengulang simulasi untuk
   beberapa jumlah farm.

Contoh:
    python broiler_cv_sim.py                      # satu dataset + ANOVA
    python broiler_cv_sim.py --power --reps 300   # analisis daya uji
"""

from __future__ import annotations

import argparse
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import statsmodels.formula.api as smf
from statsmodels.stats.anova import anova_lm


# ---------------------------------------------------------------------------
# Parameter simulasi
# ---------------------------------------------------------------------------
@dataclass
class SimConfig:
    n_farms: int = 6                    # jumlah blok (farm)
    houses_per_trt: int = 2             # kandang per perlakuan per farm
    birds_per_house: int = 100          # ayam ditimbang per kandang
    age_days: int = 35                  # umur saat penimbangan (hari)

    mean_bw: float = 2000.0             # rataan BB populasi kontrol (g)
    base_cv: float = 9.0                # CV dasar kontrol (%)

    # Efek perlakuan terhadap kontrol (selisih absolut)
    treatments: dict = field(default_factory=lambda: {
        "Kontrol": {"bw": 0.0, "cv": 0.0},
        "Perlakuan": {"bw": 40.0, "cv": -1.0},
    })

    # Keragaman antar-farm (efek blok)
    farm_sd_bw: float = 80.0            # SD efek farm terhadap rataan BB (g)
    farm_sd_cv: float = 1.0             # SD efek farm terhadap CV (poin %)

    # Keragaman antar-kandang dalam farm (galat percobaan)
    house_sd_bw: float = 40.0           # g
    house_sd_cv: float = 0.8            # poin %

    uniformity_band: float = 0.10       # ±10% dari rataan
    seed: int | None = 2026


# ---------------------------------------------------------------------------
# Pembangkitan data
# ---------------------------------------------------------------------------
def simulate_birds(cfg: SimConfig, rng: np.random.Generator) -> pd.DataFrame:
    """Bangkitkan bobot badan individu ayam."""
    rows = []
    for f in range(1, cfg.n_farms + 1):
        farm_bw = rng.normal(0, cfg.farm_sd_bw)
        farm_cv = rng.normal(0, cfg.farm_sd_cv)
        for trt, eff in cfg.treatments.items():
            for h in range(1, cfg.houses_per_trt + 1):
                mu = cfg.mean_bw + eff["bw"] + farm_bw + rng.normal(0, cfg.house_sd_bw)
                cv = cfg.base_cv + eff["cv"] + farm_cv + rng.normal(0, cfg.house_sd_cv)
                cv = max(cv, 2.0)  # CV realistis tidak di bawah 2%
                bw = rng.normal(mu, mu * cv / 100, size=cfg.birds_per_house)
                bw = np.clip(bw, 300, None)
                house_id = f"F{f:02d}-{trt[:3].upper()}-H{h}"
                rows.append(pd.DataFrame({
                    "farm": f"F{f:02d}",
                    "perlakuan": trt,
                    "kandang": house_id,
                    "umur_hari": cfg.age_days,
                    "bb_g": bw.round(0),
                }))
    return pd.concat(rows, ignore_index=True)


def summarise_houses(birds: pd.DataFrame, band: float = 0.10) -> pd.DataFrame:
    """Statistik per kandang: rataan, SD, CV (%), keseragaman (%)."""
    def _stats(g: pd.DataFrame) -> pd.Series:
        m = g["bb_g"].mean()
        sd = g["bb_g"].std(ddof=1)
        unif = ((g["bb_g"] >= m * (1 - band)) & (g["bb_g"] <= m * (1 + band))).mean() * 100
        return pd.Series({
            "n": len(g),
            "rataan_bb_g": round(m, 1),
            "sd_g": round(sd, 1),
            "cv_pct": round(sd / m * 100, 2),
            "keseragaman_pct": round(unif, 1),
        })

    return (birds.groupby(["farm", "perlakuan", "kandang"])
                 .apply(_stats, include_groups=False)
                 .reset_index())


# ---------------------------------------------------------------------------
# Analisis RAK
# ---------------------------------------------------------------------------
def anova_rcbd(houses: pd.DataFrame, response: str = "cv_pct") -> pd.DataFrame:
    """ANOVA RAK: respons ~ perlakuan + farm (farm sebagai blok)."""
    model = smf.ols(f"{response} ~ C(perlakuan) + C(farm)", data=houses).fit()
    return anova_lm(model, typ=2)


def treatment_p(houses: pd.DataFrame, response: str = "cv_pct") -> float:
    tbl = anova_rcbd(houses, response)
    return float(tbl.loc["C(perlakuan)", "PR(>F)"])


def power_analysis(cfg: SimConfig, farm_grid: list[int], reps: int,
                   alpha: float = 0.05) -> pd.DataFrame:
    """Proporsi ulangan simulasi dengan p < alpha untuk tiap jumlah farm."""
    rng = np.random.default_rng(cfg.seed)
    out = []
    for nf in farm_grid:
        sub = SimConfig(**{**cfg.__dict__, "n_farms": nf})
        hits_cv = hits_bw = 0
        for _ in range(reps):
            houses = summarise_houses(simulate_birds(sub, rng), sub.uniformity_band)
            hits_cv += treatment_p(houses, "cv_pct") < alpha
            hits_bw += treatment_p(houses, "rataan_bb_g") < alpha
        out.append({"jumlah_farm": nf,
                    "kandang_total": nf * sub.houses_per_trt * len(sub.treatments),
                    "power_cv": round(hits_cv / reps, 3),
                    "power_bb": round(hits_bw / reps, 3)})
        print(f"  farm={nf:>2}  power CV={hits_cv / reps:.2f}  power BB={hits_bw / reps:.2f}")
    return pd.DataFrame(out)


# ---------------------------------------------------------------------------
# Grafik
# ---------------------------------------------------------------------------
def plot_cv(houses: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(8, 4.5))
    farms = sorted(houses["farm"].unique())
    trts = list(houses["perlakuan"].unique())
    colors = ["#4C72B0", "#DD8452", "#55A868", "#C44E52"]
    for i, t in enumerate(trts):
        d = houses[houses["perlakuan"] == t]
        x = [farms.index(f) + (i - (len(trts) - 1) / 2) * 0.2 for f in d["farm"]]
        ax.scatter(x, d["cv_pct"], label=t, color=colors[i % 4], s=40)
    ax.set_xticks(range(len(farms)), farms)
    ax.set_xlabel("Farm (blok)")
    ax.set_ylabel("CV bobot badan (%)")
    ax.set_title("CV bobot badan per kandang menurut farm dan perlakuan")
    ax.legend(frameon=False)
    ax.grid(axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_power(power: pd.DataFrame, path: Path) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(7, 4.2))
    ax.plot(power["jumlah_farm"], power["power_cv"], marker="o", label="CV")
    ax.plot(power["jumlah_farm"], power["power_bb"], marker="s", label="Rataan BB")
    ax.axhline(0.8, ls="--", color="grey", lw=1)
    ax.set_ylim(0, 1.02)
    ax.set_xlabel("Jumlah farm (blok)")
    ax.set_ylabel("Daya uji (power)")
    ax.set_title("Daya uji menurut jumlah farm")
    ax.legend(frameon=False)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------
def main() -> None:
    p = argparse.ArgumentParser(description="Simulasi CV bobot broiler, RAK dengan farm sebagai blok")
    p.add_argument("--farms", type=int, default=6, help="jumlah farm (blok)")
    p.add_argument("--houses", type=int, default=2, help="kandang per perlakuan per farm")
    p.add_argument("--birds", type=int, default=100, help="ayam ditimbang per kandang")
    p.add_argument("--cv", type=float, default=9.0, help="CV dasar kontrol (%%)")
    p.add_argument("--cv-effect", type=float, default=-1.0, help="selisih CV perlakuan vs kontrol (poin %%)")
    p.add_argument("--bw", type=float, default=2000.0, help="rataan BB kontrol (g)")
    p.add_argument("--bw-effect", type=float, default=40.0, help="selisih BB perlakuan vs kontrol (g)")
    p.add_argument("--seed", type=int, default=2026)
    p.add_argument("--power", action="store_true", help="jalankan analisis daya uji")
    p.add_argument("--reps", type=int, default=200, help="ulangan per titik daya uji")
    p.add_argument("--out", type=Path, default=Path("output"))
    a = p.parse_args()

    cfg = SimConfig(
        n_farms=a.farms, houses_per_trt=a.houses, birds_per_house=a.birds,
        mean_bw=a.bw, base_cv=a.cv, seed=a.seed,
        treatments={"Kontrol": {"bw": 0.0, "cv": 0.0},
                    "Perlakuan": {"bw": a.bw_effect, "cv": a.cv_effect}},
    )
    a.out.mkdir(parents=True, exist_ok=True)

    rng = np.random.default_rng(cfg.seed)
    birds = simulate_birds(cfg, rng)
    houses = summarise_houses(birds, cfg.uniformity_band)
    birds.to_csv(a.out / "data_ayam.csv", index=False)
    houses.to_csv(a.out / "ringkasan_kandang.csv", index=False)

    pd.set_option("display.width", 120)
    print("\nRataan per perlakuan:")
    print(houses.groupby("perlakuan")[["rataan_bb_g", "cv_pct", "keseragaman_pct"]].mean().round(2))

    for resp, label in [("cv_pct", "CV (%)"), ("rataan_bb_g", "Rataan BB (g)"),
                        ("keseragaman_pct", "Keseragaman (%)")]:
        print(f"\nANOVA RAK - {label}:")
        print(anova_rcbd(houses, resp).round(4))

    plot_cv(houses, a.out / "cv_per_farm.png")

    if a.power:
        print(f"\nAnalisis daya uji ({a.reps} ulangan per titik):")
        grid = [3, 4, 6, 8, 10, 12]
        pw = power_analysis(cfg, grid, a.reps)
        pw.to_csv(a.out / "daya_uji.csv", index=False)
        plot_power(pw, a.out / "daya_uji.png")

    print(f"\nHasil tersimpan di folder: {a.out.resolve()}")


if __name__ == "__main__":
    main()
