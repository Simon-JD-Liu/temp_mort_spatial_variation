#!/usr/bin/env python
"""Example rows of the meta-regression dataset (development pool only; the test set is NOT read).

Draws figs/uamr_report_sample_counties.png and writes figs/uamr_report_sample_rows.csv for the
dataset section of the report: four counties in the 2010s, from a large urban county to a very
small rural one. Each panel shows the county's first-stage ER curve with its pointwise 95% CI
(from V_i) over the county's own P1-P99, and the Model 0 pooled 2010s curve fitted on the pool.

usage:  python report_samples.py
"""
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from uamr import basis, config as C, io_data, metareg, plots

SAMPLES = {"17031": "Cook County, IL", "12025": "Miami-Dade County, FL",
           "01001": "Autauga County, AL", "38001": "Adams County, ND"}
DECADE = "2010s"
SHOW_COVARIATES = ("pop_total", "pop_65plus", "tmean_winter", "tmean_summer", "poverty_rate", "md_per1000")

plots.set_style()
pool = io_data.load_pool()
d = C.DECADES.index(DECADE)
mmt = float(np.load(C.RUNS_DIR / "final" / "m1_m1r_pool.npz")["mmt"][d])   # final MMT_d (whole pool)

# Model 0 on the whole pool, this decade only (intercept-only ML random-effects meta-analysis)
m = pool.decade == d
fit0 = metareg.fit_decade(pool.theta[m], pool.V[m], Z=np.ones((m.sum(), 1)))
theta0 = fit0.B[0]
pooled = io_data.read_pooled_quantiles().loc[DECADE]
T_pool = np.linspace(pooled["pooled_p01_c"], pooled["pooled_p99_c"], 300)

rows = []
fig, axes = plt.subplots(1, len(SAMPLES), figsize=(14, 3.5), sharex=True)
for ax, (fips, name) in zip(axes, SAMPLES.items()):
    i = np.flatnonzero((pool.fips == fips) & m)
    assert len(i) == 1, fips
    i = int(i[0])
    T = np.linspace(pool.p01[i], pool.p99[i], 300)
    B = basis.centered_basis(T, mmt)
    er = B @ pool.theta[i]
    se = np.sqrt(np.einsum("ti,ij,tj->t", B, pool.V[i], B))
    ax.fill_between(T, er - 1.96 * se, er + 1.96 * se, color=C.SERIES_COLORS[0], alpha=0.18, lw=0)
    ax.plot(T, er, color=C.SERIES_COLORS[0], label="first-stage estimate (95% CI from $V_i$)")
    ax.plot(T_pool, basis.er_curve(theta0, T_pool, mmt), "--", color=C.TEXT_SECONDARY, lw=1.5,
            label=f"Model 0 pooled curve, {DECADE}")
    ax.axhline(0, color=C.TEXT_SECONDARY, lw=0.6)
    x = dict(zip(pool.feature_names, pool.X[i]))
    ax.set_title(f"{name}\npop. {x['pop_total']:,.0f}", fontsize=10)
    ax.set_xlabel("daily mean temperature (°C)")
    rows.append({"fips": fips, "county": name, "decade": DECADE,
                 **{f"theta{j + 1}": pool.theta[i, j] for j in range(4)},
                 **{f"se{j + 1}": np.sqrt(pool.V[i, j, j]) for j in range(4)},
                 "trace_V": np.trace(pool.V[i]), "p01_c": pool.p01[i], "p99_c": pool.p99[i],
                 **{v: x[v] for v in SHOW_COVARIATES}})
axes[0].set_ylabel("ER over lag 0–20 (% of daily deaths)")
handles, labels = axes[0].get_legend_handles_labels()
fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, -0.08), ncol=2)
fig.tight_layout()
print("saved:", plots.save(fig, "report_sample_counties"))

tab = pd.DataFrame(rows)
tab.to_csv(C.FIG_DIR / "uamr_report_sample_rows.csv", index=False)
print(tab.round(2).T)
print("MMT_d =", mmt)
