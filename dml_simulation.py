# DML simulation: partially linear model  Y = θ₀D + g₀(X) + ε,  D = m₀(X) + v
# m₀(X) = sin(X₁) + 0.5X₂²,  g₀(X) = sin(X₁) + X₂²,  θ₀ = 1

import os
import warnings
warnings.filterwarnings("ignore", category=UserWarning, module="sklearn")

import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.ticker

from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import KFold

THETA_0      = 1.0
N_REP        = 300
SAMPLE_SIZES = [100, 300, 1000]
N_FOLDS      = 5
MASTER_SEED  = 42
OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))

ESTIMATOR_NAMES = ["OLS", "Orth-Poly", "DML-Poly", "Orth-RF", "DML-RF"]


def generate_toy_data(n, rng):
    X = rng.standard_normal((n, 3))
    X1, X2 = X[:, 0], X[:, 1]
    m0 = np.sin(X1) + 0.5 * X2 ** 2
    g0 = np.sin(X1) + X2 ** 2
    v, eps = rng.standard_normal(n), rng.standard_normal(n)
    D = m0 + v
    Y = THETA_0 * D + g0 + eps
    return X, D, Y


def make_nuisance_learner(kind, seed=0):
    if kind == "poly":
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("lr",   LinearRegression()),
        ])
    return RandomForestRegressor(
        n_estimators=50, max_depth=5, min_samples_leaf=5,
        random_state=seed, n_jobs=1,
    )


def ols_estimate(X, D, Y):
    coef = np.linalg.lstsq(
        np.column_stack([np.ones(len(Y)), D, X]), Y, rcond=None
    )[0]
    return float(coef[1])


def _residual_regression(D_tilde, Y_tilde):
    return float(np.dot(D_tilde, Y_tilde) / np.dot(D_tilde, D_tilde))


def orthogonal_no_split(X, D, Y, learner_kind, seed=0):
    ml_g = make_nuisance_learner(learner_kind, seed)
    ml_m = make_nuisance_learner(learner_kind, seed)
    ml_g.fit(X, Y)
    ml_m.fit(X, D)
    return _residual_regression(D - ml_m.predict(X), Y - ml_g.predict(X))


def dml_crossfit(X, D, Y, learner_kind, n_folds=N_FOLDS, seed=0):
    n = len(Y)
    Y_tilde, D_tilde = np.empty(n), np.empty(n)
    for fi, (tr, te) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)):
        fs = seed + fi
        ml_g = make_nuisance_learner(learner_kind, fs)
        ml_m = make_nuisance_learner(learner_kind, fs)
        ml_g.fit(X[tr], Y[tr]); ml_m.fit(X[tr], D[tr])
        Y_tilde[te] = Y[te] - ml_g.predict(X[te])
        D_tilde[te] = D[te] - ml_m.predict(X[te])
    return _residual_regression(D_tilde, Y_tilde)


def run_simulation(n, n_rep, master_rng):
    rep_seeds = master_rng.integers(0, 2**31, size=n_rep)
    results = {name: np.empty(n_rep) for name in ESTIMATOR_NAMES}
    for rep in range(n_rep):
        if (rep + 1) % 50 == 0:
            print(f"  n={n:>5}  rep {rep+1:>4}/{n_rep}")
        seed = int(rep_seeds[rep])
        X, D, Y = generate_toy_data(n, np.random.default_rng(seed))
        results["OLS"][rep]       = ols_estimate(X, D, Y)
        results["Orth-Poly"][rep] = orthogonal_no_split(X, D, Y, "poly", seed)
        results["DML-Poly"][rep]  = dml_crossfit(X, D, Y, "poly", N_FOLDS, seed)
        results["Orth-RF"][rep]   = orthogonal_no_split(X, D, Y, "rf", seed)
        results["DML-RF"][rep]    = dml_crossfit(X, D, Y, "rf", N_FOLDS, seed)
    return pd.DataFrame(results)


def compute_metrics(estimates_df, theta_0=THETA_0):
    rows = []
    for col in estimates_df.columns:
        vals = estimates_df[col].values
        mean = vals.mean()
        rows.append({
            "Estimator": col,
            "Mean":     mean,
            "Bias":     mean - theta_0,
            "Variance": vals.var(ddof=1),
            "RMSE":     np.sqrt(np.mean((vals - theta_0) ** 2)),
        })
    return pd.DataFrame(rows).set_index("Estimator")


def plot_results(all_estimates, all_metrics, out_dir=OUTPUT_DIR):
    sample_sizes = sorted(all_estimates.keys())
    colors = plt.cm.tab10.colors
    est_colors = {name: colors[i] for i, name in enumerate(ESTIMATOR_NAMES)}

    # Boxplots
    fig, axes = plt.subplots(1, len(sample_sizes), figsize=(5 * len(sample_sizes), 6), sharey=False)
    if len(sample_sizes) == 1:
        axes = [axes]
    for ax, n in zip(axes, sample_sizes):
        df = all_estimates[n]
        bp = ax.boxplot([df[col].values for col in ESTIMATOR_NAMES],
                        patch_artist=True, notch=False,
                        medianprops={"color": "black", "linewidth": 1.5})
        for patch, name in zip(bp["boxes"], ESTIMATOR_NAMES):
            patch.set_facecolor(est_colors[name]); patch.set_alpha(0.75)
        ax.axhline(THETA_0, color="red", linestyle="--", linewidth=1.2, label="True θ₀")
        ax.set_xticks(range(1, len(ESTIMATOR_NAMES) + 1))
        ax.set_xticklabels(ESTIMATOR_NAMES, rotation=25, ha="right", fontsize=9)
        ax.set_title(f"n = {n}"); ax.set_ylabel("θ̂"); ax.legend(fontsize=8)
    fig.suptitle("Distribution of θ̂ by Estimator and Sample Size", fontsize=13)
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_boxplots.png"), dpi=120)
    plt.close(fig)

    # Histograms
    for n in sample_sizes:
        df = all_estimates[n]
        fig, axes = plt.subplots(1, len(ESTIMATOR_NAMES), figsize=(4 * len(ESTIMATOR_NAMES), 4))
        for ax, name in zip(axes, ESTIMATOR_NAMES):
            ax.hist(df[name].values, bins=40, color=est_colors[name], alpha=0.8,
                    edgecolor="white", linewidth=0.4)
            ax.axvline(THETA_0, color="red", linestyle="--", linewidth=1.5, label="True θ₀")
            ax.set_title(name, fontsize=10); ax.set_xlabel("θ̂"); ax.legend(fontsize=7)
        fig.suptitle(f"Histogram of θ̂ Estimates  (n = {n})", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"plot_histograms_n{n}.png"), dpi=120)
        plt.close(fig)

    # Metric bars
    for n in sample_sizes:
        metrics = all_metrics[n]
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric in zip(axes, ["Bias", "Variance", "RMSE"]):
            vals  = metrics[metric].values
            names = metrics.index.tolist()
            ax.bar(names, np.abs(vals) if metric == "Bias" else vals,
                   color=[est_colors[nm] for nm in names], alpha=0.85,
                   edgecolor="grey", linewidth=0.6)
            ax.set_title(f"|{metric}|" if metric == "Bias" else metric)
            ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
            ax.set_ylabel(metric)
        fig.suptitle(f"Bias / Variance / RMSE  (n = {n})", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"plot_metrics_n{n}.png"), dpi=120)
        plt.close(fig)

    # RMSE vs n
    fig, ax = plt.subplots(figsize=(8, 5))
    for name in ESTIMATOR_NAMES:
        ax.plot(sample_sizes, [all_metrics[n].loc[name, "RMSE"] for n in sample_sizes],
                marker="o", label=name, color=est_colors[name], linewidth=1.8, markersize=6)
    ax.set_xlabel("Sample size n", fontsize=11); ax.set_ylabel("RMSE", fontsize=11)
    ax.set_title("RMSE vs Sample Size", fontsize=13); ax.legend(fontsize=9)
    ax.set_xscale("log"); ax.set_xticks(sample_sizes)
    ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
    fig.tight_layout()
    fig.savefig(os.path.join(out_dir, "plot_rmse_vs_n.png"), dpi=120)
    plt.close(fig)


def main():
    master_rng = np.random.default_rng(MASTER_SEED)
    all_estimates, all_metrics, all_rows = {}, {}, []

    for n in SAMPLE_SIZES:
        print(f"\nn = {n},  reps = {N_REP}")
        estimates = run_simulation(n, N_REP, master_rng)
        metrics   = compute_metrics(estimates)
        all_estimates[n] = estimates
        all_metrics[n]   = metrics
        print(metrics.round(5).to_string())
        for est_name, row in metrics.iterrows():
            all_rows.append({"n": n, "Estimator": est_name, **row.to_dict()})

    frames = []
    for n, df in all_estimates.items():
        d2 = df.copy(); d2.insert(0, "n", n); frames.append(d2)
    pd.concat(frames, ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "toy_dml_estimates.csv"), index=False)

    summary_df = pd.DataFrame(all_rows)
    summary_df.to_csv(os.path.join(OUTPUT_DIR, "toy_dml_summary.csv"), index=False)

    pivot = summary_df.pivot_table(
        index=["Estimator"], columns="n", values=["Bias", "Variance", "RMSE"])
    print("\n", pivot.round(5).to_string())

    plot_results(all_estimates, all_metrics, OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
