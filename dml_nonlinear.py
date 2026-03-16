# DML with nonlinear treatment: Y = θ₁D + θ₂D² + g₀(X) + ε,  D = m₀(X) + v
# θ₁ = 1, θ₂ = 0.5. Compares OLS, DML with linear treatment (misspecified),
# and DML with quadratic treatment (correct) using poly and RF nuisance learners.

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

THETA1       = 1.0
THETA2       = 0.5
N_REP        = 200
SAMPLE_SIZES = [200, 500, 1000]
N_FOLDS      = 5
MASTER_SEED  = 42
OUTPUT_DIR   = os.path.dirname(os.path.abspath(__file__))

EST_THETA1 = ["OLS", "DML-Lin-Poly", "DML-Lin-RF", "DML-Quad-Poly", "DML-Quad-RF"]
EST_THETA2 = ["OLS", "DML-Quad-Poly", "DML-Quad-RF"]

COLORS = {
    "OLS":           "#1f77b4",
    "DML-Lin-Poly":  "#ff7f0e",
    "DML-Lin-RF":    "#d62728",
    "DML-Quad-Poly": "#2ca02c",
    "DML-Quad-RF":   "#9467bd",
}


def generate_data(n, rng):
    X = rng.standard_normal((n, 3))
    X1, X2 = X[:, 0], X[:, 1]
    m0 = np.sin(X1) + 0.5 * X2 ** 2
    g0 = np.sin(X1) + X2 ** 2
    v, eps = rng.standard_normal(n), rng.standard_normal(n)
    D = m0 + v
    Y = THETA1 * D + THETA2 * D ** 2 + g0 + eps
    return X, D, Y


def make_learner(kind, seed=0):
    if kind == "poly":
        return Pipeline([
            ("poly", PolynomialFeatures(degree=2, include_bias=False)),
            ("lr",   LinearRegression()),
        ])
    return RandomForestRegressor(
        n_estimators=50, max_depth=5, min_samples_leaf=5,
        random_state=seed, n_jobs=1,
    )


def ols_quad(X, D, Y):
    D2  = D ** 2
    coef = np.linalg.lstsq(
        np.column_stack([np.ones(len(Y)), D, D2, X]), Y, rcond=None
    )[0]
    return float(coef[1]), float(coef[2])


def dml_linear_crossfit(X, D, Y, kind, n_folds=N_FOLDS, seed=0):
    n = len(Y)
    Y_tilde, D_tilde = np.empty(n), np.empty(n)
    for fi, (tr, te) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)):
        fs = seed + fi
        ml_g = make_learner(kind, fs); ml_m = make_learner(kind, fs + 50)
        ml_g.fit(X[tr], Y[tr]); ml_m.fit(X[tr], D[tr])
        Y_tilde[te] = Y[te] - ml_g.predict(X[te])
        D_tilde[te] = D[te] - ml_m.predict(X[te])
    return float(np.dot(D_tilde, Y_tilde) / np.dot(D_tilde, D_tilde))


def dml_quad_crossfit(X, D, Y, kind, n_folds=N_FOLDS, seed=0):
    n = len(Y); D2 = D ** 2
    Y_tilde = np.empty(n); D1_tilde = np.empty(n); D2_tilde = np.empty(n)
    for fi, (tr, te) in enumerate(KFold(n_splits=n_folds, shuffle=True, random_state=seed).split(X)):
        fs = seed + fi
        ml_g  = make_learner(kind, fs)
        ml_m1 = make_learner(kind, fs + 50)
        ml_m2 = make_learner(kind, fs + 100)
        ml_g.fit(X[tr], Y[tr]); ml_m1.fit(X[tr], D[tr]); ml_m2.fit(X[tr], D2[tr])
        Y_tilde[te]  = Y[te]  - ml_g.predict(X[te])
        D1_tilde[te] = D[te]  - ml_m1.predict(X[te])
        D2_tilde[te] = D2[te] - ml_m2.predict(X[te])
    coef = np.linalg.lstsq(np.column_stack([D1_tilde, D2_tilde]), Y_tilde, rcond=None)[0]
    return float(coef[0]), float(coef[1])


def run_simulation(n, n_rep, master_rng):
    rep_seeds = master_rng.integers(0, 2**31, size=n_rep)
    records = []
    for rep in range(n_rep):
        if (rep + 1) % 50 == 0:
            print(f"  n={n:>5}  rep {rep+1:>4}/{n_rep}")
        seed = int(rep_seeds[rep])
        X, D, Y = generate_data(n, np.random.default_rng(seed))
        t1_ols, t2_ols = ols_quad(X, D, Y)
        t1_lp          = dml_linear_crossfit(X, D, Y, "poly", N_FOLDS, seed)
        t1_lr          = dml_linear_crossfit(X, D, Y, "rf",   N_FOLDS, seed)
        t1_qp, t2_qp   = dml_quad_crossfit(X, D, Y, "poly",  N_FOLDS, seed)
        t1_qr, t2_qr   = dml_quad_crossfit(X, D, Y, "rf",    N_FOLDS, seed)
        records.append({
            "OLS_t1": t1_ols, "OLS_t2": t2_ols,
            "DML-Lin-Poly_t1": t1_lp,
            "DML-Lin-RF_t1":   t1_lr,
            "DML-Quad-Poly_t1": t1_qp, "DML-Quad-Poly_t2": t2_qp,
            "DML-Quad-RF_t1":   t1_qr, "DML-Quad-RF_t2":   t2_qr,
        })
    return pd.DataFrame(records)


def compute_metrics(df):
    def stats(vals, true):
        mean = vals.mean()
        return {"Mean": mean, "Bias": mean - true,
                "Variance": vals.var(ddof=1),
                "RMSE": np.sqrt(np.mean((vals - true) ** 2))}
    rows1 = [{"Estimator": nm, **stats(df[f"{nm}_t1"].values, THETA1)} for nm in EST_THETA1]
    rows2 = [{"Estimator": nm, **stats(df[f"{nm}_t2"].values, THETA2)} for nm in EST_THETA2]
    return {
        "theta1": pd.DataFrame(rows1).set_index("Estimator"),
        "theta2": pd.DataFrame(rows2).set_index("Estimator"),
    }


def plot_results(all_est, all_met, out_dir=OUTPUT_DIR):
    sizes = sorted(all_est.keys())

    # Boxplots for θ₁ and θ₂
    for param, true_val, estimators, suffix in [
        ("θ₁", THETA1, EST_THETA1, "_t1"),
        ("θ₂", THETA2, EST_THETA2, "_t2"),
    ]:
        fig, axes = plt.subplots(1, len(sizes), figsize=(5 * len(sizes), 6), sharey=False)
        if len(sizes) == 1:
            axes = [axes]
        for ax, n in zip(axes, sizes):
            data = [all_est[n][f"{e}{suffix}"].values for e in estimators]
            bp = ax.boxplot(data, patch_artist=True, notch=False,
                            medianprops={"color": "black", "linewidth": 1.5})
            for patch, name in zip(bp["boxes"], estimators):
                patch.set_facecolor(COLORS[name]); patch.set_alpha(0.75)
            ax.axhline(true_val, color="red", linestyle="--", linewidth=1.4,
                       label=f"True {param} = {true_val}")
            ax.set_xticks(range(1, len(estimators) + 1))
            ax.set_xticklabels(estimators, rotation=25, ha="right", fontsize=9)
            ax.set_title(f"n = {n}"); ax.set_ylabel(f"{param} estimate"); ax.legend(fontsize=8)
        pname = param.replace("θ", "theta").replace("₁", "1").replace("₂", "2")
        fig.suptitle(f"Distribution of {param} estimates", fontsize=13)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"nl_boxplot_{pname}.png"), dpi=120)
        plt.close(fig)

    # Histograms at largest n
    n_large = max(sizes)
    for param, true_val, estimators, suffix in [
        ("θ₁", THETA1, EST_THETA1, "_t1"),
        ("θ₂", THETA2, EST_THETA2, "_t2"),
    ]:
        fig, axes = plt.subplots(1, len(estimators), figsize=(4 * len(estimators), 4))
        if len(estimators) == 1:
            axes = [axes]
        for ax, name in zip(axes, estimators):
            ax.hist(all_est[n_large][f"{name}{suffix}"].values, bins=40,
                    color=COLORS[name], alpha=0.8, edgecolor="white", linewidth=0.4)
            ax.axvline(true_val, color="red", linestyle="--", linewidth=1.5)
            ax.set_title(name, fontsize=9); ax.set_xlabel(f"{param} estimate")
        pname = param.replace("θ", "theta").replace("₁", "1").replace("₂", "2")
        fig.suptitle(f"Histogram of {param} estimates  (n = {n_large})", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"nl_hist_{pname}_n{n_large}.png"), dpi=120)
        plt.close(fig)

    # Metric bars at largest n
    for param, estimators, met_key in [
        ("θ₁", EST_THETA1, "theta1"),
        ("θ₂", EST_THETA2, "theta2"),
    ]:
        metrics = all_met[n_large][met_key]
        fig, axes = plt.subplots(1, 3, figsize=(14, 5))
        for ax, metric in zip(axes, ["Bias", "Variance", "RMSE"]):
            vals  = metrics[metric].values
            names = metrics.index.tolist()
            ax.bar(names, np.abs(vals) if metric == "Bias" else vals,
                   color=[COLORS[nm] for nm in names], alpha=0.85,
                   edgecolor="grey", linewidth=0.6)
            ax.set_title(f"|{metric}|" if metric == "Bias" else metric)
            ax.set_xticklabels(names, rotation=25, ha="right", fontsize=9)
        pname = param.replace("θ", "theta").replace("₁", "1").replace("₂", "2")
        fig.suptitle(f"Metrics for {param}  (n = {n_large})", fontsize=12)
        fig.tight_layout()
        fig.savefig(os.path.join(out_dir, f"nl_metrics_{pname}_n{n_large}.png"), dpi=120)
        plt.close(fig)

    # RMSE vs n
    for param, estimators, met_key in [
        ("θ₁", EST_THETA1, "theta1"),
        ("θ₂", EST_THETA2, "theta2"),
    ]:
        fig, ax = plt.subplots(figsize=(8, 5))
        for name in estimators:
            ax.plot(sizes, [all_met[n][met_key].loc[name, "RMSE"] for n in sizes],
                    marker="o", label=name, color=COLORS[name], linewidth=1.8, markersize=6)
        ax.set_xlabel("Sample size n", fontsize=11); ax.set_ylabel("RMSE", fontsize=11)
        ax.set_title(f"RMSE vs n  ({param})", fontsize=13); ax.legend(fontsize=9)
        ax.set_xscale("log"); ax.set_xticks(sizes)
        ax.get_xaxis().set_major_formatter(matplotlib.ticker.ScalarFormatter())
        fig.tight_layout()
        pname = param.replace("θ", "theta").replace("₁", "1").replace("₂", "2")
        fig.savefig(os.path.join(out_dir, f"nl_rmse_{pname}.png"), dpi=120)
        plt.close(fig)


def main():
    master_rng = np.random.default_rng(MASTER_SEED)
    all_est, all_met, all_rows = {}, {}, []

    for n in SAMPLE_SIZES:
        print(f"\nn = {n},  reps = {N_REP}")
        df      = run_simulation(n, N_REP, master_rng)
        metrics = compute_metrics(df)
        all_est[n] = df; all_met[n] = metrics
        print("θ₁:\n", metrics["theta1"].round(4).to_string())
        print("θ₂:\n", metrics["theta2"].round(4).to_string())
        for param, met_key in [("theta1", "theta1"), ("theta2", "theta2")]:
            for est_name, row in metrics[met_key].iterrows():
                all_rows.append({"n": n, "param": param,
                                 "Estimator": est_name, **row.to_dict()})

    frames = []
    for n, df in all_est.items():
        d2 = df.copy(); d2.insert(0, "n", n); frames.append(d2)
    pd.concat(frames, ignore_index=True).to_csv(
        os.path.join(OUTPUT_DIR, "nl_estimates.csv"), index=False)

    summary = pd.DataFrame(all_rows)
    summary.to_csv(os.path.join(OUTPUT_DIR, "nl_summary.csv"), index=False)

    for param in ["theta1", "theta2"]:
        true = THETA1 if param == "theta1" else THETA2
        print(f"\n{param}  (true = {true})")
        for met in ["Bias", "RMSE"]:
            piv = summary[summary["param"] == param].pivot_table(
                index="Estimator", columns="n", values=met)
            print(f"{met}:\n{piv.round(4).to_string()}")

    plot_results(all_est, all_met, OUTPUT_DIR)
    print("Done.")


if __name__ == "__main__":
    main()
