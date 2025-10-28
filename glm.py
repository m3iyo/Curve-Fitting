#!/usr/bin/env python3
# glm.py  — GLM with AIC stepwise, optional single-family or auto, outlier removal, optional plots

import argparse, os
import numpy as np
import pandas as pd
import statsmodels.api as sm
from statsmodels.genmod.families.links import Identity, Log
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
import matplotlib.pyplot as plt

# ---------- Helpers ----------

def _coerce_and_drop(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=[c for c in cols if c in out.columns]).reset_index(drop=True)
    return out

def _family(key):
    if key == "gaussian_id":
        return sm.families.Gaussian(link=Identity())
    if key == "gaussian_log":
        return sm.families.Gaussian(link=Log())
    if key == "gamma":
        return sm.families.Gamma(link=Log())
    raise ValueError(key)

def _fit(y, X, fam, w=None):
    return sm.GLM(y, X, family=fam, var_weights=w).fit()

def _aic_stepwise(y, X_full_df, fam, w=None):
    keep = list(X_full_df.columns)
    X = sm.add_constant(X_full_df[keep])
    best = _fit(y, X, fam, w)
    improved = True
    while improved and len(keep) > 0:
        improved = False
        best_cand = (best.aic, keep, best)
        for j in range(len(keep)):
            trial = keep[:j] + keep[j+1:]
            Xtr = sm.add_constant(X_full_df[trial])
            m = _fit(y, Xtr, fam, w)
            if m.aic + 1e-9 < best_cand[0]:
                best_cand = (m.aic, trial, m)
                improved = True
        if improved:
            _, keep, best = best_cand
    return best, ["const"] + keep

def _cv_glm(y, X, fam, w=None, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    rmses, maes = [], []
    for tr, te in kf.split(X):
        mdl = sm.GLM(y[tr], X[tr, :], family=fam, var_weights=None if w is None else w[tr]).fit()
        pred = mdl.predict(X[te, :])
        mse = mean_squared_error(y[te], pred)   
        rmses.append(float(np.sqrt(mse)))
        maes.append(float(mean_absolute_error(y[te], pred)))
    return float(np.mean(rmses)), float(np.mean(maes))

def _studentized_residuals(model):
    """
    Robust studentized residuals across statsmodels versions:
    1) try influence.resid_studentized
    2) else standardized deviance residuals: r_dev / sqrt(1 - h_ii)
    3) else fall back to model.resid_pearson
    """
    infl = model.get_influence(observed=True)
    # 1) direct if available
    if hasattr(infl, "resid_studentized") and infl.resid_studentized is not None:
        return infl.resid_studentized
    # 2) standardized deviance residuals
    try:
        r_dev = np.asarray(model.resid_deviance, dtype=float)
        h = np.asarray(infl.hat_matrix_diag, dtype=float)
        denom = np.sqrt(np.clip(1.0 - h, 1e-12, None))
        return r_dev / denom
    except Exception:
        pass
    # 3) pearson residuals from the model (not influence)
    if hasattr(model, "resid_pearson"):
        return np.asarray(model.resid_pearson, dtype=float)
    # last resort: response residuals
    return np.asarray(model.resid_response, dtype=float)

def _ensure_outdir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def _plot_figures(outdir, y, yhat, resid, model):
    # 1) Histogram
    plt.figure(); plt.hist(y, bins=30)
    plt.title("Histogram of response"); plt.xlabel("Y"); plt.ylabel("Count")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "01_hist_response.png")); plt.close()
    # 2) Observed vs Fitted
    plt.figure(); plt.scatter(y, yhat, s=18)
    lo = min(np.min(y), np.min(yhat)); hi = max(np.max(y), np.max(yhat))
    plt.plot([lo, hi], [lo, hi])
    plt.title("Observed vs Fitted"); plt.xlabel("Observed"); plt.ylabel("Fitted")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "02_obs_vs_fitted.png")); plt.close()
    # 3) Residuals vs Fitted
    plt.figure(); plt.scatter(yhat, resid, s=18); plt.axhline(0, color="k")
    plt.title("Residuals vs Fitted"); plt.xlabel("Fitted"); plt.ylabel("Residuals")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "03_residuals_vs_fitted.png")); plt.close()
    # 4) QQ-plot
    plt.figure(); sm.qqplot(resid, line="45")
    plt.title("QQ-plot of residuals")
    plt.tight_layout(); plt.savefig(os.path.join(outdir, "04_qq_residuals.png")); plt.close()
    # 5) Cook's Distance
    try:
        infl = model.get_influence(observed=True)
        cooks = infl.cooks_distance[0]
        plt.figure(); plt.stem(cooks, use_line_collection=True)
        plt.title("Cook's Distance"); plt.xlabel("Observation"); plt.ylabel("Cook's D")
        plt.tight_layout(); plt.savefig(os.path.join(outdir, "05_cooks_distance.png")); plt.close()
    except Exception:
        pass

# ---------- Main ----------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--linear", nargs="+", required=True,
                    help="All candidate linear predictors for the full model")
    ap.add_argument("--weights", default=None, help="Weights column name (e.g., 1/SE^2)")
    ap.add_argument("--family", choices=["auto", "gamma", "gaussian_id", "gaussian_log"],
                    default="auto", help="Choose a family or let the script auto-select")
    ap.add_argument("--plots", action="store_true", help="Save diagnostic figures")
    ap.add_argument("--outdir", default="figs_glm")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)
    needed = [args.response] + args.linear + ([args.weights] if args.weights else [])
    df = _coerce_and_drop(df, needed)

    y = df[args.response].values
    Xfull = df[args.linear]
    w = None if (args.weights is None or args.weights not in df.columns) else df[args.weights].values

    # Families to evaluate
    if args.family == "auto":
        fam_list = [("gaussian_id","Gaussian(identity)"),
                    ("gaussian_log","Gaussian(log)"),
                    ("gamma","Gamma(log)")]
    else:
        fam_list = [(args.family, {"gamma":"Gamma(log)","gaussian_id":"Gaussian(identity)","gaussian_log":"Gaussian(log)"}[args.family])]

    # Stepwise per family; choose best by AIC (if multiple)
    candidates = []
    for key, label in fam_list:
        fam = _family(key)
        best_model, kept = _aic_stepwise(y, Xfull, fam, w)
        candidates.append((best_model.aic, key, label, best_model, kept))
    aic_best, key_best, label_best, model_best, kept_best = min(candidates, key=lambda t: t[0])

    # Outlier removal via studentized residuals (|r|>2), then refit
    stud = _studentized_residuals(model_best)
    mask = np.abs(stud) <= 2
    removed = int(np.sum(~mask))

    df2 = df.loc[mask].copy()
    y2 = df2[args.response].values
    X2 = sm.add_constant(df2[kept_best[1:]].values)
    fam2 = _family(key_best)
    w2 = None if w is None else df2[args.weights].values
    final = sm.GLM(y2, X2, family=fam2, var_weights=w2).fit()

    # Metrics
    try:
        pseudo_r2 = 1.0 - (final.deviance / final.null_deviance)
    except Exception:
        pseudo_r2 = np.nan
    rmse, mae = _cv_glm(y2, X2, fam2, w2, k=5)

    # Console report
    print("\n=========== GLM (AIC stepwise + outlier removal) ===========")
    print(f"Chosen family: {label_best}")
    print(f"Final AIC: {final.aic:.3f} | BIC: {final.bic:.3f} | Pseudo-R²: {pseudo_r2:.4f}")
    print(f"5-fold CV RMSE: {rmse:.4f} | MAE: {mae:.4f}")
    print(f"Outliers removed (|studentized|>2): {removed} of {len(mask)}")
    print("\nKept predictors after stepwise:")
    print("  " + ", ".join(kept_best[1:]) if len(kept_best) > 1 else "  (only const)")

    print("\nCoefficients (refit on cleaned data):")
    for nm, coef, pval in zip(["const"] + kept_best[1:], final.params, final.pvalues):
        print(f"  {nm:<18} {coef:>12.6f}   p={pval:.4g}")

    # Plots (on cleaned fit)
    if args.plots:
        _ensure_outdir(args.outdir)
        yhat = final.predict(X2)
        resid = y2 - yhat
        _plot_figures(args.outdir, y2, yhat, resid, final)

if __name__ == "__main__":
    main()
