#!/usr/bin/env python3
# glm_fit.py
# Run:
#   python glm_fit.py --csv data.csv --response PI_2018 \
#     --linear ED GE I R --weights Wgt --family gamma
#
# Families:
#   --family gamma      (Gamma with log link; good for positive, right-skewed Y)
#   --family gaussian   (Gaussian with log link)
#
# Outputs: AIC, pseudo-R², 5-fold CV RMSE/MAE, and coefficient table.

import argparse
import numpy as np
import pandas as pd
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error

def _coerce_and_drop(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=[c for c in cols if c in out.columns]).reset_index(drop=True)
    return out

def kfold_glm_cv(y, X, family, weights=None, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    rmses, maes = [], []
    for tr, te in kf.split(X):
        y_tr, y_te = y[tr], y[te]
        X_tr, X_te = X[tr, :], X[te, :]
        w_tr = None if weights is None else weights[tr]
        mdl = sm.GLM(y_tr, X_tr, family=family, var_weights=w_tr).fit()
        pred = mdl.predict(X_te)
        rmses.append(mean_squared_error(y_te, pred, squared=False))
        maes.append(mean_absolute_error(y_te, pred))
    return float(np.mean(rmses)), float(np.mean(maes))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--linear", nargs="*", default=[], help="Linear predictors")
    ap.add_argument("--weights", default=None, help="Weights column name (e.g., 1/SE^2).")
    ap.add_argument("--family", choices=["gamma","gaussian"], default="gamma")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    needed = [args.response] + args.linear + ([args.weights] if args.weights else [])
    df2 = _coerce_and_drop(df, needed)

    y = df2[args.response].values
    X = sm.add_constant(df2[args.linear].values, has_constant="add")
    w = None if (args.weights is None or args.weights not in df2.columns) else df2[args.weights].values

    if args.family == "gamma":
        fam = sm.families.Gamma(link=sm.families.links.log())
    else:
        fam = sm.families.Gaussian(link=sm.families.links.log())

    model = sm.GLM(y, X, family=fam, var_weights=w).fit()

    # Metrics
    try:
        pseudo_r2 = 1.0 - (model.deviance / model.null_deviance)
    except Exception:
        pseudo_r2 = np.nan
    rmse, mae = kfold_glm_cv(y, X, fam, weights=w, k=5)

    # Console report
    print("\n================ GLM RESULTS ================")
    print(f"Family: {args.family}  |  Link: log")
    print(f"AIC: {model.aic:.3f}")
    print(f"Pseudo-R² (deviance-based): {pseudo_r2:.4f}")
    print(f"5-fold CV RMSE: {rmse:.4f}")
    print(f"5-fold CV MAE : {mae:.4f}")
    print("\nCoefficients:")
    names = ["const"] + args.linear
    for name, coef, p in zip(names, model.params, model.pvalues):
        print(f"  {name:<18} {coef:>12.6f}   p={p:.4g}")

    print("\nNotes:")
    print("- Use Gamma/log if the response is strictly positive and right-skewed.")
    print("- Inspect significance and signs; consider transformations if needed.")

if __name__ == "__main__":
    main()
