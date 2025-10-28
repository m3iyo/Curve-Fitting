#!/usr/bin/env python3
# gam_fit.py
# Run:
#   python gam_fit.py --csv data.csv --response PI_2018 \
#     --linear ED GE I R --smooth Pop_Density Elevation \
#     --coords Longitude Latitude --weights Wgt --family gamma
#
# Families:
#   --family gamma      (Gamma/log)
#   --family gaussian   (Gaussian/identity)
#
# Outputs: R²-like, 5-fold CV RMSE/MAE, per-term edof & ~p-values.

import argparse
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pygam import LinearGAM, GammaGAM, s, te, l

def _coerce_and_drop(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    out = out.dropna(subset=[c for c in cols if c in out.columns]).reset_index(drop=True)
    return out

def kfold_gam_cv(base_gam, X, y, weights=None, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    rmses, maes = []
    rmses, maes = [], []
    for tr, te in kf.split(X):
        gam = base_gam.copy()
        X_tr, X_te = X[tr, :], X[te, :]
        y_tr, y_te = y[tr], y[te]
        if weights is None:
            gam.gridsearch(X_tr, y_tr, progress=False)
            gam.fit(X_tr, y_tr)
        else:
            w_tr = weights[tr]
            gam.gridsearch(X_tr, y_tr, weights=w_tr, progress=False)
            gam.fit(X_tr, y_tr, weights=w_tr)
        pred = gam.predict(X_te)
        rmses.append(mean_squared_error(y_te, pred, squared=False))
        maes.append(mean_absolute_error(y_te, pred))
    return float(np.mean(rmses)), float(np.mean(maes))

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--linear", nargs="*", default=[], help="As linear (unpenalized) terms")
    ap.add_argument("--smooth", nargs="*", default=[], help="As smooth s() terms")
    ap.add_argument("--coords", nargs=2, default=None, help="Longitude Latitude for 2D spatial smooth")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--family", choices=["gamma","gaussian"], default="gamma")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    needed = [args.response] + args.linear + args.smooth
    if args.coords: needed += list(args.coords)
    if args.weights: needed += [args.weights]
    df2 = _coerce_and_drop(df, needed)

    # Assemble X (order matters)
    parts = []
    labels = []

    if args.linear:
        parts.append(df2[args.linear].values)
        labels += [f"Linear:{x}" for x in args.linear]
    if args.smooth:
        parts.append(df2[args.smooth].values)
        labels += [f"s({x})" for x in args.smooth]
    if args.coords:
        parts.append(df2[list(args.coords)].values)
        labels += ["te(Longitude,Latitude)"]

    X = np.hstack(parts) if parts else np.empty((len(df2), 0))
    y = df2[args.response].values
    w = None if (args.weights is None or args.weights not in df2.columns) else df2[args.weights].values

    # Build term list in the same order we stacked X
    idx = 0
    term_list = []
    for _ in args.linear:
        term_list.append(l(idx)); idx += 1
    for _ in args.smooth:
        term_list.append(s(idx)); idx += 1
    if args.coords:
        term_list.append(te(idx, idx+1)); idx += 2

    if args.family == "gamma":
        base = GammaGAM(terms=term_list)
        fam_label = "Gamma/log"
    else:
        base = LinearGAM(terms=term_list)
        fam_label = "Gaussian/identity"

    # Fit with light gridsearch
    if w is None:
        base.gridsearch(X, y, progress=False)
        base.fit(X, y)
    else:
        base.gridsearch(X, y, weights=w, progress=False)
        base.fit(X, y, weights=w)

    # Metrics
    yhat = base.predict(X)
    ss_res = float(np.sum((y - yhat)**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2_like = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    rmse, mae = kfold_gam_cv(base, X, y, weights=w, k=5)

    # Console report
    print("\n================ GAM RESULTS ================")
    print(f"Family: {fam_label}")
    print(f"In-sample R²-like: {r2_like:.4f}")
    print(f"5-fold CV RMSE: {rmse:.4f}")
    print(f"5-fold CV MAE : {mae:.4f}")

    try:
        stats = base.statistics_
        pvals = stats.get("p_values", None)
        edof  = stats.get("edof", None)
        print("\nTerms:")
        for i, t in enumerate(base.terms):
            label = labels[i] if i < len(labels) else f"term_{i}"
            pv = "NA" if pvals is None else f"{pvals[i]:.4g}"
            ed = "NA" if edof  is None else f"{edof[i]:.3f}"
            print(f"  {label:<28} edof={ed:<8} p≈{pv}")
    except Exception:
        pass

    print("\nNotes:")
    print("- Include spatial smooth with --coords Lon Lat if you have coordinates.")
    print("- Use Gamma for strictly positive outcomes; otherwise Gaussian is fine.")
    print("- Inspect partial dependence plots (base.partial_dependence(i)) if needed.")

if __name__ == "__main__":
    main()
