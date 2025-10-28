#!/usr/bin/env python3
# gam.py — GAM with linear terms, smooth terms, optional 2D spatial smooth
#
# Example:
#   py gam.py --csv globalmarket.csv --response QuarterlyCostShare ^
#     --linear QuarterlyChangeNSA MonthlyChangeNSA QuarterlyChangeSA MonthlyChangeSA YoYChangeMonth ^
#     --family gamma --plots --outdir figs_gam
#
# Requirements: pandas numpy statsmodels scikit-learn matplotlib pygam

import argparse, os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from sklearn.model_selection import KFold
from sklearn.metrics import mean_squared_error, mean_absolute_error
from pygam import LinearGAM, GammaGAM, s, te, l

# ----------------- helpers -----------------

def _coerce_and_drop(df, cols):
    out = df.copy()
    for c in cols:
        if c in out.columns:
            out[c] = pd.to_numeric(out[c], errors="coerce")
    return out.dropna(subset=[c for c in cols if c in out.columns]).reset_index(drop=True)

def kfold_gam_cv(model_ctor, terms, X, y, weights=None, k=5):
    kf = KFold(n_splits=k, shuffle=True, random_state=42)
    rmses, maes = [], []
    for tr, te in kf.split(X):
        X_tr, X_te = X[tr, :], X[te, :]
        y_tr, y_te = y[tr], y[te]
        gam = model_ctor(terms=terms)
        if weights is None:
            gam.gridsearch(X_tr, y_tr, progress=False)
            gam.fit(X_tr, y_tr)
        else:
            w_tr = weights[tr]
            gam.gridsearch(X_tr, y_tr, weights=w_tr, progress=False)
            gam.fit(X_tr, y_tr, weights=w_tr)
        pred = gam.predict(X_te)
        # Manual RMSE (avoid sklearn's 'squared' kwarg)
        mse = mean_squared_error(y_te, pred)
        rmses.append(float(np.sqrt(mse)))
        maes.append(float(mean_absolute_error(y_te, pred)))
    return float(np.mean(rmses)), float(np.mean(maes))

def _build_terms(n_linear, n_smooth, has_coords):
    """
    Build a proper pygam TermList by summing terms with '+'
    in the SAME order as the columns in X.
    """
    terms = None
    col_idx = 0
    for _ in range(n_linear):
        terms = l(col_idx) if terms is None else (terms + l(col_idx))
        col_idx += 1
    for _ in range(n_smooth):
        terms = s(col_idx) if terms is None else (terms + s(col_idx))
        col_idx += 1
    if has_coords:
        # te() uses the next two columns (lon, lat)
        terms = te(col_idx, col_idx+1) if terms is None else (terms + te(col_idx, col_idx+1))
        col_idx += 2
    if terms is None:
        raise ValueError("No terms specified. Provide at least one --linear or --smooth (or --coords).")
    return terms

def _ensure_outdir(path):
    if path and not os.path.isdir(path):
        os.makedirs(path, exist_ok=True)

def _plot_basic(outdir, y, yhat, resid):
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

def _plot_partials(outdir, model, labels):
    # Partial dependence per term (skip gracefully if not supported, e.g., te)
    for i, lab in enumerate(labels):
        try:
            XX = model.generate_X_grid(term=i)
            pdp = model.partial_dependence(term=i, X=XX)
            ci = model.partial_dependence(term=i, X=XX, width=0.95, prediction=False)
            x_axis = XX[:, i] if i < XX.shape[1] else np.arange(len(pdp))
            plt.figure()
            plt.plot(x_axis, pdp)
            plt.fill_between(x_axis, ci[0], ci[1], alpha=0.3)
            plt.title(f"Partial effect: {lab}")
            plt.xlabel(lab); plt.ylabel("Partial effect")
            plt.tight_layout()
            fname = lab.replace("(", "").replace(")", "").replace(":", "_").replace(",", "_").replace(" ", "")
            plt.savefig(os.path.join(outdir, f"partial_{i:02d}_{fname}.png")); plt.close()
        except Exception:
            # Some versions/terms might not support a clean 1D PD grid; skip without failing.
            pass

# ----------------- main -----------------

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--csv", required=True)
    ap.add_argument("--response", required=True)
    ap.add_argument("--linear", nargs="*", default=[], help="As linear (unpenalized) terms")
    ap.add_argument("--smooth", nargs="*", default=[], help="As smooth s() terms")
    ap.add_argument("--coords", nargs=2, default=None, help="Longitude Latitude for 2D spatial smooth")
    ap.add_argument("--weights", default=None)
    ap.add_argument("--family", choices=["gamma","gaussian"], default="gamma")
    ap.add_argument("--plots", action="store_true", help="Save diagnostic & partial plots")
    ap.add_argument("--outdir", default="figs_gam")
    args = ap.parse_args()

    df = pd.read_csv(args.csv)

    needed = [args.response] + args.linear + args.smooth
    if args.coords: needed += list(args.coords)
    if args.weights: needed += [args.weights]
    df2 = _coerce_and_drop(df, needed)

    # Assemble X in the SAME order used by _build_terms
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

    if parts:
        X = np.hstack(parts)
    else:
        if args.coords:
            X = df2[list(args.coords)].values
            labels = ["te(Longitude,Latitude)"]
        else:
            raise ValueError("No predictors provided. Use --linear/--smooth and/or --coords.")

    y = df2[args.response].values
    if args.family == "gamma" and np.any(y <= 0):
        raise ValueError("Gamma family requires strictly positive response values. Filter or offset Y.")
    w = None if (args.weights is None or args.weights not in df2.columns) else df2[args.weights].values

    # Build TermList via '+'
    terms = _build_terms(len(args.linear), len(args.smooth), has_coords=bool(args.coords))

    # Choose family
    if args.family == "gamma":
        ctor = GammaGAM
        fam_label = "Gamma/log"
    else:
        ctor = LinearGAM
        fam_label = "Gaussian/identity"

    # Fit (gridsearch then fit)
    model = ctor(terms=terms)
    if w is None:
        model.gridsearch(X, y, progress=False)
        model.fit(X, y)
    else:
        model.gridsearch(X, y, weights=w, progress=False)
        model.fit(X, y, weights=w)

    # Metrics
    yhat = model.predict(X)
    ss_res = float(np.sum((y - yhat)**2))
    ss_tot = float(np.sum((y - np.mean(y))**2))
    r2_like = 1.0 - ss_res/ss_tot if ss_tot > 0 else np.nan
    rmse, mae = kfold_gam_cv(ctor, terms, X, y, weights=w, k=5)

    # ------- NEW: Model statistics (AIC/BIC/GCV/UBRE) -------
    stats = getattr(model, "statistics_", {}) or {}
    aic  = stats.get("AIC", np.nan)
    gcv  = stats.get("GCV", None)
    ubre = stats.get("UBRE", None)
    edof = stats.get("edof", None)

    def _total_edof(ed):
        try:
            return float(np.sum(ed))  # list/array
        except Exception:
            try:
                return float(ed)      # scalar
            except Exception:
                return np.nan
    k = _total_edof(edof)
    n = float(len(y))
    # AIC = 2k - 2 logLik ; BIC = -2 logLik + k log n = AIC + (log n - 2) * k
    bic = aic + (np.log(n) - 2.0) * k if np.isfinite(aic) and np.isfinite(k) and n > 0 else np.nan
    # --------------------------------------------------------

    # Console report
    print("\n================ GAM RESULTS ================")
    print(f"Family: {fam_label}")
    print(f"In-sample R²-like: {r2_like:.4f}")
    print(f"AIC: {aic:.3f}" if np.isfinite(aic) else "AIC: NA")
    print(f"BIC: {bic:.3f}" if np.isfinite(bic) else "BIC: NA")
    if gcv is not None:
        print(f"GCV: {gcv:.5f}")
    if ubre is not None:
        print(f"UBRE: {ubre:.5f}")
    print(f"5-fold CV RMSE: {rmse:.4f}")
    print(f"5-fold CV MAE : {mae:.4f}")

    # Safe Terms report (robust to missing/short stats arrays)
    print("\nTerms:")
    stats = getattr(model, "statistics_", {}) or {}
    pvals = stats.get("p_values", None)
    edof  = stats.get("edof", None)

    try:
        n_terms = len(model.terms)
    except Exception:
        n_terms = len(labels)

    for i in range(n_terms):
        label = labels[i] if i < len(labels) else f"term_{i}"
        pv = "NA"
        ed = "NA"
        try:
            if pvals is not None and i < len(pvals):
                pv = f"{pvals[i]:.4g}"
        except Exception:
            pv = "NA"
        try:
            if edof is not None and i < len(edof):
                ed = f"{edof[i]:.3f}"
        except Exception:
            ed = "NA"
        print(f"  {label:<28} edof={ed:<8} p≈{pv}")

    # Plots
    if args.plots:
        _ensure_outdir(args.outdir)
        resid = y - yhat
        _plot_basic(args.outdir, y, yhat, resid)
        _plot_partials(args.outdir, model, labels)

if __name__ == "__main__":
    main()
