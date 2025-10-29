#!/usr/bin/env python3
# gam.py — GAM with linear terms, smooth terms, optional 2D spatial smooth + PH basemap
#
# Example:
#   py gam.py --csv province.csv --response pov_rate_2018 ^
#     --linear thresh_2015 thresh_2018 pov_rate_2015 poor_pop_2015k ^
#     --family gamma --plots --outdir figs_gam ^
#     --geo "geoBoundaries-PHL-ADM1.geojson" --geo-key shapeName ^
#     --map-outdir maps_gam --region-col region --weight-col= --geo-simplify 0.005
#
# Requirements: pandas numpy statsmodels scikit-learn matplotlib pygam geopandas

import argparse, os
os.environ.setdefault("OGR_GEOJSON_MAX_OBJ_SIZE", "0")  # allow large GeoJSONs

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
        mse = mean_squared_error(y_te, pred)
        rmses.append(float(np.sqrt(mse)))
        maes.append(float(mean_absolute_error(y_te, pred)))
    return float(np.mean(rmses)), float(np.mean(maes))

def _build_terms(n_linear, n_smooth, has_coords):
    """Build a proper pygam TermList via '+' in the SAME order as X."""
    terms = None
    col_idx = 0
    for _ in range(n_linear):
        terms = l(col_idx) if terms is None else (terms + l(col_idx))
        col_idx += 1
    for _ in range(n_smooth):
        terms = s(col_idx) if terms is None else (terms + s(col_idx))
        col_idx += 1
    if has_coords:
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
    lo = float(min(np.min(y), np.min(yhat))); hi = float(max(np.max(y), np.max(yhat)))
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
            pass

# ---- Basemap helper (with PSA→shapeName mapper, outline-first, simplify, match report) ----
def _map_regions(df, value_col, region_col, geo_path, out_png,
                 weight_col="poor_pop_2018k", geo_key="", simplify_tol=0.0):
    try:
        import geopandas as gpd
        import matplotlib.pyplot as plt
    except Exception as e:
        print(f"[map] Skipping map (need geopandas). Error: {e}")
        return

    # Read geo (pyogrio default, fallback to fiona)
    try:
        gdf = gpd.read_file(geo_path)
    except Exception as e1:
        try:
            gdf = gpd.read_file(geo_path, engine="fiona")
        except Exception as e2:
            print(f"[map] Failed to read {geo_path} via pyogrio ({e1}) and fiona ({e2})")
            return

    # Pick the region-name column
    if geo_key and geo_key in gdf.columns:
        key = geo_key
    else:
        candidates = ["shapeName","ADM1_EN","NAME_1","REGION","Region","NAME","name"]
        key = next((c for c in candidates if c in gdf.columns), None)
    if key is None:
        print(f"[map] Could not find region name field in {list(gdf.columns)}")
        return

    # --- Normalize + map names: CSV (PSA labels) -> GeoJSON (shapeName) ---
    def norm_basic(s: str) -> str:
        s = str(s)
        for ch in ["\u2013", "\u2014"]:  # en/em dashes → hyphen
            s = s.replace(ch, "-")
        s = s.replace("*", "").strip().lower()
        s = " ".join(s.split())  # collapse spaces
        return s

    # PSA long labels → geoBoundaries shapeName (lowercased)
    psa_to_shape = {
        "national capital region (ncr)": "ncr",
        "cordillera administrative region (car)": "car",
        "region i (ilocos region)": "ilocos region",
        "region ii (cagayan valley)": "cagayan valley",
        "region iii (central luzon)": "central luzon",
        "region iv-a (calabarzon)": "calabarzon",
        "mimaropa region": "mimaropa",
        "region v (bicol region)": "bicol region",
        "region vi (western visayas)": "western visayas",
        "region vii (central visayas)": "central visayas",
        "region viii (eastern visayas)": "eastern visayas",
        "region ix (zamboanga peninsula)": "zamboanga peninsula",
        "region x (northern mindanao)": "northern mindanao",
        "region xi (davao region)": "davao region",
        "region xii (soccsksargen)": "soccsksargen",
        "region xiii (caraga)": "caraga",
        "autonomous region in muslim mindanao (armm)": "armm",
    }

    def norm_csv_to_shape(s: str) -> str:
        b = norm_basic(s)
        return psa_to_shape.get(b, b)

    # Build join keys
    gdf["_join_key"] = gdf[key].map(lambda v: norm_basic(v))
    dd = df.copy()
    dd["_join_key"] = dd[region_col].map(lambda v: norm_csv_to_shape(v))

    # Aggregate CSV to region (weighted or simple mean)
    if weight_col and (weight_col in dd.columns):
        sub = dd[["_join_key", value_col, weight_col]].copy()
        sub[value_col]  = pd.to_numeric(sub[value_col],  errors="coerce")
        sub[weight_col] = pd.to_numeric(sub[weight_col], errors="coerce")
        sub = sub.dropna()
        if len(sub) == 0:
            print("[map] No valid rows for weighted mean; falling back to simple mean.")
            reg = dd[["_join_key", value_col]].dropna().groupby("_join_key", as_index=False).mean(numeric_only=True)
        else:
            agg = (sub.assign(wy=sub[value_col]*sub[weight_col])
                      .groupby("_join_key", as_index=False)
                      .agg(total_wy=("wy","sum"), total_w=(weight_col,"sum")))
            agg[value_col] = agg["total_wy"]/agg["total_w"]
            reg = agg[["_join_key", value_col]]
    else:
        reg = dd[["_join_key", value_col]].dropna().groupby("_join_key", as_index=False).mean(numeric_only=True)

    # Merge to geometry
    mg = gdf.merge(reg, on="_join_key", how="left")

    # Match report
    matched = mg[value_col].notna().sum()
    total = len(mg)
    print(f"[map] Matched {matched}/{total} regions.")
    # Save unmatched list for debugging
    try:
        unmatched = mg.loc[mg[value_col].isna(), [key]].drop_duplicates()
        if len(unmatched):
            base = os.path.splitext(out_png)[0]
            unmatched.to_csv(base + "_unmatched.csv", index=False)
            print(f"[map] Wrote unmatched list: {base}_unmatched.csv")
    except Exception:
        pass

    # Simplify geometry (optional)
    if simplify_tol and hasattr(mg, "geometry"):
        try:
            mg["geometry"] = mg.geometry.simplify(simplify_tol, preserve_topology=True)
        except Exception:
            pass

    # Always draw outline first
    ax = mg.plot(edgecolor="black", linewidth=0.4, facecolor="none")
    # Overlay filled polygons where data exists
    has_val = mg.dropna(subset=[value_col])
    if len(has_val):
        has_val.plot(ax=ax, column=value_col, legend=True,
                     edgecolor="black", linewidth=0.3, cmap="viridis")

    ax.set_axis_off()
    ax.set_title(f"Philippines — {value_col} by Region", pad=8)
    fig = ax.get_figure()
    fig.tight_layout()
    fig.savefig(out_png, dpi=180)
    plt.close(fig)
    print(f"[map] Saved {out_png}")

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
    # Mapping / output args
    ap.add_argument("--geo", default="", help="Path to PH Admin-1 GeoJSON/GPKG to render basemap")
    ap.add_argument("--geo-key", default="", help="Region field in GeoJSON (e.g., shapeName)")
    ap.add_argument("--region-col", default="region", help="Region name column in CSV")
    ap.add_argument("--weight-col", default="poor_pop_2018k", help="Weight column for region mean ('' for simple mean)")
    ap.add_argument("--map-outdir", default="maps_gam", help="Output folder for choropleths")
    ap.add_argument("--geo-simplify", type=float, default=0.0, help="Simplify tolerance for GeoJSON geometries")
    ap.add_argument("--save-preds", default="", help="Optional: write CSV with fitted values (yhat_gam)")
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

    # Model statistics (AIC/BIC/GCV/UBRE)
    stats = getattr(model, "statistics_", {}) or {}
    aic  = stats.get("AIC", np.nan)
    gcv  = stats.get("GCV", None)
    ubre = stats.get("UBRE", None)
    edof = stats.get("edof", None)
    def _total_edof(ed):
        try: return float(np.sum(ed))
        except Exception:
            try: return float(ed)
            except Exception: return np.nan
    k_eff = _total_edof(edof)
    n = float(len(y))
    bic = aic + (np.log(n) - 2.0) * k_eff if np.isfinite(aic) and np.isfinite(k_eff) and n > 0 else np.nan

    # Console report
    print("\n================ GAM RESULTS ================")
    print(f"Family: {fam_label}")
    print(f"In-sample R²-like: {r2_like:.4f}")
    print(f"AIC: {aic:.3f}" if np.isfinite(aic) else "AIC: NA")
    print(f"BIC: {bic:.3f}" if np.isfinite(bic) else "BIC: NA")
    if gcv is not None:  print(f"GCV: {gcv:.5f}")
    if ubre is not None: print(f"UBRE: {ubre:.5f}")
    print(f"5-fold CV RMSE: {rmse:.4f}")
    print(f"5-fold CV MAE : {mae:.4f}")

    # Safe Terms report
    print("\nTerms:")
    pvals = stats.get("p_values", None)
    try: n_terms = len(model.terms)
    except Exception: n_terms = len(labels)
    for i in range(n_terms):
        label = labels[i] if i < len(labels) else f"term_{i}"
        pv = "NA"
        try:
            if pvals is not None and i < len(pvals):
                pv = f"{pvals[i]:.4g}"
        except Exception: pass
        ed = "NA"
        try:
            if edof is not None and i < len(edof):
                ed = f"{edof[i]:.3f}"
        except Exception: pass
        print(f"  {label:<28} edof={ed:<8} p≈{pv}")

    # Plots
    if args.plots:
        _ensure_outdir(args.outdir)
        resid = y - yhat
        _plot_basic(args.outdir, y, yhat, resid)
        _plot_partials(args.outdir, model, labels)

    # Save predictions (optional)
    if args.save_preds:
        out_df = df2.copy()
        out_df["yhat_gam"] = yhat
        out_df.to_csv(args.save_preds, index=False)
        print(f"Saved predictions to {args.save_preds}")

    # Maps
    if args.geo:
        _ensure_outdir(args.map_outdir)
        # Observed map
        _map_regions(
            df2, args.response, args.region_col, args.geo,
            os.path.join(args.map_outdir, f"gam_obs_{args.response}.png"),
            weight_col=(args.weight_col if args.weight_col else None),
            geo_key=args.geo_key,
            simplify_tol=args.geo_simplify
        )
        # Predicted map
        temp = df2.copy()
        temp["yhat_gam"] = yhat
        _map_regions(
            temp, "yhat_gam", args.region_col, args.geo,
            os.path.join(args.map_outdir, f"gam_pred_{args.response}.png"),
            weight_col=(args.weight_col if args.weight_col else None),
            geo_key=args.geo_key,
            simplify_tol=args.geo_simplify
        )

if __name__ == "__main__":
    main()
