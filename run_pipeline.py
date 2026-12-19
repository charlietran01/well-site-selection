"""Run the whole study: data -> features -> cross-validated models -> site screening -> figures.

    python run_pipeline.py

Needs the licensed well exports in data/raw/ (see data/raw/README.md). Takes about 5 minutes on a
laptop CPU.
"""
import json

import numpy as np
import pandas as pd
from sklearn.model_selection import GroupKFold

from src import config as C
from src import plots
from src.data import load_counties, load_earthquakes, load_wells, filter_study_wells
from src.features import project_km, quake_features, spatial_blocks
from src.modeling import cross_validate, make_models, permutation_importance_grouped
from src.siting import candidate_cells, pareto_front, score_cells, screen
from src.data import CATEGORICAL, NUMERIC

BASIN = {"WOLFCAMP DELAWARE": "Delaware", "BONE SPRING": "Delaware", "DELAWARE": "Delaware",
         "WOLFCAMP MIDLAND": "Midland", "SPRABERRY": "Midland"}


def main():
    for p in (C.PROCESSED, C.RESULTS, C.FIGURES):
        p.mkdir(parents=True, exist_ok=True)

    print("1. Data")
    wells, filter_log = filter_study_wells(load_wells())
    quakes = load_earthquakes()
    counties = load_counties()
    filter_log.to_csv(C.RESULTS / "well_filters.csv", index=False)
    print(filter_log.to_string(index=False))
    print(f"   earthquakes in/near study area: {len(quakes)}")

    w_km = project_km(wells.lon, wells.lat)
    wells = pd.concat([wells, quake_features(w_km, quakes)], axis=1)
    wells["basin"] = wells["play"].map(BASIN).fillna("Other")
    wells.to_parquet(C.PROCESSED / "wells.parquet")   # derived from licensed data: not committed
    blocks = spatial_blocks(w_km)

    print("2. Cross-validated productivity models")
    cv, oof = cross_validate(wells, blocks)
    cv.to_csv(C.RESULTS / "cv_metrics.csv", index=False)
    # The model used from here on is the one with the best spatial-CV R^2
    BEST = cv[cv.cv == "spatial"].sort_values("r2_log").iloc[-1]["model"]

    print(f"3. Feature importance on held-out blocks ({BEST})")
    X = wells[NUMERIC + CATEGORICAL]
    y = np.log(wells["boe_12m"].to_numpy())
    fold_models, imps = [], []
    for tr, te in GroupKFold(C.N_FOLDS).split(X, groups=blocks):
        m = make_models()[BEST].fit(X.iloc[tr], y[tr])
        fold_models.append(m)
        imps.append(permutation_importance_grouped(m, wells.iloc[te]))
    imp = pd.concat(imps).groupby("feature", as_index=False).agg(r2_drop=("r2_drop", "mean"),
                                                                  sd=("r2_drop", "std"))
    imp.to_csv(C.RESULTS / "feature_importance.csv", index=False)

    print("4. Productivity vs earthquake exposure")
    trade = (wells.groupby("basin")
             .agg(wells=("api", "size"), median_boe_12m=("boe_12m", "median"),
                  median_rate=("rate_per_100km2", "median"),
                  share_m35_within_10km=("dist_m35_km", lambda s: float((s <= 10).mean())))
             .reset_index())
    rho = wells[["boe_12m", "rate_per_100km2"]].corr("spearman").iloc[0, 1]
    trade.to_csv(C.RESULTS / "basin_tradeoff.csv", index=False)
    print(trade.to_string(index=False))

    print("5. Candidate sites")
    cells = score_cells(candidate_cells(wells), fold_models, quakes)
    cells["pareto"] = pareto_front(cells.pred_boe_12m.to_numpy(), cells.rate_per_100km2.to_numpy())
    cells, summary = screen(cells)
    # Published table: model outputs and public-data features only (no observed well volumes)
    cells.drop(columns=["observed_median_boe_10km"]).to_csv(C.RESULTS / "candidate_sites.csv",
                                                             index=False)
    summary.update({
        "wells": len(wells), "earthquakes": len(quakes),
        "spearman_boe_vs_quake_rate": float(rho),
        "pareto_cells": int(cells.pareto.sum()), "site_model": BEST,
    })
    with open(C.RESULTS / "site_summary.json", "w") as f:
        json.dump(summary, f, indent=2)
    print(json.dumps(summary, indent=2))

    print("6. Figures")
    bounds = (C.LON_RANGE[0], C.LON_RANGE[1], C.LAT_RANGE[0], C.LAT_RANGE[1])
    plots.well_map(wells, quakes, counties, bounds, C.FIGURES / "well_map.png")
    plots.cv_comparison(cv, C.FIGURES / "cv_comparison.png")
    plots.importance(imp, C.FIGURES / "feature_importance.png", BEST.lower())
    plots.tradeoff(wells, C.FIGURES / "productivity_vs_seismicity.png")
    plots.site_map(cells, quakes, counties, bounds, C.FIGURES / "site_selection_map.png")
    plots.pareto(cells, C.FIGURES / "pareto_front.png")
    print("done")


if __name__ == "__main__":
    main()
