"""Candidate-site grid: predicted productivity of a standard well versus earthquake exposure."""
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree

from . import config as C
from .data import CATEGORICAL, NUMERIC
from .features import project_km, quake_features, unproject_km


def candidate_cells(wells: pd.DataFrame) -> pd.DataFrame:
    """Grid cells close enough to drilled wells that a prediction is an interpolation.

    For each cell a "standard well" is described from its neighbours: the most common play and
    target formation and the median depth among wells within SUPPORT_KM, with a 10,000 ft lateral
    completed in 2022. Cells with fewer than MIN_SUPPORT_WELLS neighbours are not scored.
    """
    w_km = project_km(wells.lon, wells.lat)
    lo, hi = w_km.min(0), w_km.max(0)
    gx = np.arange(lo[0], hi[0] + C.CELL_KM, C.CELL_KM)
    gy = np.arange(lo[1], hi[1] + C.CELL_KM, C.CELL_KM)
    centers = np.array([(x, y) for x in gx for y in gy]) + C.CELL_KM / 2

    tree = cKDTree(w_km)
    neigh = tree.query_ball_point(centers, r=C.SUPPORT_KM)
    rows = []
    for c, idx in zip(centers, neigh):
        if len(idx) < C.MIN_SUPPORT_WELLS:
            continue
        nb = wells.iloc[idx]
        rows.append({"x_km": c[0], "y_km": c[1], "n_wells_10km": len(idx),
                     "play": nb["play"].mode().iat[0], "formation": nb["formation"].mode().iat[0],
                     "depth_top_ft": float(nb["depth_top_ft"].median()),
                     "observed_median_boe_10km": float(nb["boe_12m"].median())})
    cells = pd.DataFrame(rows)
    cells["lon"], cells["lat"] = unproject_km(cells[["x_km", "y_km"]].to_numpy())
    cells["lateral_ft"] = C.STANDARD_LATERAL_FT
    cells["completion_year"] = 2022
    return cells


def score_cells(cells, models, quakes):
    """Predicted 12-month BOE (mean of the cross-validation fold models) plus earthquake exposure."""
    X = cells[NUMERIC + CATEGORICAL]
    preds = np.column_stack([np.exp(m.predict(X)) for m in models])
    cells = cells.copy()
    cells["pred_boe_12m"] = preds.mean(1)
    cells["pred_spread_pct"] = preds.std(1) / preds.mean(1) * 100
    qf = quake_features(cells[["x_km", "y_km"]].to_numpy(), quakes)
    return pd.concat([cells, qf], axis=1)


def pareto_front(prod, risk):
    """Cells not beaten on both axes (higher production and lower risk)."""
    order = np.lexsort((risk, -prod))
    best_risk, keep = np.inf, np.zeros(len(prod), bool)
    for i in order:
        if risk[i] < best_risk:
            keep[i] = True
            best_risk = risk[i]
    return keep


def screen(cells, top_n=50, risk_quantile=0.75):
    """Compare picking the top-N cells on production alone with a risk-screened pick.

    Screen: exclude cells whose earthquake rate is above the given quantile of all candidate cells,
    or that had an M3.5+ event within 10 km during 2022.
    """
    cells = cells.copy()
    limit = cells["rate_per_100km2"].quantile(risk_quantile)
    cells["passes_screen"] = (cells["rate_per_100km2"] <= limit) & (cells["dist_m35_km"] > 10)
    by_prod = cells.sort_values("pred_boe_12m", ascending=False)
    top_raw = by_prod.head(top_n)
    top_screened = by_prod[by_prod["passes_screen"]].head(top_n)
    cells["rank_production_only"] = cells["pred_boe_12m"].rank(ascending=False).astype(int)
    cells["selected_production_only"] = cells.index.isin(top_raw.index)
    cells["selected_screened"] = cells.index.isin(top_screened.index)
    summary = {
        "candidate_cells": len(cells),
        "rate_limit_per_100km2": float(limit),
        "cells_passing_screen": int(cells["passes_screen"].sum()),
        "top_n": top_n,
        "top_n_failing_screen": int((~top_raw["passes_screen"]).sum()),
        "median_pred_boe_top_production_only": float(top_raw["pred_boe_12m"].median()),
        "median_pred_boe_top_screened": float(top_screened["pred_boe_12m"].median()),
        "median_rate_top_production_only": float(top_raw["rate_per_100km2"].median()),
        "median_rate_top_screened": float(top_screened["rate_per_100km2"].median()),
    }
    summary["production_cost_of_screen_pct"] = 100 * (
        1 - summary["median_pred_boe_top_screened"] / summary["median_pred_boe_top_production_only"])
    return cells, summary
