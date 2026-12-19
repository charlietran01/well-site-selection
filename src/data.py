"""Build the analysis tables from the raw exports.

Wells: horizontal wells in the Permian Basin completed 2021-2022 with a full first 12 months of
production. Target: first-12-month production in barrels of oil equivalent (BOE = oil + gas / 6).
Earthquakes: USGS ComCat events of magnitude 2.5 or more during 2022.
"""
import json

import numpy as np
import pandas as pd

from . import config as C

# Features that are known before a well is drilled (location, target zone, design)
NUMERIC = ["lat", "lon", "lateral_ft", "depth_top_ft", "completion_year"]
CATEGORICAL = ["play", "formation"]


def _num(s):
    return pd.to_numeric(s, errors="coerce")


def load_wells() -> pd.DataFrame:
    book = pd.read_excel(C.PRODUCTION_WORKBOOK, sheet_name=None, dtype=str)
    # One production entity per well. Lease-level entities mix several wells, so they are dropped.
    wells = book["Production Well"]
    wells = wells[wells["Entity Type"].isin(["WELL", "ALLOCATED"])].drop_duplicates("Entity")
    norm = book["IP-Cum-Norm Values"].drop_duplicates("Entity")
    comp = pd.read_excel(C.COMPLETION_WORKBOOK, dtype=str)
    comp = comp[comp["Number"] == "1"].drop_duplicates("UWI")   # first (primary) completion

    d = (wells.merge(norm[["Entity", "Norm 1 yr - Oil", "Norm 1 yr - Gas", "Norm 1 yr - Water",
                           "Norm 1 yr - Num of Mos"]], on="Entity", how="left")
              .merge(comp[["UWI", "Formation Top Name", "Depth Top", "Depth Base"]],
                     left_on="API", right_on="UWI", how="left"))

    out = pd.DataFrame({
        "api": d["API"],
        "lat": _num(d["Surface Latitude"]),
        "lon": _num(d["Surface Longitude"]),
        "state": d["API"].str[:2].map({"42": "TX", "30": "NM"}),
        "hole_direction": d["Hole Direction"],
        "primary_product": d["Primary Product"],
        "play": d["Play Name"],
        "formation": d["Formation Top Name"],
        "completion_date": pd.to_datetime(d["Date Completion"], errors="coerce"),
        "depth_top_ft": _num(d["Depth Top"]),
        "depth_base_ft": _num(d["Depth Base"]),
        "oil_12m_bbl": _num(d["Norm 1 yr - Oil"]),
        "gas_12m_mcf": _num(d["Norm 1 yr - Gas"]),
        "water_12m_bbl": _num(d["Norm 1 yr - Water"]),
        "months": _num(d["Norm 1 yr - Num of Mos"]),
    })
    out["completion_year"] = out["completion_date"].dt.year
    # Gross completed interval, a close proxy for lateral length in a horizontal well
    out["lateral_ft"] = out["depth_base_ft"] - out["depth_top_ft"]
    out["boe_12m"] = out["oil_12m_bbl"] + out["gas_12m_mcf"] / 6
    return out.drop_duplicates("api").reset_index(drop=True)


def filter_study_wells(w: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Apply the study filters one at a time and record how many wells each removes."""
    steps = [
        ("Wells in the export (one record per API number)", np.ones(len(w), bool)),
        ("Inside the Permian Basin study area",
         w.lat.between(*C.LAT_RANGE) & w.lon.between(*C.LON_RANGE)),
        ("Horizontal", w.hole_direction.eq("HORIZONTAL")),
        ("Completed 2021-2022", w.completion_year.between(2021, 2022)),
        ("Full first 12 months of production", w.months.eq(12) & w.boe_12m.gt(0)),
        ("Completed interval 2,000-16,000 ft", w.lateral_ft.between(2_000, 16_000)),
    ]
    keep = np.ones(len(w), bool)
    log = []
    for name, mask in steps:
        keep &= np.asarray(mask)
        log.append({"step": name, "wells": int(keep.sum())})
    d = w[keep].copy()

    # Group rare plays and formations so every category has enough wells to learn from
    for col, minimum in [("play", 30), ("formation", 30)]:
        counts = d[col].value_counts()
        d[col] = d[col].where(d[col].map(counts).fillna(0) >= minimum, "OTHER").fillna("OTHER")
    return d.reset_index(drop=True), pd.DataFrame(log)


def load_earthquakes() -> pd.DataFrame:
    q = pd.read_csv(C.EARTHQUAKES, parse_dates=["time"])
    q = q[q["type"].eq("earthquake")
          & q.latitude.between(C.LAT_RANGE[0] - 0.5, C.LAT_RANGE[1] + 0.5)
          & q.longitude.between(C.LON_RANGE[0] - 0.5, C.LON_RANGE[1] + 0.5)]
    return q.rename(columns={"latitude": "lat", "longitude": "lon"})[
        ["time", "lat", "lon", "depth", "mag", "magType", "place", "net"]].reset_index(drop=True)


def load_counties():
    import geopandas as gpd
    return gpd.read_file(C.COUNTIES)


def make_county_file(us_counties_geojson):
    """One-off helper: keep only Texas and New Mexico counties from a US county GeoJSON."""
    with open(us_counties_geojson) as f:
        g = json.load(f)
    g["features"] = [ft for ft in g["features"] if ft["id"][:2] in ("48", "35")]
    with open(C.COUNTIES, "w") as f:
        json.dump(g, f)
