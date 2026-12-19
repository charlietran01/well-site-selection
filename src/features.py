"""Spatial helpers: projection, earthquake-hazard features, and spatial cross-validation blocks."""
import numpy as np
import pandas as pd
from pyproj import Transformer
from scipy.spatial import cKDTree

from . import config as C

_to_xy = Transformer.from_crs("EPSG:4326", C.CRS_EQUAL_AREA, always_xy=True)
_to_lonlat = Transformer.from_crs(C.CRS_EQUAL_AREA, "EPSG:4326", always_xy=True)


def project_km(lon, lat):
    x, y = _to_xy.transform(np.asarray(lon), np.asarray(lat))
    return np.column_stack([x, y]) / 1000.0


def unproject_km(xy_km):
    lon, lat = _to_lonlat.transform(xy_km[:, 0] * 1000.0, xy_km[:, 1] * 1000.0)
    return np.asarray(lon), np.asarray(lat)


def quake_features(points_km, quakes: pd.DataFrame) -> pd.DataFrame:
    """Earthquake exposure at each point.

    rate_per_100km2: Gaussian-kernel density of M>=2.5 events in 2022 (events per 100 km^2 per year),
        bandwidth config.KERNEL_KM. A smooth version of "how many felt-size quakes happen around here".
    n_within_10km: raw count of M>=2.5 events within 10 km.
    max_mag_25km: largest magnitude within 25 km (0 if none).
    dist_m35_km: distance to the nearest M>=3.5 event.
    """
    q_km = project_km(quakes.lon, quakes.lat)
    tree = cKDTree(q_km)
    h = C.KERNEL_KM

    rate = np.zeros(len(points_km))
    for i, idx in enumerate(tree.query_ball_point(points_km, r=4 * h)):
        if idx:
            d2 = ((q_km[idx] - points_km[i]) ** 2).sum(1)
            rate[i] = np.exp(-d2 / (2 * h * h)).sum() / (2 * np.pi * h * h) * 100.0

    n10 = np.array([len(i) for i in tree.query_ball_point(points_km, r=10)])
    mags = quakes.mag.to_numpy()
    max25 = np.array([mags[i].max() if i else 0.0 for i in tree.query_ball_point(points_km, r=25)])

    big = quakes.mag.to_numpy() >= 3.5
    d35, _ = cKDTree(q_km[big]).query(points_km)
    return pd.DataFrame({"rate_per_100km2": rate, "n_within_10km": n10,
                         "max_mag_25km": max25, "dist_m35_km": d35})


def spatial_blocks(points_km, block_km=C.BLOCK_KM):
    """Assign each point to a square block; blocks are the groups for spatial cross-validation."""
    ij = np.floor(points_km / block_km).astype(int)
    return pd.Series([f"{a}_{b}" for a, b in ij]).astype("category").cat.codes.to_numpy()
