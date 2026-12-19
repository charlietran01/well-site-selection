"""Paths and study settings shared by every step of the pipeline."""
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
PROCESSED = ROOT / "data" / "processed"
RESULTS = ROOT / "results"
FIGURES = ROOT / "figures"

# Licensed well data (S&P Global / IHS exports; not redistributed, see data/raw/README.md)
PRODUCTION_WORKBOOK = RAW / "production_workbook.xlsx"
COMPLETION_WORKBOOK = RAW / "Completion.xlsx"

# Public data
EARTHQUAKES = RAW / "usgs_earthquakes_us_2022_m2.5.csv"   # USGS ComCat, public domain
COUNTIES = RAW / "tx_nm_counties.geojson"                   # US Census county outlines (TX and NM)

# Study area: the Permian Basin of West Texas and southeastern New Mexico
LAT_RANGE = (30.5, 34.0)
LON_RANGE = (-105.0, -100.5)

# Equal-area projection for distances and grids (NAD83 / Conus Albers, metres)
CRS_EQUAL_AREA = "EPSG:5070"

SEED = 0
BLOCK_KM = 25          # side of the square blocks used for spatial cross-validation
N_FOLDS = 5
CELL_KM = 5            # side of candidate-site grid cells
SUPPORT_KM = 10        # a cell is a candidate only if it has drilled wells within this radius
MIN_SUPPORT_WELLS = 5
KERNEL_KM = 10         # bandwidth of the earthquake-density kernel
STANDARD_LATERAL_FT = 10_000
