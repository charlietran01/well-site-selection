# Raw data

| File | Source | In this repo? |
|---|---|---|
| `usgs_earthquakes_us_2022_m2.5.csv` | USGS ANSS Comprehensive Catalog (ComCat): U.S. earthquakes of magnitude 2.5+, 1 Jan 2022 to 1 Jan 2023. Public domain. | Yes |
| `tx_nm_counties.geojson` | Texas and New Mexico county outlines from US Census boundaries (via the plotly/datasets GeoJSON). Public domain. | Yes |
| `production_workbook.xlsx` | Well header, production tests, annual production and normalized first-12-month volumes, exported from S&P Global (IHS Markit) Enerdeq through a University of Houston license. | **No, licensed** |
| `Completion.xlsx` | Completion intervals (formation, top and base measured depth), same source. | **No, licensed** |

The two S&P Global exports cannot be redistributed, so they and everything derived from them at the
well level (`data/processed/`) are excluded by `.gitignore`. To rerun the pipeline, place your own
exports with the same sheet and column names in this folder. Columns used:

- `production_workbook.xlsx` sheet **Production Well**: Entity, Entity Type, API, Surface Latitude,
  Surface Longitude, Hole Direction, Primary Product, Play Name, Date Completion
- `production_workbook.xlsx` sheet **IP-Cum-Norm Values**: Entity, Norm 1 yr - Oil, Norm 1 yr - Gas,
  Norm 1 yr - Water, Norm 1 yr - Num of Mos
- `Completion.xlsx`: UWI, Number, Formation Top Name, Depth Top, Depth Base

Public alternatives: Texas Railroad Commission production data (reported by lease, not well), New
Mexico OCD well files, and the USGS data release *IHS Markit Oil and Gas Data for the Permian Basin,
2000-2019* (Ball et al., 2020).
