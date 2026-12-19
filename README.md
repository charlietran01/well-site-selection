# Where to Drill Next: Well Productivity vs. Induced-Earthquake Exposure in the Permian Basin

Charlie Tran · Python · geospatial machine learning

[Report (PDF)](report/report.pdf?raw=true) · [Pipeline](run_pipeline.py) · [Results](results/)

---

Operators pick well locations mainly for expected production, but in the Permian Basin the most
productive acreage overlaps the most active induced-earthquake zones. This project predicts a new
well's first-12-month production from information available **before drilling**. It then scores
candidate sites on both predicted production and local earthquake rate, to measure how much production
it costs to avoid seismically active areas.

**Data:** 4,415 horizontal wells completed in 2021-2022 (S&P Global / IHS) and 805 USGS-catalogued
earthquakes of magnitude 2.5+ during 2022.

## Key findings

- **Random cross-validation overstates accuracy.** The best model (random forest) explains 62% of the
  variance in log production under random 5-fold CV, but 37% when whole 25 km blocks are held out
  (baseline: 18%). Spatial CV is the honest test for picking sites in new areas.
- **Location, depth and completed-interval length drive productivity.** Play and formation add little
  once location and depth are known.
- **Productivity and seismicity overlap in the Delaware Basin.** Median first-year production rises
  from about 231,000 BOE where earthquakes are rare to about 411,000 BOE in the most active areas. In
  the Midland Basin it barely changes.
- **An earthquake screen costs about 15% of production.** 47 of the 50 sites with the highest
  predicted production fail a simple screen. The best 50 sites that pass give up about 15% of
  predicted production but have a local earthquake rate about 38 times lower.

<p align="center"><img src="figures/well_map.png" width="70%" alt="Wells and 2022 earthquakes"></p>
<p align="center"><img src="figures/site_selection_map.png" width="100%" alt="Top 50 sites with and without the earthquake screen"></p>

| Model | Random CV R² | Spatial CV R² | Spatial median abs. error |
|---|---:|---:|---:|
| Play median (baseline) | 0.19 | 0.18 | 31% |
| Ridge regression | 0.40 | 0.36 | 25% |
| k-nearest neighbours (location only) | 0.46 | 0.16 | 29% |
| **Random forest** | **0.62** | **0.37** | **25%** |
| Gradient boosting (LightGBM) | 0.61 | 0.32 | 26% |
| Neural network (MLP) | 0.44 | 0.29 | 26% |

R² is on log first-12-month BOE (BOE = oil + gas / 6); median absolute error is on the BOE scale.

<p align="center"><img src="figures/productivity_vs_seismicity.png" width="65%" alt="Production by earthquake rate"></p>
<p align="center"><img src="figures/pareto_front.png" width="65%" alt="Pareto front of production vs earthquake exposure"></p>

## Method

1. **Wells.** Horizontal Permian wells completed in 2021-2022 with a full first 12 months of
   production. Inputs are limited to what is known before drilling: location, play, target formation,
   completed-interval length (lateral proxy), depth and completion year. Early production and
   initial-potential tests are excluded because they would leak the answer.
2. **Models.** Play-median baseline, ridge regression, location-only k-nearest neighbours, random
   forest, LightGBM and an MLP. Each is evaluated with random 5-fold CV and with spatial 5-fold CV
   grouped by 25 km blocks.
3. **Earthquake exposure.** A Gaussian-kernel density (10 km bandwidth) of 2022 M2.5+ events in
   events per 100 km² per year, plus the distance to the nearest M3.5+ event. Distances use an
   equal-area projection (EPSG:5070).
4. **Candidate sites.** 5 km grid cells with at least five drilled wells within 10 km. Each cell is
   scored for a standard 10,000 ft well, using the ensemble of spatial-CV random forests, then ranked
   on production alone and after an earthquake screen. The Pareto front shows the full trade-off.

## Repository layout

```
run_pipeline.py        runs every step and writes results/ and figures/
src/
  config.py            paths, study area and settings
  data.py              load and filter wells; load earthquakes
  features.py          projection, earthquake-exposure features, spatial CV blocks
  modeling.py          models, random vs spatial CV, permutation importance
  siting.py            candidate grid, site scoring, Pareto front, screening
  plots.py             figures
data/raw/              public earthquake and county files; licensed well exports go here (see README)
results/               CV metrics, feature importance, basin summary, scored candidate sites
figures/               all figures in the report
report/                report.md and report.pdf
```

## Running it

```bash
pip install -r requirements.txt
python run_pipeline.py      # about 1 minute on a laptop CPU
```

The well data is licensed from S&P Global (IHS Markit) through the University of Houston and is not
included. [data/raw/README.md](data/raw/README.md) lists the exact columns needed to run the pipeline
with your own exports, and points to public alternatives. The earthquake catalog (USGS) and county
outlines (US Census) are public and included.

## Limitations

- Induced earthquakes in the Permian are driven mainly by saltwater disposal, which is not in this
  data. Earthquake rate here measures **exposure**, not something a new well would cause.
- One year (2022) of M2.5+ events; a multi-year TexNet catalog would capture how hotspots move.
- Completion design (proppant, fluid, spacing) and operator are not inputs, which caps accuracy.
- The screen threshold is illustrative; the Pareto front shows the full range of choices.

## Background

This rebuilds and extends a University of Houston data science capstone (2024) by Shinelle Barretto,
Abigail Bradshaw, Xavier Mares and Charlie Tran, which used the same data sources. The analysis, code
and evaluation in this repository are new.
