---
title: "Where to Drill Next: Balancing Well Productivity and Induced-Earthquake Exposure in the Permian Basin"
author: "Charlie Tran"
date: "December 2026"
geometry: margin=1in
fontsize: 11pt
colorlinks: true
abstract: |
  Operators choose well locations mostly for expected production, but the Permian Basin's most
  productive acreage overlaps its most active induced-earthquake zones. Using 4,415 horizontal wells
  completed in 2021-2022 and the USGS catalog of 805 magnitude 2.5+ earthquakes in and near the basin
  during 2022, I predict a well's first-12-month production from information available before
  drilling, then score 1,439 candidate 5 km sites on predicted production and local earthquake rate.
  Under spatial cross-validation, which holds out whole 25 km blocks, a random forest explains 37% of
  the variance in log production (baseline: 18%). Random cross-validation reports 62% for the same
  model, which overstates how well it predicts in new areas. In the Delaware Basin, median production
  rises from about 231,000 BOE where earthquakes are rare to 411,000 BOE in the most active areas.
  47 of the 50 sites with the highest predicted production fail a simple earthquake screen;
  the best 50 sites that pass it give up about 15% of predicted production while cutting the local
  earthquake rate by a factor of about 38.
---

# 1. Problem

Hydraulic fracturing and the disposal of produced water have made West Texas and southeastern New
Mexico the largest oil-producing region in the United States, and also one of its most seismically
active. Most felt earthquakes in the basin are linked to saltwater disposal rather than to fracturing
itself, and Texas regulators now manage disposal in designated seismic response areas. For a company
choosing where to drill, that creates a practical question: **how much expected production does it
cost to stay away from the areas where earthquakes concentrate?**

Answering it takes two pieces:

1. A model that predicts how productive a well would be at a location, using only what is known
   before the well is drilled, and that is tested honestly on areas it has not seen.
2. A measure of earthquake exposure at the same location, and a way to compare sites on both.

This project rebuilds and extends a University of Houston team capstone (Barretto, Bradshaw, Mares
and Tran, 2024), which combined the same production and earthquake sources. The analysis, code and
evaluation here are new.

# 2. Data

**Wells.** Well headers, completion intervals and normalized first-12-month production volumes come
from S&P Global (IHS Markit) exports obtained through a University of Houston license. They cannot be
redistributed, so the repository contains the code and results but not the raw well data.

**Earthquakes.** The USGS ANSS Comprehensive Catalog lists 805 earthquakes of magnitude 2.5 or more
in and around the study area during 2022, including 60 of M3.5+ and 21 of M4.0+. The largest were an
M5.4 near Coalson Draw (16 November) and an M5.2 near Range Hill (16 December), both in Texas.

**Study wells.** Table 1 shows the filters. The target is production in a well's first 12 producing
months, in barrels of oil equivalent (BOE = oil + gas / 6). The median well produced about 208,000
BOE from a completed interval of about 10,000 ft.

| Filter | Wells remaining |
|---|---:|
| Wells in the export (one record per API number) | 6,708 |
| Inside the Permian Basin study area (30.5-34.0°N, 105.0-100.5°W) | 5,768 |
| Horizontal | 5,225 |
| Completed 2021-2022 | 4,911 |
| Full first 12 months of production reported | 4,652 |
| Completed interval 2,000-16,000 ft | 4,415 |

Table: Study-well filters.

![Study wells colored by first-12-month production, with 2022 earthquakes (circle size grows with magnitude).](../figures/well_map.png){width=88%}

# 3. Methods

## 3.1 Predicting productivity before drilling

Each model predicts log first-12-month BOE from six inputs known when a location is chosen: surface
latitude and longitude, play, target formation, completed-interval length (a proxy for lateral
length), depth to the top of the completed interval, and completion year. Initial-potential tests and
early production are excluded on purpose; they are measured after drilling and would leak the answer.

I compared a play-median baseline (what a type curve gives), ridge regression, k-nearest neighbours
on location alone, a random forest, gradient boosting (LightGBM) and a multilayer perceptron.

**Spatial cross-validation.** Neighbouring wells share geology, so a randomly held-out well usually
has a nearly identical neighbour in the training set. Random cross-validation therefore measures
interpolation between known wells, not prediction at a new site. I assign every well to a 25 km
square block and hold out whole blocks in 5-fold grouped cross-validation, alongside ordinary random
5-fold cross-validation for comparison.

## 3.2 Earthquake exposure

At any point, the **earthquake rate** is a Gaussian-kernel density (10 km bandwidth) of the 2022
M2.5+ events, in events per 100 km² per year. I also record the distance to the nearest M3.5+
event.

## 3.3 Scoring candidate sites

The basin is divided into 5 km cells. A cell is scored only if at least five study wells lie within
10 km of its center, so every prediction is an interpolation inside drilled acreage. Each cell gets a
*standard well*: the most common play and formation and the median depth of its neighbours, with a
10,000 ft lateral completed in 2022. Its predicted production is the mean of the five random-forest
models fitted in spatial cross-validation; their spread is a rough uncertainty.

Two selection rules are compared:

* **Production only**: the 50 cells with the highest predicted production.
* **Screened**: the same ranking after removing cells whose earthquake rate is above the 75th
  percentile of candidate cells (0.52 per 100 km² per year) or that had an M3.5+ event within 10 km.

I also trace the Pareto front: cells that no other cell beats on both production and earthquake rate.

# 4. Results

## 4.1 Random cross-validation overstates accuracy

| Model | Random CV R² | Spatial CV R² | Spatial median abs. error |
|---|---:|---:|---:|
| Play median (baseline) | 0.19 | 0.18 | 31% |
| Ridge regression | 0.40 | 0.36 | 25% |
| k-nearest neighbours (location only) | 0.46 | 0.16 | 29% |
| **Random forest** | **0.62** | **0.37** | **25%** |
| Gradient boosting (LightGBM) | 0.61 | 0.32 | 26% |
| Neural network (MLP) | 0.44 | 0.29 | 26% |

Table: Held-out accuracy on log first-12-month BOE. Median absolute error is on the BOE scale.

![R² under random and spatial cross-validation.](../figures/cv_comparison.png){width=85%}

The random forest is the best model under both schemes, but its R² falls from 0.62 to 0.37 once
whole areas are held out. The nearest-neighbour model shows the effect most clearly: it does well
when a held-out well's neighbours are in the training set (0.46) and barely beats the baseline when
they are not (0.16). Flexible models mostly learn *local* productivity, which is real but does not
transfer to unseen acreage. The neural network trails the tree models at this data size; it might
close the gap with more wells and richer geological inputs.

![Permutation importance on held-out blocks.](../figures/feature_importance.png){width=75%}

Location carries the most information, followed by depth and completed-interval length, which is the
main design lever an operator controls. Play and formation add little once location and depth are
known, because they are largely determined by them.

## 4.2 Productivity and seismicity overlap in the Delaware Basin

![Median production by local earthquake rate, by basin.](../figures/productivity_vs_seismicity.png){width=82%}

In the Delaware Basin, median first-12-month production climbs from about 231,000 BOE where the
earthquake rate is below 0.05 per 100 km² to about 411,000 BOE where it is above 3. In the Midland
Basin production barely changes with exposure (184,000 to 200,000 BOE). This is a spatial overlap, not
evidence that drilling a well causes earthquakes near it: the southern Delaware Basin is both the most
prolific Wolfcamp acreage and the area of heaviest produced-water disposal.

## 4.3 What an earthquake screen costs

![Top 50 candidate sites without and with the earthquake screen.](../figures/site_selection_map.png){width=100%}

Of the 50 cells with the highest predicted production, **47 fail the screen**; they cluster along the
active zone in the southern Delaware Basin, and 12 lie within 10 km of an M3.5+ event. The best 50
cells that pass sit slightly to the north and east in the same Wolfcamp Delaware play. Their median
predicted production is 370,000 BOE against 438,000 BOE for the unscreened picks, **about 15% lower**,
while their median earthquake rate is 0.20 per 100 km² against 7.4, **about 38 times lower**. The
spread across the five fold models is about 6-7% of predicted production for both sets, smaller
than the gap between them.

![Predicted production against earthquake rate for all candidate cells.](../figures/pareto_front.png){width=80%}

The Pareto front shows that the trade-off is not linear: predicted production of about 375,000 BOE
is available at almost no earthquake exposure, and the last quarter or so of production requires moving into
the most active areas.

# 5. Limitations

* **Disposal is the missing variable.** Induced earthquakes in the Permian are driven mainly by
  saltwater disposal volumes and depths, which are not in this dataset. Earthquake rate is used here as
  a measure of *exposure* (regulatory, operational and reputational risk), not as something a new
  well would cause.
* **One year of earthquakes.** The 2022 catalog captures the current hotspots but not how they move.
  A longer catalog, such as TexNet's, would support time-aware risk estimates.
* **Only M2.5+.** Smaller events recorded by TexNet would sharpen the risk surface.
* **Productivity explains about a third of the variance in new areas.** Spacing, completion design
  (proppant and fluid volumes) and operator effects are not in the inputs, and are known to matter.
* **Lateral length is approximated** by the gross completed interval.
* **The screen threshold is a choice.** The 75th percentile and 10 km radius are illustrative; the
  Pareto front shows the full range of trade-offs.

# 6. Conclusion

A productivity model that is honest about new areas, combined with a simple earthquake-exposure
surface, turns well siting into an explicit trade-off. In the Permian Basin's most prolific acreage
that trade-off is real but modest: avoiding the most seismically active areas costs about 15% of
predicted first-year production at the top sites. The next steps are adding disposal-well injection
data and a multi-year earthquake catalog, then moving from screening to a forecast of earthquake
rate.

# Reproducibility

Code: `run_pipeline.py` and `src/`. With the licensed well exports in `data/raw/`, `python
run_pipeline.py` recreates every number and figure in this report in about a minute on a laptop.
Seeds are fixed (`src/config.py`).

# References

* Ball, G.P., et al. (2020). *IHS Markit Oil and Gas Data for the Permian Basin, 2000-2019.* U.S.
  Geological Survey data release.
* Roberts, D.R., et al. (2017). Cross-validation strategies for data with temporal, spatial,
  hierarchical, or phylogenetic structure. *Ecography* 40, 913-929.
* U.S. Geological Survey. ANSS Comprehensive Earthquake Catalog (ComCat).
* Railroad Commission of Texas. Seismicity Review and seismic response areas.
