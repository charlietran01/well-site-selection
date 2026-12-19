"""Figures. Static PNGs, light background, one-hue sequential ramps."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LinearSegmentedColormap

BLUE = LinearSegmentedColormap.from_list(
    "blue", ["#cce3fd", "#84b9f3", "#338ced", "#2370cd", "#1757ac", "#0e3d7e"])
SERIES = {"blue": "#257de0", "orange": "#f47230", "aqua": "#00b894"}
TEXT, TEXT2, GRID = "#191919", "#666666", "#e6e6e6"

plt.rcParams.update({
    "figure.dpi": 150, "savefig.dpi": 200, "savefig.bbox": "tight", "font.size": 10,
    "axes.edgecolor": "#bbbbbb", "axes.labelcolor": TEXT, "axes.titlesize": 12,
    "axes.titleweight": "bold", "axes.titlelocation": "left", "text.color": TEXT,
    "xtick.color": TEXT2, "ytick.color": TEXT2, "axes.grid": True, "grid.color": GRID,
    "axes.spines.top": False, "axes.spines.right": False, "legend.frameon": False,
})


def _basemap(ax, counties, bounds):
    counties.boundary.plot(ax=ax, color="#d0d0d0", linewidth=0.4, zorder=0)
    ax.set_xlim(bounds[0], bounds[1])
    ax.set_ylim(bounds[2], bounds[3])
    ax.set_aspect(1 / np.cos(np.deg2rad(np.mean(bounds[2:]))))
    ax.grid(False)
    ax.set_xticks(np.arange(np.ceil(bounds[0]), bounds[1] + 0.01, 1.0))
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")


def _quakes(ax, quakes, label=True):
    s = 4 * (quakes["mag"] - 2.0) ** 2.5
    ax.scatter(quakes.lon, quakes.lat, s=s, facecolor="none", edgecolor=SERIES["orange"],
               linewidth=0.8, alpha=0.85, zorder=3, label="M2.5+ earthquake, 2022" if label else None)


def well_map(wells, quakes, counties, bounds, path):
    fig, ax = plt.subplots(figsize=(8.5, 7))
    _basemap(ax, counties, bounds)
    sc = ax.scatter(wells.lon, wells.lat, c=wells.boe_12m / 1000, cmap=BLUE, s=5,
                    vmin=50, vmax=450, zorder=2, linewidth=0)
    _quakes(ax, quakes)
    big = quakes.nlargest(1, "mag").iloc[0]
    ax.annotate(f"M{big.mag:.1f}, {big.time:%b %Y}", (big.lon, big.lat), xytext=(-10, -45),
                textcoords="offset points", fontsize=8, color=TEXT2,
                arrowprops=dict(arrowstyle="-", color=TEXT2, lw=0.6))
    cb = fig.colorbar(sc, ax=ax, shrink=0.7, pad=0.02, extend="both")
    cb.set_label("First-12-month production (thousand BOE)")
    ax.legend(loc="upper right", fontsize=8, markerscale=1.0)
    ax.text(-104.65, 32.15, "Delaware\nBasin", fontsize=9, color=TEXT2, ha="center")
    ax.text(-101.2, 31.45, "Midland\nBasin", fontsize=9, color=TEXT2, ha="center")
    ax.set_title(f"{len(wells):,} horizontal wells (2021-22) and 2022 earthquakes, Permian Basin")
    fig.savefig(path)
    plt.close(fig)


def cv_comparison(cv, path):
    models = cv[cv.cv == "spatial"].sort_values("r2_log")["model"].tolist()
    fig, ax = plt.subplots(figsize=(8, 4.2))
    y = np.arange(len(models))
    for off, scheme, color, lab in [(0.19, "random", "#b6d5f8", "Random 5-fold CV"),
                                    (-0.19, "spatial", SERIES["blue"], "Spatial 5-fold CV (25 km blocks)")]:
        vals = cv[cv.cv == scheme].set_index("model").loc[models, "r2_log"].to_numpy()
        ax.barh(y + off, vals, height=0.36, color=color, label=lab)
        for yi, v in zip(y + off, vals):
            ax.text(max(v, 0) + 0.01, yi, f"{v:.2f}", va="center", fontsize=8, color=TEXT2)
    ax.set_yticks(y, models)
    ax.set_xlabel("R² on log first-12-month BOE (held-out wells)")
    ax.set_xlim(0, max(0.8, cv.r2_log.max() + 0.08))
    ax.grid(axis="y", visible=False)
    ax.legend(loc="lower right", fontsize=8)
    ax.set_title("Random CV overstates accuracy; spatial CV tests new areas")
    fig.savefig(path)
    plt.close(fig)


def importance(imp, path, model_name):
    imp = imp.sort_values("r2_drop")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    ax.barh(imp.feature, imp.r2_drop, xerr=imp.sd, color=SERIES["blue"], height=0.55,
            error_kw=dict(ecolor=TEXT2, lw=0.8))
    ax.set_xlabel("Drop in held-out R² when the input is shuffled")
    ax.grid(axis="y", visible=False)
    ax.set_title(f"What drives predicted productivity ({model_name}, spatial CV)")
    fig.savefig(path)
    plt.close(fig)


def tradeoff(wells, path):
    """Median productivity by earthquake-exposure band, per basin."""
    fig, ax = plt.subplots(figsize=(7.5, 4.2))
    bins = [-0.01, 0.05, 0.25, 1, 3, 100]
    labels = ["<0.05", "0.05-0.25", "0.25-1", "1-3", ">3"]
    for basin, color in [("Delaware", SERIES["orange"]), ("Midland", SERIES["blue"])]:
        d = wells[wells.basin == basin]
        g = d.groupby(np.digitize(d.rate_per_100km2, bins[1:-1]))
        med = g.boe_12m.median() / 1000
        n = g.size()
        x = med.index.to_numpy()
        ax.plot(x, med.to_numpy(), marker="o", ms=7, lw=2, color=color, label=f"{basin} Basin")
        for xi, m, k in zip(x, med, n):
            ax.text(xi, m + 6, f"n={k}", ha="center", fontsize=7, color=TEXT2)
    ax.set_xticks(range(len(labels)), labels)
    ax.set_xlabel("Earthquake rate near the well (M2.5+ per 100 km² in 2022)")
    ax.set_ylabel("Median first-12-month BOE (thousands)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("In the Delaware Basin, the best wells sit in the most active areas")
    fig.savefig(path)
    plt.close(fig)


def site_map(cells, quakes, counties, bounds, path):
    fig, axes = plt.subplots(1, 2, figsize=(14, 6.4), sharey=True)
    for ax, col, title in [(axes[0], "selected_production_only", "Top 50 sites by predicted production"),
                           (axes[1], "selected_screened", "Top 50 sites after the earthquake screen")]:
        _basemap(ax, counties, bounds)
        sc = ax.scatter(cells.lon, cells.lat, c=cells.pred_boe_12m / 1000, cmap=BLUE, s=9,
                        marker="s", vmin=100, vmax=400, linewidth=0, zorder=1)
        _quakes(ax, quakes, label=True)
        sel = cells[cells[col]]
        ax.scatter(sel.lon, sel.lat, s=34, marker="s", facecolor="none", edgecolor=TEXT,
                   linewidth=1.1, zorder=4, label="Selected 5 km cell")
        if col == "selected_screened":
            out = cells[~cells.passes_screen]
            ax.scatter(out.lon, out.lat, s=3, marker="x", color="#888888", linewidth=0.5, zorder=2,
                       label="Fails screen")
        ax.set_title(title)
        ax.legend(loc="upper right", fontsize=7.5)
    axes[1].set_ylabel("")
    cb = fig.colorbar(sc, ax=axes, shrink=0.75, pad=0.01, extend="both")
    cb.set_label("Predicted first-12-month BOE, standard 10,000 ft well (thousands)")
    fig.savefig(path)
    plt.close(fig)


def pareto(cells, path):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    x = cells.rate_per_100km2
    y = cells.pred_boe_12m / 1000
    ax.scatter(x, y, s=8, color="#b6d5f8", linewidth=0, label="Candidate cell")
    f = cells[cells.pareto].sort_values("rate_per_100km2")
    ax.plot(f.rate_per_100km2, f.pred_boe_12m / 1000, "-o", color=SERIES["blue"], ms=5, lw=2,
            label="Pareto front (no cell is both better and safer)")
    limit = cells.loc[cells.passes_screen, "rate_per_100km2"].max()
    ax.axvline(limit, color=TEXT2, lw=1, ls="--")
    ax.text(limit, y.max(), "  screen limit", fontsize=8, color=TEXT2, va="top")
    ax.set_xscale("symlog", linthresh=0.01)
    ax.set_xlim(0, x.max() * 1.3)
    ax.set_xlabel("Earthquake rate at the cell (M2.5+ per 100 km² in 2022, symlog scale)")
    ax.set_ylabel("Predicted first-12-month BOE (thousands)")
    ax.legend(fontsize=8, loc="upper left")
    ax.set_title("Production vs. earthquake exposure across candidate sites")
    fig.savefig(path)
    plt.close(fig)
