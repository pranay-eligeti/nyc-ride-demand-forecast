"""Matplotlib figures shared by the experiment script and the dashboard."""
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.collections import PatchCollection  # noqa: E402
from matplotlib.patches import PathPatch  # noqa: E402
from matplotlib.path import Path as DrawPath  # noqa: E402


def zone_patch(zone):
    """One patch per zone. Holes work because their rings have opposite orientation."""
    vertices, codes = [], []
    for ring in zone["rings"]:
        vertices += ring
        codes += [DrawPath.MOVETO] + [DrawPath.LINETO] * (len(ring) - 2) + [DrawPath.CLOSEPOLY]
    return PathPatch(DrawPath(vertices, codes))


def draw_zone_map(ax, zones, values, label, cmap="YlOrRd", highlight=None, vmax=None):
    """Choropleth of values {zone_id: number} in the shapefile's projected coordinates."""
    ids = [i for i in sorted(zones) if i in values]
    collection = PatchCollection([zone_patch(zones[i]) for i in ids], cmap=cmap,
                                 edgecolor="#555555", linewidth=0.4)
    collection.set_array(np.array([values[i] for i in ids], float))
    collection.set_clim(0, vmax)
    ax.add_collection(collection)
    if highlight in zones:
        outline = zone_patch(zones[highlight])
        outline.set(fill=False, edgecolor="#1f4fd0", linewidth=2.2)
        ax.add_patch(outline)
    ax.autoscale_view()
    ax.set_aspect("equal")
    ax.set_axis_off()
    ax.figure.colorbar(collection, ax=ax, shrink=0.7, label=label)


def map_figure(zones, values, label, title, **kwargs):
    fig, ax = plt.subplots(figsize=(4.6, 7), constrained_layout=True)
    draw_zone_map(ax, zones, values, label, **kwargs)
    ax.set_title(title, fontsize=10)
    return fig


def series_figure(panels, title):
    """panels: list of (name, hours, {label: values}); 'actual' is drawn in black."""
    fig, axes = plt.subplots(len(panels), 1, figsize=(11, 2.6 * len(panels)),
                             constrained_layout=True, squeeze=False)
    for ax, (name, hours, series) in zip(axes[:, 0], panels):
        for label, values in series.items():
            style = dict(color="black", lw=1.6) if label == "actual" else dict(lw=1.0, alpha=0.85)
            ax.plot(hours, values, label=label.replace("_", " "), **style)
        ax.set_title(name, fontsize=10)
        ax.set_ylabel("pickups / hour")
        ax.grid(alpha=0.3)
    axes[0, 0].legend(ncol=4, fontsize=8)
    fig.suptitle(title)
    return fig
