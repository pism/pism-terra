# Copyright (C) 2026 Andy Aschwanden
#
# This file is part of pism-terra.
#
# PISM-TERRA is free software; you can redistribute it and/or modify it under the
# terms of the GNU General Public License as published by the Free Software
# Foundation; either version 3 of the License, or (at your option) any later
# version.
#
# PISM-TERRA is distributed in the hope that it will be useful, but WITHOUT ANY
# WARRANTY; without even the implied warranty of MERCHANTABILITY or FITNESS
# FOR A PARTICULAR PURPOSE.  See the GNU General Public License for more
# details.
#
# You should have received a copy of the GNU General Public License
# along with PISM; if not, write to the Free Software

"""
Animate how pism-carra2-bias-correction defines the bias for one CARRA2 cell.

The animation builds the picture of one day step by step: the terrain
(CARRA2's ``orography``), the 2 m air temperature on it, the air temperature
on the pressure levels, and finally the straight line ``T = a + b z`` that
:func:`fit_to_ground` fits through the levels, carried down to the terrain.
The gap between the line at the ground and the 2 m temperature is the bias; the
last step zooms in on it.

Examples
--------
Make the animation on the S4F CARRA2 bias page::

    python docs/make_data/carra2_bias_animation.py \
        --outlines glacier_s4f_input/s4f_g.gpkg --elevation 1000 \
        -o docs/source/_static/s4f/carra2_bias_animation.gif \
        ~/storstrommen/terra/s4f_carra2_3d/carra2_daily_S4F_target_01.zarr

``--outlines`` splits the cells into those on a glacier and those off one;
``--cell`` (``on`` by default) says which to pick from, and ``--elevation``
picks the one whose terrain is closest to it. The off-glacier animation::

    python docs/make_data/carra2_bias_animation.py \
        --outlines glacier_s4f_input/s4f_g.gpkg --elevation 1000 --cell off \
        -o docs/source/_static/s4f/carra2_bias_animation_off_glacier.gif \
        ~/storstrommen/terra/s4f_carra2_3d/carra2_daily_S4F_target_01.zarr
"""

import sys
from argparse import ArgumentDefaultsHelpFormatter, ArgumentParser
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.animation import FuncAnimation, PillowWriter

from pism_terra.glacier.carra2_bias_correction import (
    DEFAULT_BELOW,
    _parse_below,
    glacier_mask,
    open_carra2,
    read_vectors,
)

sys.path.insert(0, str(Path(__file__).resolve().parent))
# pylint: disable-next=wrong-import-position,wrong-import-order
from carra2_bias_profile_figure import (  # noqa: E402
    K0,
    SEASONS,
    cell_title,
    load_cell,
    pick_cell,
    typical_day,
)

# Frames per stage: terrain, 2 m air, levels, fit, bias, zoom, hold.
STAGES = {"terrain": 18, "t2m": 18, "levels": 60, "fit": 36, "bias": 18, "zoom": 26, "hold": 40}
CAPTIONS = {
    "terrain": "1  CARRA2 terrain (orography) of the cell",
    "t2m": "2  CARRA2 2 m air temperature on that terrain",
    "levels": "3  air temperature on the pressure levels",
    "fit": "4  straight-line fit through the levels, carried down to the terrain",
    "bias": "5  bias = fit at the terrain − 2 m air temperature",
    "zoom": "5  bias = fit at the terrain − 2 m air temperature",
    "hold": "5  bias = fit at the terrain − 2 m air temperature",
}


def schedule() -> list[tuple[str, float]]:
    """
    List the frames as ``(stage, progress)``, progress running from 0 to 1 in each stage.

    Returns
    -------
    list of tuple
        One ``(stage, progress)`` per frame.
    """
    return [(stage, (i + 1) / n) for stage, n in STAGES.items() for i in range(n)]


def ease(x: float) -> float:
    """
    Smooth a progress in [0, 1] so motion starts and ends gently.

    Parameters
    ----------
    x : float
        Linear progress.

    Returns
    -------
    float
        Eased progress.
    """
    x = min(max(x, 0.0), 1.0)
    return x * x * (3.0 - 2.0 * x)


def draw_frame(ax, prof: dict, stage: str, progress: float) -> None:  # pylint: disable=too-many-locals
    """
    Draw one frame: everything up to *stage*, and *stage* itself *progress* of the way.

    Parameters
    ----------
    ax : matplotlib.axes.Axes
        Axes to draw into; cleared first.
    prof : dict
        The day's profile, as built in :func:`main`.
    stage : str
        Current stage, a key of :data:`STAGES`.
    progress : float
        Progress through the stage, 0 to 1.
    """
    order = list(STAGES)
    done = {s: order.index(s) < order.index(stage) for s in order}
    now = {s: (1.0 if done[s] else (progress if s == stage else 0.0)) for s in order}

    z, t, p, used, above = prof["z"], prof["t"], prof["p"], prof["used"], prof["above"]
    ground, t2m, t_ground, lapse, color = prof["ground"], prof["t2m"], prof["t_ground"], prof["lapse"], prof["color"]

    ax.clear()
    full_x, full_y = prof["full_xlim"], prof["full_ylim"]
    zoom_x, zoom_y = prof["zoom_xlim"], prof["zoom_ylim"]
    w = ease(now["zoom"])
    ax.set_xlim(*(np.array(full_x) * (1 - w) + np.array(zoom_x) * w))
    ax.set_ylim(*(np.array(full_y) * (1 - w) + np.array(zoom_y) * w))
    ax.set_xlabel("temperature (°C)")
    ax.set_ylabel("height (m)")
    ax.grid(alpha=0.3)

    # 1. Terrain: the ground rises into place.
    a = ease(now["terrain"])
    bottom = full_y[0] - 2000
    top = bottom + (ground - bottom) * a
    ax.axhspan(bottom, top, color="#c9b79c", alpha=0.9, zorder=0)
    ax.axhline(top, color="#6b5a43", lw=1.5, alpha=a, zorder=1)
    ax.text(
        0.02,
        0.03,
        f"terrain {ground:.0f} m",
        transform=ax.transAxes,
        va="bottom",
        fontsize=10,
        color="#4a3d2c",
        alpha=a,
    )

    # 2. 2 m air temperature: a star drops onto the ground.
    if now["t2m"] > 0:
        a = ease(now["t2m"])
        ax.plot(t2m, ground, "*", color="k", ms=8 + 10 * a, alpha=a, zorder=6)
        ax.annotate(
            f"2 m air {t2m:.1f} °C",
            (t2m, ground),
            xytext=(-14, 0),
            textcoords="offset points",
            ha="right",
            va="center",
            fontsize=10,
            alpha=a,
            bbox={"fc": "white", "ec": "none", "alpha": 0.8 * a, "pad": 1.5},
            zorder=6,
        )

    # 3. Levels, one after another from 1000 hPa up.
    if now["levels"] > 0:
        shown = now["levels"] * z.size
        for k, (zi, ti, pi, ui, ai) in enumerate(zip(z, t, p, used, above)):
            a = ease(shown - k)
            if a <= 0:
                break
            edge = color if ui else "0.6"
            ax.axhline(zi, color="0.75", lw=0.6, ls=":", alpha=a, zorder=1)
            ax.plot(ti, zi, "o", ms=8, mec=edge, mfc=edge if ai else "white", mew=1.6, alpha=a, zorder=4)
            ax.annotate(
                f"{pi:.0f} hPa",
                (ti, zi),
                xytext=(8, 0),
                textcoords="offset points",
                va="center",
                fontsize=8,
                color="0.35",
                alpha=a,
                annotation_clip=True,
            )
        ax.text(
            0.98,
            0.97,
            "filled: level above terrain\nhollow: below terrain (extrapolated)\ngrey: not in the fit",
            transform=ax.transAxes,
            ha="right",
            va="top",
            fontsize=9,
            color="0.3",
            alpha=ease(2 * now["levels"]),
            bbox={"fc": "white", "ec": "0.8", "alpha": 0.9 * ease(2 * now["levels"])},
            zorder=8,
        )

    # 4. Fit: the line grows from the top level down to the terrain.
    if now["fit"] > 0:
        z_end = z.max() - (z.max() - ground) * ease(now["fit"])
        zz = np.linspace(z_end, z.max(), 60)
        ax.plot(t_ground + lapse / 1000.0 * (zz - ground), zz, color=color, lw=2, zorder=3)
        if now["fit"] >= 1:
            ax.plot(t_ground, ground, "D", color=color, ms=9, zorder=5)
            ax.annotate(
                f"fit at terrain\n{t_ground:.1f} °C\n({lapse:.1f} K km$^{{-1}}$)",
                (t_ground, ground),
                xytext=(12, 14),
                textcoords="offset points",
                ha="left",
                fontsize=10,
                color=color,
                zorder=6,
            )

    # 5. Bias arrow between fit and 2 m air.
    if now["bias"] > 0:
        a = ease(now["bias"])
        ax.annotate(
            "",
            xy=(t2m, ground),
            xytext=(t_ground, ground),
            arrowprops={"arrowstyle": "<->", "color": "k", "lw": 1.6, "shrinkA": 7, "shrinkB": 7, "alpha": a},
            zorder=6,
        )
        ax.annotate(
            f"bias {t_ground - t2m:+.1f} K",
            ((t2m + t_ground) / 2, ground),
            xytext=(0, -22),
            textcoords="offset points",
            ha="center",
            va="top",
            fontsize=13,
            fontweight="bold",
            alpha=a,
            bbox={"fc": "white", "ec": "none", "alpha": 0.8 * a, "pad": 2},
            zorder=7,
        )

    ax.set_title(CAPTIONS[stage], loc="left", fontsize=11)


def main() -> None:
    """Make the animation."""
    parser = ArgumentParser(description=__doc__, formatter_class=ArgumentDefaultsHelpFormatter)
    parser.add_argument("store", help="Daily CARRA2 store (zarr or NetCDF).")
    parser.add_argument("--outlines", nargs="*", default=None, help="Glacier outlines; pick a cell on/off glacier.")
    parser.add_argument("--cell", choices=("on", "off"), default="on", help="With --outlines, which cell to show.")
    parser.add_argument(
        "--elevation", type=float, default=1000.0, help="Pick the cell whose terrain is closest to this, m."
    )
    parser.add_argument("--season", choices=tuple(SEASONS), default="summer", help="Season of the typical day.")
    parser.add_argument("--day", default=None, help="Date to show (default: the season's median-bias day).")
    parser.add_argument("--below", type=_parse_below, default=DEFAULT_BELOW, help="As in pism-carra2-bias-correction.")
    parser.add_argument("--fps", type=int, default=12, help="Frames per second.")
    parser.add_argument("-o", "--output", default="carra2_bias_animation.gif", help="Output GIF.")
    args = parser.parse_args()

    ds = open_carra2(args.store)
    where = ""
    candidates = np.ones(ds["orography"].shape, dtype=bool)
    if args.outlines:
        mask = glacier_mask(ds, read_vectors(args.outlines)).values
        where, candidates = ("on glacier", mask) if args.cell == "on" else ("off glacier", ~mask)
    iy, ix = pick_cell(ds, args.elevation, candidates)
    cell, fit, bias = load_cell(ds, iy, ix, args.below)
    months, color = SEASONS[args.season]
    day = pd.Timestamp(args.day) if args.day else typical_day(bias, months)

    d, f = cell.sel(time=day), fit.sel(time=day)
    z = d["geopotential_height"].values
    t = d["air_temp"].values - K0
    ground = float(d["orography"])
    t2m, t_ground = float(d["air_temp_2m"]) - K0, float(f["t_ground"]) - K0
    n_below = int((z < ground).sum())
    lo, hi = min(t.min(), t2m), max(t.max(), t2m, t_ground)
    span = hi - lo
    blo, bhi = min(t2m, t_ground), max(t2m, t_ground)
    pad = max(1.5, 0.7 * (bhi - blo))
    prof = {
        "z": z,
        "t": t,
        "p": d["pressure_level"].values,
        "used": np.arange(z.size) >= (0 if args.below is None else n_below - args.below),
        "above": z >= ground,
        "ground": ground,
        "t2m": t2m,
        "t_ground": t_ground,
        "lapse": float(f["lapse_rate"]),
        "color": color,
        "full_xlim": (lo - 0.08 * span, hi + 0.2 * span),
        "full_ylim": (min(z.min(), ground) - 300, z.max() + 300),
        "zoom_xlim": (blo - pad, bhi + 1.6 * pad),
        "zoom_ylim": (ground - 350, ground + 650),
    }

    fig, ax = plt.subplots(figsize=(7.5, 6.5), layout="constrained")
    fig.suptitle(f"CARRA2 near-surface temperature bias\n{cell_title(ds, cell, iy, ix, where)}, {day:%Y-%m-%d}")
    frames = schedule()
    anim = FuncAnimation(fig, lambda i: draw_frame(ax, prof, *frames[i]), frames=len(frames))
    anim.save(args.output, writer=PillowWriter(fps=args.fps), dpi=100)
    print(f"{where or 'cell'}: iy={iy}, ix={ix}, day {day:%Y-%m-%d}; wrote {args.output} ({len(frames)} frames)")


if __name__ == "__main__":
    main()
