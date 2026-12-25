#!/usr/bin/env python
"""
Export PISM time steps as a Blender scene, and annotate the rendered pictures.

``export`` turns every time step into three closed meshes, the bed, the ice and
the ocean, and colors the ice by a draped variable (default
``fracture_density``). ``blender_render.py`` renders them inside Blender, whose
Python has neither xarray nor matplotlib. ``annotate`` then adds the color bar
and the date to the rendered pictures, on white.

The colors, the depth of the block and the extent the camera frames are the same
in every frame. A scene directory holds::

    scene.json            what the frames share, and their dates
    surface.npz           the shape of the landscape, with --surface-dem only
    meshes/0000.npz       one per frame, numbered from 0 without gaps
    render/0000.png       written by blender_render.py
    frames/0000.png       written by annotate

Blender knows no CRS and works in single precision, so the coordinates are
written in km relative to the center of the grid. ``scene.json`` keeps the CRS,
origin and scale: ``map = origin + 1000 * scene``.

The bed is the ice base wherever the ice is grounded, and comes from ``topg`` in
the file or from ``--bed-file`` (the run's boot file, same CRS) under water and
floating ice.

``--base-cmap`` colors the terrain by its elevation in place of plain rock.
``--outlines`` drapes the outlines of a vector file over the surface, and
``--particles`` adds trails that follow the surface flow, as in
``render_terrain_3d.py``. They need the velocity components (``uvelsurf``,
``vvelsurf``). For a file with only the speed, ``--flow-from-slope`` points the
flow down the surface slope: an approximation, good for showing motion, not for
reading flow directions.

``--refine`` interpolates the fields to a finer grid so that the surface looks
smooth, and the ice edge is traced as a smooth line through the cells. Neither
adds detail the model did not resolve.

``--surface-dem`` shows the landscape of a finer DEM, such as the 30 m one written
by ``download_surface_dem.py``, in place of the modeled surface. Ice is then a
color on the DEM wherever the model has ice, and bare ground is the DEM too, also
where the model has lost ice that the DEM still shows. The shape is the same in
every frame: the ice edge and the colors change, thinning does not show. The
surface is stored once, as ``surface.npz``, and the frames hold only the colors
and the trails. There is no ocean.

Examples
--------
    python blender_export.py export spatial.nc --bed-file boot.nc -o scene --ntasks 8
    blender --background --python-exit-code 1 --python blender_render.py -- scene
    python blender_export.py annotate scene --ntasks 8
    # a single frame, the last one:
    python blender_export.py export spatial.nc --bed-file boot.nc -o scene --time-index -1
    # surface speed with colored terrain, glacier outlines and flow trails:
    python blender_export.py export spatial.nc -o scene --overlay-var velsurf_mag --overlay-cmap speed \\
        --base-cmap aktopo --outlines glaciers.gpkg --particles 3000
    # the same on a 30 m DEM:
    python download_surface_dem.py spatial.nc -o dem
    python blender_export.py export spatial.nc -o scene --surface-dem dem/surface.nc --overlay-var velsurf_mag \\
        --overlay-cmap speed --base-cmap aktopo --outlines glaciers.gpkg --particles 3000
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Callable, Iterable
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from typing import NamedTuple

import matplotlib.pyplot as plt
import numpy as np

# Imported for its side effect: registering the ``.rio`` accessor.
import rioxarray  # noqa: F401  pylint: disable=unused-import
import xarray as xr
from matplotlib.colors import ListedColormap, Normalize
from pyproj import Transformer
from scipy.ndimage import (
    binary_dilation,
    distance_transform_edt,
    gaussian_filter,
    map_coordinates,
)

from pism_terra.glacier.render_terrain_3d import (
    GridSampler,
    faded_cmap,
    load_outlines,
    particle_trails,
    per_year,
    resolve_cmap,
    robust_clim,
    time_label,
    trace_particles,
)
from pism_terra.ntasks_option import add_ntasks_argument
from pism_terra.workflow import dataset_crs

#: Values of PISM's ``mask``.
FLOATING, OCEAN = 3, 4

#: sRGB color of ice where the draped variable is low or missing.
ICE_COLOR = np.array([0.93, 0.96, 0.98])

#: Names tried for the bed elevation.
BED_NAMES = ("topg", "bed")

M_PER_UNIT = 1000.0

#: Rock drawn below the deepest bed, m.
ROCK_DEPTH = 300.0


def parse_args() -> argparse.Namespace:
    """
    Parse command-line arguments.

    Returns
    -------
    argparse.Namespace
        Parsed arguments.
    """
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="command", required=True)

    e = sub.add_parser("export", help="Write the time steps as a Blender scene.")
    e.add_argument("infile", help="PISM spatial file with usurf, thk and mask.")
    e.add_argument("-o", "--outdir", required=True, help="Scene directory to write.")
    e.add_argument(
        "--time-index", type=int, nargs="+", default=None, help="Time steps to export, e.g. 0 or -1 (default: all)."
    )
    e.add_argument("--time-stride", type=int, default=1, help="Export every Nth of the time steps (default 1).")
    e.add_argument("--bed-file", default=None, help="File with topg or bed, used when the input has no topg.")
    e.add_argument(
        "--surface-dem", default=None, help="DEM to show in place of the modeled surface, from download_surface_dem.py."
    )
    e.add_argument("--overlay-var", default="fracture_density", help="Variable coloring the ice.")
    e.add_argument("--overlay-cmap", default="YlOrRd", help="Colormap of the ice (default: YlOrRd).")
    e.add_argument(
        "--overlay-clim",
        type=float,
        nargs=2,
        default=None,
        help="Color limits MIN MAX (default: 0 1 for fracture_density, else robust over all frames).",
    )
    e.add_argument(
        "--overlay-fade",
        type=float,
        default=0.15,
        help="Lower fraction of the colormap that fades into the color of ice (default 0.15).",
    )
    e.add_argument("--min-thk", type=float, default=10.0, help="Thinnest ice drawn, m (default 10).")
    e.add_argument("--refine", type=int, default=4, help="Grid refinement by interpolation (default 4; 1: none).")
    e.add_argument(
        "--smooth-edge",
        type=float,
        default=0.5,
        help="Smoothing of the ice edge, in grid cells; more than about 0.5 loses single cells (default 0.5).",
    )
    e.add_argument("--base-cmap", default=None, help="Color the terrain by elevation, e.g. aktopo (default: rock).")
    e.add_argument(
        "--base-clim", type=float, nargs=2, default=(0.0, 3500.0), help="Terrain color limits, m (default 0 3500)."
    )
    e.add_argument(
        "--base-tint", type=float, default=0.4, help="Strength of the terrain colors, 0 (white) to 1 (default 0.4)."
    )
    e.add_argument("--outlines", default=None, help="Vector file whose outlines are all drawn on the surface; any CRS.")
    e.add_argument("--particles", type=int, default=0, help="Number of flow-tracing particles (default 0).")
    e.add_argument(
        "--flow-from-slope",
        action="store_true",
        help="Trace the particles down the surface slope at the speed velsurf_mag, for files without uvelsurf and vvelsurf.",
    )
    e.add_argument(
        "--particle-step",
        type=float,
        default=None,
        help="Years of flow per frame (default: fast ice moves one cell per frame).",
    )
    e.add_argument("--particle-life", type=int, default=40, help="Frames a particle lives (default 40).")
    e.add_argument("--particle-trail", type=int, default=12, help="Frames of trail behind a particle (default 12).")
    e.add_argument(
        "--particle-min-speed", type=float, default=1.0, help="Slowest ice with particles, m/yr (default 1)."
    )
    e.add_argument("--particle-seed", type=int, default=0, help="Random seed of the particles (default 0).")
    e.add_argument("--crs", default=None, help="CRS of the grid (default: read from the file).")

    a = sub.add_parser("annotate", help="Add the color bar and the date to the rendered pictures.")
    a.add_argument("scene", help="Scene directory.")
    a.add_argument("--framerate", type=int, default=15, help="Frames per second in the ffmpeg hint (default 15).")
    for command in (e, a):
        add_ntasks_argument(command, default=1, help_text="Parallel processes (default 1).")
    return p.parse_args()


def fill_nearest(field: np.ndarray, valid: np.ndarray) -> np.ndarray:
    """
    Replace the invalid cells of a field by their nearest valid neighbor.

    Interpolating across the ice margin would otherwise slope the calving
    front down to the ocean surface.

    Parameters
    ----------
    field : numpy.ndarray
        Field of shape ``(ny, nx)``.
    valid : numpy.ndarray
        Boolean mask of the cells to keep; at least one must be set.

    Returns
    -------
    numpy.ndarray
        The filled field.
    """
    nearest = distance_transform_edt(~valid, return_distances=False, return_indices=True)
    return field[tuple(nearest)]


def refine_grid(field: np.ndarray, factor: int, order: int) -> np.ndarray:
    """
    Interpolate a field to a grid ``factor`` times finer, over the same extent.

    Parameters
    ----------
    field : numpy.ndarray
        Field of shape ``(ny, nx)``, without missing values.
    factor : int
        Refinement factor.
    order : int
        Spline order: 1 stays within the range of the data, 3 is smooth.

    Returns
    -------
    numpy.ndarray
        Field of shape ``((ny - 1) * factor + 1, (nx - 1) * factor + 1)``.
    """
    field = np.asarray(field, dtype=float)
    if factor == 1:
        return field
    rows, cols = (np.arange((n - 1) * factor + 1) / factor for n in field.shape)
    return map_coordinates(field, np.meshgrid(rows, cols, indexing="ij"), order=order, mode="nearest")


def corners(nodes: np.ndarray) -> np.ndarray:
    """
    Stack the four corner values of every grid cell.

    Parameters
    ----------
    nodes : numpy.ndarray
        Node values of shape ``(ny, nx)``.

    Returns
    -------
    numpy.ndarray
        Shape ``(ny - 1, nx - 1, 4)``, counter-clockwise from the lower left
        when both coordinates increase.
    """
    return np.stack([nodes[:-1, :-1], nodes[:-1, 1:], nodes[1:, 1:], nodes[1:, :-1]], axis=-1)


class Surface(NamedTuple):
    """
    A triangulated part of the grid.

    Every point sits on the grid edge between the nodes ``u`` and ``v``, a
    fraction ``w`` of the way; a point on a node has ``w`` 0.
    """

    #: Point indices, counter-clockwise from above, shape ``(m, 3)``.
    faces: np.ndarray
    #: Flat grid index of the first node.
    u: np.ndarray
    #: Flat grid index of the second node.
    v: np.ndarray
    #: Fraction of the way from ``u`` to ``v``.
    w: np.ndarray

    def at(self, field: np.ndarray) -> np.ndarray:
        """
        Interpolate node values to the points.

        Parameters
        ----------
        field : numpy.ndarray
            Values whose first axis runs over the flat grid nodes.

        Returns
        -------
        numpy.ndarray
            Values at the points.
        """
        w = self.w.reshape(-1, *[1] * (field.ndim - 1))
        return field[self.u] * (1.0 - w) + field[self.v] * w


def triangulate(shape: tuple[int, int], cells: np.ndarray | None = None) -> Surface:
    """
    Split grid cells into triangles.

    Parameters
    ----------
    shape : tuple of int
        Number of nodes ``(ny, nx)``.
    cells : numpy.ndarray or None, optional
        Boolean mask of the cells to use, shape ``(ny - 1, nx - 1)``; all by default.

    Returns
    -------
    Surface
        Two triangles per cell, on the grid nodes.
    """
    nodes = np.arange(shape[0] * shape[1])
    quads = corners(nodes.reshape(shape))
    quads = quads.reshape(-1, 4) if cells is None else quads[cells]
    return Surface(np.concatenate([quads[:, [0, 1, 2]], quads[:, [0, 2, 3]]]), nodes, nodes, np.zeros(len(nodes)))


def clip(level: np.ndarray) -> Surface:
    """
    Triangulate the part of the grid where a field is positive.

    Triangles crossed by the zero contour are cut along it, so the outline
    follows the contour instead of the grid lines.

    Parameters
    ----------
    level : numpy.ndarray
        Node values, shape ``(ny, nx)``.

    Returns
    -------
    Surface
        The clipped triangles.
    """
    triangles = triangulate(level.shape).faces
    size = level.size
    values = level.ravel()
    inside = values > 0
    count = inside[triangles].sum(axis=1)

    def rotated(which: np.ndarray, first: np.ndarray) -> tuple[np.ndarray, ...]:
        """
        Turn triangles so that a given corner comes first.

        Parameters
        ----------
        which : numpy.ndarray
            Mask of the triangles.
        first : numpy.ndarray
            Mask of the nodes to put first, one per triangle.

        Returns
        -------
        tuple of numpy.ndarray
            The three corners, in the same orientation.
        """
        t = triangles[which]
        k = np.argmax(first[t], axis=1)
        rows = np.arange(len(t))
        return tuple(t[rows, (k + i) % 3] for i in range(3))

    # One corner inside leaves a triangle, two leave a quad. The cut points are
    # named by their grid edge, so that neighbors share them.
    a, b, c = rotated(count == 1, inside)
    d, e, f = rotated(count == 2, ~inside)

    def key(p: np.ndarray, q: np.ndarray) -> np.ndarray:
        """
        Name the edge between two nodes, whichever way it is crossed.

        Parameters
        ----------
        p, q : numpy.ndarray
            Flat node indices.

        Returns
        -------
        numpy.ndarray
            Edge names, above all node indices.
        """
        return size + np.minimum(p, q) * size + np.maximum(p, q)

    faces = np.concatenate(
        [
            triangles[count == 3],
            np.column_stack([a, key(a, b), key(a, c)]),
            np.column_stack([key(d, e), e, f]),
            np.column_stack([key(d, e), f, key(d, f)]),
        ]
    ).astype(np.int64)
    points, faces = np.unique(faces, return_inverse=True)
    cut = points >= size
    u = np.where(cut, (points - size) // size, points)
    v = np.where(cut, (points - size) % size, points)
    w = np.zeros(len(points))
    # Off the nodes by a little, or triangles could shrink to nothing.
    w[cut] = np.clip(values[u[cut]] / (values[u[cut]] - values[v[cut]]), 0.01, 0.99)
    return Surface(faces.reshape(-1, 3), u, v, w)


def solid(
    x: np.ndarray, y: np.ndarray, top: np.ndarray, bottom: np.ndarray, surface: Surface
) -> tuple[np.ndarray, np.ndarray, int, np.ndarray]:
    """
    Build the closed mesh between two heights over a surface.

    Parameters
    ----------
    x, y : numpy.ndarray
        Node coordinates, increasing.
    top, bottom : numpy.ndarray
        Heights at the nodes, shape ``(ny, nx)``.
    surface : Surface
        The part of the grid to fill.

    Returns
    -------
    vertices : numpy.ndarray
        Vertices, shape ``(n, 3)``.
    faces : numpy.ndarray
        Triangles with outward normals, shape ``(m, 3)``: top, then bottom, then walls.
    n_top : int
        Number of top faces.
    points : numpy.ndarray
        The point of ``surface`` each vertex lies on.
    """
    size = len(surface.u)
    upper = surface.faces
    # An edge that only one triangle has is on the outline, and gets a wall.
    edges = upper[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    _, inverse, counts = np.unique(
        edges.min(axis=1) * size + edges.max(axis=1), return_inverse=True, return_counts=True
    )
    a, b = edges[counts[inverse.ravel()] == 1].T
    faces = np.concatenate(
        [
            upper,
            upper[:, ::-1] + size,
            np.column_stack([a + size, b + size, b]),
            np.column_stack([a + size, b, a]),
        ]
    )
    xx, yy = np.meshgrid(x, y)
    px, py, high, low = (surface.at(f.ravel()) for f in (xx, yy, top, bottom))
    vertices = np.column_stack([np.tile(px, 2), np.tile(py, 2), np.concatenate([high, low])])
    used, faces = np.unique(faces, return_inverse=True)
    return vertices[used], faces.reshape(-1, 3), len(upper), used % size


def srgb_to_linear(rgb: np.ndarray) -> np.ndarray:
    """
    Convert sRGB colors to the linear colors Blender computes with.

    Parameters
    ----------
    rgb : numpy.ndarray
        Values in sRGB, in ``[0, 1]``.

    Returns
    -------
    numpy.ndarray
        Linear values, same shape.
    """
    return np.where(rgb <= 0.04045, rgb / 12.92, ((rgb + 0.055) / 1.055) ** 2.4)


def ice_colormap(name: str, fade: float) -> np.ndarray:
    """
    Sample a colormap whose lower end fades into the color of ice.

    The faded colors are used for the ice and for the color bar, so they match.

    Parameters
    ----------
    name : str
        Colormap name, see :func:`~pism_terra.glacier.render_terrain_3d.resolve_cmap`.
    fade : float
        Fraction of the colormap over which it fades in.

    Returns
    -------
    numpy.ndarray
        Colors in sRGB, shape ``(256, 3)``.
    """
    s = np.linspace(0.0, 1.0, 256)
    weight = np.clip(s / fade, 0.0, 1.0)[:, None] if fade > 0 else 1.0
    return (1.0 - weight) * ICE_COLOR + weight * resolve_cmap(name)(s)[:, :3]


def read_bed(ds: xr.Dataset, t: int, bed_file: str | None) -> np.ndarray:
    """
    Read the bed elevation on the grid of the spatial file.

    Parameters
    ----------
    ds : xarray.Dataset
        The spatial file.
    t : int
        Time step.
    bed_file : str or None
        File to interpolate the bed from; ``None`` uses ``topg`` in ``ds``.

    Returns
    -------
    numpy.ndarray
        Bed elevation, m.

    Raises
    ------
    SystemExit
        If there is no bed, or it does not cover the grid.
    """
    if bed_file is None:
        if "topg" not in ds:
            raise SystemExit("The file has no topg; give the run's boot file with --bed-file.")
        bed = ds["topg"]
        return np.asarray((bed.isel(time=t) if "time" in bed.dims else bed).values, dtype=float)
    with xr.open_dataset(Path(bed_file).expanduser(), decode_times=False) as source:
        name = next((n for n in BED_NAMES if n in source), None)
        if name is None:
            raise SystemExit(f"None of {', '.join(BED_NAMES)} in {bed_file}.")
        bed = source[name]
        if "time" in bed.dims:
            bed = bed.isel(time=0)
        values = bed.interp(x=ds["x"].values, y=ds["y"].values).transpose("y", "x").values
    if not np.isfinite(values).all():
        raise SystemExit(f"{name} in {bed_file} does not cover the grid.")
    return np.asarray(values, dtype=float)


class Fields(NamedTuple):
    """
    The fields of one time step on the model grid, as float arrays ``(ny, nx)``.
    """

    #: Surface elevation, m.
    usurf: np.ndarray
    #: Ice thickness, m.
    thk: np.ndarray
    #: The draped variable.
    overlay: np.ndarray
    #: Where there is ocean or floating ice.
    wet: np.ndarray
    #: Bed elevation, m.
    bed: np.ndarray


def read_fields(ds: xr.Dataset, t: int, overlay_var: str, bed: np.ndarray | None) -> Fields:
    """
    Read one time step.

    Parameters
    ----------
    ds : xarray.Dataset
        The spatial file, with increasing coordinates.
    t : int
        Time step.
    overlay_var : str
        The draped variable.
    bed : numpy.ndarray or None
        Bed elevation from another file; ``None`` uses ``topg`` in ``ds``.

    Returns
    -------
    Fields
        The fields; the bed is the ice base wherever that rests on it.
    """
    usurf, thk, mask, overlay = (
        np.asarray(ds[v].isel(time=t).transpose("y", "x").values, dtype=float)
        for v in ("usurf", "thk", "mask", overlay_var)
    )
    wet = np.isin(mask, (FLOATING, OCEAN))
    if not wet.any():  # the ice base is the bed everywhere
        return Fields(usurf, thk, overlay, wet, usurf - thk)
    bed = read_bed(ds, t, None) if bed is None else bed
    return Fields(usurf, thk, overlay, wet, np.where(wet, bed, usurf - thk))


class Lines(NamedTuple):
    """
    Lines to drape over the surface, joined into flat arrays.
    """

    #: Points relative to the origin of the scene, m, shape ``(n, 2)``.
    points: np.ndarray
    #: Number of points of each line.
    counts: np.ndarray
    #: Opacity at the points, 0 to 1.
    fade: np.ndarray


def read_flow(ds: xr.Dataset, t: int, from_slope: bool) -> tuple[np.ndarray, np.ndarray]:
    """
    Read the surface velocity of one time step.

    Parameters
    ----------
    ds : xarray.Dataset
        The spatial file, with increasing coordinates.
    t : int
        Time step.
    from_slope : bool
        Point ``velsurf_mag`` down the surface slope in place of reading the
        components.

    Returns
    -------
    tuple of numpy.ndarray
        The components, m/yr.
    """
    names = ("velsurf_mag",) if from_slope else ("uvelsurf", "vvelsurf")
    flow = [
        per_year(ds[n].isel(time=t).transpose("y", "x").values.astype(np.float32), ds[n].attrs.get("units", ""))
        for n in names
    ]
    if not from_slope:
        return flow[0], flow[1]
    usurf = ds["usurf"].isel(time=t).transpose("y", "x").values.astype(float)
    # One cell of smoothing: bumps of the surface do not turn the flow.
    gy, gx = np.gradient(gaussian_filter(usurf, 1.0), ds["y"].values, ds["x"].values)
    slope = np.maximum(np.hypot(gx, gy), 1e-9)
    return (-flow[0] * gx / slope).astype(np.float32), (-flow[0] * gy / slope).astype(np.float32)


def trace_trails(
    ds: xr.Dataset, steps: list[int], origin: tuple[float, float], args: argparse.Namespace
) -> list[Lines]:
    """
    Trace particles through the exported time steps.

    Parameters
    ----------
    ds : xarray.Dataset
        The spatial file, with increasing coordinates.
    steps : list of int
        The time steps.
    origin : tuple of float
        Map coordinates of the origin of the scene.
    args : argparse.Namespace
        Arguments of the ``export`` command.

    Returns
    -------
    list of Lines
        The trails of each frame, fading toward their tails.

    Raises
    ------
    SystemExit
        If the velocity is not in the file.
    """
    missing = [v for v in (("velsurf_mag",) if args.flow_from_slope else ("uvelsurf", "vvelsurf")) if v not in ds]
    if missing:
        hint = "" if args.flow_from_slope else " --flow-from-slope needs only velsurf_mag."
        raise SystemExit(f"--particles needs {', '.join(missing)}, which the file does not have.{hint}")
    x, y = ds["x"].values, ds["y"].values
    velocity = []
    for t in steps:
        ice = ds["thk"].isel(time=t).transpose("y", "x").values > args.min_thk
        velocity.append((*read_flow(ds, t, args.flow_from_slope), ice))
    step = args.particle_step
    if step is None:
        speed = np.hypot(*velocity[0][:2])[velocity[0][2]]
        speed = speed[np.isfinite(speed)]
        fast = float(np.percentile(speed, 95)) if speed.size else 1.0
        step = float(x[1] - x[0]) / max(fast, 1e-6)
    print(f"Tracing {args.particles} particles, {step:.3g} years of flow per frame")
    positions, births = trace_particles(
        velocity,
        x,
        y,
        n=args.particles,
        step=step,
        life=args.particle_life,
        min_speed=args.particle_min_speed,
        seed=args.particle_seed,
    )
    sample, flat = GridSampler(x, y), np.zeros((len(y), len(x)))
    trails = []
    for frame in range(len(steps)):
        mesh = particle_trails(positions, births, frame, trail=args.particle_trail, height=flat, sample=sample)
        if mesh is None:
            trails.append(Lines(np.empty((0, 2)), np.empty(0, dtype=int), np.empty(0)))
            continue
        fade = np.asarray(mesh["fade"])
        # Every trail ends with a fade of 1, at its head.
        counts = np.diff(np.flatnonzero(fade == 1.0), prepend=-1)
        points = np.asarray(mesh.points)[:, :2].astype(float) - origin
        trails.append(Lines(points.astype(np.float32), counts, fade.astype(np.float32)))
    return trails


def apply_colormap(values: np.ndarray, clim: tuple[float, float], colors: np.ndarray) -> np.ndarray:
    """
    Map values to colors.

    Parameters
    ----------
    values : numpy.ndarray
        The values, one-dimensional.
    clim : tuple of float
        Color limits.
    colors : numpy.ndarray
        Colormap, shape ``(256, 3)``.

    Returns
    -------
    numpy.ndarray
        The colors, shape ``(n, 3)``.
    """
    s = np.clip((values - clim[0]) / (clim[1] - clim[0]), 0.0, 1.0)
    return np.column_stack([np.interp(s, np.linspace(0, 1, 256), colors[:, i]) for i in range(3)])


def build_meshes(
    fields: Fields,
    x: np.ndarray,
    y: np.ndarray,
    *,
    colors: np.ndarray,
    clim: tuple[float, float],
    floor: float,
    min_thk: float,
    refine: int,
    smooth_edge: float,
    terrain: tuple[np.ndarray, tuple[float, float]] | None = None,
    lines: dict[str, Lines] | None = None,
) -> dict[str, np.ndarray]:
    """
    Build the bed, ice and ocean of one time step.

    Parameters
    ----------
    fields : Fields
        The fields on the model grid.
    x, y : numpy.ndarray
        Its coordinates relative to the origin of the scene, m, increasing.
    colors : numpy.ndarray
        Colormap in sRGB, shape ``(256, 3)``.
    clim : tuple of float
        Color limits.
    floor : float
        Elevation of the bottom of the block, m.
    min_thk : float
        Thinnest ice drawn, m.
    refine : int
        Refinement factor.
    smooth_edge : float
        Smoothing of the ice edge, in grid cells.
    terrain : tuple or None, optional
        Colormap and limits for the elevation of the terrain; ``None`` leaves it
        without colors.
    lines : dict of str to Lines or None, optional
        Lines to drape over the surface, by name.

    Returns
    -------
    dict of str to numpy.ndarray
        ``<name>_vertices`` (in scene units), ``<name>_faces`` and
        ``<name>_n_top`` for ``bed``, ``ice`` and ``water``, and the linear RGB
        ``ice_colors``. Without ice its arrays are empty. With ``terrain`` also
        ``bed_colors``, and for each of the ``lines`` ``<name>_points``,
        ``<name>_counts`` and ``<name>_fade``.
    """
    # Values keep to the range of the data (order 1) where that matters; the
    # surfaces and the ice edge are smooth (order 3).
    ice = fields.thk > min_thk
    bed = np.maximum(refine_grid(fields.bed, refine, 3), floor + 0.5 * ROCK_DEPTH)
    shape = bed.shape
    x, y = (np.linspace(v[0], v[-1], (len(v) - 1) * refine + 1) for v in (x, y))
    level = refine_grid(gaussian_filter(ice.astype(float), smooth_edge, mode="nearest"), refine, 3) - 0.5
    parts, ice_colors = {}, np.empty((0, 3))
    visible = bed
    if (level > 0).any():
        top = refine_grid(fill_nearest(fields.usurf, ice), refine, 3)
        base = top - np.maximum(refine_grid(fill_nearest(fields.thk, ice), refine, 3), 1.0)
        # Keep the bed just below the ice, or the two would coincide.
        bed = np.where(level > 0, np.maximum(np.minimum(bed, base - 5.0), floor + 1.0), bed)
        visible = np.where(level > 0, top, bed)
        surface = clip(level)
        parts["ice"] = solid(x, y, top, base, surface)
        rgb = np.tile(ICE_COLOR, (top.size, 1))
        valid = ice & np.isfinite(fields.overlay)
        if valid.any():
            values = refine_grid(fill_nearest(fields.overlay, valid), refine, 1).ravel()
            known = refine_grid(valid | ~ice, refine, 1).ravel() > 0.5
            rgb[known] = apply_colormap(values, clim, colors)[known]
        ice_colors = surface.at(rgb)[parts["ice"][3]]

    parts["bed"] = solid(x, y, bed, np.full(shape, floor), triangulate(shape))
    # Wider than the water, so that it reaches under the ice edge and the shore;
    # and a hair smaller, so its walls do not coincide with those of the ice.
    water = binary_dilation(refine_grid(fields.wet, refine, 1) >= 0.5, iterations=refine // 2 + 1)
    inset = 0.9995
    parts["water"] = solid(
        x * inset,
        y * inset,
        np.zeros(shape),
        np.minimum(bed, -1.0),
        triangulate(shape, corners(water).any(axis=-1)),
    )

    arrays = {
        "ice_vertices": np.empty((0, 3), dtype=np.float32),
        "ice_faces": np.empty((0, 3), dtype=np.int32),
        "ice_n_top": np.array(0),
    }
    for name, (vertices, faces, n_top, _) in parts.items():
        arrays[f"{name}_vertices"] = (vertices / M_PER_UNIT).astype(np.float32)
        arrays[f"{name}_faces"] = faces.astype(np.int32)
        arrays[f"{name}_n_top"] = np.array(n_top)
    arrays["ice_colors"] = srgb_to_linear(ice_colors).astype(np.float32)
    if terrain is not None:
        rgb = apply_colormap(refine_grid(fields.usurf, refine, 1).ravel(), terrain[1], terrain[0])
        arrays["bed_colors"] = srgb_to_linear(rgb[parts["bed"][3]]).astype(np.float32)
    for name, line in (lines or {}).items():
        xy = np.clip(line.points, (x[0], y[0]), (x[-1], y[-1]))
        z = GridSampler(x, y)(visible, xy)
        z[~np.isfinite(z)] = visible.max()  # rounding at the edge of the grid
        arrays.update(line_arrays(name, Lines(np.column_stack([xy, z]), line.counts, line.fade)))
    return arrays


class Dem(NamedTuple):
    """
    The surface of a DEM.
    """

    #: Cell-center map coordinates, increasing.
    x: np.ndarray
    #: The same for the other axis.
    y: np.ndarray
    #: Elevation, m, shape ``(ny, nx)``.
    height: np.ndarray


def read_surface_dem(path: str, crs: str, x: np.ndarray, y: np.ndarray) -> Dem:
    """
    Read the DEM to show in place of the modeled surface.

    Parameters
    ----------
    path : str
        File with ``surface``, written by ``download_surface_dem.py``.
    crs : str
        CRS of the model grid.
    x, y : numpy.ndarray
        Coordinates of the model grid.

    Returns
    -------
    Dem
        The DEM.

    Raises
    ------
    SystemExit
        If it is not in the CRS of the model, or does not cover its grid.
    """
    with xr.open_dataset(Path(path).expanduser(), decode_coords="all") as ds:
        if "surface" not in ds:
            raise SystemExit(f"No variable surface in {path}.")
        surface = ds["surface"].sortby(["x", "y"]).transpose("y", "x")
        dem = Dem(surface["x"].values, surface["y"].values, surface.values.astype(np.float32))
        dem_crs = dataset_crs(ds)
    # The same CRS can be written in several ways; compare what it does.
    moved = Transformer.from_crs(crs, dem_crs, always_xy=True).transform(x[[0, -1]], y[[0, -1]])
    if not np.allclose(moved, (x[[0, -1]], y[[0, -1]]), rtol=0.0, atol=1.0):
        raise SystemExit(f"{path} is not in the CRS of the model grid.")
    if dem.x[0] > x[0] or dem.x[-1] < x[-1] or dem.y[0] > y[0] or dem.y[-1] < y[-1]:
        raise SystemExit(f"{path} does not cover the model grid.")
    if not np.isfinite(dem.height).all():
        raise SystemExit(f"{path} has missing values.")
    return dem


def densify(lines: Lines, spacing: float) -> Lines:
    """
    Add points to lines, so that they can follow a finer surface.

    Parameters
    ----------
    lines : Lines
        The lines.
    spacing : float
        Largest distance between points, m.

    Returns
    -------
    Lines
        The same lines with points in between.
    """
    if len(lines.points) == 0:
        return lines
    points = lines.points.astype(float)
    ends = np.cumsum(lines.counts) - 1
    following = np.arange(len(points)) + 1
    following[ends] = ends
    pieces = np.maximum(np.ceil(np.linalg.norm(points[following] - points, axis=1) / spacing), 1).astype(int)
    first = np.repeat(np.arange(len(points)), pieces)
    w = (np.arange(len(first)) - np.repeat(np.cumsum(pieces) - pieces, pieces)) / pieces[first]
    second = following[first]
    return Lines(
        points[first] * (1.0 - w[:, None]) + points[second] * w[:, None],
        np.add.reduceat(pieces, ends + 1 - lines.counts),
        lines.fade[first] * (1.0 - w) + lines.fade[second] * w,
    )


def drape(lines: Lines, dem: Dem, origin: tuple[float, float]) -> Lines:
    """
    Lay lines on a DEM.

    Parameters
    ----------
    lines : Lines
        Lines inside the DEM, relative to the origin of the scene.
    dem : Dem
        The DEM.
    origin : tuple of float
        Map coordinates of the origin of the scene.

    Returns
    -------
    Lines
        The lines with three coordinates, no two points farther apart than its cells.
    """
    if len(lines.points) == 0:
        return Lines(np.empty((0, 3)), lines.counts, lines.fade)
    fine = densify(lines, float(dem.x[1] - dem.x[0]))
    xy = np.clip(fine.points + origin, (dem.x[0], dem.y[0]), (dem.x[-1], dem.y[-1]))
    z = GridSampler(dem.x, dem.y)(dem.height, xy)
    z[~np.isfinite(z)] = dem.height.max()  # rounding at the edge of the grid
    return Lines(np.column_stack([xy - origin, z]), fine.counts, fine.fade)


def line_arrays(name: str, lines: Lines) -> dict[str, np.ndarray]:
    """
    Name the arrays of draped lines as the renderer expects them.

    Parameters
    ----------
    name : str
        Name of the lines.
    lines : Lines
        The lines, with three coordinates, m.

    Returns
    -------
    dict of str to numpy.ndarray
        ``<name>_points`` (in scene units), ``<name>_counts`` and ``<name>_fade``.
    """
    return {
        f"{name}_points": (lines.points / M_PER_UNIT).astype(np.float32),
        f"{name}_counts": lines.counts.astype(np.int32),
        f"{name}_fade": lines.fade.astype(np.float32),
    }


def ice_skin(
    fields: Fields, *, colors: np.ndarray, clim: tuple[float, float], min_thk: float, refine: int, smooth_edge: float
) -> np.ndarray:
    """
    Paint the ice of one time step as a picture to lay over a DEM.

    Parameters
    ----------
    fields : Fields
        The fields on the model grid.
    colors : numpy.ndarray
        Colormap in sRGB, shape ``(256, 3)``.
    clim : tuple of float
        Color limits.
    min_thk : float
        Thinnest ice drawn, m.
    refine : int
        Refinement factor.
    smooth_edge : float
        Smoothing of the ice edge, in grid cells.

    Returns
    -------
    numpy.ndarray
        Shape ``(ny, nx, 4)``, 8 bit, first row at the lowest ``y``: the sRGB
        color, and a level above half its range where there is ice.
    """
    ice = fields.thk > min_thk
    level = refine_grid(gaussian_filter(ice.astype(float), smooth_edge, mode="nearest"), refine, 3)
    rgb = np.tile(ICE_COLOR, (level.size, 1))
    valid = ice & np.isfinite(fields.overlay)
    if valid.any():
        values = refine_grid(fill_nearest(fields.overlay, valid), refine, 1).ravel()
        known = refine_grid(valid | ~ice, refine, 1).ravel() > 0.5
        rgb[known] = apply_colormap(values, clim, colors)[known]
    skin = np.concatenate([rgb.reshape(*level.shape, 3), level[..., None]], axis=-1)
    return np.round(255.0 * np.clip(skin, 0.0, 1.0)).astype(np.uint8)


def export_skin(
    job: tuple[int, int, dict[str, Lines]], *, infile: Path, overlay_var: str, outdir: Path, options: dict
) -> str:
    """
    Write the ice colors and the draped lines of one frame.

    Parameters
    ----------
    job : tuple
        Frame number, time step and the draped lines.
    infile : Path
        The spatial file.
    overlay_var : str
        The draped variable.
    outdir : Path
        Directory of the frames.
    options : dict
        Keyword arguments of :func:`ice_skin`.

    Returns
    -------
    str
        Path of the file written.
    """
    frame, t, lines = job
    with open_spatial(infile) as ds:
        fields = read_fields(ds, t, overlay_var, None)
    arrays = {"skin": ice_skin(fields, **options)}
    for name, line in lines.items():
        arrays.update(line_arrays(name, line))
    out = outdir / f"{frame:04d}.npz"
    np.savez_compressed(out, **arrays)
    return str(out)


def export_frame(
    job: tuple[int, int, dict[str, Lines]],
    *,
    infile: Path,
    overlay_var: str,
    bed: np.ndarray | None,
    outdir: Path,
    options: dict,
) -> str:
    """
    Write the meshes of one frame.

    Parameters
    ----------
    job : tuple
        Frame number, time step and the lines to drape.
    infile : Path
        The spatial file.
    overlay_var : str
        The draped variable.
    bed : numpy.ndarray or None
        Bed elevation from another file.
    outdir : Path
        Directory of the meshes.
    options : dict
        Keyword arguments of :func:`build_meshes`, and the ``origin``.

    Returns
    -------
    str
        Path of the file written.
    """
    frame, t, lines = job
    options = dict(options)
    origin = options.pop("origin")
    with open_spatial(infile) as ds:
        fields = read_fields(ds, t, overlay_var, bed)
        x, y = ds["x"].values - origin[0], ds["y"].values - origin[1]
    out = outdir / f"{frame:04d}.npz"
    np.savez_compressed(out, **build_meshes(fields, x, y, lines=lines, **options))
    return str(out)


def open_spatial(infile: Path) -> xr.Dataset:
    """
    Open a spatial file with increasing coordinates.

    Parameters
    ----------
    infile : Path
        The file.

    Returns
    -------
    xarray.Dataset
        The dataset.
    """
    return xr.open_dataset(infile, decode_coords="all").sortby(["x", "y"])


def run_all(function: Callable, jobs: Iterable, ntasks: int) -> None:
    """
    Call a function for every frame, in parallel if asked to, and report progress.

    Parameters
    ----------
    function : callable
        Takes a job and returns the path it wrote.
    jobs : iterable
        One item per frame.
    ntasks : int
        Number of processes.
    """
    jobs = list(jobs)
    ntasks = max(1, min(ntasks, len(jobs)))
    if ntasks == 1:
        for i, job in enumerate(jobs, 1):
            print(f"[{i}/{len(jobs)}] {function(job)}", flush=True)
        return
    with ProcessPoolExecutor(max_workers=ntasks) as pool:
        for i, out in enumerate(pool.map(function, jobs), 1):
            print(f"[{i}/{len(jobs)}] {out}", flush=True)


def export(args: argparse.Namespace) -> None:
    """
    Write the meshes of the time steps, and what they share.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments of the ``export`` command.

    Raises
    ------
    SystemExit
        If a variable or time step is missing, or there is no ice.
    """
    if args.refine < 1 or args.time_stride < 1:
        raise SystemExit("--refine and --time-stride must be at least 1.")
    infile = Path(args.infile).expanduser()
    ds = open_spatial(infile)
    missing = [v for v in ("usurf", "thk", "mask", args.overlay_var) if v not in ds]
    if missing:
        raise SystemExit(f"{', '.join(missing)} not in {infile}.")
    try:
        crs = dataset_crs(ds, args.crs)
        steps = [range(ds.sizes["time"])[t] for t in args.time_index or range(ds.sizes["time"])][:: args.time_stride]
    except (ValueError, IndexError) as err:
        raise SystemExit(str(err)) from err
    bed = read_bed(ds, 0, args.bed_file) if args.bed_file else None
    x, y = ds["x"].values, ds["y"].values
    dem = read_surface_dem(args.surface_dem, crs, x, y) if args.surface_dem else None

    # What has to be the same in every frame: block depth, view and colors.
    deepest, highest, ice_values = np.inf, -np.inf, []
    for t in steps:
        if dem is not None and np.isin(ds["mask"].isel(time=t).values, (FLOATING, OCEAN)).any():
            raise SystemExit("--surface-dem shows no ocean or floating ice, which this file has.")
        fields = read_fields(ds, t, args.overlay_var, bed)
        deepest = min(deepest, float(fields.bed.min()))
        highest = max(highest, float(fields.usurf.max()))
        ice_values.append(fields.overlay[fields.thk > args.min_thk])
    if not any(v.size for v in ice_values):
        raise SystemExit(f"No ice thicker than {args.min_thk} m.")
    floor = deepest - ROCK_DEPTH
    if args.overlay_clim:
        clim = tuple(args.overlay_clim)
    elif args.overlay_var == "fracture_density":
        clim = (0.0, 1.0)
    else:
        clim = robust_clim(np.concatenate(ice_values), False)
    origin = (float(x[0] + x[-1]) / 2.0, float(y[0] + y[-1]) / 2.0)
    half = (float(x[-1] - x[0]) / 2.0, float(y[-1] - y[0]) / 2.0)
    colors = ice_colormap(args.overlay_cmap, args.overlay_fade)
    base = None
    if args.base_cmap:
        base_colors = faded_cmap(resolve_cmap(args.base_cmap), args.base_tint)(np.linspace(0.0, 1.0, 256))[:, :3]
        base = (base_colors, tuple(args.base_clim))
    lines: list[dict[str, Lines]] = [{} for _ in steps]
    if args.particles > 0:
        for frame_lines, trails in zip(lines, trace_trails(ds, steps, origin, args)):
            frame_lines["trails"] = trails
    if args.outlines:
        # On the DEM they keep its detail, but stay within the model grid.
        inside = (x, y)
        if dem is not None:
            inside = tuple(v[(v >= grid[0]) & (v <= grid[-1])] for v, grid in ((dem.x, x), (dem.y, y)))
        outlines = load_outlines(Path(args.outlines).expanduser(), crs, *inside)
        print(f"Drawing {len(outlines)} outline(s) from {args.outlines}")
        if outlines:
            points = np.concatenate(outlines) - origin
            joined = Lines(points, np.array([len(o) for o in outlines]), np.ones(len(points)))
            for frame_lines in lines:
                frame_lines["outlines"] = joined

    units = ds[args.overlay_var].attrs.get("units", "").replace("m year^-1", "m/yr")
    meta = {
        "source": str(infile),
        "crs": crs,
        "origin": origin,
        "m_per_unit": M_PER_UNIT,
        "bounds": [[-half[0] / 1e3, -half[1] / 1e3, floor / 1e3], [half[0] / 1e3, half[1] / 1e3, highest / 1e3]],
        "overlay_title": args.overlay_var.replace("_", " ") + (f" ({units})" if units not in ("", "1") else ""),
        "overlay_clim": [float(c) for c in clim],
        "colormap": colors.round(5).tolist(),
        "base": base and {"title": "elevation (m)", "clim": base[1], "colormap": base[0].round(5).tolist()},
        "frames": [{"time_index": t, "label": time_label(ds, t)} for t in steps],
    }
    if dem is not None:
        # Outer edges of the pixels of the skin, whose centers are the grid nodes.
        pad = 0.5 * float(x[1] - x[0]) / args.refine, 0.5 * float(y[1] - y[0]) / args.refine
        meta["surface"] = {
            "floor": (float(dem.height.min()) - ROCK_DEPTH) / M_PER_UNIT,
            "skin_low": [(-h - p) / M_PER_UNIT for h, p in zip(half, pad)],
            "skin_size": [2.0 * (h + p) / M_PER_UNIT for h, p in zip(half, pad)],
        }
    ds.close()
    outdir = Path(args.outdir).expanduser()
    (outdir / "meshes").mkdir(parents=True, exist_ok=True)
    (outdir / "scene.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    if dem is not None:
        arrays = {
            "x": ((dem.x - origin[0]) / M_PER_UNIT).astype(np.float32),
            "y": ((dem.y - origin[1]) / M_PER_UNIT).astype(np.float32),
            "height": dem.height / np.float32(M_PER_UNIT),
        }
        if "outlines" in lines[0]:
            arrays.update(line_arrays("outlines", drape(lines[0]["outlines"], dem, origin)))
        np.savez_compressed(outdir / "surface.npz", **arrays)
        print(f"Wrote {outdir / 'surface.npz'}, {len(dem.x)} x {len(dem.y)} cells", flush=True)
        trails_only = [{n: drape(v, dem, origin) for n, v in f.items() if n != "outlines"} for f in lines]
        paint = partial(
            export_skin,
            infile=infile,
            overlay_var=args.overlay_var,
            outdir=outdir / "meshes",
            options={
                "colors": colors,
                "clim": clim,
                "min_thk": args.min_thk,
                "refine": args.refine,
                "smooth_edge": args.smooth_edge,
            },
        )
        run_all(paint, zip(range(len(steps)), steps, trails_only), args.ntasks)
        print(f"Wrote {len(steps)} frame(s) to {outdir}")
        return
    options = {
        "origin": origin,
        "colors": colors,
        "clim": clim,
        "floor": floor,
        "min_thk": args.min_thk,
        "refine": args.refine,
        "smooth_edge": args.smooth_edge,
        "terrain": base,
    }
    write = partial(
        export_frame, infile=infile, overlay_var=args.overlay_var, bed=bed, outdir=outdir / "meshes", options=options
    )
    run_all(write, zip(range(len(steps)), steps, lines), args.ntasks)
    print(f"Wrote {len(steps)} frame(s) to {outdir}")


def annotate_frame(job: tuple[int, str], *, scene: Path, meta: dict) -> str:
    """
    Put one rendered picture on white and add the color bar and the date.

    Parameters
    ----------
    job : tuple
        Frame number and date label.
    scene : Path
        Scene directory.
    meta : dict
        Content of ``scene.json``.

    Returns
    -------
    str
        Path of the picture written.
    """
    frame, label = job
    image = plt.imread(scene / "render" / f"{frame:04d}.png")
    height, width = image.shape[:2]
    dpi = 100.0
    font = 0.022 * height * 72.0 / dpi

    fig = plt.figure(figsize=(width / dpi, height / dpi), dpi=dpi, facecolor="white")
    ax = fig.add_axes((0.0, 0.0, 1.0, 1.0))
    ax.imshow(image, interpolation="none", aspect="auto")
    ax.axis("off")
    fig.text(0.03, 0.95, label, fontsize=1.4 * font, va="top")
    bars = [(0.04, meta["overlay_title"], meta["overlay_clim"], meta["colormap"])]
    base = meta.get("base")
    if base:
        # The terrain on the left, the ice on the right.
        bars = [(0.04, base["title"], base["clim"], base["colormap"]), (0.70, *bars[0][1:])]
    for left, title, clim, colors in bars:
        # A pale panel, so that the bar can be read on top of the landscape.
        panel = plt.Rectangle((left - 0.025, 0.02), 0.31, 0.13, transform=fig.transFigure, fc="white", alpha=0.8)
        ax.add_patch(panel)
        cax = fig.add_axes((left, 0.11, 0.26, 0.02))
        mappable = plt.cm.ScalarMappable(norm=Normalize(*clim), cmap=ListedColormap(colors))
        colorbar = fig.colorbar(mappable, cax=cax, orientation="horizontal")
        colorbar.set_label(title, fontsize=font)
        colorbar.ax.tick_params(labelsize=font)
    out = scene / "frames" / f"{frame:04d}.png"
    fig.savefig(out, dpi=dpi)
    plt.close(fig)
    return str(out)


def annotate(args: argparse.Namespace) -> None:
    """
    Annotate the rendered pictures, and say how to make a movie of them.

    Parameters
    ----------
    args : argparse.Namespace
        Arguments of the ``annotate`` command.

    Raises
    ------
    SystemExit
        If nothing has been rendered.
    """
    scene = Path(args.scene).expanduser()
    meta = json.loads((scene / "scene.json").read_text(encoding="utf-8"))
    jobs = [(i, f["label"]) for i, f in enumerate(meta["frames"]) if (scene / "render" / f"{i:04d}.png").exists()]
    if not jobs:
        raise SystemExit(f"No rendered pictures in {scene / 'render'}.")
    (scene / "frames").mkdir(exist_ok=True)
    run_all(partial(annotate_frame, scene=scene, meta=meta), jobs, args.ntasks)
    total = len(meta["frames"])
    if len(jobs) < total:
        print(f"{total - len(jobs)} of {total} frames are not rendered yet.")
    print("Make an animation, e.g.:")
    print(
        f"  ffmpeg -framerate {args.framerate} -i {scene}/frames/%04d.png -frames:v {total} "
        f"-c:v libx264 -crf 18 -pix_fmt yuv420p {scene}/animation.mp4"
    )


def main() -> None:
    """Run the chosen command."""
    args = parse_args()
    if args.command == "export":
        export(args)
    else:
        annotate(args)


if __name__ == "__main__":
    main()
