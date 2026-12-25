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
Tests for the meshes of :mod:`pism_terra.glacier.blender_export`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pytest
import xarray as xr
from pyproj import Transformer

# The exporter shares code with the PyVista renderer, a development tool.
pytest.importorskip("pyvista")

# pylint: disable=wrong-import-position
from pism_terra.glacier.blender_export import (  # noqa: E402
    Fields,
    Lines,
    build_meshes,
    clip,
    densify,
    export,
    ice_colormap,
    parse_args,
    read_fields,
    read_flow,
    solid,
    trace_trails,
    triangulate,
)
from pism_terra.glacier.download_surface_dem import (  # noqa: E402
    buffered_grid,
    mosaic_covers,
)


def volume(vertices: np.ndarray, faces: np.ndarray) -> float:
    """
    Volume inside a mesh; positive when its normals point outward.

    Parameters
    ----------
    vertices, faces : numpy.ndarray
        The mesh.

    Returns
    -------
    float
        The volume.
    """
    a, b, c = (vertices[faces[:, i]].astype(float) for i in range(3))
    return float(np.einsum("ij,ij->i", a, np.cross(b, c)).sum() / 6.0)


def assert_closed(faces: np.ndarray) -> None:
    """
    Check that every edge is walked as often one way as the other.

    Parameters
    ----------
    faces : numpy.ndarray
        Triangles.
    """
    edges = faces[:, [0, 1, 1, 2, 2, 0]].reshape(-1, 2)
    forward = np.unique(edges, axis=0, return_counts=True)
    backward = np.unique(edges[:, ::-1], axis=0, return_counts=True)
    np.testing.assert_array_equal(forward[0], backward[0])
    np.testing.assert_array_equal(forward[1], backward[1])


def test_block_is_closed_and_has_its_volume():
    """
    A block over the whole grid is closed, with outward normals.
    """
    x, y = np.arange(5.0), np.arange(4.0)
    shape = (4, 5)
    vertices, faces, n_top, _ = solid(x, y, np.full(shape, 2.0), np.zeros(shape), triangulate(shape))
    assert_closed(faces)
    assert n_top == 2 * 3 * 4
    assert volume(vertices, faces) == pytest.approx(4 * 3 * 2)


def test_clip_follows_the_contour():
    """
    A disc cut out of the grid has the area and the outline of the disc.
    """
    x = y = np.linspace(-1.0, 1.0, 81)
    xx, yy = np.meshgrid(x, y)
    surface = clip(0.7 - np.hypot(xx, yy))
    shape = xx.shape
    vertices, faces, _, _ = solid(x, y, np.ones(shape), np.zeros(shape), surface)
    assert_closed(faces)
    assert volume(vertices, faces) == pytest.approx(np.pi * 0.7**2, rel=5e-3)
    assert np.hypot(surface.at(xx.ravel()), surface.at(yy.ravel())).max() == pytest.approx(0.7, abs=1e-3)


@pytest.mark.parametrize("with_ice", [True, False])
def test_build_meshes(with_ice: bool):
    """
    A slab calving into the ocean gives closed meshes, and no ice gives none.

    Parameters
    ----------
    with_ice : bool
        Whether there is any ice.
    """
    shape = (12, 16)
    x, y = 100.0 * np.arange(shape[1]), 100.0 * np.arange(shape[0])
    ice = np.zeros(shape, dtype=bool)
    ice[:, 8:] = with_ice
    overlay = np.where(ice, 1.0, 0.0)
    overlay[0, -1] = np.nan
    fields = Fields(np.where(ice, 100.0, 0.0), np.where(ice, 400.0, 0.0), overlay, ~ice, np.full(shape, -300.0))
    colors = ice_colormap("viridis", 0.1)
    arrays = build_meshes(
        fields, x, y, colors=colors, clim=(0.0, 1.0), floor=-600.0, min_thk=10.0, refine=4, smooth_edge=0.5
    )
    for name in ("bed", "ice", "water"):
        assert_closed(arrays[f"{name}_faces"])
    assert len(arrays["ice_colors"]) == len(arrays["ice_vertices"])
    if not with_ice:
        assert len(arrays["ice_faces"]) == 0
        return
    vertices = arrays["ice_vertices"]
    # The front lies midway between the last ice and the first ocean cell.
    assert vertices[:, 0].min() == pytest.approx(0.75, abs=0.01)
    assert volume(vertices, arrays["ice_faces"]) == pytest.approx(0.75 * 1.1 * 0.4, rel=0.02)


@pytest.fixture(name="slab")
def fixture_slab() -> xr.Dataset:
    """
    An ice slab on land that slopes down to the east, with the speed only.

    Returns
    -------
    xarray.Dataset
        Three time steps on a 100 m grid.
    """
    shape = (3, 12, 16)
    x, y = 5000.0 + 100.0 * np.arange(16), 100.0 * np.arange(12)
    dims = ("time", "y", "x")
    return xr.Dataset(
        {
            "usurf": (dims, np.broadcast_to(1000.0 - 0.1 * (x - x[0]), shape).copy()),
            "thk": (dims, np.full(shape, 100.0)),
            "mask": (dims, np.full(shape, 2)),
            "velsurf_mag": (dims, np.full(shape, 50.0), {"units": "m year^-1"}),
        },
        coords={"x": x, "y": y},
    )


def test_land_needs_no_bed_file(slab: xr.Dataset):
    """
    Without ocean the bed is the ice base, so ``topg`` may be missing.

    Parameters
    ----------
    slab : xarray.Dataset
        The slab.
    """
    fields = read_fields(slab, 0, "velsurf_mag", None)
    np.testing.assert_allclose(fields.bed, fields.usurf - 100.0)


def test_flow_from_slope_runs_downhill(slab: xr.Dataset):
    """
    The trails run down the slope, and every one ends at its head.

    Parameters
    ----------
    slab : xarray.Dataset
        The slab.
    """
    u, v = read_flow(slab, 0, True)
    np.testing.assert_allclose(u, 50.0, rtol=1e-5)
    np.testing.assert_allclose(v, 0.0, atol=1e-4)
    args = argparse.Namespace(
        flow_from_slope=True,
        min_thk=10.0,
        particles=20,
        particle_step=1.0,
        particle_life=40,
        particle_min_speed=1.0,
        particle_seed=0,
        particle_trail=12,
    )
    trails = trace_trails(slab, [0, 1, 2], (5000.0, 0.0), args)
    assert len(trails) == 3
    assert len(trails[0].counts) == 0
    last = trails[-1]
    assert last.counts.sum() == len(last.points) == len(last.fade)
    assert last.counts.min() >= 2
    ends = np.cumsum(last.counts)
    np.testing.assert_allclose(last.fade[ends - 1], 1.0)
    assert (last.points[ends - 1, 0] > last.points[ends - last.counts, 0]).all()
    args.flow_from_slope = False
    with pytest.raises(SystemExit, match="uvelsurf"):
        trace_trails(slab, [0, 1, 2], (5000.0, 0.0), args)


def test_lines_lie_on_the_surface(slab: xr.Dataset):
    """
    Draped lines sit on the ice, and the terrain gets a color per vertex.

    Parameters
    ----------
    slab : xarray.Dataset
        The slab.
    """
    colors = ice_colormap("viridis", 0.0)
    line = Lines(np.array([[100.0, 200.0], [150.0, 200.0]]), np.array([2]), np.ones(2))
    arrays = build_meshes(
        read_fields(slab, 0, "velsurf_mag", None),
        slab["x"].values - 5000.0,
        slab["y"].values,
        colors=colors,
        clim=(0.0, 100.0),
        floor=0.0,
        min_thk=10.0,
        refine=2,
        smooth_edge=0.5,
        terrain=(colors, (0.0, 2000.0)),
        lines={"outlines": line},
    )
    assert len(arrays["bed_colors"]) == len(arrays["bed_vertices"])
    np.testing.assert_allclose(arrays["outlines_points"], [[0.1, 0.2, 0.99], [0.15, 0.2, 0.985]], atol=1e-3)


@pytest.fixture(name="crs")
def fixture_crs() -> str:
    """
    A projected CRS around the Wrangell Mountains.

    Returns
    -------
    str
        The CRS.
    """
    return "EPSG:3338"


def test_densify_keeps_the_lines():
    """
    Added points lie on the lines, and the lines keep their ends.
    """
    lines = Lines(
        np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 1.0], [50.0, 0.0], [50.0, 5.0]]), np.array([3, 2]), np.arange(5.0)
    )
    fine = densify(lines, 2.0)
    np.testing.assert_array_equal(fine.counts, [7, 4])
    assert fine.counts.sum() == len(fine.points) == len(fine.fade)
    np.testing.assert_allclose(fine.points[[0, 5, 6, 7, 10]], lines.points)
    np.testing.assert_allclose(fine.points[1], [2.0, 0.0])
    np.testing.assert_allclose(fine.fade[[0, 1, 5, 6, 7, 10]], [0.0, 0.2, 1.0, 2.0, 3.0, 4.0])


def test_buffered_grid_covers_the_domain(crs: str):
    """
    The DEM grid reaches the buffer on all sides, for spacings that do not divide the domain.

    Parameters
    ----------
    crs : str
        The CRS.
    """
    x, y = 5000.0 + 200.0 * np.arange(16), 200.0 * np.arange(12)[::-1]
    grid = buffered_grid(x, y, crs, 1000.0, 30.0)
    for v, name in ((x, "x"), (y, "y")):
        edges = grid[f"{name}_bnds"].values
        assert len(edges) == grid.sizes[name]
        assert edges.min() == v.min() - 1100.0
        assert v.max() + 1100.0 <= edges.max() < v.max() + 1130.0


def test_mosaic_of_another_area_is_not_used(tmp_path: Path, crs: str):
    """
    A mosaic is used again only where it covers the grid.

    Parameters
    ----------
    tmp_path : Path
        Temporary directory.
    crs : str
        The CRS.
    """
    here = buffered_grid(
        500000.0 + np.arange(0, 5000.0, 200.0), 1300000.0 + np.arange(0, 5000.0, 200.0), crs, 0.0, 200.0
    )
    away = here.assign(x_bnds=here["x_bnds"] + 50000.0)
    west, south, east, north = Transformer.from_crs(crs, "EPSG:4326", always_xy=True).transform_bounds(
        500000.0, 1300000.0, 505000.0, 1305000.0
    )
    mosaic = tmp_path / "glo_30.nc"
    assert not mosaic_covers(mosaic, here, crs)
    xr.Dataset(
        coords={"x": np.linspace(west - 0.01, east + 0.01, 50), "y": np.linspace(south - 0.01, north + 0.01, 50)}
    ).assign(surface=(("y", "x"), np.ones((50, 50)))).to_netcdf(mosaic)
    assert mosaic_covers(mosaic, here, crs)
    assert not mosaic_covers(mosaic, away, crs)


@pytest.mark.parametrize("problem", [None, "ocean", "crs", "small"])
def test_export_on_a_dem(slab: xr.Dataset, tmp_path: Path, crs: str, problem: str | None):
    """
    The DEM is written once, and each frame has the ice of the model to lay over it.

    Parameters
    ----------
    slab : xarray.Dataset
        The slab.
    tmp_path : Path
        Temporary directory.
    crs : str
        The CRS.
    problem : str or None
        What is wrong with the input.
    """
    slab["thk"][:, :, 8:] = 0.0
    slab["uvelsurf"], slab["vvelsurf"] = slab["velsurf_mag"], 0.0 * slab["velsurf_mag"]
    if problem == "ocean":
        slab["mask"][1, 0, -1] = 4
    slab.rio.write_crs(crs).to_netcdf(tmp_path / "spatial.nc")
    x, y = np.arange(4000.0, 7600.0, 25.0), np.arange(-1000.0, 2200.0, 25.0)
    if problem == "small":
        x = x[x < 6000.0]
    surface = xr.DataArray(np.add.outer(0.0 * y, 0.2 * x), coords={"y": y, "x": x}, dims=("y", "x"), name="surface")
    surface.rio.write_crs("EPSG:3413" if problem == "crs" else crs).to_netcdf(tmp_path / "surface.nc")
    argv = ["blender_export.py", "export", str(tmp_path / "spatial.nc"), "-o", str(tmp_path / "scene")]
    argv += [
        "--surface-dem",
        str(tmp_path / "surface.nc"),
        "--overlay-var",
        "velsurf_mag",
        "--overlay-clim",
        "0",
        "100",
    ]
    argv += ["--particles", "20", "--particle-step", "3", "--refine", "2"]
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr("sys.argv", argv)
        args = parse_args()
    if problem:
        with pytest.raises(SystemExit, match={"ocean": "no ocean", "crs": "CRS", "small": "cover"}[problem]):
            export(args)
        return
    export(args)
    meta = json.loads((tmp_path / "scene" / "scene.json").read_text(encoding="utf-8"))
    # 15 by 11 cells of 0.1 km between the nodes, and half a refined cell around them.
    np.testing.assert_allclose(meta["surface"]["skin_low"], [-0.775, -0.575])
    np.testing.assert_allclose(meta["surface"]["skin_size"], [1.55, 1.15])
    with np.load(tmp_path / "scene" / "surface.npz") as data:
        height, first = np.asarray(data["height"]), float(np.asarray(data["x"])[0])
        assert height.shape == (len(y), len(x))
        np.testing.assert_allclose(height[0], 0.2 * x / 1000.0, rtol=1e-5)
        assert first == pytest.approx((4000.0 - 5750.0) / 1000.0)
    with np.load(tmp_path / "scene" / "meshes" / "0002.npz") as data:
        skin, points = np.asarray(data["skin"]), np.asarray(data["trails_points"])
    assert skin.shape == (23, 31, 4)
    # The ice ends midway between the columns 7 and 8 of the model grid.
    assert (skin[:, :15, 3] > 127).all() and (skin[:, 16:, 3] < 127).all()
    assert (skin[:, :15, :3] == skin[0, 0, :3]).all()
    assert len(points)
    np.testing.assert_allclose(points[:, 2], 0.2 * (points[:, 0] + 5.75), atol=1e-4)
