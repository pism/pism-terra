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

import numpy as np
import pytest
import xarray as xr

# The exporter shares code with the PyVista renderer, a development tool.
pytest.importorskip("pyvista")

# pylint: disable=wrong-import-position
from pism_terra.glacier.blender_export import (  # noqa: E402
    Fields,
    Lines,
    build_meshes,
    clip,
    ice_colormap,
    read_fields,
    read_flow,
    solid,
    trace_trails,
    triangulate,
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
