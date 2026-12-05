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
Tests for the blockwise interpolation and rotation of observed velocities.
"""

from __future__ import annotations

import numpy as np
from pyproj import Transformer
from scipy.interpolate import RegularGridInterpolator

from pism_terra.glacier.observations import rotated_velocities

SRC_CRS = "EPSG:3413"
DST_CRS = "EPSG:5936"
EPS = 10.0


def reference(x, y, src_x, src_y, src_vx, src_vy, to_src, from_src):  # pylint: disable=too-many-positional-arguments
    """
    Compute the rotated components on the whole grid at once.

    Parameters
    ----------
    x, y : numpy.ndarray
        Target coordinates.
    src_x, src_y : numpy.ndarray
        Source coordinates.
    src_vx, src_vy : numpy.ndarray
        Source components.
    to_src, from_src : pyproj.Transformer
        Transformers to the source projection and back.

    Returns
    -------
    tuple of numpy.ndarray
        The components along the target axes.
    """
    X, Y = np.meshgrid(x, y)
    X_, Y_ = to_src.transform(X, Y)
    vx_pts = RegularGridInterpolator((src_y, src_x), src_vx, bounds_error=False, fill_value=np.nan)((Y_, X_))
    vy_pts = RegularGridInterpolator((src_y, src_x), src_vy, bounds_error=False, fill_value=np.nan)((Y_, X_))
    xp, yp = from_src.transform(X_ + EPS * vx_pts, Y_ + EPS * vy_pts)
    xm, ym = from_src.transform(X_ - EPS * vx_pts, Y_ - EPS * vy_pts)
    return (xp - xm) / (2 * EPS), (yp - ym) / (2 * EPS)


def test_blocks_match_the_whole_grid():
    """
    Any block size gives the whole-grid result, including NaN outside the source.
    """
    to_src = Transformer.from_crs(DST_CRS, SRC_CRS, always_xy=True)
    from_src = Transformer.from_crs(SRC_CRS, DST_CRS, always_xy=True)

    # A target grid in Alaska and a source that covers all but its eastern edge.
    x = np.arange(2_300_000.0, 2_340_000.0, 500.0)
    y = np.arange(-1_500_000.0, -1_470_000.0, 500.0)
    cx, cy = to_src.transform(*np.meshgrid(x, y))
    src_x = np.arange(cx.min() - 2_000.0, cx.max() - 6_000.0, 120.0)
    src_y = np.arange(cy.max() + 2_000.0, cy.min() - 2_000.0, -120.0)
    sx, sy = np.meshgrid(src_x, src_y)
    src_vx = (100.0 + 1e-3 * (sx - sx.mean())).astype("float32")
    src_vy = (-50.0 + 2e-3 * (sy - sy.mean())).astype("float32")

    want_vx, want_vy = reference(x, y, src_x, src_y, src_vx, src_vy, to_src, from_src)
    assert np.isnan(want_vx).any() and np.isfinite(want_vx).any()

    for block_rows in (1, 7, 512):
        vx, vy = rotated_velocities(
            x, y, src_x, src_y, src_vx, src_vy, to_src, from_src, eps=EPS, block_rows=block_rows
        )
        assert vx.dtype == np.float32 and vx.shape == (y.size, x.size)
        np.testing.assert_allclose(vx, want_vx, rtol=1e-6, atol=1e-4)
        np.testing.assert_allclose(vy, want_vy, rtol=1e-6, atol=1e-4)

    # The two projections are rotated against each other, so the components really change.
    speed = np.hypot(vx, vy)
    inside = np.isfinite(speed)
    assert not np.allclose(vx[inside], 100.0, atol=20.0)
    np.testing.assert_allclose(speed[inside].mean(), np.hypot(100.0, -50.0), rtol=0.1)
