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
# Foundation, Inc., 51 Franklin St, Fifth Floor, Boston, MA  02110-1301  USA

"""
The cached bathymetry is reused only on the grid it was built for.
"""

from pathlib import Path

import numpy as np
import rasterio
from rasterio.transform import from_origin

from pism_terra.domain import create_domain
from pism_terra.glacier.observations import bathymetry_from_grid

CRS = "EPSG:5936"


def write_source(path: Path) -> Path:
    """
    Write a small geographic raster to stand in for GEBCO.

    Parameters
    ----------
    path : pathlib.Path
        File to write.

    Returns
    -------
    pathlib.Path
        ``path``; values fall from -100 m in the north to -300 m in the south.
    """
    lat = np.linspace(63.0, 59.0, 200)
    data = np.repeat((-100.0 - 50.0 * (63.0 - lat))[:, None], 400, axis=1).astype("float32")
    profile = {"driver": "GTiff", "height": 200, "width": 400, "count": 1, "dtype": "float32", "crs": "EPSG:4326"}
    with rasterio.open(path, "w", transform=from_origin(-154.0, 63.0, 0.02, 0.02), **profile) as dst:
        dst.write(data, 1)
    return path


def test_cache_from_another_grid_is_rebuilt(tmp_path, capsys):
    """
    A cache built on a wider grid is replaced, and one on the same grid is reused.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest's temporary directory.
    capsys : pytest.CaptureFixture
        Captured output.
    """
    source = write_source(tmp_path / "gebco.tif")
    cache = tmp_path / "bathymetry.nc"
    # The same region with a 5 km and a 2 km buffer, as stage.py and s4f.py build it.
    wide = create_domain([1_995_000.0, 2_045_000.0], [-1_105_000.0, -1_055_000.0], resolution=1000.0, crs=CRS)
    narrow = create_domain([1_998_000.0, 2_042_000.0], [-1_102_000.0, -1_058_000.0], resolution=1000.0, crs=CRS)

    first = bathymetry_from_grid(wide, uri=str(source), path=cache)
    assert first.sizes["x"] == wide.sizes["x"] and np.isfinite(first.values).all()
    built = cache.stat().st_mtime_ns

    again = bathymetry_from_grid(wide, uri=str(source), path=cache)
    assert cache.stat().st_mtime_ns == built  # reused, not rewritten
    np.testing.assert_array_equal(again.values, first.values)
    again.close()

    capsys.readouterr()
    second = bathymetry_from_grid(narrow, uri=str(source), path=cache)
    assert "different grid" in capsys.readouterr().out
    np.testing.assert_array_equal(second["x"].values, narrow["x"].values)
    np.testing.assert_array_equal(second["y"].values, narrow["y"].values)
    # The rebuilt field is the wide one's interior.
    inner = first.sel(x=narrow["x"], y=narrow["y"])
    np.testing.assert_allclose(second.values, inner.values, atol=1.0)
