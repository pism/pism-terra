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
Tests for :func:`pism_terra.workflow.make_cdo_readable`.

Covers the two things that stop CDO opening the per-region scalar files —
a leading region dimension and a string region coordinate — plus the no-op
paths for datasets that need neither.
"""

from __future__ import annotations

import numpy as np
import pytest
import xarray as xr

from pism_terra.workflow import grouped_region_id, make_cdo_readable, region_id


def labelled(dim: str = "basin", labels=("CE", "CW", "GIS"), n_time: int = 4) -> xr.Dataset:
    """
    Build a dataset shaped like the postprocess output: (region, time).

    Parameters
    ----------
    dim : str, default "basin"
        Name of the region dimension.
    labels : tuple of str
        Region labels used as the coordinate.
    n_time : int, default 4
        Length of the time dimension.

    Returns
    -------
    xarray.Dataset
        Dataset with the region dimension leading, as ``expand_dims`` leaves it.
    """
    data = np.arange(len(labels) * n_time, dtype="float64").reshape(len(labels), n_time)
    return xr.Dataset(
        {"ice_mass": ((dim, "time"), data), "scalar_only": ((), np.float64(1.0))},
        coords={dim: list(labels), "time": np.arange(n_time, dtype="float64")},
    )


def test_moves_time_first_and_indexes_labels():
    """Both fixes applied: time leads, and the labels become an integer index."""
    ds = labelled()

    out = make_cdo_readable(ds, "basin")

    assert out["ice_mass"].dims == ("time", "basin")
    assert out["basin"].dtype == np.int32
    # Ids come from the labels, not their position: a position means a
    # different region in a file with a different region set.
    assert out["basin"].values.tolist() == [region_id(label) for label in ("CE", "CW", "GIS")]
    assert out["basin_name"].values.tolist() == ["CE", "CW", "GIS"]
    # Values follow their label, they are not reshuffled.
    np.testing.assert_array_equal(
        out.set_index(basin="basin_name")["ice_mass"].sel(basin="GIS").values,
        ds["ice_mass"].sel(basin="GIS").values,
    )
    # Variables without the region dim are left alone.
    assert out["scalar_only"].dims == ()


def test_custom_dim_and_name_var():
    """The region dimension is a parameter — glacier output uses ``RGIid``."""
    ds = labelled(dim="RGIid", labels=("RGI2000-v7.0-C-01-04374", "RGI2000-v7.0-C-01-09429"))

    out = make_cdo_readable(ds, "RGIid", name_var="rgi_id")

    assert out["ice_mass"].dims == ("time", "RGIid")
    assert out["rgi_id"].values.tolist() == list(ds["RGIid"].values)
    assert "'rgi_id'" in out["RGIid"].attrs["description"]


def test_numeric_labels_are_left_alone():
    """An already-numeric region coordinate only gets the transpose."""
    ds = labelled().assign_coords(basin=[10, 20, 30])

    out = make_cdo_readable(ds, "basin")

    assert out["ice_mass"].dims == ("time", "basin")
    assert out["basin"].values.tolist() == [10, 20, 30]
    assert "basin_name" not in out.coords


def test_no_time_dim_is_a_no_op_for_the_transpose():
    """A dataset without time still gets its labels indexed, and does not raise."""
    ds = labelled().isel(time=0, drop=True)

    out = make_cdo_readable(ds, "basin")

    assert out["ice_mass"].dims == ("basin",)
    assert out["basin_name"].values.tolist() == ["CE", "CW", "GIS"]


def test_missing_dim_is_a_no_op():
    """Calling with a dimension the dataset does not have changes nothing."""
    ds = labelled()

    out = make_cdo_readable(ds, "not_a_dim")

    assert out["ice_mass"].dims == ("time", "basin")
    assert out["basin"].values.tolist() == ["CE", "CW", "GIS"]


def test_labels_are_written_as_a_char_array(tmp_path):
    """
    Store labels on disk as NC_CHAR, which every NetCDF reader understands.

    xarray defaults to the netCDF-4-only NC_STRING type, which tools that
    read variables numerically reject outright — ncview fails the file with
    "Not a valid data type or _FillValue type mismatch".

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest-provided scratch directory.
    """
    import netCDF4  # pylint: disable=import-outside-toplevel

    out = make_cdo_readable(labelled(), "basin")
    assert out["basin_name"].encoding["dtype"] == "S1"

    path = tmp_path / "scalar.nc"
    out.to_netcdf(path, encoding={var: {"zlib": True, "complevel": 2} for var in out.data_vars})

    with netCDF4.Dataset(path) as ds:  # pylint: disable=no-member
        stored = ds.variables["basin_name"]
        assert stored.dtype == np.dtype("S1"), f"stored as {stored.dtype}"
        # The char array carries a string-length dimension alongside the region.
        assert stored.dimensions[0] == "basin"
        assert len(stored.dimensions) == 2

    # And it still round-trips to labels usable for selection.
    with xr.open_dataset(path) as back:
        assert [str(v) for v in back["basin_name"].values] == ["CE", "CW", "GIS"]
        assert float(back.set_index(basin="basin_name")["ice_mass"].sel(basin="GIS").isel(time=0)) == float(
            out["ice_mass"].sel(basin=region_id("GIS")).isel(time=0)
        )


COMPLEX_A = "RGI2000-v7.0-C-01-03383"
COMPLEX_B = "RGI2000-v7.0-C-01-04024"
# Their glacier numbers interleave, as neighbouring complexes' do.
GLACIERS_A = ("RGI2000-v7.0-G-01-06506", "RGI2000-v7.0-G-01-03841", "RGI2000-v7.0-G-01-05500")
GLACIERS_B = ("RGI2000-v7.0-G-01-05415", "RGI2000-v7.0-G-01-05069")


def test_grouped_region_id():
    """
    Read region, complex number and glacier number off the digits; refuse what is no RGI id.
    """
    assert grouped_region_id(COMPLEX_A, "RGI2000-v7.0-G-01-03841") == 1_03383_03841
    assert grouped_region_id("RGI2000-v7.0-C-19-00002", "RGI2000-v7.0-G-19-99999") == 19_00002_99999
    with pytest.raises(ValueError, match="not an RGI id"):
        grouped_region_id(COMPLEX_A, "GIS")
    with pytest.raises(ValueError, match="RGI region"):
        grouped_region_id(COMPLEX_A, "RGI2000-v7.0-G-02-00001")
    with pytest.raises(ValueError, match="more than 5 digits"):
        grouped_region_id(COMPLEX_A, "RGI2000-v7.0-G-01-100000")


def test_glaciers_of_a_complex_are_numbered_and_sorted():
    """
    With a group, ids are int64 by complex and glacier, sorted, and values follow their glacier.
    """
    ds = labelled(dim="glacier_id", labels=GLACIERS_A)

    out = make_cdo_readable(ds, "glacier_id", group=COMPLEX_A)

    assert out["glacier_id"].dtype == np.int64
    assert out["glacier_id"].values.tolist() == [1_03383_03841, 1_03383_05500, 1_03383_06506]
    assert out["glacier_id_name"].values.tolist() == sorted(GLACIERS_A)
    assert out.attrs["rgi_complex"] == COMPLEX_A
    np.testing.assert_array_equal(
        out.set_index(glacier_id="glacier_id_name")["ice_mass"].sel(glacier_id=GLACIERS_A[0]).values,
        ds["ice_mass"].sel(glacier_id=GLACIERS_A[0]).values,
    )


def test_files_of_several_complexes_combine(tmp_path):
    """
    Open the per-glacier files of two complexes and their members with plain open_mfdataset.

    Parameters
    ----------
    tmp_path : pathlib.Path
        Pytest-provided scratch directory.
    """
    # pylint: disable-next=import-outside-toplevel
    from pism_terra.processing import preprocess_netcdf

    for group, glaciers in ((COMPLEX_A, GLACIERS_A), (COMPLEX_B, GLACIERS_B)):
        for uq in range(2):
            ds = labelled(dim="glacier_id", labels=glaciers) + 100 * uq
            out = make_cdo_readable(ds, "glacier_id", group=group)
            out.to_netcdf(tmp_path / f"scalar_G_g250m_{group}_id_0_uq_{uq}_2000-01-01_2001-01-01.nc")

    combined = xr.open_mfdataset(
        sorted(tmp_path.glob("scalar_G_*.nc")),
        preprocess=lambda d: preprocess_netcdf(d, rgi_dim=None),
        data_vars="minimal",
        coords="minimal",
        compat="override",
        join="outer",
    ).load()

    assert combined.sizes["glacier_id"] == 5 and combined.sizes["uq_id"] == 2
    assert combined["glacier_id_name"].values.tolist() == sorted(GLACIERS_A) + sorted(GLACIERS_B)
    assert not combined["ice_mass"].isnull().any()
    by_name = combined.set_index(glacier_id="glacier_id_name")["ice_mass"]
    expected = labelled(dim="glacier_id", labels=GLACIERS_B)["ice_mass"].sel(glacier_id=GLACIERS_B[1])
    np.testing.assert_array_equal(
        by_name.sel(glacier_id=GLACIERS_B[1], uq_id="1").squeeze().values, expected.values + 100
    )
