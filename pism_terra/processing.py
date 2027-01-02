# Copyright (C) 2025 Andy Aschwanden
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

# mypy: disable-error-code="call-overload"
# pylint: disable=too-many-positional-arguments


"""
Processing Functions.
"""

import json
import re
from collections import OrderedDict
from collections.abc import Hashable, Mapping, Sequence
from datetime import timedelta
from pathlib import Path
from typing import Any

import cftime
import numpy as np
import pint_xarray  # pylint: disable=unused-import
import xarray as xr


def onto_standard_calendar(ds: xr.Dataset) -> xr.Dataset:
    """
    Put a decoded ``365_day`` time axis on the standard calendar.

    xarray decodes a calendar numpy has no dates for to :mod:`cftime`
    objects, which neither compare with ``datetime64`` nor take a year as a
    string. Dates are carried over by their name, so a year stays a year. A
    stamp inside an interval keeps its relative position between the time
    bounds: the middle of a leap year is July 2, 00:00 on the standard
    calendar and July 2, 12:00 on ``365_day``, and two runs would not share
    a time axis if that difference survived.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset with a decoded ``time`` coordinate.

    Returns
    -------
    xarray.Dataset
        ``ds`` with ``time`` and its bounds as ``datetime64[s]``; unchanged
        when there is no time axis or it is ``datetime64`` already.

    Raises
    ------
    ValueError
        If a date does not exist on the standard calendar, e.g. February 30
        of a ``360_day`` run.
    """
    if "time" not in ds.coords or ds["time"].dtype != object or ds["time"].size == 0:
        return ds

    def by_name(dates: np.ndarray) -> np.ndarray:
        """
        Read cftime dates as standard dates of the same name.

        Parameters
        ----------
        dates : numpy.ndarray
            Array of cftime dates.

        Returns
        -------
        numpy.ndarray
            The dates as ``datetime64[us]``.
        """
        try:
            named = [np.datetime64(date.isoformat(), "us") for date in dates.ravel()]
        except ValueError as exc:
            raise ValueError(f"a {dates.flat[0].calendar} date does not exist on the standard calendar: {exc}") from exc
        return np.array(named, dtype="datetime64[us]").reshape(dates.shape)

    time = ds["time"]
    stamps = time.values
    converted = by_name(stamps)
    name = time.attrs.get("bounds") or time.encoding.get("bounds") or "time_bounds"
    bounds = ds[name] if name in ds and ds[name].dtype == object and ds[name].ndim == 2 else None
    if bounds is not None:
        edges = bounds.transpose("time", ...).values
        new_edges = by_name(edges)
        length = edges[:, 1] - edges[:, 0]
        inside = (stamps >= edges[:, 0]) & (stamps <= edges[:, 1]) & (length > timedelta(0))
        position = np.array([(t - e) / d if i else 0.0 for t, e, d, i in zip(stamps, edges[:, 0], length, inside)])
        width = (new_edges[:, 1] - new_edges[:, 0]).astype("int64")
        shift = np.round(position * width).astype("timedelta64[us]")
        converted = np.where(inside, new_edges[:, 0] + shift, converted)
        ds = ds.assign({name: (("time", *(d for d in bounds.dims if d != "time")), _whole_seconds(new_edges))})
        ds[name].attrs = bounds.attrs
    ds = ds.assign_coords(time=("time", _whole_seconds(converted), time.attrs))
    return ds


def _whole_seconds(dates: np.ndarray) -> np.ndarray:
    """
    Round dates to the nearest second.

    Parameters
    ----------
    dates : numpy.ndarray
        Dates as ``datetime64[us]``.

    Returns
    -------
    numpy.ndarray
        Dates as ``datetime64[s]``.
    """
    return (dates + np.timedelta64(500, "ms")).astype("datetime64[s]")


def integrate_rate(
    da: xr.DataArray,
    dim: str = "time",
    method: str = "left",
    widths: xr.DataArray | None = None,
    to: str | None = None,
    skipna: bool = True,
) -> xr.DataArray:
    """
    Cumulatively integrate a rate over a possibly irregular datetime axis.

    Values carrying a ``[time]`` dimension (Gt/yr, m^2/day, kg/s, W) are weighted by the
    duration of the interval each one represents before accumulating, so unequal spacing
    is handled correctly. The time unit is never parsed out of the unit string: interval
    widths are built in nanoseconds and pint reconciles them against whatever denominator
    the rate carries, which also works for derived units such as W where no explicit time
    unit appears.

    Integration runs along `dim` only; any other dimensions (``uq_id``, ``exp_id``, ``x``,
    ``y``, ...) are carried through independently, so the result keeps the input's shape,
    dimension order and coordinates. `dim` need not be the leading axis.

    Parameters
    ----------
    da : xr.DataArray
        The rate to integrate. Either pint-quantified or carrying ``attrs["units"]``.
        May have any number of dimensions in addition to `dim`.
    dim : str, optional
        The name of the time dimension, by default "time".
    method : str, optional
        Quadrature rule used when `widths` is None, by default "left".
        "left" holds each rate constant until the next sample, which is exact when the
        values are interval means. "trapezoid" interpolates linearly between samples,
        which suits instantaneous rates. Both produce ``n - 1`` increments, so the result
        starts at zero on the first timestamp and the final sample contributes nothing.
    widths : xr.DataArray or None, optional
        Explicit per-sample interval widths, by default None. One-dimensional along `dim`,
        and broadcast against the other dimensions. Either ``timedelta64`` or a
        pint-quantified duration; unquantified numeric widths are assumed to be days, which
        matches ``time.dt.days_in_month``. When given, every sample contributes and `method`
        is ignored.
    to : str or None, optional
        Target unit for the result, by default None. When None the reduced form chosen by
        pint is used, which collapses cleanly only when the time powers cancel -- pass an
        explicit unit for cases such as W (``to="J"``).
    skipna : bool, optional
        If True, treat NaN increments as zero so gaps contribute no mass, by default True.

    Returns
    -------
    xr.DataArray
        Pint-quantified cumulative integral along `dim`.

    Raises
    ------
    ValueError
        If `da` has no ``[time]`` dimension, if `dim` is not a dimension of `da`, if
        `method` is not recognized, or if `widths` is not one-dimensional.

    Notes
    -----
    Conversions involving ``year`` use pint's Julian year of 365.25 days. Pass `widths`
    explicitly if the rate is defined against calendar years.

    Examples
    --------
    >>> import pandas as pd
    >>> import xarray as xr
    >>> time = pd.to_datetime(["2020-01-01", "2020-01-02"])
    >>> rate = xr.DataArray([2.0, 2.0], coords={"time": time}, dims="time").pint.quantify("kg/s")
    >>> integrate_rate(rate).pint.magnitude
    array([     0., 172800.])
    """
    if da.pint.units is None:
        da = da.pint.quantify()
    units = da.pint.units
    ureg = units._REGISTRY  # pylint: disable=protected-access

    if units.dimensionality.get("[time]", 0) == 0:
        raise ValueError(f"{units} has no [time] dimension -- not a rate")
    if dim not in da.dims:
        raise ValueError(f"{dim!r} is not a dimension of the input, got {tuple(da.dims)}")

    magnitude = da.pint.magnitude
    axis = da.get_axis_num(dim)

    def along(arr, window):
        """
        Slice `arr` with `window` on the integration axis, taking every other axis whole.

        Parameters
        ----------
        arr : array_like
            Array to slice, with the same rank as the input rate.
        window : slice
            Slice applied to the integration axis.

        Returns
        -------
        array_like
            View of `arr` restricted to `window` along the integration axis.
        """
        index: list = [slice(None)] * arr.ndim
        index[axis] = window
        return arr[tuple(index)]

    # Interval widths are 1-D along `dim`; reshape so they broadcast over the other dims.
    shape: list[int] = [1] * da.ndim
    shape[axis] = -1

    if widths is not None:
        if widths.ndim != 1:
            raise ValueError(f"widths must be one-dimensional along {dim!r}, got {widths.ndim} dims")
        width_values = np.asarray(widths.pint.magnitude if widths.pint.units else widths)
        if np.issubdtype(width_values.dtype, np.timedelta64):
            delta = ureg.Quantity(width_values / np.timedelta64(1, "ns"), "ns")
        else:
            delta = ureg.Quantity(
                width_values.astype("float64"),
                str(widths.pint.units) if widths.pint.units else "day",
            )
        increments = magnitude * delta.reshape(shape)
    else:
        delta = ureg.Quantity(da[dim].diff(dim).values / np.timedelta64(1, "ns"), "ns").reshape(shape)
        if method == "trapezoid":
            increments = 0.5 * (along(magnitude, slice(None, -1)) + along(magnitude, slice(1, None))) * delta
        elif method == "left":
            increments = along(magnitude, slice(None, -1)) * delta
        else:
            raise ValueError(f"unknown method {method!r}, expected 'left' or 'trapezoid'")

    increments = (increments * units).to(to) if to else (increments * units).to_reduced_units()
    values = np.nan_to_num(increments.magnitude) if skipna else increments.magnitude
    cumulative = np.cumsum(values, axis=axis)
    if widths is None:
        # The diff-based rules yield n - 1 increments; the series starts at zero.
        leading = list(values.shape)
        leading[axis] = 1
        cumulative = np.concatenate([np.zeros(leading, dtype=cumulative.dtype), cumulative], axis=axis)

    out = xr.DataArray(
        ureg.Quantity(cumulative, increments.units),
        coords=da.coords,
        dims=da.dims,
        name=f"cumulative_{da.name}" if da.name else "cumulative",
    )
    if "long_name" in da.attrs:
        out.attrs["long_name"] = f"Cumulative {da.attrs['long_name']}"
    return out


def _search_id(regexp: str | Sequence[str], *sources: str) -> str | None:
    """
    Return the first capture group matched by any pattern in any source.

    Patterns are tried in order against each source in turn, so the caller can
    order them from most to least specific and let a general fallback catch the
    file names the specific pattern does not cover.

    Parameters
    ----------
    regexp : str or sequence of str
        One pattern, or several tried in order. Each must have one capture group.
    *sources : str
        Strings to search, e.g. the file path and the ``command`` attribute.
        Empty sources are skipped.

    Returns
    -------
    str or None
        The first captured identifier, or None when nothing matches.
    """
    for pattern in [regexp] if isinstance(regexp, str) else regexp:
        for source in sources:
            if not source:
                continue
            m = re.search(pattern, source)
            if m is not None:
                return m.group(1)
    return None


_CONFIG_META_SUFFIXES = ("_doc", "_type", "_units", "_option", "_choices")


def _normalize_config_value(value: Any) -> Any:
    """
    Bring one JSON-encoded PISM parameter into the attribute convention.

    ``Config::json()`` writes numbers as ``[value, units]`` pairs and flags as JSON
    booleans, whereas the per-parameter attributes hold the bare number and the
    strings ``"true"``/``"false"``. Downstream code was written against the
    attributes, so the JSON values are mapped onto that convention.

    Parameters
    ----------
    value : Any
        Value as decoded from the JSON string.

    Returns
    -------
    Any
        The value in attribute convention.
    """
    if isinstance(value, bool):
        return "true" if value else "false"
    if isinstance(value, list) and len(value) == 2 and isinstance(value[1], str):
        return value[0]
    return value


def decode_pism_config(config: xr.DataArray) -> dict[str, Any]:
    """
    Return PISM's configuration as a flat ``{parameter: value}`` dictionary.

    PISM records its configuration twice in every output file: as a JSON string in
    the data of the ``pism_config`` variable and as one attribute per parameter on
    the same variable. The JSON is preferred because it is one contiguous read,
    whereas the ~2300 attributes dominate the cost of opening a file (see
    ``docs/source/developer/ensemble_output_store.md``). The attributes are the
    fallback for files whose data carries no JSON, such as hand-made test files or
    output of PISM versions that predate the JSON blob.

    Both paths return the same dictionary: documentation attributes (``*_doc``,
    ``*_type``, ...) are dropped, and JSON values are normalised with
    :func:`_normalize_config_value`.

    Parameters
    ----------
    config : xarray.DataArray
        The ``pism_config`` variable as opened by xarray, either as the decoded
        0-d byte string, the raw ``|S1`` character array, or a scalar string.

    Returns
    -------
    dict[str, Any]
        Parameter names mapped to their values.
    """
    values = np.asarray(config.values)
    raw: Any = None
    if values.dtype.kind == "S":
        raw = values.tobytes() if values.ndim else values.item()
    elif values.dtype.kind in "UO" and values.size == 1:
        raw = values.reshape(-1)[0]

    if isinstance(raw, bytes):
        raw = raw.decode(errors="replace")
    text = raw.strip("\x00").strip() if isinstance(raw, str) else ""

    if text.startswith("{"):
        try:
            parsed = json.loads(text)
        except json.JSONDecodeError:
            parsed = None
        if isinstance(parsed, dict):
            return {k: _normalize_config_value(v) for k, v in parsed.items()}

    return {k: v for k, v in config.attrs.items() if not k.endswith(_CONFIG_META_SUFFIXES)}


def preprocess_netcdf(
    ds,
    exp_dim: str | None = "exp_id",
    exp_regexp: str | Sequence[str] | None = (r"_id_(.+?)_uq_\d+_", r"id_(.+?)_"),
    rgi_dim: str | None = "rgi_id",
    rgi_regexp: str | Sequence[str] | None = r"(RGI2000-v7\.0-[A-Z]-\d{2}-\d+)",
    uq_dim: str | None = "uq_id",
    uq_regexp: str | Sequence[str] | None = r"_uq_(\d+)",
    gcm_dim: str | None = "gcm_id",
    gcm_regexp: str | Sequence[str] | None = r"_gcm_(.+?)_exp_",
    drop_vars: list[str] | None = None,
    drop_dims: list[str] = ["nv4"],
    process_config: bool = True,
) -> xr.Dataset:
    r"""
    Add the identifiers encoded in the file name as dimensions.

    The experiment, RGI, UQ and GCM identifiers are read out of the source file name
    with regular expressions and added as length-one dimensions, so that a set of
    files opened with :func:`xarray.open_mfdataset` combines into one ensemble.
    Only `exp_dim` is required; each of the others is added when its pattern matches
    and silently skipped when it does not, which lets the same call handle glacier
    runs (``dh_RGI2000-v7.0-C-01-03383_id_0_uq_1_2000-01-01_2020-01-01.nc``), ice
    sheet runs (``spatial_GIS_g1200m_id_HIRHAM5-ERA5_YMM_1990_2019_uq_0_...nc``) and
    GCM-forced runs (``..._id_gcm_CESM2_exp_pdSST-futArcSIC_...nc``) alike.

    Patterns are matched against the name of the file the dataset was opened from
    first and, except for `uq_regexp`, against its full path next (the ISMIP7
    submission tree keeps the counter in a directory); a project directory called
    ``..._uq_50`` therefore cannot masquerade as a member id. `rgi_regexp`
    additionally falls back to the ``command`` attribute, where the RGI identifier
    shows up in the input paths of runs whose output file names do not carry it.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset to be processed.
    exp_dim : str or None, optional
        The name of the experiment dimension, by default "exp_id". ``None``
        adds no experiment dimension, for when another identifier is what the
        files are concatenated along.
    exp_regexp : str or sequence of str or None, optional
        Pattern(s) for the experiment identifier, tried in order. ``None``
        has the same effect as ``exp_dim=None``. By default the
        anchored ``_id_(.+?)_uq_\d+_`` first, so that a multi-token identifier such as
        ``HIRHAM5-ERA5_YMM_1990_2019`` is captured whole, then the looser
        ``id_(.+?)_`` for file names without a ``_uq_`` tag.
    rgi_dim : str or None, optional
        The name of the RGI dimension, by default "rgi_id". If None, no RGI dimension
        is added.
    rgi_regexp : str or sequence of str or None, optional
        Pattern(s) for the RGI identifier, by default ``r"(RGI2000-v7\.0-[A-Z]-\d{2}-\d+)"``.
        If None, no RGI dimension is added.
    uq_dim : str or None, optional
        The name of the UQ dimension, by default "uq_id". If None, no UQ dimension is
        added.
    uq_regexp : str or sequence of str or None, optional
        Pattern(s) for the UQ identifier, by default ``r"_uq_(\d+)"``. If None, no UQ
        dimension is added.
    gcm_dim : str or None, optional
        The name of the GCM dimension, by default "gcm_id". If None, no GCM dimension
        is added.
    gcm_regexp : str or sequence of str or None, optional
        Pattern(s) for the GCM identifier, by default ``r"_gcm_(.+?)_exp_"``. If None,
        no GCM dimension is added.
    drop_vars : list[str] or None, optional
        A list of variable names to be dropped from the dataset, by default None.
    drop_dims : list[str], optional
        A list of dimension names to be dropped from the dataset, by default ["nv4"].
    process_config : bool, optional
        If True, store ``pism_config`` as a JSON-encoded coordinate over the identifier
        dimensions, decoded with :func:`decode_pism_config` (the JSON blob in the
        variable's data, falling back to its attributes). If False, simply drop the
        pism_config variable and axis without re-adding it. By default True. A file
        that carries no ``pism_config`` at all — an ISMIP7 submission file, say — is
        handled as if this were False, rather than raising.

    Returns
    -------
    xarray.Dataset
        The dataset with the matched identifiers added as dimensions, and the
        requested variables and dimensions dropped.

    Raises
    ------
    ValueError
        If no `exp_regexp` pattern matches the source path.
    """

    source = str(ds.encoding.get("source", ""))
    # The file name is searched first. The member id comes from the name only:
    # a project directory such as ``..._pdd_uq_50/`` would otherwise stamp
    # ``uq_id = 50`` on every file. The other ids fall back to the full path,
    # which the ISMIP7 submission tree relies on (``.../CORE/C008/<file>``),
    # and the RGI id also to the ``command`` attribute.
    name = Path(source).name if source else ""
    command = str(ds.attrs.get("command", ""))

    expand_dims: list[str] = []
    expand_coords: dict[str, list[str]] = {}

    # Output that PISM did not write directly — an ISMIP7 submission file, say —
    # carries no ``pism_config``. Skip the config rather than failing: the
    # identifiers are the point of this function, and they come from the path.
    p_config = ds["pism_config"] if process_config and "pism_config" in ds else None

    ds = ds.drop_vars(["pism_config"], errors="ignore").drop_dims(["pism_config_axis"], errors="ignore")

    # Optional identifiers: a file name that does not carry one simply does not get
    # the dimension, so glacier, ice sheet and GCM-forced runs share one code path.
    for dim, regexp, sources in (
        (rgi_dim, rgi_regexp, (name, source, command)),
        (gcm_dim, gcm_regexp, (name, source)),
        (uq_dim, uq_regexp, (name,)),
    ):
        if dim is None or regexp is None:
            continue
        value = _search_id(regexp, *sources)
        if value is not None:
            expand_dims.append(dim)
            expand_coords[dim] = [value]

    # Unlike the optional identifiers above, a requested experiment dimension
    # that does not match is an error rather than a silent omission: it is the
    # dimension runs are concatenated along, and a file that quietly lacks it
    # would be merged into its neighbour instead of sitting beside it. Set
    # ``exp_dim=None`` when another dimension serves that role -- an ensemble
    # of one run, say, concatenated along ``uq_id``.
    if exp_dim is not None and exp_regexp is not None:
        m_exp_id = _search_id(exp_regexp, name, source)
        if m_exp_id is None:
            raise ValueError(f"{exp_regexp!r} does not match {source!r}")
        expand_dims.append(exp_dim)
        expand_coords[exp_dim] = [m_exp_id]

    ds = ds.expand_dims(expand_coords)

    if p_config is not None:
        # One JSON string per (uq_id, exp_id, ...), decoded from the blob PISM writes
        # (attributes only as a fallback). An absent or empty retreat file is
        # recorded as "false" so that the retreat method can be read off the config.
        config = decode_pism_config(p_config)
        if not config.get("geometry.front_retreat.prescribed.file"):
            config["geometry.front_retreat.prescribed.file"] = "false"

        config_json = json.dumps(OrderedDict(sorted(config.items())))
        shape = [1] * len(expand_dims)
        pism_config = xr.DataArray(
            np.array(config_json, dtype=object).reshape(shape),
            dims=expand_dims,
            coords=expand_coords,
            name="pism_config",
        )
        ds = ds.assign_coords(pism_config=pism_config)

    return ds.drop_vars(drop_vars, errors="ignore").drop_dims(drop_dims, errors="ignore")


def preprocess_config_rgi(
    ds,
    exp_regexp: str = "id_(.+?)_",
    rgi_regexp: str = r"(RGI2000-v7\.0-C-[^/\s]+)",
    exp_dim: str = "exp_id",
    rgi_dim: str = "rgi_id",
    drop_vars: list[str] | None = None,
    drop_dims: list[str] = ["nv4"],
) -> xr.Dataset:
    """
    Add experiment identifier to the dataset.

    This function processes the dataset by extracting an experiment identifier from the filename
    using a regular expression, adding it as a new dimension, and optionally dropping specified
    variables and dimensions from the dataset.

    Parameters
    ----------
    ds : xarray.Dataset
        The input dataset to be processed.
    exp_regexp : str, optional
        The regular expression pattern to extract the experiment identifier from the filename, by default "id_(.+?)_".
    rgi_regexp : str, optional
        The regular expression pattern to extract the RGI identifier from the filename, by default ``r"(RGI2000-v7\\.0-C-[^/\\s]+)"``.
    exp_dim : str, optional
        The name of the new experiment dimension to be added to the dataset, by default "exp_id".
    rgi_dim : str, optional
        The name of the new RGI dimension to be added to the dataset, by default "rgi_id".
    drop_vars : list[str]| None, optional
        A list of variable names to be dropped from the dataset, by default None.
    drop_dims : list[str], optional
        A list of dimension names to be dropped from the dataset, by default ["nv4"].

    Returns
    -------
    xarray.Dataset
        The processed dataset with the experiment identifier added as a new dimension, and specified variables and dimensions dropped.

    Raises
    ------
    AssertionError
        If the regular expression does not match any part of the filename.
    """

    m_rgi_id_re = re.search(rgi_regexp, ds.command)
    assert m_rgi_id_re is not None
    m_rgi_id = m_rgi_id_re.group(1)

    m_exp_id_re = re.search(exp_regexp, ds.encoding["source"])
    assert m_exp_id_re is not None
    m_exp_id = m_exp_id_re.group(1)

    p_config = ds["pism_config"]
    ds = ds.drop_vars(["pism_config"], errors="ignore").drop_dims(["pism_config_axis"], errors="ignore")
    ds = ds.expand_dims({rgi_dim: [m_rgi_id], exp_dim: [m_exp_id]})

    # List of suffixes to exclude
    suffixes_to_exclude = ["_doc", "_type", "_units", "_option", "_choices"]

    # Filter the dictionary and encode as a single JSON string per (rgi_id, exp_id)
    config = {k: v for k, v in p_config.attrs.items() if not any(k.endswith(suffix) for suffix in suffixes_to_exclude)}
    if "geometry.front_retreat.prescribed.file" not in config.keys():
        config["geometry.front_retreat.prescribed.file"] = "false"

    config_json = json.dumps(OrderedDict(sorted(config.items())))
    pism_config = xr.DataArray(
        np.array([[config_json]], dtype=object),
        dims=[rgi_dim, exp_dim],
        coords={rgi_dim: [m_rgi_id], exp_dim: [m_exp_id]},
        name="pism_config",
    )
    ds = ds.assign_coords(pism_config=pism_config)

    return ds.drop_vars(drop_vars, errors="ignore").drop_dims(drop_dims, errors="ignore")


def normalize_timeseries(
    ds: xr.Dataset | xr.DataArray,
    variables: str | Sequence[str] | None = None,
    reference_date: str | cftime.datetime | None = None,
) -> xr.Dataset | xr.DataArray:
    """
    Normalize time series by subtracting their values at a reference date.

    Parameters
    ----------
    ds : xr.Dataset or xr.DataArray
        The cumulative time series to normalize. A ``DataArray`` is normalized
        as a whole; a ``Dataset`` variable by variable.
    variables : str or sequence of str or None, optional
        For a ``Dataset``, the name(s) of the variables to normalize; ``None``
        (the default) takes every data variable with a ``time`` dimension.
        Ignored for a ``DataArray``.
    reference_date : str or date-like
        The date whose value is subtracted; the nearest time is used.

    Returns
    -------
    xr.Dataset or xr.DataArray
        The normalized time series, of the same type as ``ds``. Attributes,
        names and pint units are kept.

    Raises
    ------
    ValueError
        If ``reference_date`` is not given.

    Examples
    --------
    >>> import xarray as xr
    >>> import pandas as pd
    >>> time = pd.date_range("1990-01-01", "1995-01-01", freq="YE")
    >>> data = xr.Dataset({
    ...     "cumulative_var": ("time", [10, 20, 30, 40, 50, 60]),
    ... }, coords={"time": time})
    >>> normalize_timeseries(data, "cumulative_var", reference_date="1992-01-01")["cumulative_var"].values
    array([-10,   0,  10,  20,  30,  40])
    >>> normalize_timeseries(data["cumulative_var"], reference_date="1992-01-01").values
    array([-10,   0,  10,  20,  30,  40])
    """
    if reference_date is None:
        raise ValueError("normalize_timeseries() needs a reference_date")

    with xr.set_options(keep_attrs=True):
        if isinstance(ds, xr.DataArray):
            return ds - ds.sel(time=reference_date, method="nearest")

        if variables is None:
            names = [str(name) for name in ds.data_vars if "time" in ds[name].dims]
        else:
            names = [variables] if isinstance(variables, str) else list(variables)
        # Assign one variable at a time. ``ds[["a"]] -= ...`` takes a different
        # ``__setitem__`` branch for a single-element list than for a longer one
        # and fails with "cannot directly convert an xarray.Dataset into a numpy
        # array", so a one-variable list used to be an error while both a bare
        # string and a two-variable list worked.
        reference = ds[names].sel(time=reference_date, method="nearest")
        for name in names:
            ds[name] = ds[name] - reference[name]
        return ds


def standardize_variable_names(ds: xr.Dataset, name_dict: Mapping[Any, Hashable] | None) -> xr.Dataset:
    """
    Standardize variable names in an xarray Dataset.

    Parameters
    ----------
    ds : xr.Dataset
        The xarray Dataset whose variable names need to be standardized.
    name_dict : Mapping[Any, Hashable] or None
        A dictionary mapping the current variable names to the new standardized names.
        If None, no renaming is performed.

    Returns
    -------
    xr.Dataset
        The xarray Dataset with standardized variable names.

    Examples
    --------
    >>> import xarray as xr
    >>> ds = xr.Dataset({'temp': ('x', [1, 2, 3]), 'precip': ('x', [4, 5, 6])})
    >>> name_dict = {'temp': 'temperature', 'precip': 'precipitation'}
    >>> standardize_variable_names(ds, name_dict)
    <xarray.Dataset>
    Dimensions:      (x: 3)
    Dimensions without coordinates: x
    Data variables:
        temperature   (x) int64 1 2 3
        precipitation (x) int64 4 5 6
    """
    return ds.rename_vars(name_dict)
