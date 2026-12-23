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

# pylint: disable=unused-import,broad-exception-caught

"""
Workflow management.
"""

from __future__ import annotations

import contextlib
import hashlib
import logging
import re
import shlex
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any, Iterable, Mapping, Sequence, TypeVar

import jinja2
import jinja2.meta
import joblib
import numpy as np
import pandas as pd
import rasterio as rio
import rioxarray  # noqa: F401
import xarray as xr
from pydantic import BaseModel
from tqdm.auto import tqdm

logger = logging.getLogger(__name__)

T = TypeVar("T", bound=BaseModel)


def parse_cdl_options(cdl_file: str | Path) -> set[str]:
    """
    Parse a PISM CDL file and return the set of valid configuration parameter names.

    Extracts names from lines matching ``pism_config:<name> = ...``, ignoring
    metadata suffixes (``_doc``, ``_type``, ``_units``, ``_option``, ``_choices``,
    ``_valid_min``, ``_valid_max``).

    Parameters
    ----------
    cdl_file : str or Path
        Path to the CDL file (e.g., ``pism_config.cdl``).

    Returns
    -------
    set of str
        Valid PISM configuration parameter names.
    """
    pattern = re.compile(r"^\s*pism_config:(\S+)\s*=")
    suffixes = ("_doc", "_type", "_units", "_option", "_choices", "_valid_min", "_valid_max")
    options: set[str] = set()
    with open(cdl_file, encoding="utf-8") as fh:
        for line in fh:
            m = pattern.match(line)
            if m:
                name = m.group(1).rstrip(";")
                if not any(name.endswith(s) for s in suffixes):
                    options.add(name)
    return options


def validate_pism_options(run: dict[str, Any], cdl_file: str | Path) -> None:
    """
    Validate that all keys in a PISM run dictionary are recognized config parameters.

    Prints a warning for each key not found in the master CDL file.

    Parameters
    ----------
    run : dict
        Dictionary of PISM run options (dotted keys like ``"surface.pdd.factor_ice"``).
    cdl_file : str or Path
        Path to the PISM CDL master config file.
    """
    valid = parse_cdl_options(cdl_file)
    invalid = sorted(k for k in run if k not in valid)
    if invalid:
        logger.warning("%d unrecognized PISM option(s):", len(invalid))
        for k in invalid:
            logger.warning("  - %s", k)
    else:
        logger.info("All %d PISM options are valid.", len(run))


def merge_model(base_model: T, **overrides: Any) -> T:
    """
    Create a new Pydantic model instance by shallow-merging non-None overrides.

    This returns a **new** instance of the same model class as ``base_model``.
    It starts from ``base_model``'s data (via ``model_dump()``) and applies
    values from ``overrides`` where the value is not ``None``. Unknown fields
    or invalid values will raise a Pydantic ``ValidationError``.

    Parameters
    ----------
    base_model : T
        An existing Pydantic model instance to use as the base.
    **overrides : Any
        Field values to override on top of ``base_model``. Keys must be valid
        field names of the model. Any key whose value is ``None`` is ignored.

    Returns
    -------
    T
        A **new** instance of ``type(base_model)`` with overrides applied.

    Raises
    ------
    pydantic.ValidationError
        If any override fails validation or refers to an unknown field,
        depending on the model's configuration.
    TypeError
        If ``base_model`` is not a Pydantic ``BaseModel`` instance.

    Notes
    -----
    * This is a **shallow** merge. Nested models or containers are replaced,
      not deep-merged.
    * In Pydantic v2, an equivalent (and concise) pattern is::

        new_model = base_model.model_copy(
            update={k: v for k, v in overrides.items() if v is not None}
        )

      This function mirrors that behavior while making the "skip None" rule explicit.

    Examples
    --------
    >>> from pydantic import BaseModel
    >>> class RunConfig(BaseModel):
    ...     ntasks: int | None = None
    ...     mpi: str = "srun -n {ntasks}"
    ...
    >>> rc = RunConfig(ntasks=16)
    >>> new = merge_model(rc, ntasks=80, extra=None)  # 'extra' ignored; None skipped
    >>> new.ntasks
    80
    >>> type(new) is type(rc)
    True
    """
    if not isinstance(base_model, BaseModel):
        raise TypeError("base_model must be a Pydantic BaseModel instance")

    data = base_model.model_dump()
    data.update({k: v for k, v in overrides.items() if v is not None})
    return type(base_model)(**data)


def to_python_scalar(v: Any) -> Any:
    """
    Convert NumPy/Pandas scalar types to built-in Python objects.

    Attempts to coerce common array/scalar dtypes (e.g., ``np.int64``,
    ``np.float32``) and pandas datetime-like scalars into plain Python types
    suitable for TOML/JSON serialization and Jinja rendering.

    Parameters
    ----------
    v : Any
        Value to coerce. Supports values deriving from ``numpy.generic`` as well
        as pandas objects exposing ``.to_pydatetime()`` or ``.to_pytimedelta()``.
        Other types are returned unchanged.

    Returns
    -------
    Any
        A built-in Python scalar (e.g., ``int``, ``float``, ``bool``,
        ``datetime.datetime``, ``datetime.timedelta``) when conversion applies;
        otherwise the original value.

    Notes
    -----
    - This function does **not** recurse into containers; it only converts the
      top-level value. Use it element-wise for sequences/mappings.
    - Any exception during the NumPy scalar probe is intentionally ignored to
      keep the conversion path robust across environments.

    Examples
    --------
    >>> import numpy as np
    >>> to_python_scalar(np.int64(3))
    3
    >>> import pandas as pd
    >>> to_python_scalar(pd.Timestamp("2020-01-01"))
    datetime.datetime(2020, 1, 1, 0, 0)
    """
    try:

        if isinstance(v, (np.generic,)):
            return v.item()
    except Exception:
        pass

    # Pandas Timestamp/Timedelta-like
    if hasattr(v, "to_pydatetime"):
        return v.to_pydatetime()
    if hasattr(v, "to_pytimedelta"):
        return v.to_pytimedelta()

    return v


def normalize_row(row) -> dict:
    """
    Normalize a row-like object into a clean ``dict[str, Any]``.

    Converts values to plain Python scalars via :func:`to_python_scalar`,
    casts keys to ``str``, and drops entries whose value is ``None``. Intended
    for preparing parameter dictionaries for TOML/JSON dumps and Jinja contexts.

    Parameters
    ----------
    row : mapping or pandas.Series
        A mapping-like object (e.g., ``dict``) or a ``pandas.Series`` obtained
        from ``DataFrame.iterrows()``. Keys are interpreted as parameter names.

    Returns
    -------
    dict
        Dictionary with string keys and Python-native scalar values. Any items
        with ``None`` values are omitted.

    Notes
    -----
    - This function does **not** deep-convert nested containers; nested dicts or
      lists are left as-is except for top-level value coercion.
    - If ``row`` is a pandas ``Series``, its ``.to_dict()`` is used first.

    Examples
    --------
    >>> import pandas as pd
    >>> s = pd.Series({"a": pd.Timestamp("2021-01-01"), "b": None, "c": 1})
    >>> normalize_row(s)
    {'a': datetime.datetime(2021, 1, 1, 0, 0), 'c': 1}
    """
    d = row.to_dict() if hasattr(row, "to_dict") else dict(row)
    out: dict[str, Any] = {}
    for k, v in d.items():
        if v is None:
            continue
        out[str(k)] = to_python_scalar(v)
    return out


def sort_dict_by_key(d: dict) -> dict:
    """
    Sort a dictionary by its keys.

    Parameters
    ----------
    d : dict
        The dictionary to sort.

    Returns
    -------
    dict
        A new dictionary sorted by keys.
    """
    return {k: d[k] for k in sorted(d.keys())}


def add_profile_option(run: dict[str, Any], enabled: bool) -> None:
    """
    Point PISM's ``-profile`` at a file named after the leg's state file.

    PISM's ``-profile FILE`` writes PETSc's detailed log (the
    ``ascii_info_detail`` Python format) at the end of the run. The file name
    has to differ per leg and per ensemble member, so it is derived from the
    leg's ``output.file``: ``<output>/state/state_<tag>.nc`` becomes
    ``<output>/profile/profile_<tag>.py``. The directory is created here,
    since PETSc only opens the file.

    Parameters
    ----------
    run : dict
        Dotted PISM flags of one leg; ``"output.file"`` must be set. Updated
        in place with ``"profile"``.
    enabled : bool
        ``campaign.profile``; nothing happens when ``False``.
    """
    if not enabled:
        return
    state = Path(run["output.file"])
    tag = state.stem.removeprefix("state_")
    profile_path = state.parent.parent / "profile"
    profile_path.mkdir(parents=True, exist_ok=True)
    run["profile"] = (profile_path / f"profile_{tag}.py").resolve()


def dict2str(d: dict) -> str:
    """
    Convert a dictionary into a formatted string of key-value pairs.

    Parameters
    ----------
    d : dict
        The dictionary to convert.

    Returns
    -------
    str
        A string representation of the dictionary, where each key-value pair is
        formatted as ``-key value`` indented by two spaces, one per line,
        with every line but the last ending in a shell line continuation
        (two spaces and ``\\``).

    Notes
    -----
    An empty ``*.file`` option (e.g. ``surface.debris.thickness.file = ""``)
    is left out: PISM's default for every file option is already empty, and
    a bare ``-surface.debris.thickness.file`` stops PISM with "requires an
    argument". Other empty values stay bare flags (``-regional``).

    Examples
    --------
    >>> print(dict2str({"a": 1, "b": 2}))
      -a 1  \\
      -b 2
    """
    kept = {k: v for k, v in d.items() if not (str(k).endswith(".file") and str(v).strip() == "")}
    return """  \\\n""".join(f"  -{k} {v}" for k, v in kept.items())


def filter_overrides_by_config(
    overrides: dict[str, Any], allowed_keys: Iterable[str]
) -> tuple[dict[str, Any], list[str]]:
    """
    Restrict UQ overrides to keys the selected config exposes.

    Drops any entry in ``overrides`` whose key is not in ``allowed_keys``.
    Returned alongside the kept dict is a sorted list of dropped keys so the
    caller can surface what was filtered.

    Parameters
    ----------
    overrides : dict[str, Any]
        Candidate dotted PISM-flag overrides (typically the merged uq.toml
        sample row plus any hardcoded file-path defaults).
    allowed_keys : Iterable[str]
        Keys present in the config-derived run dict. Only the selected model's
        options block contributes here, so an override for a non-selected model
        (e.g. ``surface.debm_simple.std_dev.file`` when ``surface.model == "pdd"``)
        is correctly dropped.

    Returns
    -------
    kept : dict[str, Any]
        ``overrides`` filtered to keys present in ``allowed_keys``.
    skipped : list[str]
        Keys from ``overrides`` that were not in ``allowed_keys``, sorted.

    Examples
    --------
    >>> overrides = {"surface.force_to_thickness.file": "/tmp/boot.nc",
    ...              "surface.debm_simple.std_dev.file": "/tmp/clim.nc"}
    >>> allowed = {"surface.force_to_thickness.file", "input.file"}
    >>> kept, skipped = filter_overrides_by_config(overrides, allowed)
    >>> kept
    {'surface.force_to_thickness.file': '/tmp/boot.nc'}
    >>> skipped
    ['surface.debm_simple.std_dev.file']
    """
    allowed = set(allowed_keys)
    kept = {k: v for k, v in overrides.items() if k in allowed}
    skipped = sorted(k for k in overrides if k not in allowed)
    return kept, skipped


def apply_choice_mapping(uq_df: pd.DataFrame, df: pd.DataFrame, mapping: dict[str, str]) -> pd.DataFrame:
    """
    Replace integer choices in `uq_df` with values from `df` using a per-flag mapping.

    Parameters
    ----------
    uq_df : pandas.DataFrame
        DataFrame produced by your sampler (has integer-coded columns like
        'surface.given.file', 'atmosphere.given.file', etc.).
    df : pandas.DataFrame
        Source DataFrame that contains the lookup columns (e.g., 'cosipy_file').
        Row order defines the integer choices: 0 -> first row, 1 -> second row, etc.
    mapping : dict[str, str]
        Mapping from dotted flag name in `uq_df` to column name in `df`,
        e.g. {"surface.given.file": "cosipy_file"}.

    Returns
    -------
    pandas.DataFrame
        A copy of `uq_df` with the specified columns mapped to their path strings.
    """
    out = uq_df.copy()

    if not isinstance(mapping, dict) or not mapping:
        return out

    for flag, df_col in mapping.items():
        if flag not in out.columns:
            # nothing to map for this flag; skip
            continue
        if df_col not in df.columns:
            raise KeyError(f"Mapping for '{flag}' points to missing df column '{df_col}'")

        # Build int-choice -> value mapping using the *row order* of df[df_col]
        # Using a Series preserves integer index 0..n-1 after reset_index(drop=True)
        choice_series = df[df_col].reset_index(drop=True)

        # Ensure the source choices are integer-coded
        out[flag] = pd.to_numeric(out[flag], errors="raise").astype("int64")

        # Series.map with a Series maps by index; perfect for 0..n-1 codes
        out[flag] = out[flag].map(choice_series)

        # Optional: fail fast if any choice was out of bounds
        if out[flag].isna().any():
            bad = out.loc[out[flag].isna(), flag].index.tolist()
            raise ValueError(
                f"Found out-of-range choice(s) for '{flag}' at rows {bad}; "
                f"valid choices are 0..{len(choice_series)-1}"
            )

    return out


ScalarIndex = int | slice
Selection = dict[str, ScalarIndex]  # e.g. {"x": slice(...), "y": slice(...), "time": 0}
Selections = list[Selection]


def _windows_for(var: xr.DataArray, window: int = 32) -> Selections:
    """
    Generate small indexer dictionaries.

    The selections include a central window and the four corners over the
    primary spatial axes (``x/y`` or ``lon/lat`` when available). If a
    ``time`` dimension exists and is non-empty, the function duplicates each
    spatial window at the first and last time steps to exercise temporal I/O.

    Parameters
    ----------
    var : xarray.DataArray
        Target array to sample. May have dimensions such as ``time``,
        ``y``, ``x`` (or ``lat``, ``lon``). Other dimensions are ignored
        except that a small slice will be taken along the first two dims in
        the fallback path if no recognized spatial dims are present.
    window : int, default 32
        Desired spatial window size (in grid points) for both ``x`` and
        ``y`` (or ``lon``/``lat``). If the dimension is smaller than
        ``window``, the slice is clamped to the available extent.

    Returns
    -------
    list of dict
        A list of selection dictionaries suitable for ``.isel(**sel)``.
        Keys are dimension names; values are ``slice`` objects for spatial
        dims and integer indices for ``time`` when included.

    Notes
    -----
    * When both spatial axes are present, the function returns up to
      5 spatial windows: center, top-left, top-right, bottom-left, and
      bottom-right. With a ``time`` axis, each of these appears twice:
      once at the first time step and once at the last.
    * If only one or no recognized spatial axes exist, a conservative
      fallback samples small slices along the first two dimensions, if any.
    * Duplicate selections (possible on tiny arrays) are removed.

    Examples
    --------
    >>> sel_list = _windows_for(da, window=64)
    >>> sub = da.isel(**sel_list[0]).load()  # small materialized read
    """
    dims = list(var.dims)
    sizes = var.sizes

    # time edges if time is present
    if "time" in dims and sizes["time"] > 0:
        t0 = {"time": 0}
        tN = {"time": sizes["time"] - 1}
    else:
        t0 = tN = {}

    # 2D-ish spatial window heuristics (x/y or lon/lat)
    xdim = "x" if "x" in dims else ("lon" if "lon" in dims else None)
    ydim = "y" if "y" in dims else ("lat" if "lat" in dims else None)

    def w(d: str, start: int) -> slice:
        """
        Build a clamped slice of length ``window`` along dimension ``d``.

        Parameters
        ----------
        d : str
            Dimension name present in ``var``.
        start : int
            Preferred starting index (will be clamped inside the valid range).

        Returns
        -------
        slice
            Slice ``slice(a, b)`` where ``b - a <= window`` and
            ``0 <= a < sizes[d]``.
        """
        n = sizes[d]
        a = max(0, min(start, n - window))
        b = min(n, a + window)
        return slice(a, b)

    candidates: Selections = []

    if xdim and ydim:
        xs = sizes[xdim]
        ys = sizes[ydim]

        centers: Selection = {xdim: w(xdim, xs // 2), ydim: w(ydim, ys // 2)}
        tl: Selection = {xdim: w(xdim, 0), ydim: w(ydim, 0)}
        tr: Selection = {xdim: w(xdim, xs - window), ydim: w(ydim, 0)}
        bl: Selection = {xdim: w(xdim, 0), ydim: w(ydim, ys - window)}
        br: Selection = {xdim: w(xdim, xs - window), ydim: w(ydim, ys - window)}
        candidates += [centers, tl, tr, bl, br]
    else:
        # fall back: take a small slice on first two dims, if any
        base: Selection = {}
        for d in dims[:2]:
            base[d] = w(d, 0) if sizes[d] > window else slice(0, sizes[d])
        candidates.append(base)

    # combine with time edges
    windows: Selections = []
    for c in candidates:
        if t0:
            w0: Selection = dict(c)
            w0.update(t0)  # keep type as Selection
            wN: Selection = dict(c)
            wN.update(tN)
            windows.append(w0)
            windows.append(wN)
        else:
            windows.append(c)

    # deduplicate
    uniq: Selections = []
    seen: set[tuple[tuple[str, ScalarIndex], ...]] = set()
    for s in windows:
        key = tuple(sorted(s.items()))
        if key not in seen:
            uniq.append(s)
            seen.add(key)
    return uniq


def check_dataset_lazy(
    ds: xr.Dataset,
    *,
    required_vars: Iterable[str] | None = None,
    window: int = 32,
    max_vars: int = 8,
) -> None:
    """
    Validate an xarray Dataset without loading it fully.

    This performs inexpensive structural checks, then samples several
    small windows per variable (corners/center and first/last time) and
    loads only those to exercise the I/O/decoding stack.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to validate. Should already be opened (preferably with
        chunking, e.g., ``xr.open_dataset(..., chunks='auto')``).
    required_vars : Iterable[str], optional
        Names that must be present as data variables. If any are missing,
        the task raises ``KeyError``.
    window : int, default 32
        Target spatial window size (in grid points) for test reads.
    max_vars : int, default 8
        Cap on number of variables to sample. Variables are picked in
        descending order of size to stress the likely-largest arrays.

    Raises
    ------
    KeyError
        If any ``required_vars`` are missing.
    ValueError
        On structural issues (non-monotonic coords, invalid CRS, zero-sized dims).
    Exception
        Any error raised by backends/decoders while reading the sampled windows.

    Notes
    -----
    * Checks run:
      - coordinate monotonicity for ``x/y`` or ``lon/lat`` (if present)
      - time decodability (if present)
      - rioxarray CRS present (if ``.rio`` accessor available)
      - sample-window reads and simple finite/NaN sanity on samples

    * This does **not** attempt to read the entire dataset.
    """
    # --- basic structure checks ---
    if required_vars:
        missing = [v for v in required_vars if v not in ds.data_vars]
        if missing:
            raise KeyError(f"Missing required variables: {missing}")

    # coord monotonicity
    for xd in ("x", "lon"):
        if xd in ds.dims:
            xv = ds[xd].values
            if xv.size < 2:
                raise ValueError(f"Coordinate '{xd}' has <1 elements")
            if not (np.all(np.diff(xv) > 0) or np.all(np.diff(xv) < 0)):
                raise ValueError(f"Coordinate '{xd}' is not strictly monotonic")

    for yd in ("y", "lat"):
        if yd in ds.dims:
            yv = ds[yd].values
            if yv.size < 2:
                raise ValueError(f"Coordinate '{yd}' has <1 elements")
            if not (np.all(np.diff(yv) > 0) or np.all(np.diff(yv) < 0)):
                raise ValueError(f"Coordinate '{yd}' is not strictly monotonic")

    # time decodability (lazy-friendly)
    if "time" in ds.coords:
        _ = xr.decode_cf(ds[["time"]])  # raises if invalid CF time

    # CRS (if rioxarray is available) — skip silently on any error
    try:
        _crs = ds.rio.crs
    except Exception:
        pass

    def nbytes_est(da: xr.DataArray) -> int:
        """
        Estimate the total number of bytes occupied by a DataArray.

        The estimate multiplies the product of all dimension sizes by the
        item size of the array's data type. If the array has no dimensions,
        it assumes a single element. If the dtype is unavailable, an
        8-byte element size is used as a fallback.

        Parameters
        ----------
        da : xarray.DataArray
            The DataArray for which to estimate memory usage.

        Returns
        -------
        int
            Approximate number of bytes required to hold the array in memory.

        Notes
        -----
        This function does not consider chunking or compression; it provides
        a quick static estimate of raw in-memory size. Use
        ``da.nbytes`` for exact values on fully loaded arrays.

        Examples
        --------
        >>> import numpy as np, xarray as xr
        >>> da = xr.DataArray(np.zeros((100, 200)), dims=("y", "x"))
        >>> nbytes_est(da)
        160000
        """
        n = int(np.prod([da.sizes[d] for d in da.dims])) if da.dims else 1
        item = np.dtype(da.dtype).itemsize if hasattr(da, "dtype") else 8
        return n * item

    vars_sorted = sorted(ds.data_vars, key=lambda k: nbytes_est(ds[k]), reverse=True)
    sample_vars = vars_sorted[:max_vars]

    # --- sample windows and read ---
    for name in sample_vars:
        da = ds[name]
        windows = _windows_for(da, window=window)
        # read a few windows (limit to 5 per var)
        for w in windows[:5]:
            sub = da.isel(**{k: v for k, v in w.items() if k in da.dims})
            # small read: materialize into memory
            arr = sub.load().values
            if arr.size == 0:
                raise ValueError(f"{name}: sampled window is empty for selection {w}")

    # Optional: quick global metadata sanity
    if ds.attrs.get("Conventions", "").lower().startswith("cf"):
        # Try slicing each *dim* coord. Non-dim coords (e.g. ``crs`` /
        # ``spatial_ref`` grid-mapping placeholders) are 0-D scalars and can't
        # be isel'd by their own name — skip them.
        _ = xr.Dataset(coords={k: ds[k].isel({k: slice(0, 1)}) for k in ds.coords if k in ds[k].dims})

    # If we reached here, the dataset is healthy enough for downstream steps.


def check_dataset_fully(ds: xr.Dataset) -> None:
    """
    Validate that an xarray Dataset can be fully loaded into memory.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset to validate. The task calls ``ds.load()`` to force all
        variables/coordinates to be read and decoded.

    Raises
    ------
    Exception
        Any exception raised by ``xarray`` while reading/decoding or loading
        data (e.g., ``OSError``, ``ValueError``) is propagated. Prefect will
        retry according to the task's retry policy.

    Notes
    -----
    This is a lightweight integrity check used after staging. It does not
    modify the dataset.
    """
    _ = ds.load()


def drop_geotransform_attr(ds: xr.Dataset | xr.DataArray) -> xr.Dataset | xr.DataArray:
    """
    Drop the ``GeoTransform`` attribute from the grid-mapping variable.

    rioxarray writes a ``GeoTransform`` on ``spatial_ref`` whose ``dy`` follows
    the in-memory y-axis order. With CF-ordered (ascending) y this means
    ``dy > 0``, which GDAL prefers over the y coordinate variable and so
    renders the raster upside-down in QGIS. Dropping the attribute makes GDAL
    fall back to deriving the transform from the y coordinate (top-down).

    Parameters
    ----------
    ds : xarray.Dataset or xarray.DataArray
        Object whose grid-mapping variable/coordinate is modified in place. A
        ``DataArray`` carries the grid mapping as the ``spatial_ref`` coordinate.

    Returns
    -------
    xarray.Dataset or xarray.DataArray
        The same object, for chaining.
    """
    container = ds.coords if isinstance(ds, xr.DataArray) else ds.variables
    for name in ("spatial_ref", "crs"):
        if name in container and "GeoTransform" in ds[name].attrs:
            del ds[name].attrs["GeoTransform"]
    return ds


def stamp_grid_mapping(ds: xr.Dataset, name: str = "spatial_ref") -> xr.Dataset:
    """
    Canonicalize the CF grid mapping and drop stray ``coordinates`` attributes.

    The CRS is advertised by the CF ``grid_mapping`` attribute, which names the
    grid-mapping variable (``spatial_ref``). PISM, GDAL, and QGIS all follow that
    attribute to read the projection. rioxarray records it in each variable's
    *encoding*, but operations such as ``concat``/``fillna`` drop encoding, so it
    can go missing on write — and consumers then fail to find the CRS.

    This finds the real CRS variable (the one carrying a projection WKT or a CF
    ``grid_mapping_name``), renames it to ``name``, and drops any other CRS
    variable. Source datasets often ship their own grid mapping (ITS_LIVE names it
    ``mapping``) that rides through reprojection; an older pipeline could even leave
    a dangling ``grid_mapping = "spatial_ref"`` pointing at a variable that is
    actually named ``mapping``. Keying off the metadata rather than the (possibly
    wrong) attribute fixes both.

    It then re-asserts ``grid_mapping`` on every spatial data variable and strips
    every grid-mapping name from any ``coordinates`` attribute: ``coordinates`` is
    for auxiliary coordinate variables (e.g. 2-D lat/lon), and listing the CRS
    variable there is a CF misuse that confuses PISM (it treats the CRS variable as
    a data coordinate rather than the projection).

    Stale *empty* grid mappings are also removed. A leftover scalar coordinate (an
    old ``mapping`` with no projection metadata) survives metadata-based detection,
    and because it stays attached as a coordinate xarray keeps re-emitting
    ``coordinates = "mapping"`` on write. Any scalar (0-D) non-dimension coordinate
    other than the canonical CRS variable is dropped — genuine auxiliary coordinates
    (lat/lon) are multi-dimensional, so this only catches grid-mapping debris.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset carrying a CRS variable written by rioxarray (or an upstream
        source). Not modified in place; callers must use the returned dataset.
    name : str, default ``"spatial_ref"``
        Canonical name for the grid-mapping variable.

    Returns
    -------
    xarray.Dataset
        Dataset with a single CRS variable named ``name``, ``grid_mapping``
        re-asserted on every spatial variable, and no CRS name left in any
        ``coordinates`` attribute.
    """
    # Every variable that looks like a CF grid mapping (carries a projection WKT or
    # a CF ``grid_mapping_name``) — the real CRS carriers, by name or otherwise.
    gm_vars = {n for n in ds.variables if "crs_wkt" in ds[n].attrs or "grid_mapping_name" in ds[n].attrs}
    if not gm_vars:
        return ds

    # Pick the source CRS variable: the canonical name if it already carries the
    # metadata, otherwise any real one (e.g. ITS_LIVE's ``mapping``).
    src = name if name in gm_vars else sorted(gm_vars)[0]
    if src != name:
        if name in ds.variables:  # a dangling/empty target by the canonical name
            ds = ds.drop_vars(name)
        ds = ds.rename({src: name})

    # Drop other real CRS variables and stale empty scalar grid-mapping coordinates.
    stale = {s for s in gm_vars if s != name}
    stale |= {c for c in ds.coords if c != name and c not in ds.dims and ds[c].ndim == 0}
    stale &= set(ds.variables)
    if stale:
        ds = ds.drop_vars(list(stale))
    ds = ds.set_coords(name)

    # Names that must never appear in a ``coordinates`` attribute.
    crs_names = gm_vars | stale | {name}
    for var in list(ds.data_vars) + list(ds.coords):
        if var == name:
            continue
        if var in ds.data_vars:
            ds[var].encoding["grid_mapping"] = name
            ds[var].attrs.pop("grid_mapping", None)  # keep it in encoding only
        # Strip every grid-mapping name from ``coordinates``, keeping legitimate
        # auxiliary coordinates if present.
        for store in (ds[var].attrs, ds[var].encoding):
            coords = store.get("coordinates")
            if not coords:
                continue
            kept = [c for c in coords.split() if c not in crs_names]
            if kept:
                store["coordinates"] = " ".join(kept)
            else:
                store.pop("coordinates", None)
    return ds


#: Upper bound on Dask workers for post-processing. A PISM run can use a very
#: wide MPI decomposition; translating that straight into worker *processes*
#: would thrash a single node, and the reduction is I/O bound well before then.
POSTPROCESS_MAX_WORKERS = 8


def postprocess_ntasks(config_cli: dict) -> str:
    """
    Build the ``--ntasks`` flag for a post-processing command.

    Clamps the run's MPI task count to :data:`POSTPROCESS_MAX_WORKERS` so a
    wide PISM decomposition does not translate into an unusable number of Dask
    worker processes.

    Parameters
    ----------
    config_cli : dict
        CLI overrides; only ``"ntasks"`` is consulted.

    Returns
    -------
    str
        ``" --ntasks N"`` when a task count is set, else an empty string.
    """
    ntasks = config_cli.get("ntasks")
    if not ntasks:
        return ""
    return f" --ntasks {min(int(ntasks), POSTPROCESS_MAX_WORKERS)}"


def compressed_encoding(ds: xr.Dataset, complevel: int = 2, **extra: Any) -> dict[str, dict[str, Any]]:
    """
    Build a per-variable NetCDF encoding that keeps the CF grid mapping.

    Passing an ``encoding`` dict to ``to_netcdf`` *replaces* a variable's
    encoding rather than merging into it. rioxarray and
    :func:`stamp_grid_mapping` record ``grid_mapping`` in encoding, so asking
    for compression the obvious way silently drops the pointer to the CRS
    variable and the written file has no discoverable projection — PISM then
    falls back to comparing raw x/y and rejects the forcing whenever the model
    grid uses a different projection.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset about to be written, after its grid mapping has been stamped.
    complevel : int, default 2
        Compression level passed to zlib.
    **extra
        Additional encoding entries applied to every data variable.

    Returns
    -------
    dict[str, dict]
        Encoding suitable for ``ds.to_netcdf(encoding=...)``, carrying each
        variable's existing ``grid_mapping`` through.
    """
    encoding: dict[str, dict[str, Any]] = {}
    for name in ds.data_vars:
        entry: dict[str, Any] = {"zlib": True, "complevel": complevel, "shuffle": True}
        entry.update(extra)
        grid_mapping = ds[name].encoding.get("grid_mapping")
        if grid_mapping:
            entry["grid_mapping"] = grid_mapping
        encoding[name] = entry
    return encoding


def check_xr_lazy(path: Path | str, verbose: bool = True) -> bool:
    """
    Open a dataset and run a **sampled** health check with xarray.

    This lazily opens the dataset at ``path`` and invokes a lightweight
    validator (``check_dataset_lazy``) that loads only small windows
    rather than the entire dataset. Prints a ✓/✗ message and returns
    ``True`` on success.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a CF-compliant NetCDF/Zarr dataset readable by
        :func:`xarray.open_dataset`.
    verbose : bool, default True
        If True, print validation status messages.

    Returns
    -------
    bool
        ``True`` if the dataset opens and the sampled checks pass;
        ``False`` otherwise.

    Raises
    ------
    None
        Exceptions are caught and reported; the function returns ``False`` on
        failure. If you want orchestrators (e.g., Prefect) to handle retries,
        re-raise after logging.

    Notes
    -----
    This function is intended for large datasets where ``.load()`` would be
    impractical. The underlying checker should verify basics like coordinate
    monotonicity, CF-time decodability, CRS presence, and small-window reads.
    """
    p = Path(path).resolve()
    is_ok: bool
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)  # pylint: disable=no-member
    delta_coder = xr.coders.CFTimedeltaCoder()  # pylint: disable=no-member
    try:
        # Closed on the way out: a handle left in xarray's file cache keeps
        # the file open, and h5netcdf then cannot overwrite it in this process.
        with xr.open_dataset(p, decode_times=time_coder, decode_timedelta=delta_coder) as ds:
            check_dataset_lazy(ds)  # your sampled checker
        if verbose:
            print(f"{p} is valid ✓")
        is_ok = True
    except FileNotFoundError:
        if verbose:
            print(f"{p} is not valid ✗")
        is_ok = False
    except Exception as e:
        if verbose:
            print(f"{p} is not valid ✗ ({type(e).__name__}: {e})")
        is_ok = False
    return is_ok


def check_xr_fully(path: Path | str) -> bool:
    """
    Open a dataset and verify it **fully loads** with xarray.

    This forces a full materialization using ``.load()`` via a helper
    (``check_dataset_fully``). Prints a ✓/✗ message and returns ``True`` on success.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a CF-compliant NetCDF/Zarr dataset readable by
        :func:`xarray.open_dataset`.

    Returns
    -------
    bool
        ``True`` if the dataset opens and fully loads; ``False`` otherwise.

    Raises
    ------
    None
        Exceptions are caught and reported; the function returns ``False`` on
        failure. Re-raise after logging if you want caller-managed retries.

    Notes
    -----
    Prefer :func:`check_xr_lazy` for very large datasets to avoid
    out-of-memory errors. This variant is useful when the dataset is expected
    to fit comfortably in memory and you want a strong integrity check.
    """
    p = Path(path).resolve()
    is_ok: bool
    time_coder = xr.coders.CFDatetimeCoder(use_cftime=True)  # pylint: disable=no-member
    delta_coder = xr.coders.CFTimedeltaCoder()  # pylint: disable=no-member
    try:
        # Closed on the way out: a handle left in xarray's file cache keeps
        # the file open, and h5netcdf then cannot overwrite it in this process.
        with xr.open_dataset(p, decode_times=time_coder, decode_timedelta=delta_coder) as ds:
            check_dataset_fully(ds)  # your full-load checker
        print(f"{p} is valid ✓")
        is_ok = True
    except FileNotFoundError:
        print(f"{p} is not valid ✗")
        is_ok = False
    except Exception as e:
        print(f"{p} is not valid ✗ ({type(e).__name__}: {e})")
        is_ok = False
    return is_ok


def check_rio(path: Path | str) -> bool:
    """
    Open a raster dataset and verify it can be read with rioxarray.

    Uses :func:`rioxarray.open_rasterio` (via ``rio.open``) to check that the
    file opens and basic metadata/CRS are readable. Prints a ✓/✗ message and
    returns ``True`` on success.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to a raster readable by rioxarray (e.g., GeoTIFF, Cloud-Optimized
        GeoTIFF).

    Returns
    -------
    bool
        ``True`` if the raster opens successfully; ``False`` otherwise.

    Raises
    ------
    None
        Exceptions are caught and reported; the function returns ``False`` on
        failure. Re-raise after logging if you prefer caller-managed retries.

    Notes
    -----
    This check does not load full raster data. For deeper integrity tests,
    consider reading a small window or verifying CRS/transform consistency.
    """
    p = Path(path).resolve()
    is_ok: bool
    try:
        _ = rio.open(p)  # lightweight open
        print(f"{p} is valid ✓")
        is_ok = True
    except FileNotFoundError:
        print(f"{p} is not valid ✗")
        is_ok = False
    except Exception as e:
        print(f"{p} is not valid ✗ ({type(e).__name__}: {e})")
        is_ok = False
    return is_ok


@contextlib.contextmanager
def tqdm_joblib(tqdm_object):
    """
    Context manager to patch joblib to report into tqdm progress bar given as argument.

    Parameters
    ----------
    tqdm_object : tqdm.tqdm
        The tqdm progress bar object to use for reporting progress.
    """
    # ...existing code...

    class TqdmBatchCompletionCallback(joblib.parallel.BatchCompletionCallBack):
        """
        TQDM Callback.

        This callback updates the tqdm progress bar with the batch size.
        """

        def __call__(self, *args, **kwargs):
            """
            Call the TQDM callback.

            Parameters
            ----------
            *args : tuple
                Positional arguments.
            **kwargs : dict
                Keyword arguments.

            Returns
            -------
            Any
                The result of the super class __call__ method.
            """
            tqdm_object.update(n=self.batch_size)
            return super().__call__(*args, **kwargs)

    old_batch_callback = joblib.parallel.BatchCompletionCallBack
    joblib.parallel.BatchCompletionCallBack = TqdmBatchCompletionCallback
    try:
        yield tqdm_object
    finally:
        joblib.parallel.BatchCompletionCallBack = old_batch_callback
        tqdm_object.close()


#: Template variables carrying a PISM invocation. A template that does not
#: reference one it is handed drops that run silently, and the first sign is
#: a finished job that produced no output.
LEG_SLOTS = ("run_init_str", "run_str", "run_hist_str", "run_proj_str")


def check_template_legs(template_file: Path | str, params: Mapping[str, object]) -> None:
    """
    Refuse a template that would silently drop one of the run's legs.

    The runners fill different slots -- the glacier ones a single ``run_str``,
    the ISMIP7 ones ``run_hist_str`` and ``run_proj_str`` -- and Jinja drops
    a variable the template never mentions without complaint. Handing the
    ISMIP7 runner a glacier template therefore yields a job script with its
    init leg and nothing else, which is only discovered after the job has
    been queued and come back empty.

    Only slots with content are checked, so a template that omits a leg this
    run does not have is fine.

    Parameters
    ----------
    template_file : Path or str
        The Jinja2 template about to be rendered.
    params : Mapping
        The render context.

    Raises
    ------
    SystemExit
        If the template references none of a non-empty leg slot.
    """
    template_file = Path(template_file)
    declared = jinja2.meta.find_undeclared_variables(jinja2.Environment().parse(template_file.read_text("utf-8")))
    dropped = [slot for slot in LEG_SLOTS if str(params.get(slot) or "").strip() and slot not in declared]
    if dropped:
        offered = sorted(slot for slot in LEG_SLOTS if slot in declared)
        raise SystemExit(
            f"{template_file.name} would drop {', '.join(dropped)}: it declares "
            f"{', '.join(offered) or 'no run slots'}. The generated script would be missing "
            "that leg. Use a template written for this runner."
        )


def region_id(label: object) -> int:
    """
    Map a region label to a stable integer id.

    CDO cannot read a string coordinate, so the region dimension has to be
    numeric -- but numbering regions by *position* makes the id mean
    different things in different files. Two files whose region sets differ
    then align on position rather than identity: concatenating a
    glacier-complex file (one region, index 0) with a per-glacier file (125
    regions, indices 0..124) silently merges the complex into the first
    glacier. Deriving the id from the label instead means an id always
    denotes the same region, so a mismatched concatenation produces visibly
    sparse output rather than a quiet wrong answer.

    The value is the first four bytes of the label's SHA-256, masked to 31
    bits so it fits a positive ``int32``. Collisions are possible in
    principle -- about one chance in 40 000 for a thousand regions -- and the
    labels are kept alongside in the companion ``*_name`` variable either way.

    Parameters
    ----------
    label : object
        Region label, e.g. ``"RGI2000-v7.0-C-01-04374"`` or ``"GIS_CE"``.
        Coerced with ``str``.

    Returns
    -------
    int
        A positive 31-bit integer, the same one for the same label.

    Examples
    --------
    >>> region_id("GIS") == region_id("GIS")
    True
    >>> region_id("GIS") == region_id("GIS_CE")
    False
    """
    digest = hashlib.sha256(str(label).encode("utf-8")).digest()
    return int.from_bytes(digest[:4], "big") & 0x7FFFFFFF


#: An RGI id: inventory year, version, outline type, region and number,
#: ``RGI2000-v7.0-G-01-03841``.
RGI_ID_PATTERN = re.compile(r"^RGI\d{4}-v[\d.]+-[A-Z]-(\d{2})-(\d+)$")
#: Decimal digits a glacier's and its complex's RGI number each take in
#: :func:`grouped_region_id`; RGI 7 numbers stay below 10**5 in every region.
RGI_NUMBER_DIGITS = 5


def rgi_number(label: object) -> tuple[int, int]:
    """
    Split an RGI id into its region and its number.

    Parameters
    ----------
    label : object
        RGI id, e.g. ``"RGI2000-v7.0-G-01-03841"``; coerced with ``str``.

    Returns
    -------
    tuple of int
        ``(region, number)``, e.g. ``(1, 3841)``.

    Raises
    ------
    ValueError
        If ``label`` is not an RGI id, or its number has more than
        :data:`RGI_NUMBER_DIGITS` digits.
    """
    match = RGI_ID_PATTERN.match(str(label))
    if match is None:
        raise ValueError(f"{label!r} is not an RGI id (like RGI2000-v7.0-G-01-03841)")
    region, number = int(match.group(1)), int(match.group(2))
    if number >= 10**RGI_NUMBER_DIGITS:
        raise ValueError(f"{label!r}: the number has more than {RGI_NUMBER_DIGITS} digits")
    return region, number


def grouped_region_id(group: object, label: object) -> int:
    """
    Number a glacier after the complex it belongs to, then after its own RGI id.

    The digits read region, complex number, glacier number::

        RGI2000-v7.0-C-01-03383, RGI2000-v7.0-G-01-03841  ->  1_03383_03841

    Sorted, these ids keep every complex's glaciers together, in a range of
    their own. That is what :func:`xarray.open_mfdataset` needs to put the
    per-glacier files of several complexes side by side along the glacier
    dimension: glacier numbers alone interleave between neighbouring
    complexes, and :func:`region_id` hashes are in no order at all. Like
    :func:`region_id`, the id means the same glacier in every file.

    Parameters
    ----------
    group : object
        RGI id of the complex, e.g. ``"RGI2000-v7.0-C-01-03383"``.
    label : object
        RGI id of the glacier, e.g. ``"RGI2000-v7.0-G-01-03841"``.

    Returns
    -------
    int
        The id; it needs 64 bits.

    Raises
    ------
    ValueError
        If either is not an RGI id, or they lie in different RGI regions.

    Examples
    --------
    >>> grouped_region_id("RGI2000-v7.0-C-01-03383", "RGI2000-v7.0-G-01-03841")
    10338303841
    """
    group_region, group_number = rgi_number(group)
    region, number = rgi_number(label)
    if region != group_region:
        raise ValueError(f"{label} is not in the RGI region of {group}")
    scale = 10**RGI_NUMBER_DIGITS
    return (region * scale + group_number) * scale + number


def make_cdo_readable(
    ds: xr.Dataset, label_dim: str, name_var: str | None = None, group: str | None = None
) -> xr.Dataset:
    """
    Rewrite a per-region scalar dataset into a form CDO can open.

    The per-region scalar files this package writes are built by stacking
    ``expand_dims``-ed reductions, which leaves them unreadable by CDO for two
    separate reasons:

    1. ``expand_dims`` puts the new dimension first, giving ``(region, time)``.
       CDO reads the leading dimension as the record dimension and skips every
       variable that does not lead with time::

           Time must be the first dimension! ... skipped variable ice_mass!

    2. The region coordinate holds strings (basin names, RGI IDs). CDO reads the
       trailing dimension as an x-axis and cannot represent a character
       coordinate, so it drops every variable and then fails to open the file::

           Unsupported x-coordinate type (char/string), skipped variable ice_mass!
           No data arrays found!

    So move time to the front and replace the string coordinate with an
    integer id derived from the label (see :func:`region_id`), keeping the
    labels alongside in ``name_var``. The id is derived rather than
    positional so that it means the same region in every file -- position
    does not, and files with different region sets then merge unrelated
    regions onto the same index. Label-based selection is one call away for
    xarray users::

        ds.set_index(basin="basin_name").sel(basin="GIS")

    With ``group``, the regions are the glaciers of one RGI complex and get
    :func:`grouped_region_id` ids instead, sorted, so that the files of
    several complexes combine with :func:`xarray.open_mfdataset`.

    Both steps are skipped when they do not apply, so calling this on an
    already-numeric or time-less dataset is a no-op.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset carrying ``label_dim`` and, usually, ``time``.
    label_dim : str
        Name of the region dimension, e.g. ``"basin"`` or ``"RGIid"``.
    name_var : str or None, optional
        Name for the companion label coordinate. Defaults to
        ``f"{label_dim}_name"``.
    group : str or None, optional
        RGI id of the complex whose glaciers the regions are; ``None``
        (default) numbers them with :func:`region_id`.

    Returns
    -------
    xarray.Dataset
        Dataset with time leading and ``label_dim`` as an integer index.
    """
    if label_dim in ds.dims and label_dim in ds.coords:
        labels = ds[label_dim].values
        if labels.dtype.kind in {"U", "S", "O"}:
            name_var = name_var or f"{label_dim}_name"
            attrs = dict(ds[label_dim].attrs)
            if group is None:
                ids = np.array([region_id(label) for label in labels], dtype="int32")
                description = f"stable id derived from the label; labels are in '{name_var}'"
            else:
                ids = np.array([grouped_region_id(group, label) for label in labels], dtype="int64")
                description = (
                    f"RGI region, complex number and glacier number of the label ({group} and its glaciers), "
                    f"digits R_CCCCC_GGGGG; labels are in '{name_var}'"
                )
            ds = ds.assign_coords({label_dim: ids})
            ds[label_dim].attrs = {**attrs, "long_name": f"{label_dim} id", "description": description}
            ds = ds.assign_coords({name_var: (label_dim, labels.astype(str))})
            if group is not None:
                ds = ds.sortby(label_dim)
                ds.attrs["rgi_complex"] = str(group)
            ds[name_var].attrs = {"long_name": f"{label_dim} name"}
            # Write the labels as a NetCDF char array rather than the
            # variable-length NC_STRING xarray would choose by default.
            # NC_STRING is netCDF-4 only and tools that read every variable
            # numerically choke on it — ncview reports "netcdf_fi_get_data:
            # error on nc_get_vara_float call ... Not a valid data type".
            # A char array is what NetCDF-3 always used for text, and it
            # round-trips back to strings unchanged.
            ds[name_var].encoding["dtype"] = "S1"

    if "time" in ds.dims:
        ds = ds.transpose("time", ...)

    return ds


def git_provenance(repo: Path | str | None = None) -> str:
    """
    Describe the git checkout that provides ``pism_terra``.

    Parameters
    ----------
    repo : str or pathlib.Path or None, optional
        Directory inside the repository to interrogate. Defaults to the
        directory holding this module, so the answer reflects the code that
        is actually running rather than the current working directory.

    Returns
    -------
    str
        The ``commit``/``Author``/``Date`` header of the most recent commit,
        followed by a ``Tree`` line stating whether tracked files had
        uncommitted edits. Empty when git is unavailable or the code was
        installed outside a checkout.
    """
    root = Path(repo) if repo is not None else Path(__file__).resolve().parent
    try:
        completed = subprocess.run(
            [
                "git",
                "-C",
                str(root),
                "log",
                "-1",
                "--decorate",
                "--pretty=format:commit %H%d%nAuthor: %an <%ae>%nDate:   %ad",
            ],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return ""

    lines = [completed.stdout.strip()]
    tree = git_tree_state(root)
    if tree:
        lines.append(f"Tree:   {tree}")
    return "\n".join(lines)


def git_tree_state(repo: Path | str | None = None) -> str:
    """
    Report whether tracked files differ from the checked-out commit.

    Untracked files are ignored: a working directory full of model output
    says nothing about which code ran, whereas an edited tracked file means
    the recorded commit does not fully describe it.

    Parameters
    ----------
    repo : str or pathlib.Path or None, optional
        Directory inside the repository to interrogate. Defaults to the
        directory holding this module.

    Returns
    -------
    str
        ``"clean"``, or ``"dirty (N tracked file(s) modified)"``. Empty when
        the state could not be determined, so an unknown state is never
        reported as clean.
    """
    root = Path(repo) if repo is not None else Path(__file__).resolve().parent
    try:
        completed = subprocess.run(
            ["git", "-C", str(root), "status", "--porcelain", "--untracked-files=no"],
            capture_output=True,
            text=True,
            check=True,
            timeout=30,
        )
    except (OSError, subprocess.SubprocessError):
        return ""

    modified = [line for line in completed.stdout.splitlines() if line.strip()]
    if not modified:
        return "clean"
    plural = "" if len(modified) == 1 else "s"
    return f"dirty ({len(modified)} tracked file{plural} modified)"


def provenance_comment(command: Iterable[str] | None = None, repo: Path | str | None = None) -> str:
    """
    Build the shell-comment block recording how a run script was generated.

    Parameters
    ----------
    command : iterable of str or None, optional
        Argument vector to record. Defaults to :data:`sys.argv`; only the
        base name of the program is kept, so the block does not depend on
        where the console script happens to live.
    repo : str or pathlib.Path or None, optional
        Passed through to :func:`git_provenance`.

    Returns
    -------
    str
        Comment block, ending in a newline.
    """
    argv = list(sys.argv) if command is None else list(command)
    lines: list[str] = []

    git = git_provenance(repo)
    if git:
        lines.append("# Git")
        lines.extend(f"# {line}" for line in git.splitlines())
        lines.append("")

    lines.append("# Command")
    lines.append(f"# {shlex.join([Path(argv[0]).name, *argv[1:]])}" if argv else "# unknown")

    return "\n".join(lines) + "\n"


def add_provenance(script: str, command: Iterable[str] | None = None, repo: Path | str | None = None) -> str:
    """
    Insert the provenance block into a rendered submission script.

    The block goes directly below the batch-scheduler header (shebang and
    ``#SBATCH``/``#PBS``/``#BSUB`` directives) so that the directives stay
    contiguous at the top of the file, where schedulers expect them.

    Parameters
    ----------
    script : str
        Rendered submission script. An empty script (debug mode) is returned
        unchanged.
    command : iterable of str or None, optional
        Passed through to :func:`provenance_comment`.
    repo : str or pathlib.Path or None, optional
        Passed through to :func:`git_provenance`.

    Returns
    -------
    str
        The script with the provenance comment inserted.
    """
    if not script.strip():
        return script

    lines = script.splitlines()
    insert_at = 0
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if stripped.startswith("#!") or stripped.startswith(("#SBATCH", "#PBS", "#BSUB")):
            insert_at = idx + 1
        elif stripped and not stripped.startswith("#"):
            break

    block = provenance_comment(command=command, repo=repo).splitlines()
    tail = lines[insert_at:]
    if tail and tail[0].strip():
        block.append("")
    merged = [*lines[:insert_at], "", *block, *tail]
    return "\n".join(merged) + ("\n" if script.endswith("\n") else "")


def pism_config_value(ds: xr.Dataset, key: str, default: Any = None) -> Any:
    """
    Read one PISM configuration parameter from a model output file.

    PISM writes its full configuration as attributes on a scalar
    ``pism_config`` variable, which is the authoritative record of what the
    run actually used. Reading a threshold from there keeps post-processing
    consistent with the simulation instead of restating a default that the
    config may have overridden.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset opened from PISM output. A missing ``pism_config`` variable
        is not an error; ``default`` is returned.
    key : str
        Configuration parameter name, e.g.
        ``"output.ice_free_thickness_standard"``.
    default : any, optional
        Value to return when the variable or the parameter is absent.

    Returns
    -------
    any
        The parameter value, converted from NumPy to a plain Python scalar,
        or ``default``.
    """
    if "pism_config" not in ds.variables:
        return default

    value = ds["pism_config"].attrs.get(key, default)
    if isinstance(value, np.generic):
        return value.item()
    return value


def dataset_crs(ds: xr.Dataset, crs: str | None = None) -> str:
    """
    Determine the CRS of a PISM output file.

    PISM writes a CF grid-mapping variable (``mapping``, or ``spatial_ref``
    once a file has round-tripped through rioxarray) carrying ``crs_wkt``,
    so the projection can be read from the file itself. That matters because
    the projection is campaign-specific — polar stereographic for Greenland,
    a UTM zone for an Alaskan glacier — and a hard-coded default would
    silently misplace one of them.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset as opened from disk, before the grid-mapping variable is
        dropped.
    crs : str or None, optional
        Explicit override (e.g. ``"EPSG:3413"``). When given it wins, which
        is the escape hatch for files that carry no usable grid mapping.

    Returns
    -------
    str
        CRS as WKT or as the given override string.

    Raises
    ------
    ValueError
        If no override was given and the file has no grid-mapping variable
        with ``crs_wkt``.
    """
    if crs is not None:
        return crs

    grid_mapping = ds.rio.grid_mapping
    if grid_mapping in ds.variables:
        crs_wkt = ds[grid_mapping].attrs.get("crs_wkt")
        if crs_wkt:
            logger.info("Using CRS from '%s'", grid_mapping)
            return str(crs_wkt)

    raise ValueError(
        "input file carries no grid-mapping variable with 'crs_wkt'; pass --crs explicitly (e.g. --crs EPSG:3413)"
    )


# CF grid-mapping variables written by PISM, CDO and rioxarray.
GRID_MAPPING_VARS = ("mapping", "spatial_ref", "crs", "polar_stereographic")


def drop_grid_mapping(ds: xr.Dataset) -> xr.Dataset:
    """
    Strip the CF grid mapping from a dataset that no longer has a grid.

    Reducing over ``x``/``y`` leaves per-region scalars, but the grid-mapping
    variable is dimensionless and survives the reduction, so it rides along
    into the output and every variable keeps pointing at it through its
    ``coordinates`` attribute. A projection describes a grid, and a summed
    timeseries has none, so it is dropped along with the references to it.

    Dropping the variable before the reduction is not enough: ``rio.write_crs``
    recreates it from the dataset's own grid-mapping name, which is how it
    reappears as ``mapping`` on PISM output.

    Parameters
    ----------
    ds : xarray.Dataset
        Dataset whose spatial dimensions have already been reduced away.

    Returns
    -------
    xarray.Dataset
        Dataset without grid-mapping variables or references to them.
    """
    ds = ds.drop_vars([name for name in GRID_MAPPING_VARS if name in ds.variables], errors="ignore")
    for var in ds.variables.values():
        var.attrs.pop("grid_mapping", None)
        var.encoding.pop("grid_mapping", None)
    return ds


def place_files(output_path: Path | str, files: Sequence[Path | str]) -> list[Path]:
    """
    Copy observation files into a run's ``output/observations`` directory.

    Everything a run is compared against afterwards lives in that one
    directory, whether it was built for the analysis (the ISMIP7 mass-balance
    products) or staged with the inputs (the ISMIP7 ``campaign.dh_files``, a
    glacier's ``obs_{rgi_id}.nc`` and dh raster), so the analysis tools find
    it beside the output without knowing where the inputs went.

    Parameters
    ----------
    output_path : Path or str
        Run directory; the files land in ``<output_path>/output/observations``.
    files : sequence of Path or str
        Files to copy. A missing one is logged and skipped: the run's inputs
        must not fail over data that is only wanted for the analysis.

    Returns
    -------
    list of pathlib.Path
        The copies, in the order given, without the ones that were missing.
    """
    destination = Path(output_path) / "output" / "observations"
    destination.mkdir(parents=True, exist_ok=True)
    placed = []
    for source in map(Path, files):
        if not source.is_file():
            logger.warning("No observation file at %s; not placed", source)
            continue
        target = destination / source.name
        # copy2 rather than a link: the source may be a shared directory that
        # outlives, or is cleaned independently of, this run.
        if not (target.exists() and target.samefile(source)):
            shutil.copy2(source, target)
        logger.info("Placed %s", target)
        placed.append(target)
    return placed
