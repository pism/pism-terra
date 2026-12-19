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

# pylint: disable=too-many-positional-arguments

"""
Config.
"""

from __future__ import annotations

import math
import re
from pathlib import Path
from typing import Any, ClassVar, Iterator, Mapping

import pandas as pd
import scipy.stats as st
import toml
from jinja2 import Environment
from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

# Dependency-free (imports only the stdlib), so a top-level import here cannot
# create a cycle back into this module.
from pism_terra.ismip7.experiments import resolve_counter

# one Jinja environment for all renders
_JINJA = Environment(autoescape=False)

# Pseudo-distributions that draw from an explicit list of values instead of a
# SciPy random variable. Shared with :mod:`pism_terra.sampling`, which turns the
# unit-cube quantiles into category picks.
CHOICE_DISTS = frozenset({"choices", "choice", "categorical"})

# Campaign inputs a *linked* choice may set together (``choices`` given as a
# table). Only files that are staged by name alone belong here; the grid and
# the front-retreat mask are picked per resolution.
LINKED_FILE_KEYS = ("boot_file", "heatflux_file", "obs_file", "regrid_file")


def load_config(path: str | Path) -> PismConfig:
    """
    Load and validate a PISM configuration from a TOML file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the TOML configuration file.

    Returns
    -------
    PismConfig
        Parsed and validated configuration model.
    """
    data = toml.loads(Path(path).read_text("utf-8"))
    return PismConfig.model_validate(data)


def load_uq(path: str | Path) -> UQConfig:
    """
    Load and validate a UQ configuration from a TOML file.

    Parameters
    ----------
    path : str or pathlib.Path
        Path to the TOML file describing the uncertainty specification.
        The file may contain a top-level ``samples`` (int), optional
        ``mapping`` (str), and a nested or already-dotted set of leaves
        defining distributions.

    Returns
    -------
    UQConfig
        Parsed and validated configuration model.

    Raises
    ------
    FileNotFoundError
        If ``path`` does not exist.
    toml.TomlDecodeError
        If the file content is not valid TOML.
    pydantic.ValidationError
        If the parsed content fails model validation.

    Examples
    --------
    >>> uq = load_uq("uq/spec.toml")
    >>> uq.samples
    100
    >>> list(uq.to_flat().keys())[:2]
    ['surface.pdd.factor_ice', 'surface.pdd.factor_snow']
    """
    data = toml.loads(Path(path).read_text("utf-8"))
    return UQConfig.model_validate(data)


class DistSpec(BaseModel):
    """
    Distribution specification for a single random variable.

    This model captures the SciPy distribution name (``distribution``) and its
    parameters. For **continuous** distributions, ``loc`` and ``scale`` are
    typically required. For **discrete** distributions or special cases
    (e.g., ``randint``, ``truncnorm``), required parameters differ and are
    validated accordingly.

    In addition to the SciPy distributions, ``distribution`` may name a
    **categorical** pseudo-distribution (``"choices"``, ``"choice"`` or
    ``"categorical"``; see :data:`CHOICE_DISTS`), which draws from an explicit
    list of values given by ``choices``.

    Attributes
    ----------
    distribution : str
        Name of the SciPy distribution in ``scipy.stats`` (case-insensitive),
        e.g., ``"norm"``, ``"uniform"``, ``"truncnorm"``, ``"randint"``, or one
        of the categorical aliases in :data:`CHOICE_DISTS`.
    loc : float or None, default: 0.0
        Location parameter for continuous distributions. Optional to allow
        discrete distributions that do not use it. Ignored by categoricals.
    scale : float or None, default: 1.0
        Scale parameter for continuous distributions. Must be ``> 0`` when
        applicable; optional for discrete distributions that do not use it.
        Ignored by categoricals.

    Notes
    -----
    This model validates *specification* only. Construction of a frozen SciPy
    RV (e.g., via ``stats.<dist>(...).ppf``) should be done by a helper such as
    ``_make_frozen`` that interprets ``model_extra`` as needed. Categorical
    specs never produce a frozen RV; they are resolved by
    ``pism_terra.sampling._transform_quantiles``.

    Categorical specs carry two extra keys (both in ``model_extra``):

    - ``choices``: non-empty list of values to draw from. Values are used
      verbatim, so strings stay strings and numbers stay numbers. A table
      instead of a list makes a *linked* choice: its keys are the labels that
      are drawn, and each label sets the same campaign files
      (:data:`LINKED_FILE_KEYS`) together.
    - ``weights``: optional list of non-negative relative probabilities, one per
      choice. Omitted means a uniform draw.

    Examples
    --------
    .. code-block:: toml

        ['inverse.state_func']
        distribution = "choices"
        choices = ["meansquare", "huber"]
    """

    model_config = ConfigDict(extra="allow")

    # Optional so discrete dists (e.g., randint) can omit them cleanly
    loc: float | None = 0.0
    scale: float | None = 1.0
    distribution: str = Field(alias="distribution")

    @field_validator("distribution")
    @classmethod
    def _norm_name(cls, v: str) -> str:
        """
        Normalize the distribution name.

        Parameters
        ----------
        v : str
            Raw distribution name (any case, may contain surrounding spaces).

        Returns
        -------
        str
            Lower-cased, stripped distribution name suitable for
            ``getattr(scipy.stats, name)``.
        """
        return v.strip().lower()

    @model_validator(mode="after")
    def _check_params(self) -> "DistSpec":
        """
        Validate parameter completeness and basic constraints.

        Ensures that the distribution exists in ``scipy.stats`` and that the
        required parameters are present:

        - categoricals (:data:`CHOICE_DISTS`): must provide a non-empty
          ``choices`` list or table (see :meth:`_check_linked_choices`) and, if given, ``weights`` of matching length with
          non-negative entries summing to more than zero.
        - ``randint``: must provide ``low`` and ``high`` in ``model_extra``.
        - ``truncnorm``: must provide either standardized bounds ``a``, ``b`` or
          raw bounds ``lower``, ``upper`` and must have ``scale > 0``.
        - All other distributions: require ``loc`` and ``scale`` (with
          ``scale > 0``) and any shape parameters declared by
          ``scipy.stats.<dist>.shapes``.

        Returns
        -------
        DistSpec
            The validated instance (possibly unchanged).

        Raises
        ------
        ValueError
            If the distribution is unknown or any required parameters are
            missing/invalid.
        """

        name = self.distribution

        # Categoricals are not SciPy distributions; validate and return before
        # the scipy.stats lookup below would reject the name.
        if name in CHOICE_DISTS:
            extra = dict(getattr(self, "model_extra", {}) or {})
            choices = extra.get("choices")
            if not isinstance(choices, (list, tuple, dict)) or len(choices) == 0:
                raise ValueError(f"distribution '{name}' requires a non-empty 'choices' list or table")
            if isinstance(choices, dict):
                self._check_linked_choices(choices)
            weights = extra.get("weights")
            if weights is not None:
                if not isinstance(weights, (list, tuple)) or len(weights) != len(choices):
                    raise ValueError(
                        f"distribution '{name}' requires 'weights' to be a list of "
                        f"{len(choices)} value(s), one per choice"
                    )
                try:
                    w = [float(x) for x in weights]
                except (TypeError, ValueError) as exc:
                    raise ValueError(f"distribution '{name}' requires numeric 'weights'") from exc
                if any(x < 0 or not math.isfinite(x) for x in w):
                    raise ValueError(f"distribution '{name}' requires non-negative, finite 'weights'")
                if sum(w) <= 0:
                    raise ValueError(f"distribution '{name}' requires 'weights' summing to > 0")
            return self

        dist = getattr(st, name, None)
        if dist is None or not hasattr(dist, "rvs"):
            raise ValueError(f"unknown SciPy distribution: '{name}'")

        shapes = (dist.shapes or "").replace(" ", "")
        req_shapes = [s for s in shapes.split(",") if s]

        vals = dict(getattr(self, "model_extra", {}) or {})
        present = set(vals)

        # randint: require low, high; loc/scale are not used
        if name == "randint":
            if not {"low", "high"} <= present:
                raise ValueError("randint requires 'low' and 'high'")
            return self

        # truncnorm: require either (a,b) or (lower,upper) and valid scale
        if name == "truncnorm":
            if self.scale is None or float(self.scale) <= 0:
                raise ValueError("truncnorm requires 'scale' > 0")
            has_ab = {"a", "b"} <= present
            has_bounds = {"lower", "upper"} <= present
            if not (has_ab or has_bounds):
                raise ValueError("truncnorm requires 'a' and 'b' or 'lower' and 'upper'")
            return self

        # other distributions: require loc/scale and any shape params
        if self.loc is None or self.scale is None:
            raise ValueError(f"spec for '{name}' must include 'loc' and 'scale'")
        if float(self.scale) <= 0:
            raise ValueError(f"'scale' must be > 0 for '{name}'")

        if req_shapes:
            missing = [s for s in req_shapes if s not in present]
            if missing:
                raise ValueError(
                    f"distribution '{name}' requires shape parameter(s): "
                    f"{', '.join(req_shapes)} (missing: {', '.join(missing)})"
                )
        return self

    @staticmethod
    def _check_linked_choices(choices: dict[str, Any]) -> None:
        """
        Check the table of a linked choice.

        Parameters
        ----------
        choices : dict
            Mapping ``label -> {campaign key: file name}``.

        Raises
        ------
        ValueError
            If a label sets nothing, sets a key outside
            :data:`LINKED_FILE_KEYS` or a value that is not a file name, or if
            the labels do not all set the same keys.
        """
        expected: set[str] | None = None
        for label, files in choices.items():
            if not isinstance(files, dict) or not files:
                raise ValueError(f"linked choice '{label}' must be a table of campaign files")
            unknown = sorted(set(files) - set(LINKED_FILE_KEYS))
            if unknown:
                raise ValueError(
                    f"linked choice '{label}' sets {unknown}; only {list(LINKED_FILE_KEYS)} can be linked "
                    "(a label must not contain a dot unless it is quoted)"
                )
            bad = sorted(k for k, v in files.items() if not isinstance(v, str) or not v.strip())
            if bad:
                raise ValueError(f"linked choice '{label}' needs a file name for {bad}")
            if expected is None:
                expected = set(files)
            elif set(files) != expected:
                raise ValueError(
                    f"linked choices must all set the same keys: '{label}' sets {sorted(files)}, "
                    f"the first choice sets {sorted(expected)}"
                )


class DerivedSpec(BaseModel):
    """
    Specification for a parameter computed from another, not sampled.

    Some PISM options are not independent: a mass-balance profile, for
    instance, may shift as a unit, so its melt limits and ELA move together.
    Sampling them separately decorrelates values that are physically locked,
    and encoding that linkage as parallel ``choices`` lists only works if the
    sampler happens to keep the lists aligned — which Latin Hypercube
    deliberately does not.

    A derived parameter names its base and a linear relation to it::

        value = base * scale + offset

    It is evaluated after sampling, so the base may be categorical or
    continuous, and a derived parameter may itself serve as another's base.

    Attributes
    ----------
    derived_from : str
        Dotted name of the parameter this one follows. Must resolve to another
        entry in the same UQ file, sampled or derived.
    offset : float, default 0.0
        Added after scaling.
    scale : float, default 1.0
        Multiplies the base before the offset.
    """

    model_config = ConfigDict(extra="forbid")

    derived_from: str
    offset: float = 0.0
    scale: float = 1.0


class UQConfig(BaseModel):
    """
    Uncertainty specification as a flat dotted-key map with sampling metadata.

    This model holds:

    1. the number of ensemble ``samples`` (an integer),
    2. an optional column name ``mapping`` (e.g., to map categorical draws to
       filenames later), and
    3. a ``tree`` mapping from **dotted variable names** (e.g.,
       ``"surface.pdd.factor_ice"``) to :class:`DistSpec` entries that describe
       the probability distribution for each variable.

    Input TOML can be either *nested* (hierarchical tables) or already *flat*
    (quoted dotted-table keys). A ``model_validator(mode="before")`` flattens
    nested inputs by treating any dict that contains a ``"distribution"`` key as
    a *leaf* variable.

    Attributes
    ----------
    samples : int, default=1
        Number of draws to use when generating ensemble samples. Must be > 0.
        For ``method="factorial"`` this is the number of levels **per variable**
        (total runs are ``samples ** n_variables``).
    method : str or None, optional
        Sampling strategy passed to :func:`pism_terra.sampling.generate_samples`.
        ``None`` (default) or ``"lhs"`` selects Latin Hypercube; ``"factorial"``
        selects the full-factorial grid.
    mapping : dict or None, optional
        Optional mapping (e.g., to join against a lookup table of file paths).
        Not interpreted by validation; simply preserved for downstream use.
    tree : dict[str, DistSpec]
        Flat mapping from dotted variable names to validated :class:`DistSpec`
        objects.

    Notes
    -----
    - The *before* validator accepts either top-level leaves (possibly nested
      tables) or a block under the key ``"tree"``. In both cases, it extracts
      leaf specs and assigns them to ``tree``.
    - The presence of a key named ``"distribution"`` is used to detect leaves,
      deferring detailed parameter validation to :class:`DistSpec`.

    Examples
    --------
    Nested TOML (flattened automatically):

    .. code-block:: toml

        samples = 100

        [surface.pdd.factor_ice]
        distribution = "truncnorm"
        loc = 8
        scale = 4
        a = -1
        b =  1

    Categorical parameters draw from an explicit list instead:

    .. code-block:: toml

        ['inverse.state_func']
        distribution = "choices"
        choices = ["meansquare", "huber"]

    A table of ``choices`` links several campaign files to one draw:

    .. code-block:: toml

        [initial_state]
        distribution = "choices"

        [initial_state.choices.grimp]
        boot_file = "boot_grimp.nc"
        regrid_file = "state_grimp.nc"

        [initial_state.choices.pohle]
        boot_file = "boot_pohle.nc"
        regrid_file = "state_pohle.nc"

    After parsing:

    >>> uq = UQConfig.model_validate(parsed_toml)
    >>> uq.samples
    100
    >>> uq.mapping
    'surface_choice'
    >>> list(uq.to_flat().keys())
    ['surface.pdd.factor_ice']
    """

    samples: int = Field(default=1, gt=0)
    method: str | None = Field(default=None)
    mapping: dict | None = None
    tree: dict[str, "DistSpec"]  # values parsed as DistSpec after 'before' validator
    derived: dict[str, "DerivedSpec"] = {}

    @field_validator("method")
    @classmethod
    def _normalize_method(cls, v: Any) -> str | None:
        """
        Normalize and validate the sampling ``method`` name.

        Parameters
        ----------
        v : Any
            Raw method value (any case, may contain surrounding spaces) or
            ``None``.

        Returns
        -------
        str or None
            Lower-cased, stripped method name, or ``None`` when unset (which
            downstream treats as Latin Hypercube).

        Raises
        ------
        ValueError
            If the method is not a recognized Latin Hypercube or factorial alias.
        """
        if v is None:
            return None
        m = str(v).strip().lower()
        allowed = {
            "lhs",
            "latin",
            "latin_hypercube",
            "latinhypercube",
            "factorial",
            "grid",
            "full_factorial",
        }
        if m not in allowed:
            raise ValueError(f"unknown sampling method '{v}'; use 'lhs' or 'factorial'")
        return m

    @staticmethod
    def _is_leaf(node: Any) -> bool:
        """
        Return ``True`` if a node looks like a distribution spec (a "leaf").

        A *leaf* is any mapping that declares a ``"distribution"`` key; all
        additional validation is delegated to :class:`DistSpec`.

        Parameters
        ----------
        node : Any
            Arbitrary value encountered during flattening.

        Returns
        -------
        bool
            ``True`` if ``node`` is a ``dict`` with a ``"distribution"`` key,
            ``False`` otherwise.

        Examples
        --------
        >>> UQConfig._is_leaf({"distribution": "norm", "loc": 0, "scale": 1})
        True
        >>> UQConfig._is_leaf({"foo": "bar"})
        False
        """
        # Be permissive: any dict with a 'distribution' key is a candidate leaf.
        return isinstance(node, dict) and ("distribution" in node)

    @staticmethod
    def _is_derived(node: Any) -> bool:
        """
        Return ``True`` if a node declares a derived parameter.

        Parameters
        ----------
        node : Any
            Arbitrary value encountered during flattening.

        Returns
        -------
        bool
            ``True`` if ``node`` is a ``dict`` with a ``"derived_from"`` key.
        """
        return isinstance(node, dict) and ("derived_from" in node)

    @classmethod
    def _flatten_leaves(cls, node: Any, prefix: str = "") -> dict[str, dict[str, Any]]:
        """
        Recursively flatten nested dicts into dotted-key leaf specifications.

        Parameters
        ----------
        node : Any
            Root of a nested mapping (e.g., parsed TOML tables).
        prefix : str, optional
            Current dotted prefix accumulated during recursion.

        Returns
        -------
        dict[str, dict[str, Any]]
            A flat mapping from dotted names to raw (unvalidated) leaf dicts.

        Notes
        -----
        - Only entries recognized by :meth:`_is_leaf` are emitted as leaves.
        - Non-leaf dicts are traversed recursively.
        - Non-dict values are ignored.

        Examples
        --------
        >>> nested = {"surface": {"pdd": {"factor_ice": {"distribution": "norm"}}}}
        >>> UQConfig._flatten_leaves(nested)
        {'surface.pdd.factor_ice': {'distribution': 'norm'}}
        """
        flat: dict[str, dict[str, Any]] = {}
        if isinstance(node, dict):
            for k, v in node.items():
                key = f"{prefix}.{k}" if prefix else k
                if cls._is_leaf(v) or cls._is_derived(v):
                    flat[key] = v
                elif isinstance(v, dict):
                    flat.update(cls._flatten_leaves(v, key))
        return flat

    @model_validator(mode="before")
    @classmethod
    def _flatten_input(cls, v: Any) -> dict[str, Any]:
        """
        Normalize input into ``{'samples': ..., 'mapping': ..., 'tree': {...}}``.

        Accepts either nested content (hierarchical TOML tables) or an already
        dotted flat mapping. Top-level ``samples`` and ``mapping`` are preserved
        (also accepted if provided inside the raw block).

        Parameters
        ----------
        v : Any
            Raw object to validate (typically a ``dict`` parsed from TOML).

        Returns
        -------
        dict
            A dict containing normalized keys:
            ``'tree'`` (flat leaf mapping) and optionally ``'samples'``,
            ``'mapping'``.

        Notes
        -----
        - If input contains a key ``"tree"``, that block is used as the source.
        - Keys that are already dotted (contain ``'.'``) are copied into ``tree``
          if their values are ``dict``; the other tables are flattened via
          :meth:`_flatten_leaves`. Both spellings may appear in one file.

        Examples
        --------
        >>> raw = {"samples": 10, "surface": {"pdd": {"factor_ice": {"distribution": "norm"}}}}
        >>> out = UQConfig._flatten_input(raw)
        >>> sorted(out.keys())
        ['samples', 'tree']
        >>> out['tree'].keys()
        dict_keys(['surface.pdd.factor_ice'])
        """
        if not isinstance(v, dict):
            return v

        # Pull top-level fields if present
        samples = v.get("samples")
        method = v.get("method")
        mapping = v.get("mapping")
        explicit_derived = v.get("derived")

        # Where the specs live: either under 'tree' or at top level
        raw = v.get("tree", v)
        if not isinstance(raw, dict):
            outv: dict[str, Any] = {"tree": {}}
            if samples is not None:
                outv["samples"] = samples
            if method is not None:
                outv["method"] = method
            if mapping is not None:
                outv["mapping"] = mapping
            return outv

        raw = dict(raw)  # shallow copy so we can pop safely

        # Allow samples/method/mapping inside the raw block too
        if samples is None and "samples" in raw:
            samples = raw.pop("samples")
        if method is None and "method" in raw:
            method = raw.pop("method")
        if mapping is None and "mapping" in raw:
            mapping = raw.pop("mapping")
        if explicit_derived is None and "derived" in raw:
            explicit_derived = raw.pop("derived")

        # Ensure these don't leak into tree
        raw.pop("samples", None)
        raw.pop("method", None)
        raw.pop("mapping", None)
        raw.pop("derived", None)

        # A file may mix both spellings: ['a.b.c'] arrives as one dotted key,
        # [a.b.c] as nested tables. Dotted keys are kept as they are, so one
        # without a distribution is reported below; nested tables are
        # flattened by finding their leaves.
        entries: dict[str, Any] = {}
        for key, value in raw.items():
            if not isinstance(value, dict):
                continue
            if "." in key or cls._is_leaf(value) or cls._is_derived(value):
                entries[key] = value
            else:
                entries.update(cls._flatten_leaves(value, key))

        # An entry either draws from a distribution or follows another entry.
        both = sorted(k for k, v in entries.items() if cls._is_leaf(v) and cls._is_derived(v))
        if both:
            raise ValueError(
                f"UQ entries declare both 'distribution' and 'derived_from': {both}. "
                "A parameter is either sampled or derived, not both."
            )
        tree = {k: v for k, v in entries.items() if cls._is_leaf(v)}
        derived = {k: v for k, v in entries.items() if cls._is_derived(v)}
        unknown = sorted(set(entries) - set(tree) - set(derived))
        if unknown:
            raise ValueError(
                f"UQ entries declare neither 'distribution' nor 'derived_from': {unknown}. "
                "Sampled parameters need a distribution; parameters computed from another "
                "need derived_from."
            )

        if isinstance(explicit_derived, dict):
            derived = {**derived, **explicit_derived}

        out: dict[str, Any] = {"tree": tree, "derived": derived}
        if samples is not None:
            out["samples"] = samples
        if method is not None:
            out["method"] = method
        if mapping is not None:
            out["mapping"] = mapping
        return out

    @model_validator(mode="after")
    def _check_derived(self) -> "UQConfig":
        """
        Check that every derived parameter resolves and that none form a cycle.

        Catching this at load time matters: an unresolvable base would
        otherwise surface much later as a missing column, after the ensemble
        has already been staged.

        Returns
        -------
        UQConfig
            The validated model.

        Raises
        ------
        ValueError
            If a name is both sampled and derived, if a base does not exist,
            or if the derived parameters form a cycle.
        """
        both = sorted(set(self.tree) & set(self.derived))
        if both:
            raise ValueError(f"UQ parameters are both sampled and derived: {both}")

        known = set(self.tree) | set(self.derived)
        missing = sorted({spec.derived_from for spec in self.derived.values()} - known)
        if missing:
            raise ValueError(f"derived_from names no UQ parameter: {missing}; available: {sorted(known)}")

        # Depth-first walk over derived -> base edges; sampled names terminate.
        visiting: set[str] = set()
        done: set[str] = set()

        def visit(name: str, chain: list[str]) -> None:
            """
            Walk one derived parameter's chain of bases.

            Parameters
            ----------
            name : str
                Parameter to resolve.
            chain : list of str
                Names visited so far, for the error message.

            Raises
            ------
            ValueError
                If the walk revisits a name still being resolved.
            """
            if name in done or name not in self.derived:
                return
            if name in visiting:
                raise ValueError("derived parameters form a cycle: " + " -> ".join(chain + [name]))
            visiting.add(name)
            visit(self.derived[name].derived_from, chain + [name])
            visiting.discard(name)
            done.add(name)

        for name in self.derived:
            visit(name, [])
        return self

    @model_validator(mode="after")
    def _check_linked(self) -> "UQConfig":
        """
        Check that linked choices do not compete and are not derived from.

        Returns
        -------
        UQConfig
            The validated model.

        Raises
        ------
        ValueError
            If two linked choices set the same campaign file, or a parameter
            is derived from the label of one.
        """
        linked = self.linked()
        owner: dict[str, str] = {}
        for name, choices in linked.items():
            for key in next(iter(choices.values())):
                if key in owner:
                    raise ValueError(f"'{key}' is set by two linked choices: '{owner[key]}' and '{name}'")
                owner[key] = name
        derived = sorted(k for k, spec in self.derived.items() if spec.derived_from in linked)
        if derived:
            raise ValueError(f"cannot derive {derived} from a linked choice: its values are labels")
        return self

    def linked(self) -> dict[str, dict[str, dict[str, str]]]:
        """
        Return the linked choices: those whose ``choices`` is a table.

        Returns
        -------
        dict
            Mapping ``parameter -> label -> {campaign key: file name}``.
        """
        out: dict[str, dict[str, dict[str, str]]] = {}
        for name, spec in self.tree.items():
            choices = (spec.model_extra or {}).get("choices")
            if spec.distribution in CHOICE_DISTS and isinstance(choices, dict):
                out[name] = choices
        return out

    def linked_files(self) -> list[str]:
        """
        List every file the linked choices name, so that all can be staged.

        Returns
        -------
        list of str
            File names without duplicates, in declaration order.
        """
        names = (f for choices in self.linked().values() for files in choices.values() for f in files.values())
        return list(dict.fromkeys(names))

    def apply_linked(self, df: pd.DataFrame, input_path: str | Path) -> pd.DataFrame:
        """
        Point the staged file columns of each member at the files of its label.

        Parameters
        ----------
        df : pandas.DataFrame
            One row per run, carrying a label column per linked choice.
        input_path : str or Path
            Directory the files were staged into.

        Returns
        -------
        pandas.DataFrame
            A copy with the linked campaign columns replaced by absolute paths.

        Raises
        ------
        ValueError
            If a row holds a label that is not declared, e.g. from a posterior.
        """
        out = df.copy()
        for name, choices in self.linked().items():
            # A label like 1985 read back from a posterior CSV is a number.
            labels = [str(v) for v in out[name]]
            unknown = sorted(set(labels) - set(choices))
            if unknown:
                raise ValueError(f"'{name}' has no choice {unknown}; available: {list(choices)}")
            for key in next(iter(choices.values())):
                out[key] = [(Path(input_path) / choices[label][key]).resolve() for label in labels]
        return out

    def reject_linked(self, runner: str) -> None:
        """
        Refuse linked choices in a runner that does not stage their files.

        Parameters
        ----------
        runner : str
            Name of the runner, for the message.

        Raises
        ------
        ValueError
            If the specification has a linked choice.
        """
        linked = sorted(self.linked())
        if linked:
            raise ValueError(f"{runner} runs do not support linked choices (a table of 'choices'): {linked}")

    def derived_order(self) -> list[str]:
        """
        Return derived parameter names, bases before the parameters that use them.

        Returns
        -------
        list of str
            Names in an order safe to evaluate sequentially.
        """
        order: list[str] = []
        seen: set[str] = set()

        def emit(name: str) -> None:
            """
            Append one derived parameter after its base.

            Parameters
            ----------
            name : str
                Parameter to emit.
            """
            if name in seen or name not in self.derived:
                return
            seen.add(name)
            emit(self.derived[name].derived_from)
            order.append(name)

        for name in self.derived:
            emit(name)
        return order

    def apply_derived(self, df: pd.DataFrame) -> pd.DataFrame:
        """
        Add the derived parameters as columns of a sampled DataFrame.

        Each is computed as ``base * scale + offset``. When the base, the scale
        and the offset are all whole numbers the result is written as an
        integer, so an elevation stays ``1750`` rather than ``1750.0``.

        Parameters
        ----------
        df : pandas.DataFrame
            Output of :func:`pism_terra.sampling.generate_samples`, carrying one
            column per sampled parameter.

        Returns
        -------
        pandas.DataFrame
            A copy with one added column per derived parameter.

        Raises
        ------
        KeyError
            If a base column is missing from *df*.
        """
        out = df.copy()
        for name in self.derived_order():
            spec = self.derived[name]
            if spec.derived_from not in out.columns:
                raise KeyError(
                    f"derived parameter {name!r} needs column {spec.derived_from!r}, "
                    f"which the sample does not carry: {sorted(out.columns)}"
                )
            base = pd.to_numeric(out[spec.derived_from])
            values = base * spec.scale + spec.offset
            whole = (
                float(spec.scale).is_integer()
                and float(spec.offset).is_integer()
                and bool((base == base.round()).all())
            )
            out[name] = values.round().astype("int64") if whole else values
        return out

    # helpers
    def iter_specs(self) -> Iterator[tuple[str, "DistSpec"]]:
        """
        Iterate over variable specifications in the flat tree.

        Yields
        ------
        Iterator[tuple[str, DistSpec]]
            Pairs of ``(name, spec)``, where ``name`` is a dotted variable
            identifier and ``spec`` is the corresponding :class:`DistSpec`.

        Examples
        --------
        >>> for name, spec in uq.iter_specs():
        ...     print(name, spec.distribution)
        surface.pdd.factor_ice truncnorm
        """
        yield from self.tree.items()

    def to_flat(self) -> dict[str, dict[str, Any]]:
        """
        Export the flat mapping to plain dictionaries.

        Returns
        -------
        dict[str, dict[str, Any]]
            A mapping from dotted names to plain dicts created via
            ``DistSpec.model_dump()``. Useful for serialization or passing to
            sampling utilities.

        Examples
        --------
        >>> flat = uq.to_flat()
        >>> flat['surface.pdd.factor_ice']['distribution']
        'truncnorm'
        """
        # Values are DistSpec instances now; dump to plain dicts
        return {name: spec.model_dump() for name, spec in self.tree.items()}


class BaseModelWithDot(BaseModel):
    """
    Normalize dotted keys that may be redundantly prefixed with a section/table name.

    This base class lets Pydantic models accept inputs where field aliases such as
    ``"time.start"`` appear again prefixed inside a same-named table (e.g., under
    ``[time]`` you might see ``"time.time.start"``). The validator rewrites such
    keys to the exact alias expected by the model before normal field parsing.

    Attributes
    ----------
    SECTION : str or None
        The section/table name that may redundantly prefix keys (e.g., ``"time"``).
        Subclasses should set this to enable normalization.
    model_config : pydantic.ConfigDict
        Pydantic configuration for the model. Defaults to ``extra='ignore'``.

    Notes
    -----
    Normalization runs in a ``model_validator`` with ``mode='before'``. For each
    declared field, the following input keys are accepted and mapped to the field's
    alias (or the field name if no alias is set):

    * ``<alias>`` (exact), e.g., ``"time.start"``.
    * ``<SECTION>.<alias>``, e.g., ``"time.time.start"``.
    * ``<SECTION>.<field_name>`` (fallback when no alias is set).

    This enables TOML like:

    .. code-block:: toml

        [time]
        'time.start' = "1980-01-01"
        'time.end'   = "1990-01-01"

    while keeping Pydantic fields with dotted aliases.

    Examples
    --------
    >>> class TimeConfig(BaseModelWithDot):
    ...     SECTION = "time"
    ...     time_start: str = Field(alias="time.start")
    ...     time_end: str   = Field(alias="time.end")
    ...
    >>> cfg = TimeConfig.model_validate({
    ...     "time.time.start": "1980-01-01",
    ...     "time.time.end":   "1990-01-01",
    ... })
    >>> cfg.time_start, cfg.time_end
    ('1980-01-01', '1990-01-01')
    """

    model_config = ConfigDict(extra="ignore")
    SECTION: ClassVar[str | None] = None  # e.g. "time"

    @model_validator(mode="before")
    @classmethod
    def _normalize_dotted_keys(cls, v: Any) -> Any:
        """
        Rewrite redundantly prefixed dotted keys to the model's expected aliases.

        Parameters
        ----------
        v : dict or Any
            Incoming value for validation. If a mapping, keys like
            ``f"{SECTION}.{alias}"`` or ``f"{SECTION}.{field_name}"`` are
            detected and moved to the canonical key (``alias`` or field name).

        Returns
        -------
        dict or Any
            The normalized mapping if ``v`` is a dict; otherwise returns ``v``
            unchanged.
        """
        if not isinstance(v, dict):
            return v
        if cls.SECTION is None:
            return v

        out = dict(v)  # shallow copy
        sec = cls.SECTION

        # For each declared field, ensure its alias is present; if not,
        # look for a redundantly-prefixed variant like "<SECTION>.<alias>".
        for fname, field in cls.model_fields.items():
            target = field.alias or fname  # what Pydantic expects in the input
            if target in out:
                continue  # already good

            # Candidate alternative keys we accept:
            candidates = [f"{sec}.{target}", f"{sec}.{fname}"]
            for cand in candidates:
                if cand in out:
                    out[target] = out.pop(cand)
                    break

        return out


class JobConfig(BaseModelWithDot):
    """
    Scheduler job options parsed from configuration.

    Accepts dotted keys via :class:`BaseModelWithDot` and provides a compact
    export for templating.

    Attributes
    ----------
    queue : str or None
        Scheduler queue/partition name.
    walltime : str or None
        Wall clock limit in ``HH:MM:SS`` (or ``H:MM:SS``) format.
    nodes : int or None
        Number of compute nodes to request (>= 1).

    Notes
    -----
    Unknown/extra keys are forbidden (``extra='forbid'``). Use
    :meth:`as_params` to obtain only present, non-empty keys.

    Examples
    --------
    >>> jc = JobConfig(queue="normal", walltime="04:00:00", nodes=2)
    >>> jc.as_params()
    {'queue': 'normal', 'walltime': '04:00:00', 'nodes': 2}
    """

    model_config = ConfigDict()

    ntasks: int | None = None
    nodes: int | None = Field(default=None, ge=1)
    output_path: str | Path | None = None
    queue: str | None = None
    walltime: str | None = None
    tasks: int | None = None

    @field_validator("walltime")
    @classmethod
    def _hhmmss(cls, v: str | None) -> str | None:
        """
        Validate that ``walltime`` matches ``H:MM:SS`` or ``HH:MM:SS`` or ``HHH:MM:SS``.

        Parameters
        ----------
        v : str or None
            Candidate walltime string.

        Returns
        -------
        str or None
            The original value if valid; ``None`` is passed through.

        Raises
        ------
        ValueError
            If the value does not match the expected format.
        """
        if v is None:
            return v
        if not re.fullmatch(r"\d{1,3}:\d{2}:\d{2}", v):
            raise ValueError("walltime must look like HH:MM:SS (hours may have 1-3 digits)")
        return v

    def as_params(self) -> dict[str, Any]:
        """
        Export only non-empty job parameters for templating.

        Returns
        -------
        dict of str to Any
            A dictionary containing only keys whose values are present
            (i.e., excludes ``None``, unset, and defaulted fields).
        """
        return self.model_dump(exclude_none=True, exclude_unset=True, exclude_defaults=True)


#: Sections of a :class:`PismConfig` that hold PISM flags as they are, in the
#: order the runners apply them. Every runner builds its flags from these, so
#: a new pass-through section is added here and in :class:`PismConfig` only.
PASS_THROUGH_SECTIONS = (
    "geometry",
    "calving",
    "fracture_density",
    "iceflow",
    "reporting",
    "input",
    "time_stepping",
    "regional",
)


class PismConfig(BaseModelWithDot):
    """
    Top-level configuration model for a PISM run.

    This model aggregates validated sub-sections (execution, job/scheduler,
    time, physics choices, and grid) together with several pass-through
    dictionaries that hold option maps forwarded directly to PISM. Because
    it derives from :class:`BaseModelWithDot`, inputs may use dotted keys
    that are redundantly prefixed by their table/section names.

    Attributes
    ----------
    campaign : CampaignConfig
        Campaign-level metadata (data sources, forcing scenario, file references).
    run_info : InfoConfig
        Run metadata such as institution and title.
    job : JobConfig
        Scheduler options such as queue/partition, walltime, and number of
        nodes. Unknown keys are forbidden in this section.
    time : TimeConfig
        Time configuration (e.g., ``time.start``, ``time.end``, calendar).
    energy : EnergyConfig
        Energy model selection and its option set (e.g., ``energy.model`` and
        ``energy.options[model]``).
    stress_balance : StressBalanceConfig
        Stress-balance model selection and its option set (e.g.,
        ``stress_balance.model`` and ``stress_balance.options[model]``).
    grid : GridConfig
        Horizontal/vertical grid settings and registration. Derives
        ``grid.dx``/``grid.dy`` from ``resolution`` when not explicitly set.
    atmosphere : AtmosphereConfig
        Atmosphere model selection and its option set.
    ocean : OceanConfig
        Ocean model selection and its option set.
    surface : SurfaceConfig
        Surface model selection and its option set.
    frontal_melt : FrontalMeltConfig
        Frontal melt model selection and its option set.
    hydrology : HydrologyConfig
        Hydrology model selection and its option set.
    debris : DebrisConfig
        Debris model selection and its option set. Optional; a config
        without a ``[debris]`` section adds no debris flags.
    geometry : dict of str to Any, optional
        Geometry-related options to pass through. Defaults to ``{}``.
    bed_deformation : BedDeformationConfig
        Bed deformation model selection and its option set.
    calving : dict of str to Any, optional
        Calving-related options to pass through. Defaults to ``{}``.
    fracture_density : dict of str to Any, optional
        Fracture-density options (``fracture_density.*``) to pass through.
        Defaults to ``{}``.
    iceflow : dict of str to Any, optional
        Ice-flow-related options to pass through. Defaults to ``{}``.
    reporting : dict of str to Any, optional
        Reporting/output options to pass through. Defaults to ``{}``.
    input : dict of str to Any, optional
        Input file options to pass through. Defaults to ``{}``.
    time_stepping : dict of str to Any, optional
        Time-stepping-related options to pass through. Defaults to ``{}``.
    regional : dict of str to Any, optional
        PISM's regional (outlet glacier) mode: the ``regional`` flag, which
        turns it on whatever its value, and the ``regional.*`` options, passed
        through. Defaults to ``{}`` (no regional mode).
    inverse : dict of str to Any, optional
        Inverse options to pass through. Defaults to ``{}``.
    solver : dict of str to Any, optional
        PETSc/Blatter solver knobs split by run kind, with ``forward`` and
        ``inverse`` sub-tables (``[solver.forward]`` / ``[solver.inverse]``).
        The ``forward`` half is injected into the forward ``pism`` command and
        the ``inverse`` half into the ``pismi`` command. Defaults to ``{}``.

    Notes
    -----
    * Dotted option keys inside nested tables are accepted due to
      :class:`BaseModelWithDot` (e.g., inside ``[time]`` you may still use
      ``'time.start'``).
    * The dictionary sections (:data:`PASS_THROUGH_SECTIONS`, ``inverse``,
      ``solver``) are intentionally permissive and are stored as-is to be forwarded to
      PISM; validation of their contents is out of scope for this model.

    Examples
    --------
    >>> cfg = PismConfig.model_validate(data)  # 'data' parsed from TOML
    >>> cfg.run.ntasks
    56
    >>> cfg.grid.as_run()["grid.dx"]
    '200m'
    """

    campaign: CampaignConfig
    run_info: InfoConfig
    job: JobConfig = Field(default_factory=JobConfig)
    time: TimeConfig
    energy: EnergyConfig
    stress_balance: StressBalanceConfig
    grid: GridConfig
    atmosphere: AtmosphereConfig
    ocean: OceanConfig
    surface: SurfaceConfig
    # Optional: a run that does not model them omits the section entirely and
    # PISM keeps its defaults. Both are read only by the ISMIP7 and KITP
    # runners, whose configs declare them.
    frontal_melt: FrontalMeltConfig = Field(default_factory=lambda: _no_model(FrontalMeltConfig))
    bed_deformation: BedDeformationConfig = Field(default_factory=lambda: _no_model(BedDeformationConfig))
    hydrology: HydrologyConfig
    # Optional like frontal_melt: only the glacier runs with debris declare it.
    debris: DebrisConfig = Field(default_factory=lambda: _no_model(DebrisConfig))
    geometry: dict[str, Any] = {}
    calving: dict[str, Any] = {}
    fracture_density: dict[str, Any] = {}
    iceflow: dict[str, Any] = {}
    reporting: dict[str, Any] = {}
    input: dict[str, Any] = {}
    time_stepping: dict[str, Any] = {}
    regional: dict[str, Any] = {}
    inverse: dict[str, Any] = {}
    solver: dict[str, Any] = {}

    @model_validator(mode="after")
    def _expand_ismip7_counter(self) -> "PismConfig":
        """
        Expand ``run_info.counter`` into the derived experiment fields.

        When an ISMIP7 Core Experiment counter (e.g. ``"C003"``) is set, it is the
        single source of truth for the experiment identity: it fills
        ``run_info.experiment``, ``campaign.pathway``, ``campaign.gcms``,
        ``campaign.climate_version`` / ``campaign.ocean_version`` (kept if
        explicitly set), and the projection end -- the last year in the
        projection forcing filenames, ``campaign.projection_end_year``, and
        ``time.end``, which is January 1 of the year after it -- from
        :data:`pism_terra.ismip7.experiments.CORE_EXPERIMENTS`. This runs for both
        the staging and running entry points (both call :func:`load_config`), so a
        single field drives the whole ISMIP7 pipeline. Non-counter (legacy) configs
        are left untouched.

        Returns
        -------
        PismConfig
            The same instance, with counter-derived fields populated.
        """
        if not self.run_info.counter:
            if self.time.time_end is None:
                raise ValueError("time.end is required unless run_info.counter is set")
            return self
        spec = resolve_counter(self.run_info.counter)
        self.run_info.experiment = spec.experiment_id
        self.campaign.pathway = spec.pathway
        self.campaign.gcms = [spec.esm_id]
        # ``proj_end_year`` is the last year that is simulated, so the run
        # stops when the next one starts: 2300 means ``time.end 2301-01-01``.
        self.time.time_end = f"{spec.proj_end_year + 1}-01-01"
        # The published projection forcing spans 2015 to the pathway's end
        # year (2100 for ssp370, 2300 otherwise), so the counter also fixes
        # the year in the staged filenames; a config saying 2300 for an
        # ssp370 counter would ask S3 for a file that does not exist.
        self.campaign.projection_end_year = str(spec.proj_end_year)
        # Filename version tags of the published forcing (per-ESM and
        # per-forcing, decoupled from campaign.version which names the S3
        # directory). Explicit config values win, e.g. to point at a
        # re-published forcing set.
        if self.campaign.climate_version is None:
            self.campaign.climate_version = spec.climate_version
        if self.campaign.ocean_version is None:
            self.campaign.ocean_version = spec.ocean_version
        return self

    def select_models(self, overrides: Mapping[str, object]) -> None:
        """
        Point each model section at the model an ensemble row selects.

        Sections with a ``model`` and per-model option tables (``surface``,
        ``hydrology``, ``stress_balance``, ...) contribute only the selected
        table to a run. A UQ row may pick the model itself through the dotted
        ``<section>.model`` flag; applying that before the run dict is built
        makes the whole option table follow the choice, instead of one flag
        being overwritten while the previous model's options linger.

        Parameters
        ----------
        overrides : Mapping[str, object]
            Dotted PISM flags of one ensemble member. Only ``<section>.model``
            keys are read here; the rest are applied as plain flag overrides
            by the runners.

        Raises
        ------
        ValueError
            If a ``<section>.model`` override names no ``[<section>.options.*]``
            table: keeping the config's model silently would make the member
            a duplicate of another one.
        """
        for section, block in self:
            if not isinstance(block, ModelWithOptions):
                continue
            model = overrides.get(f"{section}.model")
            if model is None:
                continue
            if model not in block.options:
                raise ValueError(
                    f"uq override {section}.model = {model!r} names no [{section}.options.*] table "
                    f"in the config; available: {sorted(block.options)}"
                )
            block.model = str(model)


class RestartConfig(BaseModelWithDot):
    """
    Info settings for restarting.

    Accepts dotted keys inside the ``[restart]`` table (via BaseModelWithDot)
    and exports params with *quoted* string values for use in templates.
    """

    SECTION = "restart"
    model_config = ConfigDict(populate_by_name=True, extra="ignore")


class InfoConfig(BaseModelWithDot):
    """
    Info settings for run metadata.

    Accepts dotted keys inside the ``[run_info]`` table (via BaseModelWithDot)
    and exports params with *quoted* string values for use in templates.
    """

    SECTION = "run_info"
    model_config = ConfigDict(populate_by_name=True)

    institution: str = Field(
        default="University of Alaska Fairbanks",
        alias="run_info.institution",
    )
    title: str = Field(
        default="PISM Campaign",
        alias="run_info.title",
    )
    # Forwarded to PISM as run_info.* options (written as output global
    # attributes, ISMIP7 section 5) AND used for submission naming (section 8).
    group: str | None = Field(default=None, alias="run_info.group")
    model: str | None = Field(default=None, alias="run_info.model")
    contact_name: str | None = Field(default=None, alias="run_info.contact_name")
    contact_email: str | None = Field(default=None, alias="run_info.contact_email")
    # pism-terra-only ISMIP7 naming metadata (section 8); NOT PISM options, so
    # they are kept out of the run command and consumed by the naming logic.
    domain: str | None = Field(default=None, alias="run_info.domain")
    set_id: str | None = Field(default=None, alias="run_info.set")
    ism: str | None = Field(default=None, alias="run_info.ism")
    experiment: str | None = Field(default=None, alias="run_info.experiment")
    # ISMIP7 Core Experiment counter (e.g. "C003"). When set, PismConfig expands it
    # into experiment/pathway/gcms/time.end (see PismConfig's counter resolver and
    # pism_terra.ismip7.experiments). Naming-only, so kept out of _PISM_FIELDS.
    counter: str | None = Field(default=None, alias="run_info.counter")

    @staticmethod
    def _quote(v: Any) -> str:
        """
        Return ``v`` as a double-quoted string, escaping inner quotes/backslashes.

        Parameters
        ----------
        v : str
            String to quote.

        Returns
        -------
        str
            String in quotes.
        """
        s = str(v)
        # strip existing wrapping quotes to avoid double-quoting
        if len(s) >= 2 and s[0] == s[-1] and s[0] in {"'", '"'}:
            s = s[1:-1]
        s = s.replace("\\", "\\\\").replace('"', '\\"')
        return f'"{s}"'

    # Fields PISM recognizes as run_info.* options (written as output global
    # attributes). The ISMIP7 naming-only fields (domain/set/ism/experiment)
    # are intentionally excluded so they don't reach the PISM command.
    _PISM_FIELDS: ClassVar[tuple[str, ...]] = (
        "institution",
        "title",
        "group",
        "model",
        "contact_name",
        "contact_email",
    )

    def as_params(self) -> dict[str, Any]:
        """
        Export PISM run-info parameters with dotted aliases and quoted string values.

        Emits only the fields PISM understands (``institution``, ``title``,
        ``group``, ``model``, ``contact_name``, ``contact_email``), which it
        writes as output global attributes. The ISMIP7 naming-only fields
        (``domain``, ``set``, ``ism``, ``experiment``) are kept out of the PISM
        command and consumed by the naming logic instead.

        Returns
        -------
        dict[str, Any]
            Dictionary like ``{'run_info.institution': '\"Foo\"', 'run_info.group': '\"UAF\"'}``.
        """
        out = {}
        for name in self._PISM_FIELDS:
            value = getattr(self, name)
            if value is not None:
                out[f"run_info.{name}"] = self._quote(value)
        return out


class GridConfig(BaseModelWithDot):
    """
    Grid settings.
    """

    SECTION = "grid"
    model_config = ConfigDict(populate_by_name=True, extra="ignore")

    # what your TOML shows:
    resolution: str = Field(alias="resolution")  # e.g. "200m" (also accepts "grid.resolution")
    Lbz: int | None = Field(default=None, alias="grid.Lbz")
    Lz: int | float | None = Field(default=None, alias="grid.Lz")
    Mbz: int | None = Field(default=None, alias="grid.Mbz")
    Mz: int | None = Field(default=None, alias="grid.Mz")
    extrapolation: str | None = Field(default=None, alias="grid.allow_extrapolation")
    registration: str | None = Field(default=None, alias="grid.registration")
    file: str | None = Field(default=None, alias="grid.file")

    # derived / optionally provided:
    dx: str | None = Field(default=None, alias="grid.dx")
    dy: str | None = Field(default=None, alias="grid.dy")

    @field_validator("resolution")
    @classmethod
    def _check_resolution(cls, v: str) -> str:
        """
        Validate and normalize the grid resolution string.

        Parameters
        ----------
        v : str
            Resolution value, e.g., ``"200m"``, ``"1500 m"``, ``"0.2km"``, or ``"1 km"``.
            Optional whitespace is allowed; units must be meters (``m``) or kilometers (``km``).

        Returns
        -------
        str
            Normalized resolution with whitespace removed (e.g., ``"200m"``).

        Raises
        ------
        ValueError
            If the value does not match the expected ``<number><unit>`` pattern,
            where ``unit`` is ``m`` or ``km`` (e.g., ``"200m"``, ``"0.2km"``).

        Notes
        -----
        The numeric part may be an integer or a decimal. Only ``m`` and ``km`` are accepted units.
        """
        # accept "200m", "0.2km", "1500 m", "1 km" (with optional space)
        if not re.fullmatch(r"\s*\d+(\.\d+)?\s*(m|km)\s*", v):
            raise ValueError('resolution must look like "200m" or "0.2km"')
        return re.sub(r"\s+", "", v)  # normalize by removing spaces

    @field_validator("registration")
    @classmethod
    def _check_registration(cls, v: str | None) -> str | None:
        """
        Validate and normalize ``grid.registration``.

        Parameters
        ----------
        v : str or None
            Candidate registration string.

        Returns
        -------
        str or None
            Lowercased normalized value (``"center"`` or ``"corner"``) or
            ``None`` if not provided.

        Raises
        ------
        ValueError
            If ``v`` is not one of ``{"center", "corner"}``.

        Notes
        -----
        Leading/trailing whitespace is stripped and the value is lowercased
        before validation.
        """
        if v is None:
            return v
        v_norm = v.strip().lower()
        if v_norm not in {"center", "corner"}:
            raise ValueError('grid.registration must be "center" or "corner"')
        return v_norm

    @model_validator(mode="after")
    def _derive_dx_dy(self) -> "GridConfig":
        """
        Derive ``grid.dx`` and ``grid.dy`` from ``resolution`` when absent.

        Returns
        -------
        GridConfig
            The same instance with ``dx`` and/or ``dy`` populated if they
            were ``None``.

        Notes
        -----
        - If either ``dx`` or ``dy`` is missing, it is set to the normalized
          ``resolution`` string (e.g., ``"200m"``).
        - Existing values for ``dx``/``dy`` are left unchanged.
        """
        if self.dx is None:
            self.dx = self.resolution
        if self.dy is None:
            self.dy = self.resolution
        return self

    def as_params(self) -> dict[str, Any]:
        """
        Export grid parameters as dotted keys suitable for runtime.

        Ensures ``'grid.dx'`` and ``'grid.dy'`` are present (derived from
        ``resolution`` if necessary) and omits the plain ``resolution`` key.

        Returns
        -------
        dict[str, Any]
            Dictionary with dotted aliases (e.g., ``'grid.Mz'``, ``'grid.dx'``,
            ``'grid.dy'``) and no ``None`` values. The ``'resolution'`` key is
            removed from the output.

        Examples
        --------
        >>> g = GridConfig(resolution="200m", Mz=101)
        >>> g.as_params()["grid.dx"], g.as_params()["grid.dy"]
        ('200m', '200m')
        """
        out = self.model_dump(by_alias=True, exclude_none=True)
        out["grid.dx"] = self.dx or self.resolution
        out["grid.dy"] = self.dy or self.resolution
        del out["resolution"]
        return out


class TimeConfig(BaseModelWithDot):
    """
    Time configuration (accepts dotted keys inside the ``[time]`` table).

    Because this inherits from :class:`BaseModelWithDot` with
    ``SECTION = "time"``, inputs may redundantly prefix keys with ``"time."``
    (e.g., ``"time.time.start"``) and they will be normalized to the aliases
    declared below.

    Attributes
    ----------
    time_start : str
        Simulation start time (alias: ``"time.start"``).
    time_end : str or None
        Simulation end time (alias: ``"time.end"``). May be omitted when the run
        is ISMIP7 counter-driven, in which case ``PismConfig`` fills it from the
        Core Experiment's projection end year.
    calendar : str or None
        Calendar name (alias: ``"time.calendar"``), e.g., ``"standard"``.
    reference_date : str or None
        Reference date (alias: ``"time.reference_date"``).
    """

    SECTION = "time"
    model_config = ConfigDict(populate_by_name=True)

    time_start: str = Field(alias="time.start")
    time_end: str | None = Field(default=None, alias="time.end")
    calendar: str | None = Field(default=None, alias="time.calendar")
    reference_date: str | None = Field(default=None, alias="time.reference_date")

    def as_params(self) -> dict[str, Any]:
        """
        Export time parameters using dotted aliases.

        Returns
        -------
        dict of str to Any
            Dictionary with aliases (e.g., ``"time.start"``) and no ``None`` values.
        """
        return self.model_dump(by_alias=True, exclude_none=True)


class ModelWithOptions(BaseModelWithDot):
    """
    Generic "pick a model and its option set" section.

    This shape is used by sub-sections like energy and stress balance that
    specify a chosen ``model`` and an ``options`` mapping keyed by model name.

    Attributes
    ----------
    model : str
        Name of the selected sub-model (e.g., ``"ssa"``).
    options : dict of str to dict
        Mapping from model name to that model's option dictionary.

    Notes
    -----
    Inheriting from :class:`BaseModelWithDot` allows accepting dotted keys
    if the subclass sets ``SECTION`` appropriately.
    """

    model: str
    options: dict[str, dict[str, Any]]

    def selected(self) -> dict[str, Any]:
        """
        Return the option dictionary for the selected model.

        Returns
        -------
        dict
            Options corresponding to ``self.model``, e.g., ``options[model]``.

        Raises
        ------
        ValueError
            If ``self.model`` is not present in ``options``.
        """
        try:
            return self.options[self.model]
        except KeyError as e:
            raise ValueError(f"model '{self.model}' not in options") from e


class AtmosphereConfig(ModelWithOptions):
    """
    Atmosphere model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "atmosphere"


class OceanConfig(ModelWithOptions):
    """
    Ocean model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "ocean"


class SurfaceConfig(ModelWithOptions):
    """
    Surface model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "surface"


class EnergyConfig(ModelWithOptions):
    """
    Energy model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "energy"


class HydrologyConfig(ModelWithOptions):
    """
    Hydrology model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "hydrology"


class BedDeformationConfig(ModelWithOptions):
    """
    Bed deformation model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "bed_deformation"


class FrontalMeltConfig(ModelWithOptions):
    """
    Frontal melt model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "frontal_melt"


class DebrisConfig(ModelWithOptions):
    """
    Supraglacial debris model configuration.

    Selects PISM's debris model (``debris.models``), e.g. ``transport`` for
    englacial and supraglacial debris transport. Not to be confused with
    ``campaign.debris``, which names the debris-thickness dataset staged for
    the glacier.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "debris"


def _no_model(cls: type) -> Any:
    """
    Build an empty "no model selected" section.

    Used as the default for optional sub-sections: ``selected()`` then returns
    an empty option dict, so a config that omits the section simply adds no
    flags and PISM keeps its own defaults.

    Parameters
    ----------
    cls : type
        A :class:`ModelWithOptions` subclass.

    Returns
    -------
    ModelWithOptions
        Instance with ``model = "none"`` and a single empty option table.
    """
    return cls(model="none", options={"none": {}})


class StressBalanceConfig(ModelWithOptions):
    """
    Stress-balance model configuration.

    Inherits fields/behavior from :class:`ModelWithOptions`.
    """

    SECTION = "stress_balance"


def version_tag(value: Any) -> str:
    """
    Render an ISMIP7 forcing version as the ``"v<n>"`` tag used in filenames.

    Parameters
    ----------
    value : Any
        ``3``, ``"3"`` or ``"v3"`` (case-insensitive, surrounding whitespace
        ignored).

    Returns
    -------
    str
        ``"v3"`` for any of the inputs above.

    Raises
    ------
    ValueError
        If ``value`` is not a non-negative integer in one of those forms.

    Examples
    --------
    >>> version_tag(3), version_tag("3"), version_tag(" V3 ")
    ('v3', 'v3', 'v3')
    """
    if isinstance(value, bool):
        raise ValueError(f"invalid forcing version {value!r}")
    if isinstance(value, int):
        number = value
    else:
        text = str(value).strip().lower()
        text = text[1:] if text.startswith("v") else text
        if not text.isdigit():
            raise ValueError(f"invalid forcing version {value!r}; expected an integer or a 'v<n>' tag")
        number = int(text)
    if number < 0:
        raise ValueError(f"invalid forcing version {value!r}")
    return f"v{number}"


class CampaignConfig(BaseModel):
    """
    Campaign-level metadata describing the simulation experiment.

    Holds high-level identifiers for the data sources, forcing scenario,
    and file references that define a simulation campaign. Fields are
    optional so the same model can serve both glacier-scale and ice-sheet
    (e.g., ISMIP7) workflows.

    Attributes
    ----------
    bathymetry : str or None
        bathymetry data source identifier (e.g., ``"gebco"``).
    bucket : str or None
        S3 bucket (e.g., ``"pism-cloud7-data"``).
    climate : str or None
        Climate forcing source identifier (e.g., ``"era5"``, ``"pmip4"``).
    climatology : str or None
        Climate forcing source identifier (e.g., ``"HIRHAM5-ERA5_YMM_1990_2019"``, ``"CARRA2_YMM"``).
    debris : str or None
        Debris-thickness data source identifier (e.g., ``"rounce"`` for the
        NSIDC HMA_DTE v1 global estimates). Omit or set ``"none"`` to skip
        staging a debris file.
    dem : str or None
        DEM data source identifier (e.g., ``"copernicus"``).
    dh : str or None
        Observed surface-elevation-change data source identifier (e.g.,
        ``"hugonnet"`` for the Hugonnet et al. (2021) 2000-2020 maps). When
        set, staging adds ``dh``/``dh_err`` to the observations file. Omit or
        set ``"none"`` to skip.
    forcing_mask : str or None
        Forcing mask ("all", "glacier", "none").
    velocity : str or None
        Velocity data source identifier (e.g., ``"its_live"``).
    heatflux : str or None
        Heat-flow data source identifier (e.g., ``"lucazeau"``).
    gcms : str, list, dict, or None
        GCM model name(s) used for climate forcing.
    boot_file : str or None
        Path to the boot NetCDF file (relative to the input directory).
    outline_file : str or None
        Path to GPKG basin file (relative to the input directory).
    grid_file : str or None
        Path to the grid NetCDF file (relative to the input directory).
    heatflux_file : str or None
        Path to the heat flux NetCDF file (relative to the input directory).
    ice_thickness : str or None
        Ice thickness data source identifier (e.g., ``"millan2022"``).
    name : str or None
        Human-readable campaign name.
    ocean_moat : str or None
        Whether to surround the domain with a 4 km ocean "moat" (bedrock
        ``-2000`` m, surface ``0`` m, thickness ``0`` m). ``"yes"`` enables it;
        ``"no"`` (default) leaves the perimeter untouched.
    ocean_file : str or None
        Ocean forcing file name.
    obs_file : str or None
        Observations file name.
    pathway : str or None
        Forcing pathway or scenario identifier (e.g., ``"ssp585"``).
    prefix : str or None
        path to data in bucket (e.g., ``"ismip7_greenland_input"``). Addresses
        the datasets shared by every project (GEBCO, heat flux, SNAP, the
        merged CARRA2 store).
    project_directory : str or None
        Project subdirectory under ``prefix`` holding the datasets that depend
        on the project's CRS overrides (RGI outlines, ice thickness, per-group
        climate), e.g. ``"s4f"``. Leave unset for campaigns whose input tree is
        not split by project.
    present_day_forcings : str, list, or None
        Present-day forcing identifier(s).
    regrid_file : str or None
        State file to regrid from while bootstrapping. ISMIP7: a filename in
        the bucket (relative to the input directory), downloaded by staging.
        Glacier runs: a local path or S3/HTTP URI, overridden by
        ``--regrid-file``.
    dh_files : list of str or None
        Observed thickness-change files to stage alongside the run inputs, as
        written by ``pism-ismip7-greenland-prepare --include dh``. PISM does
        not read them -- they are what a run is compared against afterwards --
        so they are optional and a config that omits them stages as before.
        Staging also copies them into ``<output-path>/output/observations``,
        beside the mass-balance products, where the comparison tools look.
    retreat_file : str or None
        Front-retreat mask NetCDF (relative to the input directory). The mask
        is published once per grid resolution, named by a ``g<res>m`` token
        (``pism_g450m_frontretreat_calfin_1972_2019_MS.nc``); staging swaps
        that token for the run's resolution and warns when no such file exists.
        ``"none"`` (or leaving it out) runs without a prescribed front: no
        mask is staged and the retreat options stay off PISM's command line.
    rgi_complex_file : str or None
        Filename of the RGI glacier-complex ("-C") outlines in the bucket.
    rgi_glacier_file : str or None
        Filename of the RGI glacier ("-G") outlines in the bucket.
    init_climate : str or None
        Climate builder used for the init leg only, as a key of
        ``pism_terra.glacier.stage.CLIMATE`` (e.g.
        ``"carra2-monthly-mean"``). Lets a run spin up on a climatology and
        then continue on the transient forcing named by ``climate``. When
        unset the init leg reuses ``climate``.
    init_surface_model : str or None
        Surface model used for the init leg only, naming a key of the config's
        ``[surface.options.*]`` tables (e.g. ``"debm_enhanced_forcing"``). Lets
        the spin-up run a different surface scheme — typically one adding
        ``forcing`` to hold the geometry — before the run of interest continues
        with ``[surface] model``. When unset the init leg keeps that model.
    init_spatial_times : int, float, str, or None
        ``output.spatial.times`` of the init leg only, e.g. ``10`` for every
        ten model years or ``"yearly"``. A spin-up does not need the monthly
        fields the run of interest writes. When unset the init leg keeps the
        config's ``output.spatial.times``.
    init_start : str or None
        Start of the inverse-workflow init (prior) leg as ``YYYY-MM-DD``
        (e.g. ``"2006-01-01"``); required by
        ``pism-ismip7-greenland-run-inverse``.
    init_end : str or None
        End of the inverse-workflow init (prior) leg as ``YYYY-MM-DD``
        (e.g. ``"2007-01-01"``); required by
        ``pism-ismip7-greenland-run-inverse``.
    historical_start_year : str, float, or None
        First year of the historical forcing file.
    historical_end_year : str, float, or None
        Last (inclusive) year of the historical forcing file (e.g. 2014
        under the ISMIP7 convention where projections start in 2015).
    profile : bool
        Save PETSc profiling data for every ``pism`` leg: the runners add
        ``-profile <output>/profile/profile_<tag>.py``, ``<tag>`` being the
        leg's state-file tag, so an ensemble member never overwrites
        another's file. Read it with :func:`pism_terra.profiling.load_profile`.
        Default ``False``.
    two_leg : bool
        Whether the forward run is the protocol's two legs -- historical to
        2015-01-01, then a projection to ``time.end`` on the projection-epoch
        forcing -- rather than one invocation spanning the config's whole time
        range. A CORE ``run_info.counter`` implies this and ignores the flag;
        it exists for the sets that have no counter (PPE, ESM), which still
        run the protocol's two legs.
    set_counter_start : int
        First ``set_counter`` this campaign allocates. The counter is unique
        across a whole ISMIP7 set, but a set is usually submitted as several
        invocations -- one per scenario -- each of which numbers its own runs
        from the start. Giving each config a different base keeps the numbers
        apart, e.g. 1 / 101 / 201 for three scenarios of up to 100 runs each.
        Ignored when a CORE ``run_info.counter`` supplies the counter.
    projection_start_year : str, float, or None
        First year of the projection forcing file (e.g. 2015 for ISMIP7).
    projection_end_year : str, float, or None
        Last (inclusive) year of the projection forcing file. This value
        differs per pathway (e.g. 2100 for ssp370, 2300 for ssp585).
    version : str or None
        Dataset or experiment version string; for ISMIP7 campaigns it names
        the S3 directory (``<prefix>/<version>/``) the staged inputs live in.
    climate_version : str or None
        Version tag embedded in the ISMIP7 climate (and climate-gradient)
        forcing *filenames* (per-ESM, e.g. ``"v2"`` for MRI-ESM2-0). Filled
        from the Core Experiment counter when unset; falls back to
        ``version`` for non-counter configs.
    ocean_version : str or None
        Same as ``climate_version`` for the ocean forcing filenames — the
        two datasets are published on independent version tracks.
    forcing_versions : dict or None
        Per-GCM version tags of the ISMIP7 forcing *filenames*, keyed by GCM
        and then by forcing product (``climate`` — also used for the
        climate-gradient file — and ``ocean``), e.g.
        ``{"CESM2-WACCM": {"climate": 3, "ocean": 2}}``. These are the same
        numbers as ``[gcms.<GCM>.source]`` in ``setup_ismip7_greenland.toml``;
        values may be integers, digit strings or ``"v<n>"`` tags and are
        normalised to ``"v<n>"``. Staging uses them verbatim instead of picking
        "the newest file present", which silently selects a stale product when
        an older tag is still on S3 or in the input directory. Takes precedence
        over ``climate_version`` / ``ocean_version``.
    """

    # A key that is not a field is a mistake, not an extension: ``init_forcing``
    # for ``init_climate`` was ignored in ten configs for two weeks, and their
    # init legs ran on the wrong forcing without a word.
    model_config = ConfigDict(extra="forbid")

    bathymetry: str | None = Field(default=None)
    bucket: str | None = Field(default=None)
    climate: str | None = Field(default=None)
    climatology: str | None = Field(default=None)
    debris: str | None = Field(default=None)
    dem: str | None = Field(default=None)
    dh: str | None = Field(default=None)
    forcing_mask: str | None = Field(default=None)
    velocity: str | None = Field(default=None)
    heatflux: str | None = Field(default=None)
    gcms: str | list | dict | None = Field(default=None)
    boot_file: str | None = Field(default=None)
    outline_file: str | None = Field(default=None)
    grid_file: str | None = Field(default=None)
    heatflux_file: str | None = Field(default=None)
    ice_thickness: str | None = Field(default=None)
    name: str | None = Field(default=None)
    obs_file: str | None = Field(default=None)
    ocean_moat: str | None = Field(default="no")
    ocean_file: str | None = Field(default=None)
    pathway: str | None = Field(default=None)
    prefix: str | None = Field(default=None)
    project_directory: str | None = Field(default=None)
    present_day_forcings: str | list | None = Field(default=None)
    regrid_file: str | None = Field(default=None)
    retreat_file: str | None = Field(default=None)
    dh_files: list[str] | None = Field(default=None)
    rgi_complex_file: str | None = Field(default=None)
    rgi_glacier_file: str | None = Field(default=None)
    init_climate: str | None = Field(default=None)
    init_surface_model: str | None = Field(default=None)
    init_spatial_times: int | float | str | None = Field(default=None)
    init_start: str | None = Field(default=None)
    init_end: str | None = Field(default=None)
    historical_start_year: str | float | None = Field(default=None)
    historical_end_year: str | float | None = Field(default=None)
    projection_start_year: str | float | None = Field(default=None)
    projection_end_year: str | float | None = Field(default=None)
    two_leg: bool = Field(default=False)
    profile: bool = Field(default=False)
    set_counter_start: int = Field(default=1)
    version: str | None = Field(default=None)
    climate_version: str | None = Field(default=None)
    ocean_version: str | None = Field(default=None)
    forcing_versions: dict[str, dict[str, str]] | None = Field(default=None)

    @field_validator("forcing_versions", mode="before")
    @classmethod
    def _normalise_forcing_versions(cls, value: Any) -> Any:
        """
        Normalise the per-GCM forcing version tags to ``"v<n>"`` strings.

        Parameters
        ----------
        value : Any
            Raw ``forcing_versions`` mapping from the TOML (or ``None``).

        Returns
        -------
        Any
            The mapping with every version rendered as ``"v<n>"``, or ``None``.

        Raises
        ------
        ValueError
            If the mapping is malformed or names an unknown forcing product.
        """
        if value is None:
            return None
        if not isinstance(value, dict):
            raise ValueError("campaign.forcing_versions must be a table keyed by GCM name")
        allowed = {"climate", "ocean"}
        result: dict[str, dict[str, str]] = {}
        for gcm, per_forcing in value.items():
            if not isinstance(per_forcing, dict):
                raise ValueError(f"campaign.forcing_versions.{gcm} must be a table like {{climate = 3, ocean = 2}}")
            unknown = set(per_forcing) - allowed
            if unknown:
                raise ValueError(
                    f"campaign.forcing_versions.{gcm}: unknown forcing(s) {sorted(unknown)}; "
                    f"expected {sorted(allowed)}"
                )
            result[str(gcm)] = {forcing: version_tag(v) for forcing, v in per_forcing.items()}
        return result

    def as_params(self, **extra: Any) -> dict[str, Any]:
        """
        Export non-empty parameters and render templated strings.

        Any string field containing Jinja expressions is rendered using a
        context composed of the model's own values plus ``extra``.

        Parameters
        ----------
        **extra
            Additional key/value pairs to inject into the Jinja render
            context (these do not mutate the model).

        Returns
        -------
        dict of str to Any
            Dictionary of parameters suitable for template rendering.
            Fields with ``None``/unset/default values are omitted; templated
            strings (e.g., ``mpi``) are rendered to plain strings.
        """
        params = self.model_dump(exclude_none=True, exclude_unset=True, exclude_defaults=False)
        ctx = {**params, **extra}

        def _render(v: Any) -> Any:
            """
            Render templated strings using the current context.

            Parameters
            ----------
            v : Any
                Candidate value to render. If `v` is a string containing Jinja
                delimiters (``{{ ... }}``), it is rendered using the closure
                context ``ctx``; otherwise it is returned unchanged.

            Returns
            -------
            Any
                The rendered string when `v` is a templated string; otherwise the
                original value.
            """
            if isinstance(v, str) and "{{" in v:
                return _JINJA.from_string(v).render(ctx)
            return v

        return {k: _render(v) for k, v in params.items()}
