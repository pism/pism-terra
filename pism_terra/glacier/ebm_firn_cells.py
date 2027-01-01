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
Many EBM-Firn columns at once: the state as arrays, for the compiled kernel.

:mod:`pism_terra.glacier.ebm_firn_kernel` advances the columns of a grid in
parallel and knows nothing but arrays of bare numbers. This module is what
stands between it and :mod:`pism_terra.glacier.ebm_firn_model`: it packs
columns and settings into those arrays, unpacks them again, and runs the
time loop. Example, for columns that all start alike::

    settings = ebm_firn_model._Settings.from_parameters(parameters)
    cells = Cells.from_columns([column] * count, settings, step)
    output = run_cells(cells, forcing, step, settings)

with ``forcing`` of shape ``(steps, cells, len(ebm_firn_kernel.FORCING))``,
from :func:`forcing_rows` for each cell.
"""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from tqdm.auto import tqdm

from pism_terra.glacier import ebm_firn_kernel as kernel
from pism_terra.glacier.ebm_firn_model import (  # pylint: disable=protected-access
    Column,
    _Settings,
)


def pack_settings(settings: _Settings) -> np.ndarray:
    """
    Put the settings into the array the kernel reads.

    Parameters
    ----------
    settings : pism_terra.glacier.ebm_firn_model._Settings
        The settings, in SI base units.

    Returns
    -------
    numpy.ndarray
        In the order of :data:`pism_terra.glacier.ebm_firn_kernel.SETTINGS`.
    """
    values = {name: getattr(settings, name) for name in kernel.SETTINGS if hasattr(settings, name)}
    values.update({name: getattr(settings.compaction, name) for name in kernel.SETTINGS if name not in values})
    return np.array([float(values[name]) for name in kernel.SETTINGS], dtype="float64")


def recent_steps(settings: _Settings, step: float) -> int:
    """
    Count the steps the start of the accumulation season is judged over.

    Parameters
    ----------
    settings : pism_terra.glacier.ebm_firn_model._Settings
        The settings.
    step : float
        Time step, s.

    Returns
    -------
    int
        Steps of snowfall a column remembers.
    """
    return max(int(round(settings.new_snow_time / step)), 1)


def forcing_rows(series: dict[str, np.ndarray]) -> np.ndarray:
    """
    Put the forcing of one column into the array the kernel reads.

    Parameters
    ----------
    series : dict
        What :func:`pism_terra.glacier.ebm_firn_model.prepare_forcing` returns.

    Returns
    -------
    numpy.ndarray
        ``(steps, len(FORCING))``; the albedo is NaN where the forcing has none.
    """
    steps = len(series["air_temperature"])
    rows = np.full((steps, len(kernel.FORCING)), np.nan)
    for index, name in enumerate(kernel.FORCING):
        if name in series:
            rows[:, index] = series[name]
    return rows


@dataclass
class Cells:  # pylint: disable=too-many-instance-attributes
    """
    The state of many columns, as the kernel keeps it.

    Attributes
    ----------
    enthalpy, mass, thickness, age : numpy.ndarray
        Of each layer from the surface down, ``(cells, slots)``.
    counts : numpy.ndarray
        ``(cells, 5)`` integers, by the kernel's ``N_`` indices.
    state : numpy.ndarray
        ``(cells, 7)`` numbers, by the kernel's ``X_`` indices.
    recent : numpy.ndarray
        ``(cells, steps)``: the snowfall of the latest steps, kg m^-2.
    ice_layers : int
        Number of ice layers of every column.
    """

    enthalpy: np.ndarray
    mass: np.ndarray
    thickness: np.ndarray
    age: np.ndarray
    counts: np.ndarray
    state: np.ndarray
    recent: np.ndarray
    ice_layers: int

    @property
    def size(self) -> int:
        """
        Count the columns.

        Returns
        -------
        int
            Number of columns.
        """
        return self.mass.shape[0]

    @classmethod
    def from_columns(cls, columns: Sequence[Column], settings: _Settings, step: float) -> "Cells":
        """
        Pack columns into arrays.

        Parameters
        ----------
        columns : sequence of pism_terra.glacier.ebm_firn_model.Column
            The columns; the same one may be given many times.
        settings : pism_terra.glacier.ebm_firn_model._Settings
            The settings.
        step : float
            Time step, s.

        Returns
        -------
        Cells
            Copies of their state.
        """
        ice_layers = len(settings.ice_thickness)
        most = settings.maximum_snow_layers + max(settings.maximum_firn_layers, 1)
        slots = max(most, max(column.porous for column in columns)) + ice_layers + kernel.SPARE_SLOTS
        count = len(columns)
        cells = cls(
            enthalpy=np.zeros((count, slots)),
            mass=np.zeros((count, slots)),
            thickness=np.zeros((count, slots)),
            age=np.zeros((count, slots)),
            counts=np.zeros((count, 5), dtype="int64"),
            state=np.zeros((count, 7)),
            recent=np.zeros((count, recent_steps(settings, step))),
            ice_layers=ice_layers,
        )
        for index, column in enumerate(columns):
            layers = len(column.mass)
            cells.enthalpy[index, :layers] = column.enthalpy
            cells.mass[index, :layers] = column.mass
            cells.thickness[index, :layers] = column.thickness
            cells.age[index, : column.porous] = column.age
            kept = column.recent_snow[-cells.recent.shape[1] :]
            cells.recent[index, : len(kept)] = kept
            cells.counts[index] = (
                column.snow_layers,
                column.firn_layers,
                int(column.in_event),
                column.firn_year,
                len(kept),
            )
            cells.state[index] = (
                column.albedo,
                column.surface_temperature,
                column.event_albedo,
                column.event_mass,
                column.event_depth,
                column.dry_time,
                column.surface_height,
            )
        return cells

    def take(self, indices: np.ndarray) -> "Cells":
        """
        Make columns that are copies of these.

        Parameters
        ----------
        indices : numpy.ndarray
            For each new column, the one it copies.

        Returns
        -------
        Cells
            The copies, in the order asked for.
        """
        return Cells(
            enthalpy=self.enthalpy[indices],
            mass=self.mass[indices],
            thickness=self.thickness[indices],
            age=self.age[indices],
            counts=self.counts[indices],
            state=self.state[indices],
            recent=self.recent[indices],
            ice_layers=self.ice_layers,
        )

    def column(self, index: int) -> Column:
        """
        Unpack one column.

        Parameters
        ----------
        index : int
            Which.

        Returns
        -------
        pism_terra.glacier.ebm_firn_model.Column
            A copy of its state.
        """
        snow_layers, firn_layers, in_event, firn_year, steps = (int(value) for value in self.counts[index])
        porous = snow_layers + firn_layers
        layers = porous + self.ice_layers
        ring = self.recent.shape[1]
        # The oldest of the ring first, as the column's list has it.
        order = [(steps + offset) % ring for offset in range(ring)] if steps >= ring else list(range(steps))
        numbers = self.state[index]
        return Column(
            enthalpy=self.enthalpy[index, :layers].copy(),
            mass=self.mass[index, :layers].copy(),
            thickness=self.thickness[index, :layers].copy(),
            snow_layers=snow_layers,
            albedo=float(numbers[kernel.X_ALBEDO]),
            surface_temperature=float(numbers[kernel.X_SURFACE_TEMPERATURE]),
            in_event=bool(in_event),
            event_albedo=float(numbers[kernel.X_EVENT_ALBEDO]),
            event_mass=float(numbers[kernel.X_EVENT_MASS]),
            event_depth=float(numbers[kernel.X_EVENT_DEPTH]),
            dry_time=float(numbers[kernel.X_DRY_TIME]),
            firn_layers=firn_layers,
            age=self.age[index, :porous].copy(),
            recent_snow=[float(self.recent[index, position]) for position in order],
            firn_year=firn_year,
            surface_height=float(numbers[kernel.X_SURFACE_HEIGHT]),
        )

    def step(self, forcing: np.ndarray, step: float, settings: np.ndarray, ice_thickness: np.ndarray) -> np.ndarray:
        """
        Advance every column by one time step.

        Parameters
        ----------
        forcing : numpy.ndarray
            ``(cells, len(FORCING))``: the step's forcing.
        step : float
            Time step, s.
        settings : numpy.ndarray
            From :func:`pack_settings`.
        ice_thickness : numpy.ndarray
            Thicknesses of the ice layers, m.

        Returns
        -------
        numpy.ndarray
            ``(cells, len(OUTPUT))``: the step's diagnostics.
        """
        output = np.empty((self.size, len(kernel.OUTPUT)))
        kernel.step_cells(
            self.enthalpy,
            self.mass,
            self.thickness,
            self.age,
            self.counts,
            self.state,
            self.recent,
            np.ascontiguousarray(forcing, dtype="float64"),
            float(step),
            settings,
            ice_thickness,
            output,
        )
        return output


def run_cells(
    cells: Cells, forcing: np.ndarray, step: float, settings: _Settings, progress: bool | str = False
) -> np.ndarray:
    """
    Run the columns through a forcing.

    Parameters
    ----------
    cells : Cells
        The columns, changed in place.
    forcing : numpy.ndarray
        ``(steps, cells, len(FORCING))``.
    step : float
        Time step, s.
    settings : pism_terra.glacier.ebm_firn_model._Settings
        The settings.
    progress : bool or str, optional
        Show a progress bar, labelled with the string if one is given.

    Returns
    -------
    numpy.ndarray
        ``(steps, cells, len(OUTPUT))``: the diagnostics of every step.
    """
    packed = pack_settings(settings)
    ice_thickness = np.ascontiguousarray(settings.ice_thickness, dtype="float64")
    output = np.empty((forcing.shape[0], cells.size, len(kernel.OUTPUT)))
    label = progress if isinstance(progress, str) else "EBM-Firn"
    for index in tqdm(range(forcing.shape[0]), desc=label, unit="step", disable=not progress):
        output[index] = cells.step(forcing[index], step, packed, ice_thickness)
    return output
