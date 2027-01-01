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

# pylint: disable=too-many-arguments,too-many-positional-arguments,too-many-locals
# pylint: disable=too-many-statements,too-many-branches,too-many-instance-attributes

"""
The EBM-Firn column model: energy solve, layering and time stepping.

One column of snow layers, and firn layers where snow outlasts the summer,
over a fixed depth of ice, at one point on a glacier, stepped through a forcing series (WEB-GM; Ding et al., 2017,
doi:10.1002/2016WR018865). The parameterizations are those of
:mod:`pism_terra.glacier.ebm_firn`; this module adds what the paper's section 2
and Appendix B describe, and :func:`run` is the entry point. :func:`spin_up` repeats a reference
forcing until the firn and the temperature of the ice are steady, and
returns the column for :func:`run` to start from; :func:`set_snow` puts a
measured snowpack on it.

**State.** Each layer carries its enthalpy and total mass per area, and its
thickness. Ice mass, liquid mass and temperature follow from those two
(eqs. B11-B13), so melting and refreezing need no bookkeeping of their own.
Layers are stored from the surface down, the reverse of the paper's
numbering.

**One step** follows the paper's Figure 2: precipitation is added to the
surface layer or starts a new one; snow compacts; the albedo and the
turbulent transfer coefficient are updated; the enthalpy of every layer is
found from the implicit energy balance (eqs. B1-B3); liquid water above
what a snow layer can hold infiltrates or runs off (eqs. A11, A13); and the
layers are tidied up.

**Where this departs from the paper.**

- *The energy solve.* The paper iterates on temperature with the water
  state lagged (its Steps 1-4), which converges slowly for thin layers at
  the melting point. Here the same equations are solved for enthalpy by
  Newton's method, with temperature the piecewise-linear function of
  enthalpy of eq. B13. Thermal conductivities and the transfer coefficient
  are held at their values from the start of the step.
- *Sublimation.* The latent heat flux uses the latent heat of sublimation
  over a frozen surface, as the paper has it. The mass it removes was ice
  with an enthalpy of minus the latent heat of fusion, so that much is
  credited back to the layer; without it fusion would be paid for twice.
- *Latent heat at the melting point.* The paper switches from sublimation
  to evaporation when the surface reaches the melting point, which makes
  the latent heat flux jump there; a step whose balance falls in the jump
  has no solution. Here the latent heat goes continuously from that of
  sublimation to that of vaporization as the surface layer melts, in
  proportion to the part of it that has melted: vapour is taken from its
  ice and its water as they are present. Melting ice whose meltwater has
  run off therefore sublimates. For a surface layer lighter than twice
  what can evaporate in a step the change is spread over that mass.
- *Warm water.* A layer that melts completely within a step is held at
  the melting point, not warmed as water (the liquid branch of eq. B13):
  its meltwater leaves it within the step, and a few grams of snow left
  on the ice would otherwise be heated by thousands of kelvin, for which
  the surface balance has no solution. The heat it takes in beyond its
  melting is handed to the layer below with its water, so that liquid
  water leaves every layer at the freezing point as the paper assumes.
- *Percolation* runs from the top down within a step, each layer seeing
  what the one above just sent it, not all layers at once.
- *Precipitation* arrives at the wet-bulb temperature, but snow no warmer
  and rain no colder than the freezing point.
- *The ice column* keeps its depth: ice is added at the bottom at the
  bottom layer's temperature as the surface melts, and reported as
  ``ice_supply`` so the mass budget closes without it.

- *Compaction* has the paper's form (eqs. A2-A5, after Anderson, 1976) but
  by default the constants of Boone (2002) that PEBSI uses
  (:data:`pism_terra.glacier.ebm_firn.COMPACTION_BOONE`), which carry on to the
  density of ice; :attr:`Parameters.compaction` takes the paper's.
- *Firn* is not in the paper, whose model is for an ablation zone. It
  follows PEBSI (Wilson et al., 2026, doi:10.1017/jog.2026.10154). Once a
  year, when the accumulation season starts (enough snowfall within a few
  days, in a window that begins late in summer), the snow layers older than
  :attr:`Parameters.firn_age` are merged into one firn layer. Firn is snow
  in every respect (compaction, conduction, water) but its albedo, a
  constant when it is at the surface. The lowest firn layers that reach
  :attr:`Parameters.firn_ice_density` join the ice, and the water they hold
  runs off. PEBSI turns any such firn layer into ice, not only the lowest.
- *Ageing snow* darkens toward :attr:`Parameters.minimum_albedo`, the
  paper's ``alpha_min``, "the minimum value of the glacier surface
  albedo". The paper's glacier had thin summer snow over ice with an
  albedo near 0.3, and a deep melting snowpack that decays to such a
  value within two weeks loses twice the snow it should (Gulkana 2024,
  Storglaciaren 2020). The default here is 0.5, the limit for melting
  snow in Verseghy (1991), from whom the paper takes the decay; ``None``
  restores the ice albedo. The albedo steps down to that of the ice when
  the last snow has gone.
- *A firn aquifer* is not in the paper either, and is off unless
  :attr:`Parameters.firn_aquifer` is set. In the paper water a layer cannot
  hold, and the layer below has no room for, runs off from that layer.
  With the aquifer, under firn, it moves on down to the ice, which is
  watertight, and fills the pores from there up; the water table is the
  top of the filled firn. The aquifer drains sideways as Darcy flow
  (:func:`_aquifer`). Snow and firn compact as if that water were not
  there, which presses it out. Its water freezes like any other when the
  winter's cold reaches it. The defaults are the conductivity Schneider
  (1999) measured on Storglaciaren and a guessed slope and length; water
  crosses the firn within a step, so the days it takes in nature to reach
  the water table are not there. Snow on bare ice sheds its water as before.

**What the paper does not specify** and is chosen here: the thicknesses of
the ice layers, when snow layers are merged, and when a snowfall event ends
for the albedo (after :attr:`Parameters.event_gap` without snowfall).

Every step is checked against its own budgets: the change of the column's
enthalpy and mass against the fluxes through its boundaries. The two
residuals are returned and should be at rounding level.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from pathlib import Path

import numpy as np
import pandas as pd
import pint
import pint_xarray  # noqa: F401  # pylint: disable=unused-import
import xarray as xr
from scipy.linalg import solve_banded
from tqdm.auto import tqdm

from pism_terra.glacier import ebm_firn
from pism_terra.glacier.ebm_firn import ureg
from pism_terra.glacier.ebm_firn_forcing import (
    FORCING_UNITS,
    clear_sky_shortwave,
    solar_elevation,
)

logger = logging.getLogger(__name__)

_C_ICE = ebm_firn.C_ICE.magnitude
_C_WATER = ebm_firn.C_WATER.magnitude
_L_FUSION = ebm_firn.L_FUSION.magnitude
_L_SUBLIMATION = ebm_firn.L_SUBLIMATION.magnitude
_L_VAPORIZATION = ebm_firn.L_VAPORIZATION.magnitude
_T_FREEZE = ebm_firn.T_FREEZE.magnitude
_RHO_WATER = ebm_firn.RHO_WATER.magnitude
_RHO_ICE = ebm_firn.RHO_ICE.magnitude
_K_ICE = ebm_firn.K_ICE.magnitude
_CP_AIR = ebm_firn.CP_AIR.magnitude
_EMISSIVITY = ebm_firn.EMISSIVITY.magnitude
_SIGMA = ebm_firn.STEFAN_BOLTZMANN.magnitude
_GRAVITY = ebm_firn.GRAVITY.magnitude
#: Grain diameter of ice layers, m: eq. A9 at any density of 400 kg m^-3 or more.
_ICE_GRAIN = 2.796e-3
#: Mass below which a layer is treated as empty, kg m^-2.
_EMPTY = 1e-9

#: Units of what :func:`run` returns. The mass fluxes carry PISM's names; files hold them per
#: year (:func:`per_year`).
OUTPUT_UNITS = {
    "surface_temperature": "K",
    "surface_albedo": "1",
    "snow_depth": "m",
    "snow_mass": "kg m^-2",
    "firn_depth": "m",
    "firn_mass": "kg m^-2",
    "surface_height": "m",
    "shortwave_net": "W m^-2",
    "longwave_net": "W m^-2",
    "sensible_heat_flux": "W m^-2",
    "latent_heat_flux": "W m^-2",
    "precipitation_heat_flux": "W m^-2",
    "surface_accumulation_flux": "kg m^-2 s^-1",
    "rainfall": "kg m^-2 s^-1",
    "sublimation": "kg m^-2 s^-1",
    "surface_melt_flux": "kg m^-2 s^-1",
    "refreeze": "kg m^-2 s^-1",
    "surface_runoff_flux": "kg m^-2 s^-1",
    "climatic_mass_balance": "kg m^-2 s^-1",
    "ice_supply": "kg m^-2 s^-1",
    "aquifer_storage": "kg m^-2",
    "aquifer_drainage": "kg m^-2 s^-1",
    "water_table_depth": "m",
    "energy_residual": "J m^-2",
    "mass_residual": "kg m^-2",
    "iterations": "1",
}

#: Output along ``time`` and ``layer``: the state of each layer at the end of the step.
LAYER_UNITS = {
    "layer_temperature": "K",
    "layer_depth": "m",
    "layer_thickness": "m",
    "layer_liquid_water": "kg m^-2",
    "layer_type": "1",
}

_LAYER_LONG_NAMES = {
    "layer_temperature": "temperature of the layer at the end of the step",
    "layer_depth": "depth of the middle of the layer below the surface at the end of the step",
    "layer_thickness": "thickness of the layer at the end of the step",
    "layer_liquid_water": "liquid water in the layer at the end of the step",
    "layer_type": "kind of layer at the end of the step: 0 snow, 1 firn, 2 ice",
}

_LONG_NAMES = {
    "surface_temperature": "temperature of the surface layer at the end of the step",
    "surface_albedo": "surface albedo",
    "snow_depth": "depth of snow over the firn or ice at the end of the step",
    "snow_mass": "mass of the snow layers, ice and liquid, at the end of the step",
    "firn_depth": "depth of firn over the ice at the end of the step",
    "firn_mass": "mass of the firn layers, ice and liquid, at the end of the step",
    "surface_height": "height of the surface above where it was at the start of the run",
    "shortwave_net": "shortwave radiation absorbed by the column",
    "longwave_net": "net longwave radiation, positive downward",
    "sensible_heat_flux": "sensible heat flux, positive downward",
    "latent_heat_flux": "latent heat flux, positive downward",
    "precipitation_heat_flux": "enthalpy of precipitation relative to liquid water at the freezing point",
    "surface_accumulation_flux": "solid precipitation",
    "rainfall": "liquid precipitation",
    "sublimation": "sublimation and evaporation, negative for deposition and condensation",
    "surface_melt_flux": "ice turned to liquid water, summed over the layers that lost ice",
    "refreeze": "liquid water turned to ice, summed over the layers that gained ice",
    "surface_runoff_flux": "liquid water leaving the column",
    "climatic_mass_balance": "snowfall plus rainfall less sublimation and runoff",
    "ice_supply": "ice added at the bottom to keep the ice column's depth; not part of the mass balance",
    "aquifer_storage": "liquid water of the firn aquifer beyond what the firn holds by itself, at the end of the step",
    "aquifer_drainage": "liquid water leaving the firn aquifer sideways; part of the runoff",
    "water_table_depth": "depth of the water table of the firn aquifer below the surface; NaN without one",
    "energy_residual": "change of the column's enthalpy less the energy through its boundaries",
    "mass_residual": "change of the column's mass less the mass through its boundaries",
    "iterations": "Newton iterations of the energy solve",
}


def _default_ice_layers() -> pint.Quantity:
    """
    Return the thicknesses of the ice layers, from the surface down.

    Returns
    -------
    pint.Quantity
        Twelve layers, 2 cm at the surface growing to 3 m, 10 m in all:
        the depth at which the paper sets the heat flux to zero.
    """
    return ureg.Quantity(np.array([0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1.0, 2.0, 2.0, 3.0]), "m")


@dataclass(frozen=True)
class Parameters:
    """
    Settings of the column model, with units.

    Attributes
    ----------
    ice_albedo : pint.Quantity
        Albedo of bare ice; constant, and a property of the glacier.
    minimum_albedo : pint.Quantity or None
        Lowest albedo ageing snow decays to (eq. 22). The default is the
        limit for melting snow of Verseghy (1991), whose decay the paper
        uses; the ice albedo when None.
    initial_albedo : pint.Quantity or None
        Basic albedo of the initial snow, before the cloud and
        solar-elevation corrections; when None, that of fresh snow with
        grains of the size its density gives.
    firn_albedo : pint.Quantity
        Albedo of firn at the surface; constant.
    roughness_length : pint.Quantity
        Aerodynamic roughness length.
    wind_height : pint.Quantity
        Height of the wind speed above the surface.
    temperature_height : pint.Quantity
        Height of the air temperature and humidity above the surface.
    ice_layers : pint.Quantity
        Thicknesses of the ice layers, from the surface down.
    new_layer_thickness : pint.Quantity
        Snowfall starts a new layer once the surface snow layer is thicker than this.
    minimum_layer_mass : pint.Quantity
        Snow layers lighter than this are merged with a neighbour, and
        snowfall lighter than this joins the surface layer whatever its thickness.
    trace_snow_mass : pint.Quantity
        A lone snow layer lighter than this is no layer: its mass and
        enthalpy go to the firn or ice below. A film of a few micrograms
        per square metre, as trace precipitation leaves on bare ice, has no
        heat capacity to speak of, and its temperature runs away.
    maximum_snow_layers : int
        Most snow layers kept; beyond it the thinnest neighbours are merged.
    maximum_firn_layers : int
        Most firn layers kept; beyond it the thinnest neighbours are merged.
    compaction : pism_terra.glacier.ebm_firn.Compaction
        Constants of the compaction of snow and firn.
    firn_age : pint.Quantity
        Age from which a snow layer turns into firn when the accumulation season starts.
    firn_ice_density : pint.Quantity
        Density of its ice matrix at which a firn layer becomes ice.
    summer_end_day : int
        Day of the year from which the start of the accumulation season is looked for.
    summer_end_window : pint.Quantity
        How long it is looked for.
    new_snow_threshold : pint.Quantity
        Snowfall within ``new_snow_time`` that starts the accumulation season.
    new_snow_time : pint.Quantity
        Time over which that snowfall is summed.
    event_gap : pint.Quantity
        Time without snowfall after which a snowfall event is over for the albedo.
    enthalpy_tolerance : pint.Quantity
        Largest residual of a layer's energy balance, per area, at convergence.
    maximum_iterations : int
        Most Newton iterations of the energy solve.
    transfer_iterations : int
        Iterations for the turbulent transfer coefficient.
    initial_snow_depth : pint.Quantity
        Depth of snow at the start.
    initial_snow_density : pint.Quantity
        Density of that snow.
    initial_firn_depth : pint.Quantity
        Depth of firn at the start, for a site in the accumulation area.
    initial_firn_density : pint.Quantity
        Density of that firn.
    initial_temperature : pint.Quantity or None
        Temperature of every layer at the start; when None, the mean air
        temperature of the forcing, but no warmer than the freezing point.
    firn_aquifer : bool
        Whether water that reaches the ice under firn collects there, as an
        aquifer that drains sideways, in place of running off at once.
    aquifer_conductivity : pint.Quantity
        Hydraulic conductivity of the saturated firn.
    aquifer_slope : pint.Quantity
        Slope of the water table, as the sine of its angle.
    aquifer_length : pint.Quantity
        Distance along the slope over which the aquifer drains, to the
        crevasses or the edge of the firn.
    """

    ice_albedo: pint.Quantity = ureg.Quantity(0.3, "dimensionless")
    minimum_albedo: pint.Quantity | None = ureg.Quantity(0.5, "dimensionless")
    initial_albedo: pint.Quantity | None = None
    firn_albedo: pint.Quantity = ureg.Quantity(0.4, "dimensionless")
    roughness_length: pint.Quantity = ebm_firn.Z0M
    wind_height: pint.Quantity = ureg.Quantity(10.0, "m")
    temperature_height: pint.Quantity = ureg.Quantity(2.0, "m")
    ice_layers: pint.Quantity = field(default_factory=_default_ice_layers)
    new_layer_thickness: pint.Quantity = ureg.Quantity(0.02, "m")
    minimum_layer_mass: pint.Quantity = ureg.Quantity(0.5, "kg m^-2")
    trace_snow_mass: pint.Quantity = ureg.Quantity(0.01, "kg m^-2")
    maximum_snow_layers: int = 10
    maximum_firn_layers: int = 10
    compaction: ebm_firn.Compaction = ebm_firn.COMPACTION_BOONE
    firn_age: pint.Quantity = ureg.Quantity(60.0, "day")
    firn_ice_density: pint.Quantity = ureg.Quantity(900.0, "kg m^-3")
    summer_end_day: int = 228
    summer_end_window: pint.Quantity = ureg.Quantity(60.0, "day")
    new_snow_threshold: pint.Quantity = ureg.Quantity(50.0, "kg m^-2")
    new_snow_time: pint.Quantity = ureg.Quantity(10.0, "day")
    event_gap: pint.Quantity = ureg.Quantity(6.0, "hour")
    enthalpy_tolerance: pint.Quantity = ureg.Quantity(1.0, "J m^-2")
    maximum_iterations: int = 50
    transfer_iterations: int = 10
    initial_snow_depth: pint.Quantity = ureg.Quantity(0.0, "m")
    initial_snow_density: pint.Quantity = ureg.Quantity(350.0, "kg m^-3")
    initial_firn_depth: pint.Quantity = ureg.Quantity(0.0, "m")
    initial_firn_density: pint.Quantity = ureg.Quantity(700.0, "kg m^-3")
    initial_temperature: pint.Quantity | None = None
    firn_aquifer: bool = False
    aquifer_conductivity: pint.Quantity = ureg.Quantity(4.9e-5, "m s^-1")
    aquifer_slope: pint.Quantity = ureg.Quantity(0.1, "dimensionless")
    aquifer_length: pint.Quantity = ureg.Quantity(300.0, "m")


@dataclass(frozen=True)
class _Settings:
    """
    :class:`Parameters` as bare numbers in SI base units, for the time loop.

    Attributes
    ----------
    ice_albedo, minimum_albedo, firn_albedo : float
        Albedos.
    roughness_length, wind_height, temperature_height : float
        Heights, m.
    ice_thickness : numpy.ndarray
        Thicknesses of the ice layers, m.
    new_layer_thickness : float
        Thickness, m.
    minimum_layer_mass, trace_snow_mass : float
        Masses, kg m^-2.
    maximum_snow_layers, maximum_firn_layers : int
        Counts.
    compaction : pism_terra.glacier.ebm_firn.Compaction
        Constants of the compaction.
    firn_age, summer_end_window, new_snow_time : float
        Times, s.
    firn_ice_density : float
        Density, kg m^-3.
    summer_end_day : int
        Day of the year.
    new_snow_threshold : float
        Mass, kg m^-2.
    event_gap : float
        Time, s.
    enthalpy_tolerance : float
        Enthalpy, J m^-2.
    maximum_iterations, transfer_iterations : int
        Counts.
    firn_aquifer : bool
        Whether water collects on the ice under firn.
    aquifer_rate : float
        Part of the saturated thickness that drains per time, s^-1: the
        conductivity times the slope over the length.
    """

    ice_albedo: float
    minimum_albedo: float
    firn_albedo: float
    roughness_length: float
    wind_height: float
    temperature_height: float
    ice_thickness: np.ndarray
    new_layer_thickness: float
    minimum_layer_mass: float
    trace_snow_mass: float
    maximum_snow_layers: int
    maximum_firn_layers: int
    compaction: ebm_firn.Compaction
    firn_age: float
    firn_ice_density: float
    summer_end_day: int
    summer_end_window: float
    new_snow_threshold: float
    new_snow_time: float
    event_gap: float
    enthalpy_tolerance: float
    maximum_iterations: int
    transfer_iterations: int
    firn_aquifer: bool = False
    aquifer_rate: float = 0.0

    @classmethod
    def from_parameters(cls, parameters: Parameters) -> "_Settings":
        """
        Strip the units off a set of parameters.

        Parameters
        ----------
        parameters : Parameters
            The settings, with units.

        Returns
        -------
        _Settings
            The same, in SI base units.
        """
        ice_albedo = float(parameters.ice_albedo.to("dimensionless").magnitude)
        minimum = parameters.minimum_albedo
        return cls(
            ice_albedo=ice_albedo,
            minimum_albedo=ice_albedo if minimum is None else float(minimum.to("dimensionless").magnitude),
            firn_albedo=float(parameters.firn_albedo.to("dimensionless").magnitude),
            roughness_length=float(parameters.roughness_length.to("m").magnitude),
            wind_height=float(parameters.wind_height.to("m").magnitude),
            temperature_height=float(parameters.temperature_height.to("m").magnitude),
            ice_thickness=np.asarray(parameters.ice_layers.to("m").magnitude, dtype="float64"),
            new_layer_thickness=float(parameters.new_layer_thickness.to("m").magnitude),
            minimum_layer_mass=float(parameters.minimum_layer_mass.to("kg m^-2").magnitude),
            trace_snow_mass=float(parameters.trace_snow_mass.to("kg m^-2").magnitude),
            maximum_snow_layers=int(parameters.maximum_snow_layers),
            maximum_firn_layers=int(parameters.maximum_firn_layers),
            compaction=parameters.compaction,
            firn_age=float(parameters.firn_age.to("s").magnitude),
            firn_ice_density=float(parameters.firn_ice_density.to("kg m^-3").magnitude),
            summer_end_day=int(parameters.summer_end_day),
            summer_end_window=float(parameters.summer_end_window.to("s").magnitude),
            new_snow_threshold=float(parameters.new_snow_threshold.to("kg m^-2").magnitude),
            new_snow_time=float(parameters.new_snow_time.to("s").magnitude),
            event_gap=float(parameters.event_gap.to("s").magnitude),
            enthalpy_tolerance=float(parameters.enthalpy_tolerance.to("J m^-2").magnitude),
            maximum_iterations=int(parameters.maximum_iterations),
            transfer_iterations=int(parameters.transfer_iterations),
            firn_aquifer=bool(parameters.firn_aquifer),
            aquifer_rate=float(
                (parameters.aquifer_conductivity * parameters.aquifer_slope / parameters.aquifer_length)
                .to("s^-1")
                .magnitude
            ),
        )


@dataclass
class Column:
    """
    State of one column, in SI base units, layers from the surface down.

    Attributes
    ----------
    enthalpy : numpy.ndarray
        Enthalpy of each layer, J m^-2 (eq. 4).
    mass : numpy.ndarray
        Total mass of each layer, ice and liquid, kg m^-2.
    thickness : numpy.ndarray
        Thickness of each layer, m.
    snow_layers : int
        How many of the layers, counted from the surface, are snow.
    albedo : float
        Basic albedo of the surface, before the cloud and solar-elevation corrections.
    surface_temperature : float
        Temperature of the surface layer, K.
    in_event : bool
        Whether a snowfall event is under way.
    event_albedo : float
        Basic albedo when the event began.
    event_mass : float
        Snowfall since the event began, kg m^-2.
    event_depth : float
        Depth of that snowfall, m.
    dry_time : float
        Time since the last snowfall, s.
    firn_layers : int
        How many of the layers below the snow are firn; the rest are ice.
    age : numpy.ndarray
        Age of each snow and firn layer, s, the mass-weighted mean of what
        it is made of; zeros when left empty.
    recent_snow : list of float
        Snowfall of the latest steps, kg m^-2, as far back as the start of
        the accumulation season is judged over.
    firn_year : int
        Year in which snow was last turned into firn.
    surface_height : float
        Height of the surface above where it was when counting began, m:
        the change of the depth of snow and firn less the ice lost.
    """

    enthalpy: np.ndarray
    mass: np.ndarray
    thickness: np.ndarray
    snow_layers: int
    albedo: float
    surface_temperature: float
    in_event: bool = False
    event_albedo: float = 0.0
    event_mass: float = 0.0
    event_depth: float = 0.0
    dry_time: float = 0.0
    firn_layers: int = 0
    age: np.ndarray = field(default_factory=lambda: np.zeros(0))
    recent_snow: list[float] = field(default_factory=list)
    firn_year: int = -1
    surface_height: float = 0.0

    def __post_init__(self) -> None:
        """
        Give every snow and firn layer an age.
        """
        if len(self.age) == 0:
            self.age = np.zeros(self.porous)

    @property
    def porous(self) -> int:
        """
        Count the layers above the ice.

        Returns
        -------
        int
            Snow and firn layers.
        """
        return self.snow_layers + self.firn_layers


def _phases(enthalpy: np.ndarray, mass: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Ice, liquid, temperature and its slope from enthalpy (eqs. B11-B13).

    The same relation as :func:`pism_terra.glacier.ebm_firn.state_from_enthalpy`,
    with the derivative the Newton iteration needs, except that a layer
    melted through stays at the melting point: enthalpy above that of
    water at the melting point is heat on its way to the layer below (see
    the module docstring), not warmth of the water.

    Parameters
    ----------
    enthalpy : numpy.ndarray
        Enthalpy of each layer, J m^-2.
    mass : numpy.ndarray
        Total mass of each layer, kg m^-2; positive.

    Returns
    -------
    tuple of numpy.ndarray
        Ice mass and liquid mass, kg m^-2; temperature, K; and the
        derivative of temperature with respect to enthalpy, K m^2 J^-1,
        which is zero for a layer that is not frozen through.
    """
    frozen = enthalpy <= -mass * _L_FUSION
    liquid = enthalpy >= 0.0
    ice = np.where(liquid, 0.0, np.where(frozen, mass, -enthalpy / _L_FUSION))
    temperature = np.where(frozen, _T_FREEZE + (enthalpy + mass * _L_FUSION) / (mass * _C_ICE), _T_FREEZE)
    slope = np.where(frozen, 1.0 / (mass * _C_ICE), 0.0)
    return ice, mass - ice, temperature, slope


def _snow_stack(depth: float) -> list[float]:
    """
    Split a depth of snow into layers, thin at the surface and thicker below.

    Parameters
    ----------
    depth : float
        Depth of the snow, m; positive.

    Returns
    -------
    list of float
        Thicknesses of the layers, from the surface down, m.
    """
    snow: list[float] = []
    for layer in (0.02, 0.03, 0.05, 0.1, 0.2):
        if depth - sum(snow) > 2.0 * layer:
            snow.append(layer)
    snow.append(depth - sum(snow))
    return snow


def set_snow(
    column: Column, depth: pint.Quantity, density: pint.Quantity, temperature: pint.Quantity | None = None
) -> None:
    """
    Replace the snow of a column by a snowpack of a given depth and density.

    For a run that starts from a measured snowpack on a column that was
    spun up: the firn and the ice are kept as they are. The new snow is dry
    and, unless a temperature is given, has the mean temperature of the
    snow it replaces, or that of the surface where there was none.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    depth : pint.Quantity
        Depth of the snow; none is left when it is zero.
    density : pint.Quantity
        Density of the snow.
    temperature : pint.Quantity or None, optional
        Temperature of the snow; no warmer than the freezing point.
    """
    old = column.snow_layers
    kelvin = column.surface_temperature
    if old:
        was = _phases(column.enthalpy[:old], column.mass[:old])[2]
        kelvin = float(np.average(was, weights=column.mass[:old]))
    if temperature is not None:
        kelvin = float(temperature.to("K").magnitude)
    kelvin = min(kelvin, _T_FREEZE)
    metres = float(depth.to("m").magnitude)
    snow = np.asarray(_snow_stack(metres)) if metres > 0.0 else np.zeros(0)
    mass = float(density.to("kg m^-3").magnitude) * snow
    column.thickness = np.concatenate([snow, column.thickness[old:]])
    column.mass = np.concatenate([mass, column.mass[old:]])
    column.enthalpy = np.concatenate([mass * (_C_ICE * (kelvin - _T_FREEZE) - _L_FUSION), column.enthalpy[old:]])
    column.age = np.concatenate([np.zeros(len(snow)), column.age[old:]])
    column.snow_layers = len(snow)
    column.in_event = False
    column.dry_time = 0.0
    if len(snow):
        with ebm_firn.si_values():
            column.albedo = max(float(ebm_firn.fresh_snow_albedo(ebm_firn.snow_grain_diameter(density))), column.albedo)
    column.surface_temperature = float(_phases(column.enthalpy[:1], column.mass[:1])[2][0])


def initialize(parameters: Parameters, temperature: pint.Quantity) -> Column:
    """
    Set up a column of ice, and snow if asked for, at one temperature.

    Parameters
    ----------
    parameters : Parameters
        The settings; they give the ice layers and the initial snow and firn.
    temperature : pint.Quantity
        Temperature of every layer; at most the freezing point.

    Returns
    -------
    Column
        The column, frozen throughout.

    Raises
    ------
    ValueError
        If the temperature is above the freezing point.
    """
    settings = _Settings.from_parameters(parameters)
    kelvin = float(temperature.to("K").magnitude)
    if kelvin > _T_FREEZE:
        raise ValueError(f"the initial temperature must not exceed the freezing point, got {kelvin} K")
    thickness = settings.ice_thickness.copy()
    mass = _RHO_ICE * thickness
    firn_layers = 0
    depth = float(parameters.initial_firn_depth.to("m").magnitude)
    if depth > 0.0:
        density = float(parameters.initial_firn_density.to("kg m^-3").magnitude)
        # Layers of about a metre, as many as are kept.
        firn_layers = int(min(max(round(depth), 1), settings.maximum_firn_layers))
        firn = np.full(firn_layers, depth / firn_layers)
        thickness = np.concatenate([firn, thickness])
        mass = np.concatenate([density * firn, mass])
    snow_layers = 0
    depth = float(parameters.initial_snow_depth.to("m").magnitude)
    if depth > 0.0:
        density = float(parameters.initial_snow_density.to("kg m^-3").magnitude)
        snow = _snow_stack(depth)
        thickness = np.concatenate([snow, thickness])
        mass = np.concatenate([density * np.asarray(snow), mass])
        snow_layers = len(snow)
    enthalpy = mass * (_C_ICE * (kelvin - _T_FREEZE) - _L_FUSION)
    albedo = settings.firn_albedo if firn_layers else settings.ice_albedo
    if snow_layers and parameters.initial_albedo is not None:
        albedo = float(parameters.initial_albedo.to("dimensionless").magnitude)
    elif snow_layers:
        with ebm_firn.si_values():
            grain = ebm_firn.snow_grain_diameter(parameters.initial_snow_density)
            albedo = max(float(ebm_firn.fresh_snow_albedo(grain)), albedo)
    # Initial firn is old; initial snow is taken to be this winter's.
    age = np.concatenate([np.zeros(snow_layers), np.full(firn_layers, 2.0 * settings.firn_age)])
    return Column(enthalpy, mass, thickness, snow_layers, albedo, kelvin, firn_layers=firn_layers, age=age)


def _regrid_ice(
    enthalpy: np.ndarray, mass: np.ndarray, thickness: np.ndarray
) -> tuple[np.ndarray, np.ndarray, float, float]:
    """
    Put the ice back on its fixed layers, conserving mass and enthalpy.

    The ice is taken to fill each layer evenly. Where melt has thinned the
    column, ice with the bottom layer's enthalpy per mass is added below;
    where refrozen water has thickened it, the surplus is cut off below.

    Parameters
    ----------
    enthalpy : numpy.ndarray
        Enthalpy of the ice layers, from the surface down, J m^-2.
    mass : numpy.ndarray
        Their mass, kg m^-2.
    thickness : numpy.ndarray
        The fixed layer thicknesses, m.

    Returns
    -------
    tuple
        Enthalpy and mass on the fixed layers, and the mass, kg m^-2, and
        enthalpy, J m^-2, added at the bottom (negative when cut off).
    """
    keep = mass > _EMPTY
    depth = np.concatenate([[0.0], np.cumsum(mass[keep] / _RHO_ICE)])
    total = float(np.sum(thickness))
    cumulative_mass = np.concatenate([[0.0], np.cumsum(mass[keep])])
    cumulative_enthalpy = np.concatenate([[0.0], np.cumsum(enthalpy[keep])])
    if depth[-1] < total:
        added = (total - depth[-1]) * _RHO_ICE
        specific = enthalpy[keep][-1] / mass[keep][-1]
        depth = np.append(depth, total)
        cumulative_mass = np.append(cumulative_mass, cumulative_mass[-1] + added)
        cumulative_enthalpy = np.append(cumulative_enthalpy, cumulative_enthalpy[-1] + added * specific)
    edges = np.concatenate([[0.0], np.cumsum(thickness)])
    edges[-1] = total
    new_mass = np.diff(np.interp(edges, depth, cumulative_mass))
    new_enthalpy = np.diff(np.interp(edges, depth, cumulative_enthalpy))
    return (
        new_enthalpy,
        new_mass,
        float(new_mass.sum() - mass.sum()),
        float(new_enthalpy.sum() - enthalpy.sum()),
    )


def _remove(column: Column, index: int) -> None:
    """
    Take a snow or firn layer out of the arrays and the counts.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    index : int
        Index of the layer.
    """
    for name in ("enthalpy", "mass", "thickness", "age"):
        setattr(column, name, np.delete(getattr(column, name), index))
    if index < column.snow_layers:
        column.snow_layers -= 1
    else:
        column.firn_layers -= 1


def _merge(column: Column, upper: int) -> None:
    """
    Merge a snow or firn layer with the layer of its kind below it.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    upper : int
        Index of the upper of the two layers.
    """
    total = column.mass[upper] + column.mass[upper + 1]
    if total > 0.0:
        column.age[upper + 1] = (
            column.age[upper] * column.mass[upper] + column.age[upper + 1] * column.mass[upper + 1]
        ) / total
    for name in ("enthalpy", "mass", "thickness"):
        values = getattr(column, name)
        values[upper + 1] += values[upper]
    _remove(column, upper)


def _snow_to_firn(column: Column, settings: _Settings) -> None:
    """
    Turn the old snow into one firn layer, at the start of the accumulation season.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    settings : _Settings
        The settings.
    """
    old = 0
    while old < column.snow_layers and column.age[column.snow_layers - 1 - old] >= settings.firn_age:
        old += 1
    if not old:
        return
    for _ in range(old - 1):
        _merge(column, column.snow_layers - 2)
    column.snow_layers -= 1
    column.firn_layers += 1


def _firn_to_ice(column: Column, settings: _Settings) -> None:
    """
    Hand the lowest firn layers that have reached the density of ice to the ice.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    settings : _Settings
        The settings.
    """
    while column.firn_layers:
        last = column.porous - 1
        ice = _phases(column.enthalpy[last : last + 1], column.mass[last : last + 1])[0][0]
        if ice < settings.firn_ice_density * column.thickness[last]:
            break
        column.age = np.delete(column.age, last)
        column.firn_layers -= 1


def _tidy_snow(column: Column, settings: _Settings) -> None:
    """
    Remove empty snow and firn layers and merge those too light or too many.

    A lone snow layer is kept while it is heavier than
    ``settings.trace_snow_mass``: the albedo depends on whether there is
    snow, but a film lighter than that has no heat capacity to speak of and
    its temperature runs away. What is left of an emptied layer goes to the
    layer below, snow, firn or ice.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    settings : _Settings
        The settings.
    """
    index = 0
    while index < column.porous:
        trace = index == 0 and column.snow_layers == 1 and column.mass[0] < settings.trace_snow_mass
        if column.mass[index] <= _EMPTY or trace:
            for name in ("enthalpy", "mass"):
                values = getattr(column, name)
                values[index + 1] += values[index]
            _remove(column, index)
        else:
            index += 1
    index = 0
    while column.snow_layers > 1 and index < column.snow_layers:
        if column.mass[index] < settings.minimum_layer_mass:
            _merge(column, index if index < column.snow_layers - 1 else index - 1)
        else:
            index += 1
    index = column.snow_layers
    while column.firn_layers > 1 and index < column.porous:
        if column.mass[index] < settings.minimum_layer_mass:
            _merge(column, index if index < column.porous - 1 else index - 1)
        else:
            index += 1
    # The surface layer answers to the weather within a step, so it is kept
    # thin: one grown past twice the new-layer thickness is split in two.
    if (
        column.snow_layers
        and column.thickness[0] > 2.0 * settings.new_layer_thickness
        and column.mass[0] > 2.0 * settings.minimum_layer_mass
    ):
        share = settings.new_layer_thickness / column.thickness[0]
        for name in ("enthalpy", "mass", "thickness"):
            values = getattr(column, name)
            setattr(column, name, np.concatenate([[share * values[0]], values]))
            getattr(column, name)[1] *= 1.0 - share
        column.age = np.concatenate([column.age[:1], column.age])
        column.snow_layers += 1
    while column.snow_layers > settings.maximum_snow_layers:
        # Leave the surface layer alone; merge the thinnest pair below it.
        pairs = column.thickness[1 : column.snow_layers - 1] + column.thickness[2 : column.snow_layers]
        _merge(column, 1 + int(np.argmin(pairs)))
    while column.firn_layers > max(settings.maximum_firn_layers, 1):
        first = column.snow_layers
        pairs = column.thickness[first : column.porous - 1] + column.thickness[first + 1 : column.porous]
        _merge(column, first + int(np.argmin(pairs)))


def _solve_energy(
    enthalpy: np.ndarray,
    mass: np.ndarray,
    absorbed: np.ndarray,
    conductance: np.ndarray,
    forcing: dict[str, float],
    exchange: float,
    step: float,
    settings: _Settings,
) -> tuple[np.ndarray, dict[str, float], int]:
    """
    Solve the implicit energy balance of the column for its enthalpy (eqs. B1-B3).

    Newton's method on the enthalpy of every layer, with the step halved
    while it does not reduce the largest residual.

    Parameters
    ----------
    enthalpy : numpy.ndarray
        Enthalpy of each layer at the start of the step, J m^-2.
    mass : numpy.ndarray
        Mass of each layer, kg m^-2.
    absorbed : numpy.ndarray
        Shortwave radiation each layer absorbs, W m^-2.
    conductance : numpy.ndarray
        Heat flux between each layer and the one below per kelvin of
        difference, W m^-2 K^-1 (eq. 12).
    forcing : dict
        The step's forcing; ``air_temperature``, ``humidity``,
        ``air_pressure`` and ``longwave_down`` are used.
    exchange : float
        Air density times wind speed times transfer coefficient, kg m^-2 s^-1.
    step : float
        Time step, s.
    settings : _Settings
        The settings.

    Returns
    -------
    tuple
        Enthalpy at the end of the step; the surface fluxes ``longwave``,
        ``sensible`` and ``latent``, W m^-2, with the ``latent_heat`` used,
        J kg^-1; and the iterations taken, negative if they did not converge.
    """
    pressure = forcing["air_pressure"]
    # Mass over whose melting the latent heat changes: the surface layer, or
    # twice what can evaporate from a melting surface in the step if that is
    # more. A few grams of snow would otherwise gain more from the drop in
    # latent heat as they melt than the melting costs, and the balance
    # would have several solutions or none.
    vapour = (
        step * exchange * abs(forcing["humidity"] - float(ebm_firn.saturation_specific_humidity(_T_FREEZE, pressure)))
    )
    window = max(float(mass[0]), 2.0 * vapour)

    def evaluate(trial: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, dict[str, float]]:
        """
        Residual of the energy balance for a trial enthalpy.

        Parameters
        ----------
        trial : numpy.ndarray
            Enthalpy of each layer, J m^-2.

        Returns
        -------
        tuple
            The residual, J m^-2; temperature, K; its slope; and the surface fluxes.
        """
        _, _, temperature, slope = _phases(trial, mass)
        # Keep a wild trial step finite; the line search turns it down.
        surface = float(np.clip(temperature[0], 100.0, 400.0))
        # The latent heat goes from that of sublimation to that of
        # vaporization as the surface layer melts, continuously in enthalpy;
        # see the module docstring.
        melted = float(np.clip((trial[0] + mass[0] * _L_FUSION) / (window * _L_FUSION), 0.0, 1.0))
        latent_heat = _L_SUBLIMATION - (_L_SUBLIMATION - _L_VAPORIZATION) * melted
        latent_heat_slope = -(_L_SUBLIMATION - _L_VAPORIZATION) / (window * _L_FUSION) if 0.0 < melted < 1.0 else 0.0
        saturation = float(ebm_firn.saturation_specific_humidity(surface, pressure))
        fluxes = {
            "longwave": _EMISSIVITY * (forcing["longwave_down"] - _SIGMA * surface**4),
            "sensible": exchange * _CP_AIR * (forcing["air_temperature"] - surface),
            "latent": exchange * latent_heat * (forcing["humidity"] - saturation),
            "latent_heat": latent_heat,
            "latent_slope": exchange * latent_heat_slope * (forcing["humidity"] - saturation),
        }
        flux = absorbed.copy()
        flux[0] += fluxes["longwave"] + fluxes["sensible"] + fluxes["latent"]
        conducted = conductance * (temperature[:-1] - temperature[1:])
        flux[:-1] -= conducted
        flux[1:] += conducted
        return trial - enthalpy - step * flux, temperature, slope, fluxes

    layers = len(enthalpy)
    current = enthalpy.copy()
    residual, temperature, slope, fluxes = evaluate(current)
    for iteration in range(settings.maximum_iterations + 1):
        worst = float(np.max(np.abs(residual)))
        if worst < settings.enthalpy_tolerance:
            return current, fluxes, iteration
        if iteration == settings.maximum_iterations:
            break
        surface = float(temperature[0])
        humidity_slope = (
            float(ebm_firn.saturation_specific_humidity(surface + 0.01, pressure))
            - float(ebm_firn.saturation_specific_humidity(surface - 0.01, pressure))
        ) / 0.02
        flux_slope = np.zeros(layers)
        flux_slope[0] = -(
            4.0 * _EMISSIVITY * _SIGMA * surface**3
            + exchange * _CP_AIR
            + exchange * fluxes["latent_heat"] * humidity_slope
        )
        flux_slope[:-1] -= conductance
        flux_slope[1:] -= conductance
        banded = np.zeros((3, layers))
        banded[1] = 1.0 - step * flux_slope * slope
        banded[1, 0] -= step * fluxes["latent_slope"]
        banded[0, 1:] = -step * conductance * slope[1:]
        banded[2, :-1] = -step * conductance * slope[:-1]
        change = solve_banded((1, 1), banded, -residual)
        # Temperature has a kink in enthalpy where a layer starts to melt, and
        # for a thin layer the slope changes a thousandfold across it, so a
        # full Newton step taken from one side can overshoot far on the other.
        scale = 1.0
        for _ in range(30):
            trial = evaluate(current + scale * change)
            if float(np.max(np.abs(trial[0]))) < worst:
                break
            scale *= 0.5
        current = current + scale * change
        residual, temperature, slope, fluxes = trial
    return current, fluxes, -settings.maximum_iterations


def _aquifer(
    column: Column, settings: _Settings, step: float, squeeze: np.ndarray | None = None
) -> tuple[float, float, float, float]:
    """
    Let water collect in the firn on the ice, and drain sideways.

    The ice is taken to be watertight. Water beyond what the pores of a
    layer have room for is passed to the layer above, from the bottom up,
    so the snow and firn fill from the ice surface; what the top layer
    cannot take runs off. The saturated thickness is counted from the ice
    up to the first layer that is not full, of which the filled part
    counts. The aquifer loses water as Darcy flow down the slope of the
    water table does over the length it drains across,
    ``conductivity * slope * saturated thickness / length``, taken from the
    water table down.

    Parameters
    ----------
    column : Column
        The column, with at least one firn layer; changed in place.
    settings : _Settings
        The settings.
    step : float
        Time step, s.
    squeeze : numpy.ndarray or None, optional
        For the layers from the surface down, the part of its thickness
        each is left with once the water that compaction presses out of it
        has gone; none is pressed out when None.

    Returns
    -------
    tuple of float
        The water that ran off at the surface and the water drained
        sideways, kg m^-2; the water left in the aquifer beyond what the
        firn holds by itself, kg m^-2; and the depth of the water table
        below the surface, m, NaN without an aquifer.
    """
    porous = column.porous
    thickness = column.thickness[:porous]
    ice, liquid, _, _ = _phases(column.enthalpy[:porous], column.mass[:porous])
    if squeeze is not None and len(squeeze):
        count = min(len(squeeze), porous)
        kept = np.minimum(liquid, np.asarray(ebm_firn.holding_capacity(ice / thickness)) * ice)[:count]
        thickness[:count] = np.maximum(thickness[:count] * squeeze[:count], ice[:count] / _RHO_ICE + kept / _RHO_WATER)
    pores = np.maximum(_RHO_WATER * (thickness - ice / _RHO_ICE), 0.0)
    surplus = 0.0
    for index in range(porous - 1, -1, -1):
        liquid[index] += surplus
        surplus = max(float(liquid[index] - pores[index]), 0.0)
        liquid[index] -= surplus
    overflow = surplus

    held = np.minimum(np.asarray(ebm_firn.holding_capacity(ice / thickness)) * ice, pores)
    free = np.maximum(liquid - held, 0.0)
    room = pores - held
    # A layer without room for free water is as good as full.
    filled = np.where(room > _EMPTY, free / np.maximum(room, _EMPTY), 1.0)
    saturated = 0.0
    top = porous
    for index in range(porous - 1, -1, -1):
        if filled[index] <= 0.0:
            break
        saturated += float(filled[index] * thickness[index])
        top = index
        if filled[index] < 1.0 - 1e-9:
            break
    storage = float(free[top:].sum())
    drainage = min(_RHO_WATER * settings.aquifer_rate * saturated * step, storage)
    left = drainage
    for index in range(top, porous):
        taken = min(left, float(free[index]))
        liquid[index] -= taken
        left -= taken
        if left <= 0.0:
            break
    column.mass[:porous] = ice + liquid
    water_table = max(float(thickness.sum()) - saturated, 0.0) if saturated > 0.0 else np.nan
    return overflow, drainage, storage - drainage, water_table


def step_column(column: Column, forcing: dict[str, float], step: float, settings: _Settings) -> dict[str, float]:
    """
    Advance a column by one time step, in place.

    Must be called inside :func:`pism_terra.glacier.ebm_firn.si_values`; every
    number is in SI base units.

    Parameters
    ----------
    column : Column
        The column, changed in place.
    forcing : dict
        The step's forcing: ``air_temperature``, ``air_pressure``,
        ``wind_speed``, ``humidity`` (specific), ``air_density``,
        ``shortwave_down``, ``longwave_down``, ``snowfall``, ``rainfall``,
        ``wet_bulb``, ``fresh_density``, and the albedo corrections
        ``cloud_correction`` and ``sun_correction``.
    step : float
        Time step, s.
    settings : _Settings
        The settings.

    Returns
    -------
    dict
        The step's diagnostics, keyed as :data:`OUTPUT_UNITS`, rates as
        means over the step.
    """
    enthalpy_start = float(column.enthalpy.sum())
    cover_start = float(column.thickness[: column.porous].sum())
    mass_start = float(column.mass.sum())
    had_snow = column.snow_layers > 0
    column.age = column.age + step

    # Precipitation joins the surface layer or starts a new one (eqs. 13, B10).
    snow = forcing["snowfall"] * step
    rain = forcing["rainfall"] * step
    snow_enthalpy = snow * (_C_ICE * (min(forcing["wet_bulb"], _T_FREEZE) - _T_FREEZE) - _L_FUSION)
    rain_enthalpy = rain * _C_WATER * (max(forcing["wet_bulb"], _T_FREEZE) - _T_FREEZE)
    snow_depth = snow / forcing["fresh_density"] if snow > 0.0 else 0.0
    # Ice in each layer before the rain is mixed in, to tell afterwards what froze and what melted.
    ice_before = _phases(column.enthalpy, column.mass)[0]
    if snow > 0.0:
        thick = column.snow_layers > 0 and column.thickness[0] > settings.new_layer_thickness
        if column.snow_layers == 0 and snow < settings.trace_snow_mass:
            # Too little to make a layer of (see _tidy_snow): it joins the
            # firn or ice before the energy solve rather than after it.
            column.enthalpy[0] += snow_enthalpy
            column.mass[0] += snow
            ice_before[0] += snow
        elif column.snow_layers == 0 or (thick and snow >= settings.minimum_layer_mass):
            column.enthalpy = np.concatenate([[snow_enthalpy], column.enthalpy])
            column.mass = np.concatenate([[snow], column.mass])
            column.thickness = np.concatenate([[snow_depth], column.thickness])
            column.age = np.concatenate([[0.0], column.age])
            column.snow_layers += 1
            ice_before = np.concatenate([[snow], ice_before])
        else:
            column.age[0] *= column.mass[0] / (column.mass[0] + snow)
            column.enthalpy[0] += snow_enthalpy
            column.mass[0] += snow
            column.thickness[0] += snow_depth
            ice_before[0] += snow
    if rain > 0.0:
        column.enthalpy[0] += rain_enthalpy
        column.mass[0] += rain

    snow_layers = column.snow_layers
    porous = column.porous
    is_snow = np.arange(len(column.mass)) < porous
    ice, liquid, temperature, _ = _phases(column.enthalpy, column.mass)
    underlying = settings.firn_albedo if column.firn_layers else settings.ice_albedo

    # Snow and firn compact under metamorphism and their own weight (eqs. A1-A5).
    squeeze = np.ones(0)
    if porous:
        top = slice(0, porous)
        load = _GRAVITY * (np.cumsum(column.mass[top]) - 0.5 * column.mass[top])
        # The water of an aquifer does not stiffen the firn: it is pressed out
        # of the pores as they close. The layers keep room for it until
        # _aquifer has moved it on, and shrink there by what is noted here.
        water = liquid[top]
        if settings.firn_aquifer and column.firn_layers:
            water = np.minimum(
                water, np.asarray(ebm_firn.holding_capacity(ice[top] / column.thickness[top])) * ice[top]
            )
        rate = ebm_firn.compaction_metamorphism(
            temperature[top],
            ice[top] / column.thickness[top],
            liquid[top] / column.thickness[top],
            settings.compaction,
        ) + ebm_firn.compaction_overburden(
            temperature[top], (ice[top] + water) / column.thickness[top], load, settings.compaction
        )
        compacted = np.maximum(column.thickness[top] * np.exp(rate * step), ice[top] / _RHO_ICE + water / _RHO_WATER)
        column.thickness[top] = np.maximum(compacted, ice[top] / _RHO_ICE + liquid[top] / _RHO_WATER)
        squeeze = compacted / column.thickness[top]

    # Albedo (section 3.1).
    melting = bool(liquid[0] > 0.0 or temperature[0] >= _T_FREEZE)
    if snow > 0.0:
        if not column.in_event:
            column.in_event = True
            column.event_albedo = column.albedo if had_snow else underlying
            column.event_mass = 0.0
            column.event_depth = 0.0
        column.event_mass += snow
        column.event_depth += snow_depth
        column.dry_time = 0.0
        grain = ebm_firn.snow_grain_diameter(forcing["fresh_density"])
        new = ebm_firn.new_snow_albedo(
            ebm_firn.fresh_snow_albedo(grain),
            ebm_firn.fresh_snow_optical_depth(grain, column.event_mass),
            column.event_albedo,
        )
        covered = ebm_firn.sleet_albedo(new, column.event_albedo, snow / (snow + rain))
        cover = ebm_firn.snow_cover_fraction(column.event_depth)
        column.albedo = float(ebm_firn.snowfall_basic_albedo(covered, column.event_albedo, cover))
    else:
        column.dry_time += step
        if column.dry_time > settings.event_gap:
            column.in_event = False
        if snow_layers:
            column.albedo = float(ebm_firn.aged_albedo(column.albedo, step, melting, settings.minimum_albedo))
    if not snow_layers:
        column.albedo = underlying
        column.in_event = False
    albedo = float(ebm_firn.surface_albedo(column.albedo, forcing["cloud_correction"], forcing["sun_correction"]))
    # A measured albedo replaces the modelled one in the energy balance; the
    # scheme's own state goes on ageing underneath, for steps without one.
    if np.isfinite(forcing.get("albedo", np.nan)):
        albedo = forcing["albedo"]

    # Turbulent exchange, with the surface temperature of the start of the step (section 3.3).
    coefficient = float(
        ebm_firn.heat_transfer_coefficient(
            forcing["wind_speed"],
            forcing["air_temperature"],
            temperature[0],
            forcing["air_pressure"],
            settings.wind_height,
            settings.temperature_height,
            settings.roughness_length,
            settings.transfer_iterations,
        )
    )
    exchange = forcing["air_density"] * max(forcing["wind_speed"], ebm_firn.MIN_WIND_SPEED) * coefficient

    # Shortwave radiation each layer absorbs (eqs. 7-8).
    dry_density = np.where(is_snow, ice / column.thickness, _RHO_ICE)
    grains = np.where(
        is_snow & (dry_density > 0.0), ebm_firn.snow_grain_diameter(np.maximum(dry_density, 1e-6)), _ICE_GRAIN
    )
    transmission = np.asarray(ebm_firn.shortwave_transmission(column.mass, grains), dtype="float64").copy()
    transmission[0] *= np.exp(-0.8)
    shortwave_net = (1.0 - albedo) * forcing["shortwave_down"]
    passing = shortwave_net * np.cumprod(transmission)
    absorbed = -np.diff(np.concatenate([[shortwave_net], passing]))

    # Heat conduction between neighbours (eq. 12, A14-A16).
    conductivity = np.where(
        is_snow,
        ebm_firn.snow_thermal_conductivity(column.mass / column.thickness, temperature, forcing["air_pressure"]),
        _K_ICE,
    )
    conductance = (
        2.0
        * conductivity[:-1]
        * conductivity[1:]
        / (conductivity[:-1] * column.thickness[1:] + conductivity[1:] * column.thickness[:-1])
    )

    column.enthalpy, fluxes, iterations = _solve_energy(
        column.enthalpy, column.mass, absorbed, conductance, forcing, exchange, step, settings
    )

    # Melt and refreezing, and the thinning of snow that melts (eq. A6).
    ice_after, liquid_after, _, _ = _phases(column.enthalpy, column.mass)
    melt = float(np.sum(np.maximum(ice_before - ice_after, 0.0)))
    refreeze = float(np.sum(np.maximum(ice_after - ice_before, 0.0)))
    if porous:
        top = slice(0, porous)
        thinning = (ice_after[top] < ice[top]) & (ice[top] / column.thickness[top] < 250.0)
        ratio = np.where(thinning, ice_after[top] / np.maximum(ice[top], _EMPTY), 1.0)
        # Never thinner than the ice and water in it: a layer that melts through keeps its water's depth.
        solid = ice_after[top] / _RHO_ICE + liquid_after[top] / _RHO_WATER
        column.thickness[top] = np.maximum(column.thickness[top] * ratio, solid)

    # Sublimation and deposition (eq. 2). The mass carries off the enthalpy
    # the latent heat flux has not already taken; see the module docstring.
    sublimed = -fluxes["latent"] / fluxes["latent_heat"] * step
    sublimed = min(sublimed, 0.9 * float(column.mass[0]))
    column.mass[0] -= sublimed
    sublimation_enthalpy = sublimed * (fluxes["latent_heat"] - _L_VAPORIZATION)
    column.enthalpy[0] += sublimation_enthalpy

    # Firn that has reached the density of ice is ice from here on, and gives up its water.
    _firn_to_ice(column, settings)
    porous = column.porous

    # Liquid water: infiltration and runoff, from the top down (eqs. A10-A13).
    runoff = 0.0
    heat_lost = 0.0
    # Under firn the water can collect on the ice (see _aquifer); snow on bare
    # ice sheds it along the ice surface, as in the paper.
    aquifer = settings.firn_aquifer and column.firn_layers > 0
    drainage, storage, water_table = 0.0, 0.0, np.nan
    layers = len(column.mass)
    for index in range(layers):
        if column.enthalpy[index] > 0.0:
            if index + 1 < layers:
                column.enthalpy[index + 1] += column.enthalpy[index]
            else:
                heat_lost += float(column.enthalpy[index])
            column.enthalpy[index] = 0.0
        if column.mass[index] <= 0.0:
            continue
        layer_ice, layer_liquid, _, _ = _phases(column.enthalpy[index], column.mass[index])
        if index >= porous:
            # Ice holds no liquid water: it goes to the aquifer on top of it, or runs off.
            if aquifer:
                column.mass[porous - 1] += layer_liquid
            else:
                runoff += float(layer_liquid)
            column.mass[index] -= layer_liquid
            continue
        bulk = layer_ice / column.thickness[index]
        excess = float(layer_liquid - ebm_firn.holding_capacity(bulk) * layer_ice)
        if excess <= 0.0:
            continue
        if aquifer:
            # All of it moves on, into wet layers too; what the layers below
            # have no room for comes back up in _aquifer.
            if index + 1 < porous:
                grain = ebm_firn.snow_grain_diameter(bulk) if bulk > 0.0 else _ICE_GRAIN
                flow = min(excess, float(ebm_firn.potential_infiltration(grain, bulk)) * _RHO_WATER * step)
                column.mass[index] -= flow
                column.mass[index + 1] += flow
            continue
        infiltration = 0.0
        if index + 1 < porous:
            below_ice, below_liquid, _, _ = _phases(column.enthalpy[index + 1], column.mass[index + 1])
            capacity = ebm_firn.holding_capacity(below_ice / column.thickness[index + 1]) * below_ice
            grain = ebm_firn.snow_grain_diameter(bulk) if bulk > 0.0 else _ICE_GRAIN
            potential = float(ebm_firn.potential_infiltration(grain, bulk)) * _RHO_WATER * step
            infiltration = max(min(excess, float(capacity - below_liquid), potential), 0.0)
            column.mass[index + 1] += infiltration
        column.mass[index] -= excess
        runoff += excess - infiltration
    if aquifer:
        overflow, drainage, storage, water_table = _aquifer(column, settings, step, squeeze)
        runoff += overflow + drainage

    # The accumulation season starts once enough snow has fallen within a few
    # days late in the year: the snow of the season before becomes firn.
    column.recent_snow.append(snow)
    del column.recent_snow[: -max(int(round(settings.new_snow_time / step)), 1)]
    since = (forcing["day_of_year"] - settings.summer_end_day) * 86400.0
    if (
        column.firn_year != int(forcing["year"])
        and 0.0 <= since <= settings.summer_end_window
        and sum(column.recent_snow) >= settings.new_snow_threshold
    ):
        column.firn_year = int(forcing["year"])
        _snow_to_firn(column, settings)

    # Tidy up: snow and firn layers, their thickness, and the ice back on its layers.
    _tidy_snow(column, settings)
    snow_layers = column.snow_layers
    porous = column.porous
    top = slice(0, porous)
    if porous:
        layer_ice, layer_liquid, _, _ = _phases(column.enthalpy[top], column.mass[top])
        solid = layer_ice / _RHO_ICE + layer_liquid / _RHO_WATER
        column.thickness[top] = np.maximum(column.thickness[top], solid)
    ice_enthalpy, ice_mass, supply, supply_enthalpy = _regrid_ice(
        column.enthalpy[porous:], column.mass[porous:], settings.ice_thickness
    )
    column.enthalpy = np.concatenate([column.enthalpy[top], ice_enthalpy])
    column.mass = np.concatenate([column.mass[top], ice_mass])
    column.thickness = np.concatenate([column.thickness[top], settings.ice_thickness])
    column.surface_temperature = float(_phases(column.enthalpy[:1], column.mass[:1])[2][0])
    # The ice keeps its depth, so what it lost at the top is what was added below.
    column.surface_height += float(column.thickness[:porous].sum()) - cover_start - supply / _RHO_ICE

    absorbed_total = shortwave_net - float(passing[-1])
    surface_flux = fluxes["longwave"] + fluxes["sensible"] + fluxes["latent"]
    energy_in = (
        step * (absorbed_total + surface_flux)
        + snow_enthalpy
        + rain_enthalpy
        + sublimation_enthalpy
        + supply_enthalpy
        - heat_lost
    )
    mass_in = snow + rain - sublimed - runoff + supply
    return {
        "surface_temperature": column.surface_temperature,
        "surface_albedo": albedo,
        "snow_depth": float(column.thickness[:snow_layers].sum()),
        "snow_mass": float(column.mass[:snow_layers].sum()),
        "firn_depth": float(column.thickness[snow_layers:porous].sum()),
        "firn_mass": float(column.mass[snow_layers:porous].sum()),
        "surface_height": column.surface_height,
        "shortwave_net": absorbed_total,
        "longwave_net": fluxes["longwave"],
        "sensible_heat_flux": fluxes["sensible"],
        "latent_heat_flux": fluxes["latent"],
        "precipitation_heat_flux": (snow_enthalpy + rain_enthalpy) / step,
        "surface_accumulation_flux": snow / step,
        "rainfall": rain / step,
        "sublimation": sublimed / step,
        "surface_melt_flux": melt / step,
        "refreeze": refreeze / step,
        "surface_runoff_flux": runoff / step,
        "climatic_mass_balance": (snow + rain - sublimed - runoff) / step,
        "ice_supply": supply / step,
        "aquifer_storage": storage,
        "aquifer_drainage": drainage / step,
        "water_table_depth": water_table,
        "energy_residual": float(column.enthalpy.sum()) - enthalpy_start - energy_in,
        "mass_residual": float(column.mass.sum()) - mass_start - mass_in,
        "iterations": float(iterations),
    }


def _daily_mean(series: xr.DataArray, units: str) -> xr.DataArray:
    """
    Replace each value of a series by the mean of its day.

    Parameters
    ----------
    series : xarray.DataArray
        A quantified series along ``time``.
    units : str
        Units to take the mean in.

    Returns
    -------
    xarray.DataArray
        The quantified daily means, at every time of the series.
    """
    values = pd.Series(series.pint.to(units).pint.dequantify().values, index=pd.DatetimeIndex(series["time"].values))
    means = values.groupby(values.index.normalize()).transform("mean")
    return xr.DataArray(means.values, dims="time", coords={"time": series["time"].values}).pint.quantify(units)


def prepare_forcing(
    forcing: xr.Dataset, latitude: pint.Quantity, longitude: pint.Quantity, elevation: pint.Quantity
) -> tuple[dict[str, np.ndarray], float]:
    """
    Check a forcing and work out everything that depends on it alone.

    The precipitation type and what follows from it, the humidity and
    density of the air, and the cloud and solar-elevation corrections of
    the albedo do not depend on the state of the glacier, so they are
    computed here for the whole series at once, with units, before the
    time loop.

    Parameters
    ----------
    forcing : xarray.Dataset
        The variables of :data:`pism_terra.glacier.ebm_firn_forcing.FORCING_UNITS`
        along a uniform ``time`` axis (the start of each step, UTC), either
        quantified or with ``units`` attributes. An ``albedo`` between 0 and
        1, if it is there, is used in place of the modelled albedo at every
        step where it is not NaN.
    latitude, longitude : pint.Quantity
        Position of the site, for the sun.
    elevation : pint.Quantity
        Surface elevation of the site, for the precipitation type and the
        clear-sky radiation.

    Returns
    -------
    tuple
        The per-step series the time loop reads, in SI base units, and the
        time step in seconds.

    Raises
    ------
    ValueError
        If a variable is missing, the time axis is not uniform, or a given
        albedo is not between 0 and 1.
    """
    missing = [name for name in FORCING_UNITS if name not in forcing]
    if missing:
        raise ValueError(f"the forcing lacks {missing}")
    index = pd.DatetimeIndex(forcing["time"].values)
    # Not index.asi8: its unit follows the index's resolution, which is not always nanoseconds.
    steps = np.asarray((index[1:] - index[:-1]).total_seconds())
    if len(steps) == 0 or not np.allclose(steps, steps[0]):
        raise ValueError("the forcing needs at least two times, evenly spaced")
    step = float(steps[0])
    if step > 3 * 3600:
        logger.warning("time step of %.0f s: the paper finds the model unreliable beyond 3 hours", step)

    quantified = forcing[list(FORCING_UNITS)].pint.quantify()
    fields = {name: quantified[name].pint.to(units) for name, units in FORCING_UNITS.items()}
    air_temperature = fields["air_temperature"]
    relative_humidity = fields["relative_humidity"]
    pressure = fields["air_pressure"]

    wet_bulb = ebm_firn.wet_bulb_temperature(air_temperature, relative_humidity, pressure)
    snowfall, rainfall = ebm_firn.partition_precipitation(
        fields["precipitation"],
        _daily_mean(wet_bulb, "K"),
        _daily_mean(relative_humidity, "dimensionless"),
        elevation,
    )
    middle = index + pd.Timedelta(seconds=step / 2)
    sun = solar_elevation(middle, latitude, longitude).assign_coords(time=index)
    cloud = ebm_firn.cloud_fraction(fields["shortwave_down"], clear_sky_shortwave(index, sun, elevation))
    derived = {
        "air_temperature": air_temperature,
        "air_pressure": pressure,
        "wind_speed": fields["wind_speed"],
        "shortwave_down": fields["shortwave_down"],
        "longwave_down": fields["longwave_down"],
        "humidity": ebm_firn.specific_humidity(air_temperature, relative_humidity, pressure),
        "air_density": ebm_firn.air_density(pressure, air_temperature),
        "snowfall": snowfall,
        "rainfall": rainfall,
        "wet_bulb": wet_bulb,
        "fresh_density": ebm_firn.fresh_snow_density(wet_bulb),
        "cloud_correction": ebm_firn.cloud_albedo_correction(cloud),
        "sun_correction": ebm_firn.solar_elevation_albedo_correction(sun),
    }
    # The forcing was converted to FORCING_UNITS above and the parameterizations
    # return SI base units, so the magnitudes are already what the loop expects.
    series = {name: np.asarray(values.pint.dequantify().values, dtype="float64") for name, values in derived.items()}
    for name, values in series.items():
        if not np.all(np.isfinite(values)):
            raise ValueError(f"the forcing gives non-finite {name}")
    if "albedo" in forcing:
        given = np.asarray(forcing["albedo"].pint.dequantify().values, dtype="float64")
        if np.any((given < 0.0) | (given > 1.0)):
            raise ValueError("the albedo of the forcing has to be between 0 and 1, or NaN to leave it to the model")
        series["albedo"] = given
    series["day_of_year"] = np.asarray(index.day_of_year, dtype="float64")
    series["year"] = np.asarray(index.year, dtype="float64")
    return series, step


def run(
    forcing: xr.Dataset,
    latitude: pint.Quantity,
    longitude: pint.Quantity,
    elevation: pint.Quantity,
    parameters: Parameters | None = None,
    column: Column | None = None,
    progress: bool | str = False,
) -> xr.Dataset:
    """
    Run the column model through a forcing series.

    Parameters
    ----------
    forcing : xarray.Dataset
        The variables of :data:`pism_terra.glacier.ebm_firn_forcing.FORCING_UNITS`
        along a uniform ``time`` axis (the start of each step, UTC), either
        quantified or with ``units`` attributes. Three hours is the longest
        step the paper finds reliable.
    latitude, longitude : pint.Quantity
        Position of the site.
    elevation : pint.Quantity
        Surface elevation of the site.
    parameters : Parameters or None, optional
        The settings; the defaults when None.
    column : Column or None, optional
        A column to continue from; it is changed in place. When None, one
        is set up from the parameters.
    progress : bool or str, optional
        Show a progress bar over the steps; a string is its label.

    Returns
    -------
    xarray.Dataset
        The variables of :data:`OUTPUT_UNITS` along ``time``, and those of
        :data:`LAYER_UNITS` along ``time`` and ``layer``, with ``units``
        attributes (``ds.pint.quantify()`` restores the units). Fluxes and
        rates are means over the step that starts at each time; states are
        at its end. ``layer`` counts down from the ice surface: the ice
        layers are 0, 1, ... and the firn and snow layers -1, -2, ...
        upward, so the surface layer is the first that is not NaN. Layers
        that are not there at a time are NaN; ``layer_depth`` gives where
        each one is and ``layer_type`` what it is.
    """
    parameters = Parameters() if parameters is None else parameters
    settings = _Settings.from_parameters(parameters)
    series, step = prepare_forcing(forcing, latitude, longitude, elevation)
    if column is None:
        start = parameters.initial_temperature
        if start is None:
            start = ureg.Quantity(min(float(series["air_temperature"].mean()), _T_FREEZE), "K")
        column = initialize(parameters, start)

    column.surface_height = 0.0
    steps = len(series["air_temperature"])
    output = {name: np.empty(steps) for name in OUTPUT_UNITS}
    # The ice layers keep their slots; the snow and firn layers fill the slots
    # above them from the ice surface up, and the slots of absent layers stay NaN.
    snow_slots = max(settings.maximum_snow_layers, column.snow_layers) + max(
        settings.maximum_firn_layers, column.firn_layers, 1
    )
    slots = snow_slots + len(settings.ice_thickness)
    layers = {name: np.full((steps, slots), np.nan) for name in LAYER_UNITS}
    with ebm_firn.si_values():
        label = progress if isinstance(progress, str) else "EBM-Firn"
        for index in tqdm(range(steps), desc=label, unit="step", disable=not progress):
            current = {name: float(values[index]) for name, values in series.items()}
            for name, value in step_column(column, current, step, settings).items():
                output[name][index] = value
            first = snow_slots - column.porous
            _, liquid, temperature, _ = _phases(column.enthalpy, column.mass)
            layers["layer_temperature"][index, first:] = temperature
            layers["layer_depth"][index, first:] = np.cumsum(column.thickness) - 0.5 * column.thickness
            layers["layer_thickness"][index, first:] = column.thickness
            layers["layer_liquid_water"][index, first:] = liquid
            kind = np.full(len(column.mass), 2.0)
            kind[: column.porous] = 1.0
            kind[: column.snow_layers] = 0.0
            layers["layer_type"][index, first:] = kind

    failed = int(np.sum(output["iterations"] < 0))
    if failed:
        logger.warning("the energy solve did not converge in %d of %d steps", failed, steps)
    result = xr.Dataset(
        {
            name: ("time", values, {"units": OUTPUT_UNITS[name], "long_name": _LONG_NAMES[name]})
            for name, values in output.items()
        }
        | {
            name: (("time", "layer"), values, {"units": LAYER_UNITS[name], "long_name": _LAYER_LONG_NAMES[name]})
            for name, values in layers.items()
        },
        coords={
            "time": forcing["time"].values,
            "layer": (
                "layer",
                np.arange(-snow_slots, slots - snow_slots),
                {
                    "long_name": "layer, counted down from the ice surface: negative in snow and firn, 0 the top ice layer"
                },
            ),
        },
    )
    result.attrs.update(
        {
            "title": "EBM-Firn column model",
            "references": "Ding et al. (2017), doi:10.1002/2016WR018865",
            "latitude": float(latitude.to("degree").magnitude),
            "longitude": float(longitude.to("degree").magnitude),
            "elevation_m": float(elevation.to("m").magnitude),
            "time_step_s": step,
            "steps_not_converged": failed,
        }
    )
    return result


def saved_units(units: str) -> tuple[str, float]:
    """
    Find the units a diagnostic is written to a file in, and the factor that takes it there.

    The model works per second. Mass fluxes are written per year, as PISM
    writes them; a year is pint's, of 365.25 days. Everything else is
    written as it is.

    Parameters
    ----------
    units : str
        The units the model gives the diagnostic in.

    Returns
    -------
    tuple
        The units written, and what the model's numbers are multiplied by.
    """
    if ureg.Quantity(1.0, units).dimensionality != ureg.Quantity(1.0, "kg m^-2 s^-1").dimensionality:
        return units, 1.0
    yearly = units.replace("s^-1", "year^-1")
    return yearly, float(ureg.Quantity(1.0, units).to(yearly).magnitude)


def per_year(dataset: xr.Dataset) -> xr.Dataset:
    """
    Turn the mass fluxes of an output from per second to per year, for writing.

    Parameters
    ----------
    dataset : xarray.Dataset
        Output of :func:`run` or :func:`spin_up`, or several of them combined.

    Returns
    -------
    xarray.Dataset
        A copy whose mass fluxes are in kg m^-2 year^-1 (:func:`saved_units`).
    """
    yearly = dataset.copy()
    for name in dataset.data_vars:
        units = dataset[name].attrs.get("units")
        if not isinstance(units, str):
            continue
        written, factor = saved_units(units)
        if written != units:
            yearly[name] = (dataset[name] * factor).assign_attrs({**dataset[name].attrs, "units": written})
    return yearly


#: Level of the deflate compression of the NetCDF files written.
COMPRESSION_LEVEL = 2


def write_netcdf(dataset: xr.Dataset, path: Path | str, level: int = COMPRESSION_LEVEL) -> None:
    """
    Write a dataset as NetCDF with its numbers compressed.

    Parameters
    ----------
    dataset : xarray.Dataset
        What to write; it is left as it is.
    path : Path or str
        The file.
    level : int, optional
        Level of the deflate compression, 1 to 9.
    """
    packed = dataset.copy()
    for name in packed.data_vars:
        if packed[name].ndim and packed[name].dtype.kind in "fiu":
            # Added to the encoding, which may name a grid mapping; one passed to to_netcdf would replace it.
            packed[name].encoding.update(zlib=True, complevel=level, shuffle=True)
    packed.to_netcdf(path)


#: What :func:`spin_up` records of each loop, and its units.
SPIN_UP_UNITS = {
    "firn_depth": "m",
    "firn_mass": "kg m^-2",
    "firn_layers": "1",
    "snow_mass": "kg m^-2",
    "ice_temperature": "K",
    "climatic_mass_balance": "kg m^-2 s^-1",
    "surface_melt_flux": "kg m^-2 s^-1",
    "refreeze": "kg m^-2 s^-1",
    "surface_runoff_flux": "kg m^-2 s^-1",
    "steps_not_converged": "1",
}

_SPIN_UP_LONG_NAMES = {
    "firn_depth": "depth of the firn at the end of the loop",
    "firn_mass": "mass of the firn layers, ice and liquid, at the end of the loop",
    "firn_layers": "firn layers at the end of the loop",
    "snow_mass": "mass of the snow layers, ice and liquid, at the end of the loop",
    "ice_temperature": "mean temperature of the ice layers at the end of the loop",
    "climatic_mass_balance": "snowfall plus rainfall less sublimation and runoff, mean of the loop",
    "surface_melt_flux": "ice turned to liquid water, mean of the loop",
    "refreeze": "liquid water turned to ice, mean of the loop",
    "surface_runoff_flux": "liquid water leaving the column, mean of the loop",
    "steps_not_converged": "steps of the loop in which the energy solve did not converge",
}


def spin_up(
    forcing: xr.Dataset,
    latitude: pint.Quantity,
    longitude: pint.Quantity,
    elevation: pint.Quantity,
    parameters: Parameters | None = None,
    column: Column | None = None,
    *,
    maximum_loops: int = 30,
    firn_tolerance: float = 0.01,
    temperature_tolerance: pint.Quantity = ureg.Quantity(0.05, "K"),
    progress: bool | str = False,
) -> tuple[Column, xr.Dataset]:
    """
    Run a reference forcing over and over until the column no longer changes.

    This is how firn models are started (IMAU-FDM, the Community Firn
    Model, GEMB): the forcing of a reference period is repeated until the
    firn has been replaced by what the model itself makes of that climate.
    Here the loops stop when, from the end of one loop to the end of the
    next, the mass of the firn and the temperature of every ice layer have
    stopped changing. Where no firn forms that leaves the temperature of
    the ice to settle.

    The forcing should span several whole years, so that one year's weather
    does not set the firn, and end at the time of year the run that follows
    starts.

    Parameters
    ----------
    forcing : xarray.Dataset
        The reference forcing, as for :func:`run`.
    latitude, longitude : pint.Quantity
        Position of the site.
    elevation : pint.Quantity
        Surface elevation of the site.
    parameters : Parameters or None, optional
        The settings; the defaults when None.
    column : Column or None, optional
        A column to start from; it is changed in place. When None, one is
        set up from the parameters.
    maximum_loops : int, optional
        Most loops run.
    firn_tolerance : float, optional
        Largest change of the firn mass from one loop to the next, as a
        fraction of the firn mass, at which the firn counts as steady.
    temperature_tolerance : pint.Quantity, optional
        Largest change of the temperature of an ice layer from one loop to
        the next at which the ice counts as steady.
    progress : bool or str, optional
        Show a progress bar over the steps of each loop; a string is its label.

    Returns
    -------
    tuple
        The column at the end of the last loop, and the variables of
        :data:`SPIN_UP_UNITS` along ``loop``, with the attributes ``loops``,
        ``converged`` (0 or 1) and ``years_per_loop``.

    Raises
    ------
    ValueError
        If ``maximum_loops`` is less than one.
    """
    if maximum_loops < 1:
        raise ValueError(f"maximum_loops has to be at least 1, got {maximum_loops}")
    parameters = Parameters() if parameters is None else parameters
    settings = _Settings.from_parameters(parameters)
    series, step = prepare_forcing(forcing, latitude, longitude, elevation)
    if column is None:
        start = parameters.initial_temperature
        if start is None:
            start = ureg.Quantity(min(float(series["air_temperature"].mean()), _T_FREEZE), "K")
        column = initialize(parameters, start)
    tolerance = float(temperature_tolerance.to("delta_degC").magnitude)

    steps = len(series["air_temperature"])
    ice_layers = len(settings.ice_thickness)
    records: dict[str, list[float]] = {name: [] for name in SPIN_UP_UNITS}
    converged = False
    with ebm_firn.si_values():
        label = progress if isinstance(progress, str) else "spin-up"
        for loop in range(1, maximum_loops + 1):
            firn_before = float(column.mass[column.snow_layers : column.porous].sum())
            ice_before = _phases(column.enthalpy[-ice_layers:], column.mass[-ice_layers:])[2]
            # The years come round again: let this loop's autumns make firn.
            column.firn_year = -1
            totals = {
                name: 0.0 for name in ("climatic_mass_balance", "surface_melt_flux", "refreeze", "surface_runoff_flux")
            }
            failed = 0
            steps_bar = tqdm(
                range(steps),
                desc=f"{label}, loop {loop} of at most {maximum_loops}",
                unit="step",
                leave=False,
                disable=not progress,
            )
            for index in steps_bar:
                current = {name: float(values[index]) for name, values in series.items()}
                result = step_column(column, current, step, settings)
                for name in totals:
                    totals[name] += result[name]
                failed += result["iterations"] < 0
            firn = float(column.mass[column.snow_layers : column.porous].sum())
            ice = _phases(column.enthalpy[-ice_layers:], column.mass[-ice_layers:])[2]
            records["firn_depth"].append(float(column.thickness[column.snow_layers : column.porous].sum()))
            records["firn_mass"].append(firn)
            records["firn_layers"].append(float(column.firn_layers))
            records["snow_mass"].append(float(column.mass[: column.snow_layers].sum()))
            records["ice_temperature"].append(float(np.average(ice, weights=settings.ice_thickness)))
            for name, total in totals.items():
                records[name].append(total / steps)
            records["steps_not_converged"].append(float(failed))
            steady_firn = abs(firn - firn_before) <= firn_tolerance * max(firn, firn_before)
            if steady_firn and float(np.max(np.abs(ice - ice_before))) <= tolerance:
                converged = True
                break

    loops = len(records["firn_mass"])
    if not converged:
        logger.warning("the spin-up was not steady after %d loops", loops)
    summary = xr.Dataset(
        {
            name: ("loop", np.asarray(values), {"units": SPIN_UP_UNITS[name], "long_name": _SPIN_UP_LONG_NAMES[name]})
            for name, values in records.items()
        },
        coords={"loop": np.arange(1, loops + 1)},
        attrs={
            "title": "EBM-Firn spin-up",
            "loops": loops,
            "converged": int(converged),
            "years_per_loop": steps * step / (365.25 * 86400.0),
            "time_step_s": step,
        },
    )
    return column, summary
