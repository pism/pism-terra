# EBM-Firn: an energy-balance model of snow, firn and ice

EBM-Firn is pism-terra's energy balance model with firn. It is a Python
implementation of WEB-GM, the Water and Enthalpy Budget-based Glacier mass
balance Model of {cite:t}`Ding2017`, extended with firn and snow compaction
after PEBSI {cite:p}`Wilson2026`. It computes the
surface mass balance of a glacier from sub-daily weather by solving the energy
and water budgets of a column of snow, firn and ice.

This page describes what the code computes: the equations, how they are
solved, and where each parameterization comes from. Equation numbers such as
"eq. 22" or "eq. A10" are those of {cite:t}`Ding2017`.

```{contents}
:local:
:depth: 2
```

## Overview

The model is a column: snow layers, firn layers where snow outlasts the
summer, and a fixed 10 m of ice below. Every layer carries three numbers, its
enthalpy $H$ (J m⁻²), its mass $M$ (kg m⁻²) and its thickness $\Delta z$ (m).
Temperature and the split into ice and liquid water follow from $H$ and $M$.

The column is stepped through a forcing of seven series at a step of three
hours or less (the paper finds the model unreliable beyond that; the code
warns):

| Variable | Units |
|---|---|
| air temperature $T_a$ | K |
| relative humidity $\phi$ | 1 |
| air pressure $p$ | Pa |
| wind speed $u$ | m s⁻¹ |
| precipitation $P$ | kg m⁻² s⁻¹ |
| downward shortwave radiation $S_\downarrow$ | W m⁻² |
| downward longwave radiation $L_\downarrow$ | W m⁻² |

It can be run in two ways:

- **at a point**, such as a mass-balance stake, with the weather of a station
  or of CARRA2 ({func}`pism_terra.glacier.ebm_firn_model.run`);
- **on every ice cell of a glacier's grid**, with daily CARRA2 regridded to
  the cells ({func}`pism_terra.glacier.ebm_firn_distributed.run_distributed`).

### Where each part comes from

| Part | Source |
|---|---|
| Enthalpy formulation, energy and water budgets | WEB-GM (eqs. 1–6, B1–B13) |
| Precipitation type from wet-bulb temperature | WEB-GM (eqs. 25–32) |
| Albedo: fresh snow, snow cover, ageing, cloud and sun corrections | WEB-GM (eqs. 15–24) |
| Shortwave penetration into snow and ice | WEB-GM (eqs. 7–8) |
| Longwave balance | WEB-GM (eq. 9) |
| Turbulent fluxes, thermal roughness length | WEB-GM (eqs. 10–11, 33–35) |
| Heat conduction, thermal conductivity of snow | WEB-GM (eqs. 12, A14–A16) |
| Fresh-snow density, grain diameter, water-holding capacity | WEB-GM (eqs. A7, A9, A10) |
| Infiltration and runoff | WEB-GM (eqs. A11–A13) |
| Form of the compaction law | WEB-GM (eqs. A1–A6), after Anderson (1976) |
| **Constants** of the compaction law (default) | PEBSI (Boone, 2002) |
| Firn: yearly conversion of old snow, firn to ice, firn albedo | PEBSI |
| Lower limit of ageing snow albedo (0.5) | Verseghy (1991); not WEB-GM's default |
| Saturation vapour pressure, wet-bulb temperature, air density, stability functions | literature; WEB-GM cites but does not give them |
| Newton solve for enthalpy, continuous latent heat, trace-snow rule, ice regridding | this implementation |
| Firn aquifer | this implementation |
| Clear-sky radiation (FAO-56), station and CARRA2 forcing, regridding, band spin-up | this implementation |

The sections below mark each parameterization as **WEB-GM**, **PEBSI** or
**pism-terra** (EBM-Firn's own).

### Modules

| Module | Content |
|---|---|
| `pism_terra.glacier.ebm_firn` | the parameterizations, one function per formula, with units |
| `pism_terra.glacier.ebm_firn_model` | the column: state, one time step, energy solve, layering, spin-up |
| `pism_terra.glacier.ebm_firn_forcing` | sun, clear-sky radiation, station and CARRA2 forcing |
| `pism_terra.glacier.ebm_firn_kernel`, `ebm_firn_cells` | the same time step compiled with Numba, for many columns at once |
| `pism_terra.glacier.ebm_firn_regrid`, `ebm_firn_carra2` | CARRA2 cut-outs and their regridding to a glacier's grid |
| `pism_terra.glacier.ebm_firn_distributed` | the run on every ice cell of a grid |
| `pism_terra.glacier.ebm_firn_stakes`, `ebm_firn_wgms_stakes`, `ebm_firn_gulkana_2024` | runs at stakes of Gulkana, Wolverine and Storglaciären |

### Units and signs

Every function of `ebm_firn` takes values with units, as `pint` quantities or
pint-quantified `xarray` arrays, converts them to the units its formula was
fitted in, and returns a value with units. Inside the time loop the same
functions run on bare SI numbers (`ebm_firn.si_values()`), so the formulas exist
once. Energy fluxes are positive toward the glacier.

## Constants

| Symbol | Value | Meaning |
|---|---|---|
| $c_i$ | 2117.27 J kg⁻¹ K⁻¹ | specific heat of ice |
| $c_w$ | 4188 J kg⁻¹ K⁻¹ | specific heat of water |
| $L_f$ | 0.3336 × 10⁶ J kg⁻¹ | latent heat of fusion |
| $L_s$ | 2.844 × 10⁶ J kg⁻¹ | latent heat of sublimation |
| $L_v$ | 2.5104 × 10⁶ J kg⁻¹ | latent heat of vaporization |
| $T_f$ | 273.15 K | freezing point |
| $\rho_w$ | 1000 kg m⁻³ | density of water |
| $\rho_i$ | 917 kg m⁻³ | density of ice |
| $\varepsilon$ | 0.99 | longwave emissivity of the surface |
| $\sigma$ | 5.669 × 10⁻⁸ W m⁻² K⁻⁴ | Stefan–Boltzmann constant, as the paper has it |
| $c_p$ | 1004 J kg⁻¹ K⁻¹ | specific heat of air |
| $k_a$, $k_i$ | 0.023, 2.29 W m⁻¹ K⁻¹ | thermal conductivity of air and ice |
| $z_{0m}$ | 0.005 m | aerodynamic roughness length |
| $\kappa$ | 0.4 | von Kármán constant |
| $R_d$ | 287.05 J kg⁻¹ K⁻¹ | gas constant of dry air (not in the paper) |
| $g$ | 9.80665 m s⁻² | gravity (not in the paper) |

## State: enthalpy

**WEB-GM (eq. 4).** The enthalpy of a layer per area is zero for liquid water
at the freezing point:

$$
H = (M_i c_i + M_l c_w)(T - T_f) - M_i L_f ,
$$

with $M_i$ and $M_l$ the masses of ice and liquid water, $M = M_i + M_l$.

Inverting it (eqs. B11–B13) gives the state from $H$ and $M$:

$$
M_i = \begin{cases} M & H \le -M L_f \\ -H / L_f & -M L_f < H < 0 \\ 0 & H \ge 0 \end{cases}
\qquad
T = \begin{cases} T_f + \dfrac{H + M L_f}{M c_i} & H \le -M L_f \\ T_f & \text{otherwise} \end{cases}
$$

Melting and refreezing therefore need no bookkeeping of their own: they are
changes of $M_i$ as $H$ changes.

**pism-terra.** In the time step a layer that has melted completely stays at
$T_f$; the paper's liquid branch, $T = T_f + H / (M c_w)$, is not used there
(see [Warm water](#warm-water)). The function
`ebm_firn.state_from_enthalpy` keeps all three branches. The paper prints the
liquid branch with the heat capacity of ice; that of water is used.

Layers are stored from the surface down, the reverse of the paper's numbering.

## One time step

A step of length $\Delta t$ follows the paper's Figure 2:

1. Precipitation is split into snow and rain and added to the column.
2. Snow and firn compact.
3. The albedo is updated.
4. The turbulent transfer coefficient is computed from the surface temperature
   at the start of the step.
5. The shortwave radiation each layer absorbs and the conductances between
   layers are computed.
6. The enthalpy of every layer at the end of the step is found from the
   implicit energy balance.
7. Melt and refreezing are read off the change of ice mass; melting snow thins.
8. Sublimation or deposition changes the mass of the surface layer.
9. Firn that has reached the density of ice becomes ice.
10. Liquid water percolates from the top down and runs off.
11. Once a year, old snow becomes firn.
12. Layers are tidied: empty, light or surplus layers are merged, and the ice
    is put back on its fixed layers.

Everything that depends on the weather alone (step 1's split, humidity, air
density, the cloud and sun corrections of the albedo) is computed for the
whole forcing before the loop, with units
({func}`pism_terra.glacier.ebm_firn_model.prepare_forcing`).

## Moist air

None of these are given in the paper.

**Saturation vapour pressure** (Magnus form, coefficients of Alduchov and
Eskridge, 1996), with $\theta = T - T_f$ in °C:

$$
e_{sat,w} = 610.94 \exp\!\left(\frac{17.625\,\theta}{243.04 + \theta}\right) \text{ Pa},
\qquad
e_{sat,i} = 611.21 \exp\!\left(\frac{22.587\,\theta}{273.86 + \theta}\right) \text{ Pa}.
$$

The surface is saturated over ice below $T_f$ and over water at or above it.

**Specific humidity**, with $\epsilon = 0.622$:

$$
q = \frac{\epsilon\, e}{p - (1 - \epsilon)\, e},
\qquad e = \phi\, e_{sat,w}(T_a) \text{ for the air}.
$$

Relative humidity is with respect to liquid water at every temperature.

**Air density** is that of a dry ideal gas, $\rho_a = p / (R_d T_a)$.

**Wet-bulb temperature** $T_w$ solves the psychrometric equation

$$
\phi\, e_{sat,w}(T_a) = e_{sat,w}(T_w) - \frac{c_p\, p}{\epsilon\, L_v}\,(T_a - T_w)
$$

by 40 bisections between $T_a - 60$ K and $T_a$.

## Precipitation

### Snow, sleet or rain

**WEB-GM (eqs. 25–32).** With $\phi$ as a fraction and $z$ the elevation in km:

$$
\begin{aligned}
\Delta T &= 0.215 - 0.099\,\phi + 1.018\,\phi^2 \\
\Delta S &= 2.374 - 1.634\,\phi \\
T_0 &= 267.28 - 0.1042\,z + 0.0885\,z^2 + 16.06\,\phi - 9.614\,\phi^2 \quad \text{(K)}
\end{aligned}
$$

For $\phi > 0.78$ there is a band of sleet between

$$
T_{min} = T_0 - \Delta S \ln\!\left(e^{\Delta T/\Delta S} - 2 e^{-\Delta T/\Delta S}\right),
\qquad
T_{max} = 2 T_0 - T_{min};
$$

otherwise $T_{min} = T_{max} = T_0$. The solid fraction of the precipitation is

$$
f_s = \begin{cases} 1 & T_w \le T_{min} \\ \left[1 + \exp\!\left(\dfrac{T_w - T_0}{\Delta S}\right)\right]^{-1} & T_{min} < T_w < T_{max} \\ 0 & T_w \ge T_{max} \end{cases}
$$

so snowfall is $P_s = f_s P$ and rainfall $P_l = (1 - f_s) P$.

**pism-terra.** $T_w$ and $\phi$ in these formulas are the **means of the day**,
so the precipitation type does not flip with the daily cycle of temperature.

### What precipitation brings

**WEB-GM (eqs. 13, B10).** Over a step, snow $P_s \Delta t$ and rain
$P_l \Delta t$ join the column with the enthalpy

$$
\Delta H = P_s \Delta t \left[c_i (\min(T_w, T_f) - T_f) - L_f\right] + P_l \Delta t\, c_w (\max(T_w, T_f) - T_f).
$$

**pism-terra.** The $\min$ and $\max$ are additions: precipitation arrives at
the wet-bulb temperature, but snow no warmer and rain no colder than $T_f$.

**Fresh-snow density, WEB-GM (eq. A7)**, with $T_w$ in K:

$$
\rho_{new} = \begin{cases} 169 & T_w > T_f + 2 \\ 50 + 1.7\,(T_w - 258.15)^{1.5} & T_f - 15 < T_w \le T_f + 2 \\ 50 & T_w \le T_f - 15 \end{cases} \quad \text{kg m}^{-3}.
$$

### Where the snow goes

**pism-terra** (the paper does not specify layering):

- Snow on a surface without snow starts a new layer, unless it is lighter than
  `trace_snow_mass` (0.01 kg m⁻²): then its mass and enthalpy go straight to
  the firn or ice. A film of nanograms per square metre has no heat capacity
  to speak of, and the energy solve fails on it.
- Snow on snow starts a new layer when the surface layer is thicker than
  `new_layer_thickness` (2 cm) and the snowfall of the step is at least
  `minimum_layer_mass` (0.5 kg m⁻²); otherwise it joins the surface layer.
- Rain joins the surface layer.

## Albedo

**WEB-GM (section 3.1).** The surface albedo is a *basic* albedo $\alpha_b$
plus two corrections, kept within 0 to 1 (eq. 15):

$$
\alpha = \alpha_b + \Delta\alpha_{cloud} + \Delta\alpha_{sun}.
$$

### During snowfall

A snowfall *event* begins with the first snowfall and ends after `event_gap`
(6 h, **pism-terra**) without any. At its start the albedo of the surface then,
$\alpha_{b0}$, is remembered: the snow's albedo if there was snow, else that of
the firn or ice. The mass $M_{sn}$ and depth $D_{sn}$ of the event's snow are
summed.

With the grain diameter $d$ (m) of the falling snow from eq. A9 at the
fresh-snow density:

$$
d = \begin{cases} 1.6 \times 10^{-4} + 1.1 \times 10^{-13} \rho^4 & \rho < 400 \\ 2.796 \times 10^{-3} & \rho \ge 400 \end{cases}
$$

the albedo of a deep cover of that snow is (eq. 19)

$$
\alpha_{fs} = 0.61 + 0.21 \exp\!\left(-\frac{d}{1.069 \times 10^{-3}}\right),
$$

and how far a cover of mass $M_{sn}$ hides what is under it is measured by
(eqs. 18, 20)

$$
\tau = \left[2.4 \exp\!\left(-\frac{d}{1.16 \times 10^{-4}}\right) + 0.33\right] M_{sn}^{\,1 + b},
\qquad
b = -0.91 \exp\!\left(-\frac{d}{1.06 \times 10^{-4}}\right) - 0.03 ,
$$

$$
\alpha_0 = \alpha_{fs}\left(1 - e^{-\tau}\right) + \alpha_{b0}\, e^{-2\tau}.
$$

The paper gives $K = \tau / M_{sn}$, which is infinite without snow; the code
works with the product. The constant $-0.03$ is as in the text of eq. 20; it
is garbled in the paper's Appendix C.

When part of the precipitation is rain, with solid fraction $f_s$ (eq. 17):

$$
\alpha_1 = \alpha_{b0} + (\alpha_0 - \alpha_{b0}) \cdot \operatorname{clip}\!\left(\frac{f_s - 0.5}{0.5}, 0, 1\right).
$$

New snow covers a fraction of the surface that grows with its depth (eq. 21),
with $D_{1/2} = 0.02$ m, and the basic albedo is the mix (eq. 16):

$$
f_{sn} = \frac{D_{sn}}{D_{sn} + D_{1/2}},
\qquad
\alpha_b = \alpha_1 f_{sn} + \alpha_{b0}\,(1 - f_{sn}).
$$

### Ageing

**WEB-GM (eq. 22), after Verseghy (1991).** In a step without snowfall, with
$\Delta t$ in days:

$$
\alpha_b \leftarrow \begin{cases} \alpha_{min} + (\alpha_b - \alpha_{min})\, e^{-0.24\,\Delta t} & \text{surface melting} \\ \max(\alpha_b - 0.008\,\Delta t,\ \alpha_{min}) & \text{otherwise} \end{cases}
$$

The surface counts as melting when its layer holds liquid water or is at $T_f$.

**pism-terra.** In the paper $\alpha_{min}$ is the albedo of the glacier's
ice, about 0.3. Its glacier had thin summer snow over ice. A deep melting
snowpack that decays to 0.3 within two weeks loses about twice the snow it
should (Gulkana 2024, Storglaciären 2020). The default here is
`minimum_albedo = 0.5`, the limit for melting snow in Verseghy (1991);
`None` restores the paper's behaviour.

### Without snow

The albedo is constant: `ice_albedo` (0.3) over ice, and `firn_albedo`
(0.4, **PEBSI**'s value) over firn. It steps to that value when the last snow
has gone.

### Cloud and sun

**WEB-GM (eqs. 23, 24, A17).** With the cloud fraction $c$ and the elevation
of the sun $\beta$ in degrees:

$$
c = \begin{cases} 1 - S_\downarrow / S_{clear} & S_{clear} > 0,\ S_\downarrow < S_{clear} \\ 0 & \text{otherwise} \end{cases}
$$

$$
\Delta\alpha_{cloud} = 0.00449 + 0.097\, c^3,
\qquad
\Delta\alpha_{sun} = \begin{cases} -0.019 + 0.248\, e^{-\beta / 15.5} & \beta \le 40^\circ \\ 0 & \beta > 40^\circ \end{cases}
$$

**pism-terra.** The clear-sky radiation $S_{clear}$ is the FAO-56 form,
top-of-atmosphere radiation times $0.75 + 2 \times 10^{-5} z$ with $z$ in
metres. The paper uses the scheme of Yang et al. (2006), which is not
reproduced. The sun's position follows Spencer (1971).

### Measured albedo

**pism-terra.** If the forcing has an `albedo` series, it replaces the
modelled $\alpha$ in the energy balance wherever it is not NaN. The scheme's
own state goes on ageing underneath.

## Radiation

### Shortwave

**WEB-GM (eqs. 7–8).** The net shortwave radiation is
$S_{net} = (1 - \alpha) S_\downarrow$. It is absorbed through the column: a
layer of mass $M$ (kg m⁻²) and grain diameter $d$ (m) passes on the fraction

$$
t = \exp\!\left(-3.795 \times 10^{-3}\, \frac{M}{\sqrt{d}}\right),
$$

and the surface layer a further factor $e^{-0.8}$. Layer $j$ absorbs

$$
S_j = S_{net} \left(\prod_{m<j} t_m\right) (1 - t_j).
$$

Snow and firn take $d$ from eq. A9 at their dry density $M_i / \Delta z$; ice
layers use $d = 2.796$ mm, eq. A9 at any density of 400 kg m⁻³ or more. What
passes the lowest ice layer is not absorbed; `shortwave_net` reports what the
column did absorb.

### Longwave

**WEB-GM (eq. 9).** With the surface temperature $T_s$:

$$
Q_{lw} = \varepsilon \left(L_\downarrow - \sigma T_s^4\right).
$$

## Turbulent fluxes

**WEB-GM (eqs. 10–11).** By the bulk method:

$$
Q_H = \rho_a c_p C_H u\,(T_a - T_s),
\qquad
Q_L = \rho_a L\, C_H u\,(q_a - q_{sat}(T_s)).
$$

### Transfer coefficient

**WEB-GM (eqs. 33–35).** With the wind at height $z_m$ (10 m) and the
temperature at $z_h$ (2 m):

$$
C_H = \frac{\kappa^2}{Pr \left[\ln\dfrac{z_m}{z_{0m}} - \psi_m\!\left(\dfrac{z_m}{L}\right) + \psi_m\!\left(\dfrac{z_{0m}}{L}\right)\right] \left[\ln\dfrac{z_h}{z_{0h}} - \psi_h\!\left(\dfrac{z_h}{L}\right) + \psi_h\!\left(\dfrac{z_{0h}}{L}\right)\right]}
$$

with $Pr = 1$ for stable and 0.95 for unstable stratification. The thermal
roughness length is that of Yang et al. (2008):

$$
z_{0h} = \frac{70\,\nu}{u_*} \exp\!\left(-7.2\, u_*^{0.5}\, |T_*|^{0.25}\right),
\qquad
\nu = 1.328 \times 10^{-5}\, \frac{p_0}{p} \left(\frac{T_a}{T_f}\right)^{1.754} \text{ m}^2\,\text{s}^{-1},
$$

with $p_0 = 1.013 \times 10^5$ Pa (printed as $10^{-5}$ in the paper) and

$$
u_* = \frac{\kappa u}{[\,\cdot\,]_m},
\qquad
T_* = \frac{\kappa\,(T_a - T_s)}{Pr\,[\,\cdot\,]_h},
\qquad
\frac{1}{L} = \frac{\kappa\, g\, T_*}{T_a\, u_*^2}.
$$

**pism-terra.** The stability functions, which the paper cites without giving,
are those of Paulson (1970) for unstable and Holtslag and De Bruin (1988) for
stable stratification. With $\zeta = z/L$ and $x = (1 - 16\zeta)^{1/4}$:

$$
\psi_m = 2\ln\frac{1+x}{2} + \ln\frac{1+x^2}{2} - 2\arctan x + \frac{\pi}{2},
\qquad
\psi_h = 2\ln\frac{1+x^2}{2}
\qquad (\zeta < 0)
$$

$$
\psi_m = \psi_h = -\left[0.7\,\zeta + 0.75\left(\zeta - \frac{5}{0.35}\right) e^{-0.35\,\zeta} + \frac{0.75 \cdot 5}{0.35}\right]
\qquad (\zeta \ge 0)
$$

$L$ and $z_{0h}$ depend on the fluxes, so they are found by fixed-point
iteration from neutral stratification (`transfer_iterations`, 10), with $1/L$
relaxed by half each pass. Three guards are not in the paper: $u \ge 0.1$
m s⁻¹, $|z_m / L| \le 5$, and each bracket at least 0.5.

The coefficient is computed once per step, from the surface temperature at
the start of the step, and held through the energy solve.

### Latent heat at the melting point

**pism-terra.** The paper uses $L_s$ below the melting point and $L_v$ at it,
which makes $Q_L$ jump there; a step whose balance falls in the jump has no
solution. Here the latent heat goes continuously from one to the other as the
surface layer melts:

$$
L = L_s - (L_s - L_v)\, m,
\qquad
m = \operatorname{clip}\!\left(\frac{H_1 + M_1 L_f}{W L_f},\ 0,\ 1\right),
\qquad
W = \max\!\left(M_1,\ 2\,\Delta t\, \rho_a C_H u\, |q_a - q_{sat}(T_f)|\right).
$$

$m$ is the melted part of the surface layer. $W$ spreads the change over at
least twice the mass that can evaporate in a step: a few grams of snow would
otherwise gain more from the drop in latent heat than their melting costs.

### Sublimation

**WEB-GM (eq. 2).** The mass the surface loses in a step is
$E = -Q_L \Delta t / L$ (negative for deposition). It is taken from the
surface layer, never more than 90 % of it.

**pism-terra.** The flux $Q_L$ already removed the energy $E\,L$. The mass
that left was ice with enthalpy $-L_f$ per mass (or water with 0), so
$E\,(L - L_v)$ is credited back to the layer. Without it, fusion would be paid
for twice.

## Heat conduction

**WEB-GM (eq. 12).** The flux from layer $j$ to the layer below is

$$
G_j = \frac{2\, k_j\, k_{j+1}}{k_j\, \Delta z_{j+1} + k_{j+1}\, \Delta z_j}\,(T_j - T_{j+1}),
$$

and there is no flux through the bottom of the column, 10 m into the ice.

**Conductivity of snow and firn, WEB-GM (eqs. A14–A16).** With the bulk
density $\rho$ (kg m⁻³), $T \le T_f$ in K and $p$ in hPa:

$$
k = k_a + \left(7.75 \times 10^{-5} \rho + 1.105 \times 10^{-6} \rho^2\right)(k_i - k_a)
+ \left(-0.06023 - \frac{2.5425}{T - 289.99}\right) \frac{1000}{p}.
$$

The second term is the heat that water vapour carries. Two misprints are
corrected: the paper has $1.105 \times 10^{-5}$ (Jordan, 1991, has $10^{-6}$,
which returns $k_i$ at the density of ice), and a denominator $T - T_f + c$
that makes the vapour term negative (Sun et al., 1999, have $T + c$). Ice
layers use $k_i$.

Conductivities are computed at the start of the step and held through the
solve.

## The energy solve

**WEB-GM (eqs. B1–B3).** The enthalpy of every layer at the end of the step,
$H_j$, satisfies the implicit balance

$$
R_j(H) = H_j - H_j^{n} - \Delta t\, F_j(H) = 0,
$$

$$
F_1 = S_1 + Q_{lw}(T_1) + Q_H(T_1) + Q_L(T_1, H_1) - G_1,
\qquad
F_j = S_j + G_{j-1} - G_j \quad (j > 1),
$$

with the surface temperature $T_s = T_1$ and $G_N = 0$ at the bottom. $H^n$
already includes the step's precipitation.

**pism-terra.** The paper iterates on temperature with the water state lagged
(its Steps 1–4), which converges slowly for thin layers at the melting point.
Here the same equations are solved for $H$ by Newton's method, with $T(H)$ the
piecewise-linear function above:

- The Jacobian is tridiagonal, with $\partial T_j / \partial H_j = 1/(M_j c_i)$
  for a frozen layer and 0 otherwise, and is solved as a banded system.
- The slope of the surface flux is
  $-\left(4 \varepsilon \sigma T_s^3 + \rho_a C_H u\, c_p + \rho_a C_H u\, L\, \partial q_{sat}/\partial T\right)$,
  plus the term from $\partial L / \partial H_1$.
- $T(H)$ has a kink where a layer starts to melt. A full Newton step from one
  side can overshoot far on the other, so the step is halved, up to 30 times,
  until the largest residual falls.
- It stops when $\max_j |R_j| <$ `enthalpy_tolerance` (1 J m⁻²), after at most
  `maximum_iterations` (50).

The number of iterations is an output; it is negative when the solve did not
converge.

(warm-water)=
### Warm water

**pism-terra.** A layer that melts completely within a step is held at $T_f$
rather than warmed as water. Its meltwater leaves it within the step, and a
few grams of snow left on the ice would otherwise be heated by thousands of
kelvin. The enthalpy it takes in beyond its melting ($H_j > 0$) is handed to
the layer below with its water, so liquid water leaves every layer at the
freezing point, as the paper assumes.

### Melt and refreezing

With $M_{i,j}$ the ice of layer $j$ before the step's rain was mixed in and
$M'_{i,j}$ after the solve:

$$
\text{melt} = \sum_j \max(M_{i,j} - M'_{i,j},\ 0),
\qquad
\text{refreezing} = \sum_j \max(M'_{i,j} - M_{i,j},\ 0).
$$

## Snow and firn

### Compaction

**WEB-GM (eqs. A1–A5), after Anderson (1976).** The thickness of a snow or firn
layer changes at the rate

$$
\frac{1}{\Delta z}\frac{d\,\Delta z}{dt} = -a_1\, f_w\, \exp\!\left[-a_2 (T_f - T) - a_3 \max(0,\ \gamma_i - \gamma_0)\right] - \frac{P_s}{\eta_0 \exp\!\left[a_4 (T_f - T) + a_5\, \rho\right]}
$$

The first term is settling by destructive metamorphism, with $\gamma_i$ the
bulk density of the layer's ice and $f_w$ a factor for layers that hold liquid
water. The second is compression under the load
$P_s = g\,(\sum_{m<j} M_m + M_j/2)$ of the snow above. The thickness is updated
as $\Delta z \leftarrow \Delta z\, \exp(\text{rate} \cdot \Delta t)$, and is
never less than the layer's ice and water take up,
$M_i/\rho_i + M_l/\rho_w$.

**Constants.** The defaults are **PEBSI**'s, from Boone (2002); the paper's are
available as `ebm_firn.COMPACTION_DING`:

| | $\eta_0$ (Pa s) | $a_4$ (K⁻¹) | $a_5$ (m³ kg⁻¹) | $a_1$ (s⁻¹) | $a_2$ (K⁻¹) | $a_3$ (m³ kg⁻¹) | $\gamma_0$ (kg m⁻³) | $f_w$ |
|---|---|---|---|---|---|---|---|---|
| PEBSI / Boone (default) | 3.7 × 10⁷ | 0.081 | 0.016 | 2.7 × 10⁻⁶ | 0.042 | 0.046 | 50 | 1 |
| WEB-GM / Ding | 3.6 × 10⁶ | 0.08 | 0.021 | 2.778 × 10⁻⁶ | 0.04 | 0.046 | 150 | 2 |

Against the paper's, Boone's let fresh snow compact several times more slowly
and firn several times faster, and they carry on to the density of ice.

**Melting, WEB-GM (eq. A6).** A layer with $\gamma_i < 250$ kg m⁻³ that loses
ice to melt thins in proportion, $\Delta z \leftarrow \Delta z\, M'_i / M_i$,
again never below what its ice and water take up.

### Liquid water

**WEB-GM (eqs. A10–A13).** A layer can hold liquid water up to a fraction of
its ice mass, with $\gamma_i$ in kg m⁻³:

$$
C = \begin{cases} 0.03 & \gamma_i \ge 200 \\ 0.03 + 0.07\, \dfrac{200 - \gamma_i}{200} & \gamma_i < 200 \end{cases}
$$

Water above that, $X_j = M_{l,j} - C_j M_{i,j}$, leaves the layer. What the
layer below takes in is the least of three amounts: the excess, the room left
below, and what the layer can pass in the step,

$$
I_j = \max\!\left\{0,\ \min\!\left[X_j,\ C_{j+1} M_{i,j+1} - M_{l,j+1},\ \rho_w\, \Delta t \cdot 4.2129 \times 10^{5}\, d_j^{\,2}\, e^{-7.8 \times 10^{-3} \gamma_{i,j}}\right]\right\},
$$

with $d$ in m. The rest runs off from that layer: $R_j = X_j - I_j$. Ice holds
no water: liquid in an ice layer runs off.

**pism-terra.** Percolation runs from the top down within a step, each layer
seeing what the one above just sent it, rather than all layers at once. The
paper's expression for $I_j$ can go negative; it is floored at zero.

### Firn

Firn is not in the paper, whose model is for an ablation zone.

**PEBSI** {cite:p}`Wilson2026`:

- **Snow to firn.** Once a year, when the accumulation season starts, the snow
  layers older than `firn_age` (60 days) are merged into one firn layer. The
  season starts when, from day 228 of the year on, at least
  `new_snow_threshold` (50 kg m⁻²) of snow has fallen within `new_snow_time`
  (10 days). These four numbers are PEBSI's.
- **Firn to ice.** A firn layer whose ice matrix reaches `firn_ice_density`
  (900 kg m⁻³, PEBSI's density of ice) joins the ice, and the water it holds
  runs off.
- **Albedo.** Firn at the surface has a constant albedo of 0.4.

In every other respect firn is snow: it compacts, conducts and holds water by
the same formulas.

**pism-terra:**

- The season is looked for within `summer_end_window` (60 days) of day 228.
- Only the *lowest* firn layers become ice, one after another; PEBSI turns any
  firn layer of that density into ice.
- The age of a layer is the mass-weighted mean of what was merged into it.

### Firn aquifer

**pism-terra**; off unless `firn_aquifer` is set. In the paper, water a layer
cannot hold and the layer below has no room for runs off at once. With the
aquifer, under firn:

1. All excess water moves on down, limited only by the potential infiltration
   rate, into wet layers too.
2. The ice is watertight. Water beyond the pore space of a layer,
   $\rho_w (\Delta z - M_i/\rho_i)$, is passed to the layer above, from the
   bottom up, so the firn fills from the ice surface. What the top layer
   cannot take runs off.
3. The saturated thickness $h$ is counted from the ice up to the first layer
   that is not full, of which the filled part counts. The water table is at
   the top of it.
4. The aquifer drains sideways as Darcy flow down the slope $s$ of the water
   table over the length $\ell$ it drains across:

$$
D = \rho_w\, \frac{K s}{\ell}\, h\, \Delta t ,
$$

   taken from the water table down, and no more than is stored.

The defaults are $K = 4.9 \times 10^{-5}$ m s⁻¹, which Schneider (1999)
measured on Storglaciären, and a guessed $s = 0.1$ and $\ell = 300$ m. Snow and
firn compact as if the aquifer's water were not there, which presses it out.
Water crosses the firn within a step, so the days it takes in nature to reach
the water table are not represented. The aquifer's water freezes like any
other when the winter's cold reaches it.

### Layers

**pism-terra** (the paper does not specify this):

- An empty layer (under 10⁻⁹ kg m⁻²) gives what is left of it to the layer
  below. A lone snow layer lighter than `trace_snow_mass` does too.
- Snow layers lighter than `minimum_layer_mass` (0.5 kg m⁻²) are merged with a
  neighbour, as are firn layers.
- The surface layer answers to the weather within a step, so it is kept thin:
  one grown past twice `new_layer_thickness` is split in two.
- At most `maximum_snow_layers` (10) and `maximum_firn_layers` (10) are kept;
  beyond that the thinnest neighbouring pair is merged, leaving the surface
  layer alone.

## The ice

**pism-terra.** The ice is 12 layers of fixed thickness, 2 cm at the surface
growing to 3 m, 10 m in all: 0.02, 0.03, 0.05, 0.1, 0.2, 0.3, 0.5, 0.8, 1, 2,
2 and 3 m. Ten metres is the depth at which the paper sets the heat flux to
zero.

After every step the ice is put back on these layers, conserving mass and
enthalpy. Where melt has thinned the column, ice with the bottom layer's
enthalpy per mass is added below; where refrozen water has thickened it, the
surplus is cut off below. What is added is reported as `ice_supply` and is
not part of the mass balance. The run therefore never runs out of ice, and
does not know how thick the glacier is.

The height of the surface relative to the start of the run, `surface_height`,
changes by the change in snow and firn depth less the ice supplied:
$\Delta h = \Delta(\text{snow} + \text{firn depth}) - \text{supply}/\rho_i$.

## Budgets and outputs

### Surface mass balance

$$
\text{climatic mass balance} = P_s + P_l - E - R ,
$$

snowfall plus rainfall less sublimation and runoff. Melt that refreezes or is
held in the snow is not lost.

Every step is checked against its own budgets: the change of the column's
enthalpy against the energy through its boundaries, and the change of its mass
against the mass through them. Both residuals are outputs (`energy_residual`,
`mass_residual`) and are at rounding level.

### Names and units

The diagnostics that PISM also has carry PISM's names. The model works per
second; **files hold mass fluxes per year** (kg m⁻² year⁻¹, a year of 365.25
days), as PISM writes them.

| Output | Meaning | Units in files |
|---|---|---|
| `climatic_mass_balance` | snowfall + rainfall − sublimation − runoff | kg m⁻² year⁻¹ |
| `surface_accumulation_flux` | snowfall | kg m⁻² year⁻¹ |
| `surface_melt_flux` | ice turned to water, summed over layers | kg m⁻² year⁻¹ |
| `surface_runoff_flux` | liquid water leaving the column | kg m⁻² year⁻¹ |
| `rainfall`, `refreeze`, `sublimation` | | kg m⁻² year⁻¹ |
| `ice_supply`, `aquifer_drainage` | | kg m⁻² year⁻¹ |
| `surface_albedo` | albedo used in the energy balance | 1 |
| `surface_temperature` | temperature of the surface layer | K |
| `snow_depth`, `firn_depth`, `surface_height`, `water_table_depth` | | m |
| `snow_mass`, `firn_mass`, `aquifer_storage` | | kg m⁻² |
| `shortwave_net`, `longwave_net`, `sensible_heat_flux`, `latent_heat_flux`, `precipitation_heat_flux` | | W m⁻² |
| `energy_residual`, `mass_residual`, `iterations` | checks | J m⁻², kg m⁻², 1 |

`surface_temperature` is the skin temperature, not PISM's `ice_surface_temp`,
which is the temperature at the top of the ice. A point run also returns
`layer_temperature`, `layer_depth`, `layer_thickness`, `layer_liquid_water`
and `layer_type` (0 snow, 1 firn, 2 ice) along `layer`.

## Starting a run

### Initial column

{func}`pism_terra.glacier.ebm_firn_model.initialize` makes a column at one
temperature: the ice layers, and on request firn (`initial_firn_depth`, in
layers of about a metre at `initial_firn_density`, 700 kg m⁻³) and snow
(`initial_snow_depth` at `initial_snow_density`, 350 kg m⁻³, in layers of 2,
3, 5, 10 and 20 cm and the rest). By default the temperature is the mean air
temperature of the forcing, but no warmer than $T_f$.

### Spin-up

Firn models are started by repeating the forcing of a reference period until
the firn has been replaced by what the model itself makes of that climate
(IMAU-FDM, the Community Firn Model, GEMB).
{func}`pism_terra.glacier.ebm_firn_model.spin_up` does this: the loops stop when,
from the end of one to the end of the next, the firn mass has changed by less
than 1 % and no ice layer's temperature by more than 0.05 K, or after
`maximum_loops` (30). The period should be several whole years and end at the
time of year the run starts.

## Forcing

### Weather stations

{func}`pism_terra.glacier.ebm_firn_forcing.station_forcing` builds the hourly
forcing from a station record (USGS benchmark glaciers, Tarfala). Measured
series are used as they are; gaps of up to 24 hours are interpolated; hours
without a precipitation record count as dry. What the station does not
measure is estimated and marked `source = "estimated"`:

- **Air pressure:** $p = 101325\, e^{-z/8000}$ Pa.
- **Longwave down:** Brutsaert's (1975) clear-sky emissivity blended toward
  0.976 under cloud,

$$
L_\downarrow = \left[1.24 \left(\frac{e}{T_a}\right)^{1/7} (1 - n^2) + 0.976\, n^2\right] \sigma T_a^4 ,
$$

  with $e$ in hPa. The cloud cover $n$ of each day is one minus the ratio of
  the measured shortwave sum to the clear-sky sum, over hours with the sun
  more than 5° up.

### Daily CARRA2, spread over the hours

The daily CARRA2 cut-outs hold means of air temperature, relative humidity,
pressure, wind speed, precipitation and both radiation streams.
{func}`pism_terra.glacier.ebm_firn_forcing.daily_forcing` (one point) and
`ebm_firn_distributed.hourly_rows` (many cells) spread a day over the steps by
the same rules:

| Variable | Rule |
|---|---|
| Shortwave | in proportion to top-of-atmosphere radiation at the middle of each step, conserving the day's mean |
| Air temperature | daily mean $+\ A \cos\!\left(2\pi\,(t_{local} - 15)/24\right)$, $A = 3$ K, local time from longitude |
| Precipitation | an even rate through the day, times `precipitation_factor` |
| Humidity, wind, pressure, longwave | constant through the day |

### Moving weather to another elevation

{func}`pism_terra.glacier.ebm_firn_forcing.move_to_elevation`, for a rise $\Delta z$:

- air temperature falls by the lapse rate (6.5 K km⁻¹ by default);
- pressure is multiplied by $e^{-\Delta z / 8000\,\text{m}}$;
- longwave changes by an optional gradient, precipitation by an optional
  relative gradient (both 0 by default);
- relative humidity, wind speed and shortwave stay as they are.

### CARRA2 temperature bias

Optionally, the correction PISM's `carra2_bias` atmosphere model applies is
added to the 2 m temperature. With $z$ held within 625 to 5125 m and $t$ the
fraction of the calendar year:

$$
b = b_0 + b_1\, e^{-z / z_s} + (c_0 + c_1 z) \cos 2\pi t + (s_0 + s_1 z) \sin 2\pi t ,
$$

with the S4F calibration $b_0 = 2.22$ K, $b_1 = 3.09$ K, $z_s = 1250$ m,
$c_0 = -1.45$ K, $s_0 = -0.57$ K, $c_1 = 0.53$ K km⁻¹, $s_1 = 0.12$ K km⁻¹.
See {doc}`../s4f/carra2_bias`.

## The distributed run

{func}`pism_terra.glacier.ebm_firn_distributed.run_distributed` runs the model on
every cell of a grid that carries ice (`thickness > 0`), for instance the
boot file of `pism-glacier-stage`.

1. **Regridding.** A day of CARRA2 is interpolated bilinearly to the cells'
   positions in CARRA2's projection and moved from CARRA2's orography to the
   grid's surface.
2. **Hours.** The day is spread over the steps as above.
3. **Kernel.** Every column is advanced by the compiled kernel
   (`ebm_firn_kernel`), a Numba port of the time step that runs the cells in
   parallel. It is tested to agree with the column model.
4. **Output.** Daily means go to a Zarr store, or a NetCDF file if the output
   name ends in `.nc`, along `time`, `y` and `x`.

### Spin-up by bands

A spin-up of every cell would cost the run itself once per loop and year.
Instead the cells are sorted into bands of elevation (25 m by default). One
column per band is forced with the mean daily CARRA2 of the band's cells, at
their mean elevation and position, and looped until every band is steady by
the test above. Every cell then starts from the column of its band. Cells of a
band that are far apart, on a wet and a dry side of a range, therefore start
alike.

### Saved state

With `--save-state` the state of every column is also written at each write
interval, along `state_time` and `layer`: temperature, liquid water, mass,
thickness, density, depth, kind, age and enthalpy of each layer, and the
per-column state.

### Running it

```bash
python scripts/ebm_firn_distributed.py CARRA2_CUTOUT.nc BOOTFILE.nc --start 2003-10-01 --end 2004-10-01 --spin-up 2003-10-01 2004-10-01 --output gulkana_2004.nc
```

At stakes:

```bash
python scripts/ebm_firn_gulkana_stakes.py --year 2004 --carra2-daily CARRA2_CUTOUT.nc
```

## Parameters

The settings of {class}`pism_terra.glacier.ebm_firn_model.Parameters` and their
defaults:

| Parameter | Default | Source |
|---|---|---|
| `ice_albedo` | 0.3 | WEB-GM (its glacier); a property of the glacier |
| `minimum_albedo` | 0.5 | Verseghy (1991); WEB-GM uses the ice albedo |
| `firn_albedo` | 0.4 | PEBSI |
| `roughness_length` | 0.005 m | WEB-GM (Table 1) |
| `wind_height`, `temperature_height` | 10 m, 2 m | pism-terra |
| `ice_layers` | 12 layers, 10 m | pism-terra |
| `new_layer_thickness` | 0.02 m | pism-terra |
| `minimum_layer_mass` | 0.5 kg m⁻² | pism-terra |
| `trace_snow_mass` | 0.01 kg m⁻² | pism-terra |
| `maximum_snow_layers`, `maximum_firn_layers` | 10, 10 | pism-terra |
| `compaction` | Boone (2002) | PEBSI; WEB-GM's as `COMPACTION_DING` |
| `firn_age` | 60 days | PEBSI |
| `firn_ice_density` | 900 kg m⁻³ | PEBSI |
| `summer_end_day` | 228 | PEBSI |
| `summer_end_window` | 60 days | pism-terra |
| `new_snow_threshold`, `new_snow_time` | 50 kg m⁻², 10 days | PEBSI |
| `event_gap` | 6 h | pism-terra |
| `enthalpy_tolerance`, `maximum_iterations` | 1 J m⁻², 50 | pism-terra |
| `transfer_iterations` | 10 | pism-terra |
| `initial_snow_density`, `initial_firn_density` | 350, 700 kg m⁻³ | pism-terra |
| `firn_aquifer` | off | pism-terra |
| `aquifer_conductivity` | 4.9 × 10⁻⁵ m s⁻¹ | Schneider (1999) |
| `aquifer_slope`, `aquifer_length` | 0.1, 300 m | pism-terra (guesses) |

Nothing has been calibrated.

## Coupling to PISM

EBM-Firn is not coupled to PISM. This section sets out what a coupling needs,
following the enthalpy formulation of {cite:t}`Aschwanden2012`, which PISM
implements. Nothing described here is in the code.

PISM owns the ice and sets its enthalpy at the ice surface, a Dirichlet
condition. The question is which condition EBM-Firn should give it.

### The surface balance of the enthalpy formulation

{cite:t}`Aschwanden2012` treat the surface as a thin layer that can hold and
move meltwater, of thickness $\eta_h$. With $M_h$ the surface mass balance
after meltwater storage and runoff, $\mathbf q$ the conductive flux in the
ice, $\mathbf q^{atm}$ the non-latent flux from the atmosphere, and $a_i^\perp$
and $a_w^\perp$ the accumulation of snow and rain, the balance of energy at the
ice surface is (their eq. 36)

$$
M_h\,(H - H_l^{atm}) + (\mathbf q - \mathbf q^{atm})\cdot\mathbf n
= a_i^\perp\,(H_i^{snow} - H_l^{atm}) + a_w^\perp\,(H_w^{rain} - H_l^{atm}),
$$

with $H_l^{atm}$ the enthalpy of liquid water at the melting point. With a
conductive flux $\mathbf q = -K_i(H)\nabla H$ this is a **Robin** condition: it
ties the value $H$ to its gradient. Two limits are familiar:

- **Dirichlet** (their eq. 37): no meltwater in the layer and conduction into
  the ice neglected. The surface enthalpy is then the mass-weighted enthalpy of
  what the atmosphere delivers. This is what PISM uses.
- **Neumann** (their eq. 38 without water): no accumulation and no meltwater,
  so $\mathbf q\cdot\mathbf n = \mathbf q^{atm}\cdot\mathbf n$.

EBM-Firn is a resolved model of that thin layer. Its liquid water in snow,
firn and the aquifer is $\eta_h$, and the energy that reaches the ice through
the snow and firn is $\mathbf q^{atm}$.

### Where to put the interface

At the **bottom of EBM-Firn's ice column**, not at the ice surface. PISM's
vertical grid and time step cannot resolve the daily and seasonal temperature
waves; EBM-Firn's ten metres of ice hold the daily wave and most of the
seasonal one. PISM then sees a slowly varying boundary.

### Which condition

Neither Dirichlet nor Neumann is right everywhere. As at the base of the ice
in {cite:t}`Aschwanden2012`, it depends on whether the interface is cold or
temperate:

| Interface | Condition for PISM | Why |
|---|---|---|
| temperate | Dirichlet, $H = H_s(p) + \omega L$ | a flux cannot be conducted into temperate ice: the flux there is only the small regularizing $-K_0 \nabla H$ (their eq. 61), so imposed heat would collect as water in the top cell |
| cold | flux: the time-integrated conductive flux, plus the enthalpy of the ice that crosses the interface | conserves energy between the two models, which an imposed value does not |

The simplest first step keeps PISM's Dirichlet condition everywhere and gives
it the time-mean enthalpy of EBM-Firn's lowest layer. The conductive flux at
that depth is of the order of hundredths of a W m⁻², against tens of W m⁻² in
the surface balance, so the energy that goes unaccounted for is small.

### What EBM-Firn would have to change

- **Its bottom boundary.** The heat flux through the bottom of the column is
  zero, so the column never exchanges heat with the glacier. For a two-way
  coupling the flux would follow from PISM's enthalpy just below.
- **The ice supplied from below.** Where melt thins the column, ice is added at
  the bottom with the bottom layer's own enthalpy. In the ablation zone that
  ice emerges from the glacier and should carry PISM's enthalpy, its water
  content included. Here information travels upward, from PISM to EBM-Firn.
- **The water content of new ice.** When firn becomes ice, the water it holds
  runs off, so ice always forms with $\omega = 0$. On a polythermal glacier the
  water content of temperate ice originates at that transition.
- **The mass handed over.** `climatic_mass_balance` is the balance of the whole
  column, snow and firn included. The mass that crosses into the ice is
  `ice_supply` with its sign reversed. The two agree over time only where the
  snow and firn are steady.

### Exchanging values

The two enthalpies differ by a constant and by their constants. EBM-Firn's is
per area and zero for liquid water at the freezing point; PISM's is per mass
and zero for ice at a reference temperature. The material constants differ
too:

| | EBM-Firn | PISM default |
|---|---|---|
| specific heat of ice (J kg⁻¹ K⁻¹) | 2117.27 | 2009 |
| latent heat of fusion (J kg⁻¹) | 3.336 × 10⁵ | 3.34 × 10⁵ |
| density of ice (kg m⁻³) | 917 | 910 |
| conductivity of ice (W m⁻¹ K⁻¹) | 2.29 | 2.10 |

Exchanging temperature and liquid water fraction, and letting each model
convert with its own constants, avoids both problems. EBM-Firn also takes the
freezing point as constant, which is right at the surface.

## Where the code departs from the papers

### From WEB-GM

Corrected misprints:

- eq. 35: $p_0$ is printed as 1.013 × 10⁻⁵ Pa; 1.013 × 10⁵ Pa is used.
- eq. B13: the temperature of an all-liquid layer is printed with the heat
  capacity of ice; that of water is used.
- eq. A15: the quadratic coefficient is printed as 1.105 × 10⁻⁵; 1.105 × 10⁻⁶
  is used.
- eq. A16: the denominator is printed as $T - T_f + c$; $T + c$ is used.
- eq. 20: the exponent's constant is garbled in Appendix C; −0.03 is used.

Choices:

- The energy balance is solved for enthalpy by Newton's method, not by the
  paper's iteration on temperature.
- The latent heat is continuous across the melting point.
- Sublimated mass carries its enthalpy of fusion with it.
- A layer melted through stays at the melting point.
- Percolation runs from the top down within a step.
- Snow arrives no warmer, and rain no colder, than the freezing point.
- The precipitation type uses daily means of wet-bulb temperature and humidity.
- The ice column keeps its depth; ice is supplied at the bottom.
- Ageing snow darkens to 0.5, not to the ice albedo.
- Compaction uses Boone's constants by default.
- Clear-sky radiation is FAO-56, not Yang et al. (2006).
- Firn, the firn aquifer and the trace-snow rule are additions.

### From PEBSI

Only the compaction constants and the firn rules are taken from PEBSI. The
energy balance, albedo, turbulent fluxes, percolation and layering are
WEB-GM's or this implementation's, not PEBSI's. Within the firn rules, only the
lowest firn layers turn to ice here.

## Limits

- **No terrain.** The sun is that of a flat, open surface: slope, aspect and
  shading do not enter.
- **No debris, no wind redistribution of snow, no avalanching.**
- **No feedback of the surface height** on the forcing, and no ice flow.
- **No lateral exchange** between columns other than the aquifer's drainage,
  which leaves the model.
- **Uncalibrated**, and on Gulkana and Wolverine in 2004 the CARRA2-forced
  runs have not been compared with station-forced ones.
- **Spin-up** of the test runs loops a single year.

## References

- Alduchov, O. A., and R. E. Eskridge (1996), Improved Magnus form
  approximation of saturation vapor pressure, *J. Appl. Meteorol.*, 35, 601–609.
- Anderson, E. A. (1976), *A point energy and mass balance model of a snow
  cover*, NOAA Tech. Rep. NWS 19.
- Aschwanden, A., E. Bueler, C. Khroulev, and H. Blatter (2012), An enthalpy
  formulation for glaciers and ice sheets, *J. Glaciol.*, 58(209), 441–457,
  doi:10.3189/2012JoG11J088.
- Boone, A. (2002), *Description du schéma de neige ISBA-ES*, Note de Centre,
  Météo-France/CNRM.
- Brutsaert, W. (1975), On a derivable formula for long-wave radiation from
  clear skies, *Water Resour. Res.*, 11, 742–744.
- Ding, B., K. Yang, W. Yang, X. He, Y. Chen, Lazhu, X. Guo, L. Wang, H. Wu,
  and T. Yao (2017), Development of a Water and Enthalpy Budget-based Glacier
  mass balance Model (WEB-GM) and its preliminary validation, *Water Resour.
  Res.*, 53, 3146–3178, doi:10.1002/2016WR018865.
- Holtslag, A. A. M., and H. A. R. De Bruin (1988), Applied modeling of the
  nighttime surface energy balance over land, *J. Appl. Meteorol.*, 27, 689–704.
- Jordan, R. (1991), *A one-dimensional temperature model for a snow cover*,
  CRREL Spec. Rep. 91-16.
- Paulson, C. A. (1970), The mathematical representation of wind speed and
  temperature profiles in the unstable atmospheric surface layer, *J. Appl.
  Meteorol.*, 9, 857–861.
- Schneider, T. (1999), Water movement in the firn of Storglaciären, Sweden,
  *J. Glaciol.*, 45, 286–294.
- Spencer, J. W. (1971), Fourier series representation of the position of the
  sun, *Search*, 2, 172.
- Verseghy, D. L. (1991), CLASS – A Canadian land surface scheme for GCMs. I.
  Soil model, *Int. J. Climatol.*, 11, 111–133.
- Wilson, C. V., D. R. Rounce, L. Sass, A. Wells, E. Baker, M. Flanner, and
  S. M. Skiles (2026), The Python Energy Balance model for Snow and Ice
  (PEBSI): Application and tradeoff analysis on Gulkana Glacier, Alaska,
  *J. Glaciol.*, 72, e47, doi:10.1017/jog.2026.10154.
- Yang, K., T. Koike, H. Ishikawa, J. Kim, X. Li, H. Liu, S. Liu, Y. Ma, and
  J. Wang (2008), Turbulent flux transfer over bare-soil surfaces:
  characteristics and parameterization, *J. Appl. Meteorol. Climatol.*, 47,
  276–290.
