"""SI (meter-based) facade over the inch/foot aero engine.

The aero engine (aero.py and friends) deliberately matches RASAero
II and therefore works in imperial units: inches for geometry, feet
for altitude, square inches for areas. This module is an additive
layer for SI consumers - it converts at the API boundary and leaves
the engine untouched.

Covered by the conversion:
  - PartSI / FinSetSI: geometry in meters (areas in m^2), same
    diameter conventions as Part/FinSet (nose dia_front = base dia;
    fins dia_rear = LE dia, dia_front = TE dia)
  - RocketModelSI.compute(mach, altitude_m): altitude in meters
  - AeroResultSI: cp / cp_0_4 in meters
  - roughness_m, mach_alt_table_m, boattail_rear_dia_m properties

Not converted (dimensionless or out of scope):
  - alpha and plate angle_deg (degrees), Mach, RE and all CD/CA/CL/CN
    coefficients
  - the Atmosphere launch-site correction fields (deg R / ft / psia,
    rarely used; set them on model.atmos directly if needed)
  - .ras / .CDX1 documents (imperial by definition); load them with
    ss_aero_lib.load_ras and wrap calls with compute_si() or RocketModelSI
"""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field

from .aero import RocketModel
from .parts import FinSet, Part
from .results import AeroResult

# exact definitions (1 in = 25.4 mm, 1 ft = 12 in)
M_PER_IN = 0.0254
M_PER_FT = 0.3048
IN_PER_M = 1.0 / M_PER_IN
FT_PER_M = 1.0 / M_PER_FT


@dataclass
class FinSetSI:
    """Fin set inputs in meters (see FinSet for the field semantics)."""

    count: int = 3
    root_chord: float = 0.0        # m
    tip_chord: float = 0.0         # m
    sweep_dist: float = 0.0        # m, LE sweep distance at tip
    span: float = 0.0             # m, semispan
    cross_section: str = "Double Wedge"
    fx1: float = 0.0              # m, wedge geometry
    fx3: float = 0.0               # m, wedge geometry
    thickness: float = 0.0625 * M_PER_IN   # 0.0625 in stock default
    le_radius: float = 0.0        # m
    location: float = 0.0         # m, within the parent part

    def to_imperial(self) -> FinSet:
        return FinSet(
            count=self.count,
            root_chord=self.root_chord * IN_PER_M,
            tip_chord=self.tip_chord * IN_PER_M,
            sweep_dist=self.sweep_dist * IN_PER_M,
            span=self.span * IN_PER_M,
            cross_section=self.cross_section,
            fx1=self.fx1 * IN_PER_M,
            fx3=self.fx3 * IN_PER_M,
            thickness=self.thickness * IN_PER_M,
            le_radius=self.le_radius * IN_PER_M,
            location=self.location * IN_PER_M,
        )


@dataclass
class PartSI:
    """Rocket part inputs in meters (see Part for the diameter
    conventions per kind; same semantics, different units)."""

    kind: str = "BodyTube"
    x_station: float = 0.0         # m from nose tip
    length: float = 0.0            # m
    dia_front: float = 0.0         # m; nose: BASE dia; fins: TE dia
    dia_rear: float = 0.0          # m; nose: 0; fins: LE dia
    nose_shape: str = ""
    nose_power: float = 0.0
    nose_blunt_dia: float = 0.0    # m
    fins: FinSetSI = field(default_factory=FinSetSI)
    width: float = 0.0             # m, rail guide
    height: float = 0.0            # m, rail guide
    area: float = 0.0              # m^2, launch shoe / plate
    angle_deg: float = 0.0        # dimensionless
    area_a4: float = 0.0           # m^2, streamlined protuberance
    area_a5: float = 0.0           # m^2, streamlined protuberance
    surface_finish: float = 0.0    # option passthrough
    transition_state: int = 1      # option passthrough

    def to_imperial(self) -> Part:
        return Part(
            kind=self.kind,
            x_station=self.x_station * IN_PER_M,
            length=self.length * IN_PER_M,
            dia_front=self.dia_front * IN_PER_M,
            dia_rear=self.dia_rear * IN_PER_M,
            nose_shape=self.nose_shape,
            nose_power=self.nose_power,
            nose_blunt_dia=self.nose_blunt_dia * IN_PER_M,
            fins=self.fins.to_imperial(),
            width=self.width * IN_PER_M,
            height=self.height * IN_PER_M,
            area=self.area / (M_PER_IN * M_PER_IN),
            angle_deg=self.angle_deg,
            area_a4=self.area_a4 / (M_PER_IN * M_PER_IN),
            area_a5=self.area_a5 / (M_PER_IN * M_PER_IN),
            surface_finish=self.surface_finish,
            transition_state=self.transition_state,
        )


@dataclass
class AeroResultSI:
    """AeroResult with cp / cp_0_4 in meters (station measured from
    the nose tip); all other fields are identical to AeroResult."""

    mach: float = 0.0
    alpha: float = 0.0
    cd: float = 0.0
    cd_power_off: float = 0.0
    cd_power_on: float = 0.0
    re: float = 0.0
    cp: float = 0.0               # m
    cp_0_4: float = 0.0           # m
    cn_alpha_0_4: float = 0.0
    ca_power_off: float = 0.0
    ca_power_on: float = 0.0
    cl: float = 0.0
    cl_power_off: float = 0.0
    cn: float = 0.0
    cn_viscous: float = 0.0
    cn_potential: float = 0.0
    bl: float = 0.0

    @classmethod
    def from_imperial(cls, r: AeroResult) -> AeroResultSI:
        return cls(
            mach=r.mach, alpha=r.alpha, cd=r.cd,
            cd_power_off=r.cd_power_off, cd_power_on=r.cd_power_on,
            re=r.re, cp=r.cp * M_PER_IN, cp_0_4=r.cp_0_4 * M_PER_IN,
            cn_alpha_0_4=r.cn_alpha_0_4,
            ca_power_off=r.ca_power_off, ca_power_on=r.ca_power_on,
            cl=r.cl, cl_power_off=r.cl_power_off, cn=r.cn,
            cn_viscous=r.cn_viscous, cn_potential=r.cn_potential,
            bl=r.bl,
        )

    def to_imperial(self) -> AeroResult:
        return AeroResult(
            mach=self.mach, alpha=self.alpha, cd=self.cd,
            cd_power_off=self.cd_power_off, cd_power_on=self.cd_power_on,
            re=self.re, cp=self.cp * IN_PER_M, cp_0_4=self.cp_0_4 * IN_PER_M,
            cn_alpha_0_4=self.cn_alpha_0_4,
            ca_power_off=self.ca_power_off, ca_power_on=self.ca_power_on,
            cl=self.cl, cl_power_off=self.cl_power_off, cn=self.cn,
            cn_viscous=self.cn_viscous, cn_potential=self.cn_potential,
            bl=self.bl,
        )


class RocketModelSI(RocketModel):
    """RocketModel with SI inputs/outputs.

    Accepts only PartSI parts (a plain imperial Part raises TypeError
    - mixing unit systems silently is the failure this facade exists
    to prevent). compute() takes altitude in meters (None or a
    negative value = the engine's sea-level sentinel) and returns an
    AeroResultSI (cp in meters). set_alpha() stays in degrees.
    """

    def __init__(self, parts: Iterable[PartSI]) -> None:
        converted: list[Part] = []
        for p in parts:
            if isinstance(p, PartSI):
                converted.append(p.to_imperial())
            elif isinstance(p, Part):
                raise TypeError(
                    "RocketModelSI got an imperial Part; use PartSI "
                    "(ss_aero_lib.si), or plain RocketModel for inches")
            else:
                raise TypeError("expected PartSI, got %r" % type(p).__name__)
        super().__init__(converted)

    # ---- option/geometry setters in SI ------------------------------
    # (the engine's own fields stay imperial; these convert on access)

    @property
    def roughness_m(self) -> float:
        """Surface finish roughness height in meters (this.a7)."""
        return self.roughness * M_PER_IN

    @roughness_m.setter
    def roughness_m(self, value_m: float) -> None:
        self.roughness = value_m * IN_PER_M

    @property
    def boattail_rear_dia_m(self) -> float | None:
        """Boattail rear / nozzle exit diameter in meters (this.a2);
        None means 'use the base diameter' (unchanged semantics)."""
        if self.boattail_rear_dia is None:
            return None
        return self.boattail_rear_dia * M_PER_IN

    @boattail_rear_dia_m.setter
    def boattail_rear_dia_m(self, value_m: float | None) -> None:
        if value_m is None:
            self.boattail_rear_dia = None
        else:
            self.boattail_rear_dia = value_m * IN_PER_M

    @property
    def mach_alt_table_m(self) -> list[tuple[float, float]]:
        """Mach/altitude table with altitude in meters (List<bn>)."""
        return [(m, a * M_PER_FT) for (m, a) in self.mach_alt_table]

    @mach_alt_table_m.setter
    def mach_alt_table_m(self, table_m: Iterable[tuple[float, float]]) -> None:
        self.mach_alt_table = [(m, a * FT_PER_M) for (m, a) in table_m]

    # ---- compute in SI ----------------------------------------------

    def set_launch_site(self, altitude_m: float = 0.0, pressure_pa: float = 0.0) -> None:
        """SI variant of RocketModel.set_launch_site: site elevation in
        meters, barometric pressure in pascals (0 = standard)."""
        self.atmos.set_elevation_pressure(altitude_m * FT_PER_M,
                                          pressure_pa / 3386.389)

    def set_site_temperature(self, temperature_c: float) -> None:
        """SI variant of RocketModel.set_site_temperature (deg C)."""
        self.atmos.set_temperature_f(temperature_c * 9.0 / 5.0 + 32.0)

    # deliberate override: AeroResultSI is a separate dataclass (same
    # fields, cp in meters), so it is not an AeroResult subtype
    def compute(  # type: ignore[override]
        self, mach: float, altitude_m: float | None = None
    ) -> AeroResultSI:
        """Mach (dimensionless), altitude in meters. None or negative
        passes the engine's sea-level sentinel through unchanged."""
        if altitude_m is None or altitude_m < 0.0:
            alt_ft = -1.0
        else:
            alt_ft = altitude_m * FT_PER_M
        return AeroResultSI.from_imperial(super().compute(mach, alt_ft))


def compute_si(model: RocketModel, mach: float,
               altitude_m: float | None = None) -> AeroResultSI:
    """SI convenience over ANY RocketModel (including one built by
    ss_aero_lib.load_ras): altitude in, AeroResultSI out (cp in meters).
    The model itself stays imperial; alpha via model.set_alpha(deg).
    """
    if altitude_m is None or altitude_m < 0.0:
        alt_ft = -1.0
    else:
        alt_ft = altitude_m * FT_PER_M
    return AeroResultSI.from_imperial(model.compute(mach, alt_ft))
