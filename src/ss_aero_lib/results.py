"""Result struct: the per-state aero coefficients.

Field layout follows the RASAero II Aero Plots data table columns.

Sign convention: cn / cl / cl_power_off / cn_viscous / cn_potential
carry the sign of the set_alpha() argument, applied directly in
compute(); cd, cp, cn_alpha_0_4 and the ca_* fields do not. `bl` is
always zero.
"""

from dataclasses import dataclass


@dataclass
class AeroResult:
    mach: float = 0.0
    alpha: float = 0.0
    cd: float = 0.0
    cd_power_off: float = 0.0
    cd_power_on: float = 0.0
    re: float = 0.0
    cp: float = 0.0
    cp_0_4: float = 0.0
    cn_alpha_0_4: float = 0.0
    ca_power_off: float = 0.0
    ca_power_on: float = 0.0
    cl: float = 0.0
    cl_power_off: float = 0.0
    cn: float = 0.0
    cn_viscous: float = 0.0
    cn_potential: float = 0.0
    bl: float = 0.0
