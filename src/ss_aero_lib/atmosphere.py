"""US 1962 standard atmosphere with launch-site corrections.

Units: density slug/ft^3, temperature deg R, pressure psia,
altitude ft, speed of sound ft/s.

The constants, branch limits and expressions match the reference
implementation, so numeric output agrees with it.
"""

import math


class Atmosphere:
    RHO_SL: float = 0.002378          # slug/ft^3 at sea level
    P_SL_PSIA: float = 14.6958        # psia at sea level
    GAMMA_R: float = 2403.07606       # gamma * R, for speed of sound

    def __init__(self) -> None:
        # launch-site corrections (all zero for a standard day at SL)
        self.temp: float = 0.0        # deg R
        self.elev: float = 0.0        # ft
        self.pressure: float = 0.0    # psia
        self.rho: float = 0.0         # slug/ft^3
        self.d_off: float = 0.0       # density offset
        self.t_off: float = 0.0       # temperature offset
        self.p_off: float = 0.0       # pressure-altitude offset
        self.alt: float = 0.0         # ft
        self.sos: float = 0.0         # ft/s

    # ---------------- core atmosphere --------------
    def _compute(self, alt: float):
        # temperature as a function of (t_off + alt); 1962 atmosphere layers
        t = self.t_off + alt
        if t < 36000.0:
            num2 = 518.69 * (1.0 - t * 6.944e-06)
        elif t <= 65800.0:
            num2 = 389.97
        elif t < 105000.0:
            num2 = 389.97 + 0.000543852 * (t - 65800.0)
        elif t < 155500.0:
            num2 = 411.289 + 0.0015025939999999999 * (t - 105000.0)
        elif t <= 172000.0:
            num2 = 487.17
        elif t < 200000.0:
            num2 = 487.17 - 0.0010775 * (t - 172000.0)
        elif t < 262500.0:
            num2 = 457.0 - 0.00210928 * (t - 200000.0)
        elif t <= 295000.0:
            num2 = 325.17
        elif t < 300000.0:
            num2 = 325.17 + 0.001546 * (t - 295000.0)
        else:
            num2 = 332.9


        # density
        d3 = self.d_off + alt
        if d3 <= 16000.0:
            self.rho = 0.002378 * (1.0 - d3 * 2.5e-05)
        elif d3 <= 36000.0:
            self.rho = 0.002378 * (1.0 - d3 * 6.944e-06) ** 4.2561
        elif d3 < 46000.0:
            self.rho = 0.002378 * (0.3 + -1.1579e-05 * (d3 - 36000.0))
        else:
            self.rho = 0.00046227 * math.exp(-4.7823e-05 * (d3 - 45000.0))

        # pressure, psia
        p5 = self.p_off + alt
        if p5 <= 36089.0:
            self.pressure = 14.6958 * (1.0 - 6.8735e-06 * p5) ** 5.2561
        elif p5 <= 82021.0:
            self.pressure = 3.2824244964 * math.exp(-4.80634e-05 * (p5 - 36089.24))
        elif p5 <= 160000.0:
            self.pressure = 3.2824244964 * math.exp(
                -4.80634e-05 * (p5 - 36089.24 - 0.128239654 * (p5 - 82021.0)))
        else:
            self.pressure = 3.2824244964 * math.exp(-4.80634e-05 * (p5 - 46098.24))

        # speed of sound
        self.sos = math.sqrt(2403.07606 * num2)
        self.alt = alt

    # ------------- kinematic viscosity ------------
    def kinematic_viscosity(self, alt: float) -> float:
        """nu, ft^2/s."""
        e = self.d_off + alt
        if e <= 29500.0:
            nu = 0.00015723 + 5.7908e-09 * e
        elif e < 80000.0:
            nu = 8.2492e-05 * 10.0 ** (2.0265e-05 * e)
        elif e < 146000.0:
            nu = 7.4809e-05 * 10.0 ** (2.0971e-05 * e)
        else:
            nu = 0.00039234 * 10.0 ** (1.6057e-05 * e)
        return nu

    # ------------- convenience wrappers ------------
    def speed_of_sound(self, alt: float) -> float:
        """ab.d(alt)"""
        self._compute(alt)
        return self.sos

    # ------------- launch-site setters -------------
    def set_elevation_pressure(self, elev_ft: float, pressure_inhg: float) -> None:
        """Launch-site elevation (ft) and barometric pressure
        (in-Hg; 0 = standard pressure at the site elevation).

        Site correction (anchoring quirks included):
        pressure is re-anchored to the pressure-altitude offset lookup
        once the offset is derived, and the pressure constants here
        differ slightly from the core profile's (6.8753e-06 /
        6.87535e-06 vs the profile's 6.8735e-06). If a site
        temperature is already set, the density and temperature
        offsets are refreshed.
        """
        self.elev = float(elev_ft)
        self.pressure = float(pressure_inhg) * 0.49117
        if self.pressure == 0.0:
            self.pressure = 14.6958 * (1.0 - 6.8753e-06 * self.elev) ** 5.2561
            self.p_off = self.elev
        else:
            self.p_off = self.elev + (
                ((self.pressure / 14.6958) ** 0.19026 - 1.0) / -6.87535e-06)
            self.pressure = 14.6958 * (
                1.0 - 6.87535e-06 * self.p_off) ** 5.2561
        if self.temp > 0.0:
            self._site_density()

    def set_temperature_f(self, temp_f: float) -> None:
        """Launch-site temperature in deg F (note the 459.69 offset,
        not 459.67). Refreshes the density/temperature
        offsets only when a pressure is also set (both must be
        nonzero)."""
        self.temp = float(temp_f) + 459.69
        if self.pressure > 0.0 and self.temp > 0.0:
            self._site_density()

    def _site_density(self):
        """Ideal-gas site density (air R = 1716.4829) and the
        linearized density/temperature lookup offsets (inversions of
        the standard profile's linear branches: 2.5e-05 and 6.944e-06
        lapsed over 40000/144000)."""
        self.rho = 1.0 / (1716.4829 * self.temp / (self.pressure * 144.0))
        self.d_off = (self.rho / 0.002378 - 1.0) * -40000.0
        self.t_off = (self.temp / 518.69 - 1.0) * -144000.0

    def temperature_R(self, alt: float) -> float:
        """Temperature in deg R at the given (offset) altitude."""
        t = self.t_off + alt
        if t < 36000.0:
            return 518.69 * (1.0 - t * 6.944e-06)
        if t <= 65800.0:
            return 389.97
        if t < 105000.0:
            return 389.97 + 0.000543852 * (t - 65800.0)
        if t < 155500.0:
            return 411.289 + 0.0015025939999999999 * (t - 105000.0)
        if t <= 172000.0:
            return 487.17
        if t < 200000.0:
            return 487.17 - 0.0010775 * (t - 172000.0)
        if t < 262500.0:
            return 457.0 - 0.00210928 * (t - 200000.0)
        if t <= 295000.0:
            return 325.17
        if t < 300000.0:
            return 325.17 + 0.001546 * (t - 295000.0)
        return 332.9
