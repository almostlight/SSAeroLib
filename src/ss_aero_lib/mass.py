"""Component mass and CG from OpenRocket geometry.

Every function here answers the same two questions for one component:
how heavy is it (kg) and where is its centre of gravity (m from the
component's front end). Geometry is SI throughout (metres, kg, kg/m^3
for bulk materials and kg/m^2 for surface materials); the .ork loader
converts to the engine's inch/lb convention at its boundary.

Bodies of revolution share one numeric integration of the radius
profile, so a tube, a conical transition, every OpenRocket nose shape
and a solid disk go through the same code: the profile r(t) is the
radius at t in [0, 1] as a fraction of the base radius, the wall
thickness turns the body into a shell (a zero wall is solid), and the
mass follows from the enclosed volume times the material density.
Nose cones, transitions and the different shell/surface material
types therefore need no per-shape formulas beyond the profile itself.

Only the shapes OpenRocket 22.02+ writes are modelled. A component
whose mass the file does not state (no <material> density, no
<override>, no <mass>) is not estimated here: the loader reports it.
"""

import math
from dataclasses import dataclass

KG_TO_LB = 2.2046226218487757
M_TO_IN = 1.0 / 0.0254

_STEPS = 200


@dataclass(frozen=True)
class MassItem:
    """One component's mass contribution (SI, metres from the tip)."""

    kind: str
    name: str
    mass_kg: float
    cg_m: float


def summarize(items):
    """(total mass kg, CG m from the tip) of a list of MassItem;
    (0.0, 0.0) when nothing was counted."""
    total = 0.0
    moment = 0.0
    for item in items:
        total += item.mass_kg
        moment += item.mass_kg * item.cg_m
    if total <= 0.0:
        return 0.0, 0.0
    return total, moment / total


def polygon(points):
    """(area m^2, centroid x m) of a closed polygon given as
    [(x, y), ...] with the vertices in order (shoelace formulas)."""
    area2 = 0.0
    cx6 = 0.0
    count = len(points)
    for i in range(count):
        x0, y0 = points[i]
        x1, y1 = points[(i + 1) % count]
        cross = x0 * y1 - x1 * y0
        area2 += cross
        cx6 += (x0 + x1) * cross
    if abs(area2) < 1e-15:
        return 0.0, 0.0
    area = abs(area2) / 2.0
    return area, cx6 / (3.0 * area2)


# -- radius profiles (radius over base radius, t in [0, 1]) -------------

def profile_tube(_t):
    return 1.0


def profile_conical(t):
    return t


def profile_ellipsoid(t):
    return math.sqrt(max(0.0, 1.0 - (1.0 - t) * (1.0 - t)))


def profile_parabolic(t):
    return 2.0 * t - t * t


def profile_ogive(t, ratio):
    """Tangent ogive: a circular arc of radius (R^2 + L^2) / 2R meeting
    the body tangentially at the base; ratio is L / R."""
    rho = (1.0 + ratio * ratio) / 2.0
    x = ratio * (1.0 - t)
    value = math.sqrt(max(0.0, rho * rho - x * x)) + 1.0 - rho
    return max(0.0, value)


def profile_haack(t, series):
    """Haack series: series 0 is the Von Karman, 1/3 the LV-Haack."""
    theta = math.acos(min(1.0, max(-1.0, 1.0 - 2.0 * t)))
    value = theta - math.sin(2.0 * theta) / 2.0
    value += series * math.sin(theta) ** 3
    return math.sqrt(max(0.0, value) / math.pi)


def nose_profile(shape, power):
    """The radius profile of an OpenRocket nose shape. Returns a
    function of (t, ratio) where ratio is length / base radius."""
    key = (shape or "").strip().lower().replace(" ", "")
    if key == "conical":
        return lambda t, _ratio: t
    if key in ("ogive", "tangentogive", "tangent"):
        return profile_ogive
    if key == "vonkarman":
        return lambda t, _ratio: profile_haack(t, 0.0)
    if key == "lvhaack":
        return lambda t, _ratio: profile_haack(t, 1.0 / 3.0)
    if key == "haack":
        return lambda t, _ratio: profile_haack(t, power or 0.0)
    if key == "ellipsoid":
        return lambda t, _ratio: profile_ellipsoid(t)
    if key == "parabolic":
        return lambda t, _ratio: profile_parabolic(t)
    if key in ("power", "powerseries"):
        exponent = power if power and power > 0.0 else 0.5
        return lambda t, _ratio: t ** exponent
    return profile_ogive


# -- the shared body-of-revolution integral ----------------------------

def revolved(length_m, base_radius_m, profile, density,
             thickness_m=0.0, ratio=1.0, filled=False, surface=False):
    """(mass kg, CG m from the front) of a body of revolution.

    profile(t, ratio) is the radius over the base radius at station
    fraction t; thickness_m is the wall, and a zero wall (or
    filled=True) means a solid body;
    surface=True means the density is kg/m^2 of wetted area, which is
    how OpenRocket marks paint and fabric materials.

    OpenRocket keeps the wall normal to the surface, so on a tapered
    part the radial wall is thickness * (slant / axial length). It is
    recovered here per station from the profile's slope.
    """
    if length_m <= 0.0 or base_radius_m <= 0.0 or density <= 0.0:
        return 0.0, 0.0
    solid = filled or thickness_m <= 1e-9
    wall = 0.0 if solid else thickness_m / base_radius_m
    slope_scale = base_radius_m / length_m
    span = 1.0 / _STEPS
    area_sum = 0.0       # int f dt
    area_x = 0.0         # int t f dt
    volume_sum = 0.0     # int (f^2 - f_inner^2) dt
    volume_x = 0.0       # int t (f^2 - f_inner^2) dt
    for i in range(_STEPS):
        t = (i + 0.5) / _STEPS
        outer = profile(t, ratio)
        if outer <= 0.0:
            continue
        area_sum += outer
        area_x += t * outer
        if solid:
            inner = 0.0
        else:
            lo = max(0.0, t - span)
            hi = min(1.0, t + span)
            slope = (profile(hi, ratio) - profile(lo, ratio)) / (hi - lo)
            slant = math.hypot(1.0, slope_scale * slope)
            inner = outer - wall * slant
            if inner < 0.0:
                inner = 0.0
        section = outer * outer - inner * inner
        volume_sum += section
        volume_x += t * section
    area_sum /= _STEPS
    area_x /= _STEPS
    volume_sum /= _STEPS
    volume_x /= _STEPS
    if surface:
        area = 2.0 * math.pi * base_radius_m * length_m * area_sum
        if area_sum <= 0.0:
            return 0.0, 0.0
        return area * density, length_m * area_x / area_sum
    volume = math.pi * base_radius_m * base_radius_m * length_m * volume_sum
    if volume_sum <= 0.0:
        return 0.0, 0.0
    return volume * density, length_m * volume_x / volume_sum


def tube(length_m, radius_m, density, thickness_m=0.0, surface=False):
    """A cylindrical body: <thickness> wall, solid at zero (a disk)."""
    return revolved(length_m, radius_m, lambda t, _r: 1.0, density,
                    thickness_m=thickness_m, surface=surface)


def nose(shape, power, length_m, base_radius_m, density, thickness_m=0.0,
         filled=False, surface=False):
    """An OpenRocket nose cone (or its shoulder-less body)."""
    if base_radius_m <= 0.0:
        return 0.0, 0.0
    profile = nose_profile(shape, power)
    return revolved(length_m, base_radius_m, profile, density,
                    thickness_m=thickness_m, ratio=length_m / base_radius_m,
                    filled=filled, surface=surface)


def transition(length_m, front_radius_m, rear_radius_m, density,
               thickness_m=0.0, filled=False, surface=False):
    """A conical transition / boattail between two radii."""
    base = max(front_radius_m, rear_radius_m)
    if base <= 0.0:
        return 0.0, 0.0
    front = front_radius_m / base
    rear = rear_radius_m / base
    return revolved(length_m, base,
                    lambda t, _r: front + (rear - front) * t, density,
                    thickness_m=thickness_m, filled=filled,
                    surface=surface)


def ring(length_m, outer_radius_m, inner_radius_m, density, surface=False):
    """A tube with an explicit inner radius (centering rings). A ring
    with no wall has no material, unlike tube()'s solid at zero."""
    wall = outer_radius_m - max(0.0, inner_radius_m)
    if wall <= 0.0:
        return 0.0, 0.0
    return tube(length_m, outer_radius_m, density, wall, surface)


def fin_set(area_m2, cg_m, thickness_m, count, density, surface=False):
    """count identical fins of the given planform.

    area_m2 / cg_m come from polygon(): the planform area and the
    centroid's chordwise position relative to the root leading edge.
    Surface materials cover both faces of every fin.
    """
    if area_m2 <= 0.0 or count <= 0 or density <= 0.0:
        return 0.0, 0.0
    if surface:
        return 2.0 * area_m2 * density * count, cg_m
    return area_m2 * thickness_m * density * count, cg_m
