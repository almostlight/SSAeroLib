"""OpenRocket .ork document loader (.ork -> RocketModel).

Loads an OpenRocket design (a .ork zip container since 22.02, or a
plain-XML .ork from the 15.03 era) into the same RocketModel the
.ras loader produces, so the engine can run on it.
Geometry is converted meters -> inches.

Component mapping:
  nosecone      -> Part(kind="NoseCone", dia_front = base dia)
  bodytube      -> Part(kind="BodyTube"); adjacent tubes with equal
                   diameter are merged into one part (RASAero designs
                   use a single tube)
  transition    -> Part(kind="Expansion" if front < rear else
                   "Reducer"); the OpenRocket shape (ogive, parabolic,
                   ...) is approximated as conical (RASAero transitions
                   are conical only) - a warning is emitted
  freeformfinset / trapezoidfinset -> Part(kind="Fins"), freeform
                   points fitted to RASAero's trapezoid through the
                   outline's corners (root chord = the outline's chord
                   along the body, y = 0, span = max y, sweep = tip LE
                   x - root LE x, tip chord = tip x extent)
  launchlug     -> Part(kind="LaunchLug", dia_front = outer dia)
  railbutton    -> Part(kind="RailGuide") approximation (warning)
  podset / boosterset / tubefinset -> skipped with a warning (external
                   aero the RASAero model cannot represent)

Mass (a second pass alongside the aero walk, see mass.py): the mass
data OpenRocket 22.02+ writes inline - <material density>,
<thickness>, <override mass>, <mass> - gives every component's mass
and CG, summed into model.airframe_mass_lb / airframe_cg_in (and
listed per component in model.mass_items). The motors the design
mounts are reported as model.mounted_motors (designation, CG station):
a .ork names a motor but carries no motor mass, which lives in the
.eng data. Components the file does not describe are listed in
ork_warnings, never estimated: pre-22.02 files have no material
densities at all.

Fin leading/trailing-edge body diameters follow the same pass the
.ras loader runs (see loader.py): the diameter is interpolated on the
mount transition's taper (extrapolated past its aft end for fin
overhangs, and looked up on the adjacent tube forward of it), or the
mount tube's diameter for tube fins.

Options: the nose cone's <finish> maps to a RASAero surface roughness
(Smooth Paint etc. table); Modified Barrowman / Turbulence / nozzle
exit diameter have no OpenRocket equivalent and stay at their
defaults. Non-fatal mapping decisions are collected in
model.ork_warnings.

Multi-stage: OpenRocket lists stages nose-first (sustainer first).
stage=0 loads the first stage alone; stage=n loads stages 0..n
stacked, mirroring load_ras stage semantics (approximation: the
booster stack is appended; only single-stage designs are validated).
"""

import io
import math
import xml.etree.ElementTree as ET
import zipfile
from os import PathLike
from typing import Optional, Union

from . import mass as masslib
from .aero import RocketModel
from .mass import KG_TO_LB, MassItem, summarize
from .parts import FinSet, Part

IN_PER_M = 1.0 / 0.0254

# OpenRocket nose shape -> RASAero shape string (engine spellings)
NOSE_SHAPES = {
    "conical": "Conical",
    "ogive": "Tangent Ogive",
    "tangent": "Tangent Ogive",
    "vonkarman": "Von Karman Ogive",
    "haack": "Von Karman Ogive",
    "lvhaack": "LV-Haack",
    "ellipsoid": "Elliptical",
    "parabolic": "Parabolic",
    "power": "Power Law",
}
NOSE_DEFAULT = "Tangent Ogive"

# OpenRocket fin cross-section -> engine cross-section. OpenRocket's
# "airfoil" is a rounded leading edge with a tapered trailing edge,
# which is the section the engine calls Subsonic NACA - the mapping
# OpenRocket's own RASAero exporter makes (and the RockSim importer
# makes here), so a design round-tripped through either tool keeps the
# same fin.
FIN_SECTIONS = {
    "square": "Square",
    "rounded": "Rounded",
    "airfoil": "Subsonic NACA",
    "diamond": "Double Wedge",
    "wedge": "Double Wedge",
    "hexagonal": "Hexagonal",
}
FIN_DEFAULT = "Square"

# OpenRocket finish -> RASAero combo roughness (loader.py table, inches)
FINISH_ROUGHNESS = {
    "rough": 0.0012,        # Rough Camouflage Paint
    "normal": 0.0004,       # Camouflage Paint
    "smooth": 0.00025,      # Smooth Paint
    "optimum": 5e-05,       # Polished
    "polished": 5e-05,      # Polished
}

FIN_TAGS = ("freeformfinset", "trapezoidfinset", "trapezfinset")
SKIP_WARN = ("podset", "boosterset", "tubefinset")
WEDGE_SECTIONS = ("Double Wedge", "Single Wedge", "Hexagonal",
                  "Hexagonal Blunt Base", "Biconvex")


def _text(elem, tag, default=None):
    child = elem.find(tag)
    if child is None or child.text is None:
        return default
    value = child.text.strip()
    return value or default


def _num(elem, tag, default=0.0):
    value = _text(elem, tag)
    if value is None:
        return default
    try:
        return float(value)
    except ValueError:
        return default


def _radius(text, fallback=None):
    """OpenRocket radius element: '0.09', 'auto 0.09' (auto with the
    resolved value) or bare 'auto' (resolve from the neighbor)."""
    if text is None:
        return fallback
    value = text.strip().lower()
    if value.startswith("auto"):
        rest = value[4:].strip()
        if rest:
            try:
                return float(rest)
            except ValueError:
                pass
        return fallback
    try:
        return float(value)
    except ValueError:
        return fallback


def _dia(text, fallback_dia=None):
    r = _radius(text, fallback_dia and fallback_dia / 2.0)
    return 2.0 * r if r is not None else None


def _absolute_front(elem, parent_front, parent_length, length):
    """Absolute front x of a component (meters) from <position type=...>
    (or <axialoffset method=...>); None when the file gives no position
    (OpenRocket stage-level components stack sequentially).

    The methods are OpenRocket's (AxialMethod): top and absolute measure
    the component's own front, middle and bottom measure to the matching
    end of the component ("bottom" = the parent's rear to its rear), and
    after places it behind the parent.
    """
    pos = elem.find("position")
    if pos is not None and pos.text is not None and pos.text.strip():
        value = float(pos.text)
        ptype = (pos.get("type") or "top").lower()
    else:
        ao = elem.find("axialoffset")
        if ao is None or ao.text is None or not ao.text.strip():
            return None
        value = float(ao.text)
        ptype = (ao.get("method") or "top").lower()
    if ptype == "middle":
        return parent_front + value + parent_length / 2.0 - length / 2.0
    if ptype == "bottom":
        return parent_front + value + parent_length - length
    if ptype == "after":
        return parent_front + parent_length + value
    if ptype == "absolute":
        return value
    return parent_front + value    # top / tip


def _root_chord(pts):
    """(leading, trailing) x of a fin outline where it meets the body
    (y = 0), meters.

    OpenRocket lets an outline run below the body line - a fillet or a
    root that tucks inside - and the fin's root chord is the part on
    the surface, not the bounding box's width.
    """
    crossings = []
    for i, (x1, y1) in enumerate(pts):
        x2, y2 = pts[(i + 1) % len(pts)]
        if y1 == 0.0:
            crossings.append(x1)
        if (y1 < 0.0) != (y2 < 0.0):
            crossings.append(x1 + (x2 - x1) * (-y1) / (y2 - y1))
    if not crossings:
        xs = [p[0] for p in pts]
        return min(xs), max(xs)
    return min(crossings), max(crossings)


def _fin_fit(elem, warnings):
    """Fit a fin set to RASAero's trapezoid (the root chord along the
    body, the tip chord at the span, meters). Returns (count, root,
    tip, sweep, span, thickness, section)."""
    count = int(_num(elem, "fincount", _num(elem, "instancecount", 3)) or 3)
    thickness = _num(elem, "thickness")
    section_key = (_text(elem, "crosssection", "square") or "square").lower()
    section = FIN_SECTIONS.get(section_key)
    if section is None:
        warnings.append("unknown fin cross-section '%s'; using %s"
                        % (section_key, FIN_DEFAULT))
        section = FIN_DEFAULT
    if elem.tag in ("trapezoidfinset", "trapezfinset"):
        root = _num(elem, "rootchord")
        return (count, root, _num(elem, "tipchord"), _num(elem, "sweep"),
                _num(elem, "height"), thickness, section)
    pts = [(float(p.get("x")), float(p.get("y")))
           for p in elem.find("finpoints")]
    if len(pts) < 3:
        raise ValueError("fin set '%s' has fewer than 3 points"
                         % _text(elem, "name", elem.tag))
    span = max(p[1] for p in pts)
    tip_pts = [p for p in pts if abs(p[1] - span) < 1e-9]
    tip_le = min(p[0] for p in tip_pts)
    tip_te = max(p[0] for p in tip_pts)
    root_le, root_te = _root_chord(pts)
    root = root_te - root_le
    # a clean 4-point trapezoid matches the fit exactly; warn otherwise
    if not (len(pts) == 4 and len(tip_pts) == 2
            and min(root, span, tip_te - tip_le) > 0.0
            and abs(root_le - min(p[0] for p in pts)) < 1e-9):
        warnings.append("freeform fin '%s' approximated by the trapezoid "
                        "through its root and tip corners"
                        % _text(elem, "name", "fin set"))
    return (count, root, tip_te - tip_le, tip_le - root_le, span,
            thickness, section)


class _Body:
    """Axial body profile (meters): station -> diameter lookup for the
    fin LE/TE pass."""

    def __init__(self):
        self.sections = []   # (front, length, front_dia, rear_dia)

    def add(self, front, length, dia_front, dia_rear):
        self.sections.append((front, length, dia_front, dia_rear))

    def _dia(self, front, length, dia_front, dia_rear, x):
        if length > 0.0 and dia_front != dia_rear:
            slope = (dia_front - dia_rear) / length
            return dia_front - slope * (x - front)
        return dia_front

    def dia_at(self, x):
        for front, length, dia_front, dia_rear in self.sections:
            if front <= x < front + length:
                return self._dia(front, length, dia_front, dia_rear, x)
        # past the last section: extrapolate its taper (fin overhang
        # behavior), or hold the diameter
        front, length, dia_front, dia_rear = self.sections[-1]
        return self._dia(front, length, dia_front, dia_rear,
                         min(x, front + length))


def _add_fin(comp, body, parts, warnings):
    (count, root, tip, sweep, span, thickness,
     section) = _fin_fit(comp, warnings)
    if root <= 0.0 or span <= 0.0:
        warnings.append("fin set '%s' has zero chord/span; skipped"
                        % _text(comp, "name", comp.tag))
        return
    mount = body.sections[-1]                 # the parent component
    mount_front, mount_len = mount[0], mount[1]
    x_le = _absolute_front(comp, mount_front, mount_len, root)
    if x_le is None:
        x_le = mount_front + mount_len - root  # OR default: bottom
    x_te = x_le + root
    le_dia = body.dia_at(x_le)
    te_dia = body.dia_at(x_te)
    sweep_in = sweep * IN_PER_M
    if sweep_in == 0.0:
        sweep_in = 0.01      # min sweep clamp, same as the .ras loader
    # fx1/fx3: wedge apex positions, a symmetric diamond by default;
    # unused by the engine for the other sections
    fx = root / 2.0 if section in WEDGE_SECTIONS else 0.0
    parts.append(Part(
        kind="Fins", x_station=x_le * IN_PER_M, length=0.0,
        dia_rear=le_dia * IN_PER_M, dia_front=te_dia * IN_PER_M,
        fins=FinSet(count=count, root_chord=root * IN_PER_M,
                    tip_chord=tip * IN_PER_M, sweep_dist=sweep_in,
                    span=span * IN_PER_M, cross_section=section,
                    fx1=fx * IN_PER_M, fx3=fx * IN_PER_M,
                    thickness=thickness * IN_PER_M, le_radius=0.0,
                    location=(mount_front + mount_len - x_le) * IN_PER_M)))


def _walk(children, cursor, body, parts, warnings, finish):
    """Walk one component level sequentially; returns the new cursor
    (meters) and the last finish seen."""
    prev_dia = body.sections[-1][3] if body.sections else None
    for comp in children:
        tag = comp.tag
        length = _num(comp, "length")
        if tag in ("nosecone", "bodytube", "transition"):
            explicit = _absolute_front(comp, cursor, 0.0, length)
            if explicit is not None:
                warnings.append("explicit position on '%s' not applied; "
                                "stage components stack sequentially"
                                % _text(comp, "name", tag))
        if tag == "nosecone":
            dia = _dia(_text(comp, "aftradius"), prev_dia)
            if not dia:
                warnings.append("nose cone '%s' has no base radius"
                                % _text(comp, "name", "nosecone"))
                continue
            shape_key = (_text(comp, "shape", "ogive") or "ogive").lower()
            shape = NOSE_SHAPES.get(shape_key)
            if shape is None:
                warnings.append("unknown nose shape '%s'; using %s"
                                % (shape_key, NOSE_DEFAULT))
                shape = NOSE_DEFAULT
            parts.append(Part(kind="NoseCone", x_station=cursor * IN_PER_M,
                              length=length * IN_PER_M,
                              dia_front=dia * IN_PER_M, dia_rear=0.0,
                              nose_shape=shape,
                              nose_power=_num(comp, "shapeparameter")))
            body.add(cursor, length, dia, dia)
            prev_dia = dia
            cursor += length
            finish = _text(comp, "finish") or finish
        elif tag == "bodytube":
            dia = _dia(_text(comp, "radius"), prev_dia)
            if not dia:
                warnings.append("body tube '%s' has no radius; skipped"
                                % _text(comp, "name", "bodytube"))
                continue
            # merge adjacent equal-diameter tubes
            if (parts and parts[-1].kind == "BodyTube"
                    and abs(parts[-1].dia_front - dia * IN_PER_M) < 1e-9
                    and abs(parts[-1].x_station
                            + parts[-1].length - cursor * IN_PER_M) < 1e-6):
                parts[-1].length += length * IN_PER_M
            else:
                parts.append(Part(kind="BodyTube",
                                  x_station=cursor * IN_PER_M,
                                  length=length * IN_PER_M,
                                  dia_front=dia * IN_PER_M,
                                  dia_rear=dia * IN_PER_M))
            body.add(cursor, length, dia, dia)
            prev_dia = dia
            cursor += length
            finish = _text(comp, "finish") or finish
        elif tag == "transition":
            dia_front = _dia(_text(comp, "foreradius"), prev_dia)
            dia_rear = _dia(_text(comp, "aftradius"), dia_front)
            if not dia_front or not dia_rear:
                warnings.append("transition '%s' has no radius; skipped"
                                % _text(comp, "name", "transition"))
                continue
            shape_key = _text(comp, "shape")
            if shape_key and shape_key.lower() != "conical":
                warnings.append("transition '%s' shape '%s' approximated "
                                "as conical" % (_text(comp, "name",
                                                "transition"), shape_key))
            kind = "Expansion" if dia_front < dia_rear else "Reducer"
            parts.append(Part(kind=kind, x_station=cursor * IN_PER_M,
                              length=length * IN_PER_M,
                              dia_front=dia_front * IN_PER_M,
                              dia_rear=dia_rear * IN_PER_M))
            body.add(cursor, length, dia_front, dia_rear)
            prev_dia = dia_rear
            cursor += length
            finish = _text(comp, "finish") or finish
        elif tag in FIN_TAGS:
            _add_fin(comp, body, parts, warnings)
        elif tag == "launchlug":
            dia = _dia(_text(comp, "outerradius"), prev_dia)
            if dia:
                parts.append(Part(kind="LaunchLug",
                                  dia_front=dia * IN_PER_M))
        elif tag == "railbutton":
            warnings.append("rail button '%s' approximated as a rail guide"
                            % _text(comp, "name", "railbutton"))
            dia = _dia(_text(comp, "outerradius"), prev_dia)
            if dia:
                height = (_num(comp, "totalheight",
                               _num(comp, "height")
                               + _num(comp, "screwheight")))
                parts.append(Part(kind="RailGuide",
                                  width=dia * IN_PER_M,
                                  height=height * IN_PER_M))
        elif tag in SKIP_WARN:
            warnings.append("component '%s' (%s) not representable in "
                            "the RASAero model; skipped"
                            % (_text(comp, "name", tag), tag))
        # mass / internal components: silently skipped (no aero)
        # recurse for fin sets nested in this component's children
        subs = comp.find("subcomponents")
        if subs is not None:
            cursor, finish = _walk(subs, cursor, body, parts,
                                   warnings, finish)
    return cursor, finish


# -- mass / CG (OpenRocket component data) -----------------------------
#
# Parallel to _walk: the aero walk needs stations and diameters, this
# one needs geometry plus the mass data OpenRocket 22.02+ writes inline
# (<material density>, <thickness>, <override mass>, <mass>). Nothing
# is guessed: a component whose mass the file does not state is listed
# in the warnings and left out, so the imported weight is a lower
# bound the user can see through, not a silent estimate.

_SHELL_TAGS = ("innertube", "tubecoupler", "engineblock", "launchlug")
_POINT_TAGS = ("parachute", "shockcord")


def _auto_num(elem, tag, default=None):
    """A numeric child that may carry OpenRocket's "auto" prefix
    ("auto 0.05") or an empty value."""
    value = _text(elem, tag)
    if value is None:
        return default
    try:
        return float(value.split()[-1])
    except (IndexError, ValueError):
        return default


def _filled(comp):
    return (_text(comp, "filled", "false") or "").lower() == "true"


def _material(comp):
    """(density, is_surface) from the component's <material>, or None.

    OpenRocket 22.02+ writes the density inline: type="bulk" in
    kg/m^3, type="surface" in kg/m^2. Earlier formats name the
    material only; those components are reported, not guessed."""
    element = comp.find("material")
    if element is None:
        return None
    try:
        density = float(element.get("density"))
    except (TypeError, ValueError):
        return None
    if density <= 0.0:
        return None
    return density, (element.get("type") or "bulk").lower() == "surface"


def _override(comp):
    """(mass kg, cg m from the component front or None, covers
    subcomponents) from the file's mass override, or None when the
    component's own geometry stands.

    OpenRocket 1.10 (24.12) writes <overridemass> /
    <overridesubcomponentsmass> elements; RocketComponentSaver emits
    them only when the override is switched on, so their presence is
    the flag and the value may be zero (a component declared
    weightless). <override mass=... cg=.../> is the older attribute
    form. An overridden component therefore ignores its geometry,
    including a shell with no wall thickness."""
    element = comp.find("override")
    if element is not None:
        try:
            value = float(element.get("mass"))
        except (TypeError, ValueError):
            value = 0.0
        if value > 0.0:
            try:
                cg = float(element.get("cg"))
            except (TypeError, ValueError):
                cg = None
            covers = (element.get("subcomponents") or "").lower() == "true"
            return value, cg, covers
        return None
    element = comp.find("overridemass")
    if element is None:
        return None
    value = _auto_num(comp, "overridemass", 0.0)
    cg = _auto_num(comp, "overridecg", None)
    if cg is not None and cg <= 0.0:
        cg = None
    covers = ((_text(comp, "overridesubcomponentsmass", "false") or "")
              .lower() == "true")
    return value, cg, covers


def _emit(kind, name, comp, front, length, geometric, items, warnings):
    """Record one component's mass: an <override> wins over the
    geometry, and a component the file does not describe is reported
    by whoever built the geometry."""
    override = _override(comp)
    if override is not None:
        mass_kg, cg, covers = override
        if cg is None:
            cg = geometric[1] if geometric else length / 2.0
        items.append(MassItem(kind, name, mass_kg, front + cg))
        if covers:
            warnings.append("override on '%s' covers its subcomponents; "
                            "only the component's own mass was replaced"
                            % name)
        return
    if geometric is None or geometric[0] <= 0.0:
        return
    items.append(MassItem(kind, name, geometric[0], front + geometric[1]))


def _shell(comp, length, radius, kind, name, warnings):
    """(mass, cg offset) of a hollow cylinder, solid when filled."""
    if not radius or radius <= 0.0:
        warnings.append("%s '%s' has no radius; not counted"
                        % (kind.lower(), name))
        return None
    material = _material(comp)
    if material is None:
        warnings.append("%s '%s' has no material density; not counted"
                        % (kind.lower(), name))
        return None
    density, surface = material
    if surface:
        return masslib.tube(length, radius, density, 0.0, True)
    if _filled(comp):
        return masslib.tube(length, radius, density)
    element = comp.find("thickness")
    if element is None:
        warnings.append("%s '%s' has no <thickness>; not counted"
                        % (kind.lower(), name))
        return None
    thickness = _auto_num(comp, "thickness", 0.0)
    if thickness <= 0.0:
        return 0.0, 0.0        # a stated zero wall holds no material
    return masslib.tube(length, radius, density, thickness)


def _walk_mass(comps, cursor, radius, wall, items, warnings, found):
    """Walk one stage level nose-first (cursor, radius and wall in
    metres), counting body components and everything they contain.
    Returns the new (cursor, radius, wall)."""
    for comp in comps:
        tag = comp.tag
        length = _num(comp, "length")
        subs = comp.find("subcomponents")
        if tag == "nosecone":
            base = _auto_num(comp, "aftradius", radius)
            name = _text(comp, "name", "nose cone")
            material = _material(comp)
            thickness = _auto_num(comp, "thickness", 0.0)
            geometric = None
            if material is None:
                warnings.append("nose cone '%s' has no material density; "
                                "not counted" % name)
            elif base and base > 0.0:
                geometric = masslib.nose(
                    _text(comp, "shape", "ogive"),
                    _num(comp, "shapeparameter"), length, base,
                    material[0], thickness, _filled(comp), material[1])
            _emit("NoseCone", name, comp, cursor, length, geometric,
                  items, warnings)
            if subs is not None:
                _inner_mass(subs, comp, cursor, length, base, thickness,
                            items, warnings, found)
            _collect_mounts(comp, cursor, length, found)
            cursor += length
            radius = base or radius
            wall = thickness
        elif tag == "bodytube":
            dia = _auto_num(comp, "radius", radius)
            name = _text(comp, "name", "body tube")
            thickness = _auto_num(comp, "thickness", 0.0)
            _emit("BodyTube", name, comp, cursor, length,
                  _shell(comp, length, dia, "BodyTube", name, warnings),
                  items, warnings)
            if subs is not None:
                _inner_mass(subs, comp, cursor, length, dia, thickness,
                            items, warnings, found)
            _collect_mounts(comp, cursor, length, found)
            cursor += length
            radius = dia or radius
            wall = thickness
        elif tag == "transition":
            front = _auto_num(comp, "foreradius", radius)
            rear = _auto_num(comp, "aftradius", front)
            name = _text(comp, "name", "transition")
            material = _material(comp)
            thickness = _auto_num(comp, "thickness", 0.0)
            geometric = None
            if material is None:
                warnings.append("transition '%s' has no material density; "
                                "not counted" % name)
            elif not front or not rear:
                warnings.append("transition '%s' has no radius; not "
                                "counted" % name)
            else:
                geometric = masslib.transition(
                    length, front, rear, material[0], thickness,
                    _filled(comp), material[1])
            _emit("Transition", name, comp, cursor, length, geometric,
                  items, warnings)
            if subs is not None:
                _inner_mass(subs, comp, cursor, length, front, thickness,
                            items, warnings, found)
            _collect_mounts(comp, cursor, length, found)
            cursor += length
            radius = rear or radius
            wall = thickness
        else:
            _inner_mass([comp], None, 0.0, 0.0, None, 0.0,
                        items, warnings, found)
    return cursor, radius, wall


def _fin_planform(comp):
    """(area m^2, cg m from the root LE, thickness m, count, root
    chord m) of a fin set, measured on the file's own outline."""
    count = int(_num(comp, "fincount", _num(comp, "instancecount", 3)) or 3)
    thickness = _num(comp, "thickness")
    if comp.tag in ("trapezoidfinset", "trapezfinset"):
        root = _num(comp, "rootchord")
        tip = _num(comp, "tipchord")
        sweep = _num(comp, "sweep")
        span = _num(comp, "height")
        points = [(0.0, 0.0), (root, 0.0), (sweep + tip, span),
                  (sweep, span)]
    else:
        try:
            points = [(float(p.get("x")), float(p.get("y")))
                      for p in comp.find("finpoints")]
        except (TypeError, ValueError):
            return None
        if len(points) < 3:
            return None
        root = max(p[0] for p in points) - min(p[0] for p in points)
    area, cg = masslib.polygon(points)
    if area <= 0.0 or root <= 0.0:
        return None
    lead = min(p[0] for p in points)
    return area, cg - lead, thickness, count, root


def _fin_mass(comp, parent_front, parent_length, items, warnings):
    """A fin set costs planform area x thickness x count of material."""
    name = _text(comp, "name", "fin set")
    planform = _fin_planform(comp)
    if planform is None:
        warnings.append("fin set '%s' has no usable outline; not counted"
                        % name)
        return
    area, cg, thickness, count, root = planform
    position = _absolute_front(comp, parent_front, parent_length, root)
    if position is None:
        position = parent_front + parent_length - root
    if position < 0.0:
        position = 0.0
    geometric = None
    material = _material(comp)
    if material is None:
        warnings.append("fin set '%s' has no material density; not counted"
                        % name)
    elif material[1]:
        geometric = masslib.fin_set(area, cg, thickness, count, material[0],
                                    surface=True)
    elif thickness <= 0.0:
        warnings.append("fin set '%s' has no <thickness>; not counted"
                        % name)
    else:
        geometric = masslib.fin_set(area, cg, thickness, count, material[0])
    _emit("Fins", name, comp, position, root, geometric, items, warnings)


def _inner_radius(comp, parent_radius, parent_wall):
    """The outer radius of a component mounted inside a body: its own
    <radius> / <outerradius>, or OpenRocket's "auto", which means the
    parent's inner surface (a coupler is fitted inside the tube)."""
    value = (_auto_num(comp, "outerradius", None)
             or _auto_num(comp, "radius", None))
    if value:
        return value
    if parent_radius and parent_radius > 0.0:
        inner = parent_radius - max(0.0, parent_wall or 0.0)
        return inner if inner > 0.0 else parent_radius
    return None


def _sibling_radius(parent, front, length, parent_front, parent_length,
                    parent_radius, parent_wall, outer_radius):
    """The bore a centering ring is fitted around, as OpenRocket
    computes it (CenteringRing.getInnerRadius): the widest inner tube
    that axially overlaps the ring, clamped to the ring's own radius.
    No such tube means a solid ring."""
    if parent is None:
        return None
    subs = parent.find("subcomponents")
    if subs is None:
        return None
    bore = 0.0
    for comp in subs:
        if comp.tag != "innertube":
            continue
        value = _inner_radius(comp, parent_radius, parent_wall)
        if not value:
            continue
        tube_length = _num(comp, "length")
        tube_front = _absolute_front(comp, parent_front, parent_length,
                                    tube_length)
        if tube_front is None:
            tube_front = parent_front + parent_length - tube_length
        if front < tube_front + tube_length and tube_front < front + length:
            bore = max(bore, value)
    if bore <= 0.0:
        return None
    return min(bore, outer_radius)


def _collect_mounts(comp, front, length, found):
    """Record a component's motor mount: its configid (the handle
    pre-1.10 motor references use) and the motors sitting in it."""
    configid = comp.get("configid")
    if configid:
        found["mounts"][configid] = (front, length)
    mount = comp.find("motormount")
    if mount is not None:
        found["motors"].extend(_motors_in(mount, front, length))


def _motors_in(mount, front, length):
    """[(designation, centre m, configid)] for the motors a mount
    holds. OpenRocket seats a motor so that its rear end sits at the
    mount's rear end plus its <overhang> (BodyTube/InnerTube
    getMotorPosition = length - motor.length + overhang), so a motor
    longer than the mount reaches forward past the mount's front. The
    only floor is the nose tip: OpenRocket would place such a motor
    ahead of the rocket itself."""
    motors = []
    overhang = _num(mount, "overhang", 0.0)
    for motor in mount.findall("motor"):
        designation = _text(motor, "designation")
        if not designation:
            continue
        motor_length = _num(motor, "length", 0.0)
        if motor_length > 0.0:
            motor_front = front + length + overhang - motor_length
            if motor_front < 0.0:
                motor_front = 0.0
            centre = motor_front + motor_length / 2.0
        else:
            centre = front + length / 2.0
        motors.append((designation, max(0.0, centre),
                       motor.get("configid") or ""))
    return motors


def _inner_mass(comps, parent, parent_front, parent_length, parent_radius,
                parent_wall, items, warnings, found):
    """Everything mounted inside a body component: fins, inner tubes,
    rings, bulkheads, mass components, recovery hardware. parent is the
    owning element (None at stage level); its radius and wall resolve
    OpenRocket's "auto" dimensions."""
    for comp in comps:
        tag = comp.tag
        length = _num(comp, "length")
        front = parent_front
        radius = parent_radius
        wall = parent_wall
        if tag in FIN_TAGS:
            _fin_mass(comp, parent_front, parent_length, items, warnings)
        else:
            front = _absolute_front(comp, parent_front, parent_length, length)
            if front is None:
                if parent_length <= 0.0 and tag not in SKIP_WARN:
                    warnings.append("component '%s' (%s) has no position; "
                                    "counted at the nose tip"
                                    % (_text(comp, "name", tag), tag))
                front = parent_front + parent_length - length
            if front < 0.0:
                front = 0.0
            _collect_mounts(comp, front, length, found)
            name = _text(comp, "name", tag)
            radius = _inner_radius(comp, parent_radius, parent_wall)
            wall = _auto_num(comp, "thickness", 0.0)
            if tag == "masscomponent":
                mass_kg = _num(comp, "mass", 0.0)
                if mass_kg <= 0.0:
                    warnings.append("mass component '%s' has no <mass>; "
                                    "not counted" % name)
                else:
                    items.append(MassItem("MassComponent", name, mass_kg,
                                          front + length / 2.0))
            elif tag == "centeringring":
                material = _material(comp)
                inner = _auto_num(comp, "innerradius", None)
                geometric = None
                if material is None:
                    warnings.append("centering ring '%s' has no material "
                                    "density; not counted" % name)
                elif not radius:
                    warnings.append("centering ring '%s' has no radius; "
                                    "not counted" % name)
                else:
                    if inner is None:
                        bore = _sibling_radius(
                            parent, front, length, parent_front,
                            parent_length, parent_radius, parent_wall,
                            radius)
                        if bore is None:
                            warnings.append(
                                "centering ring '%s' has an auto inner "
                                "radius with no inner tube spanning it; "
                                "counted as a solid ring" % name)
                            inner = 0.0
                        else:
                            inner = bore
                    geometric = masslib.ring(length, radius,
                                             min(inner, radius), material[0],
                                             material[1])
                _emit("CenteringRing", name, comp, front, length, geometric,
                      items, warnings)
            elif tag == "bulkhead":
                # a solid disk of the given thickness
                material = _material(comp)
                geometric = None
                if material is None:
                    warnings.append("bulkhead '%s' has no material density; "
                                    "not counted" % name)
                elif not radius:
                    warnings.append("bulkhead '%s' has no radius; not "
                                    "counted" % name)
                else:
                    geometric = masslib.tube(length, radius, material[0])
                _emit("Bulkhead", name, comp, front, length, geometric,
                      items, warnings)
            elif tag in _SHELL_TAGS:
                _emit("InnerPart", name, comp, front, length,
                      _shell(comp, length, radius, tag.title(), name,
                             warnings),
                      items, warnings)
            elif tag in _POINT_TAGS:
                _point_mass(comp, tag, name, front, length, items, warnings)
            else:
                # any other component counts when the file states its
                # mass outright, and is named when it does not
                material = _material(comp)
                geometric = None
                if material is not None and length > 0.0:
                    geometric = _shell(comp, length, radius, tag.title(),
                                       name, warnings)
                if _override(comp) is None and geometric is None:
                    warnings.append("component '%s' (%s) has no mass data; "
                                    "not counted" % (name, tag))
                _emit(tag.title(), name, comp, front, length, geometric,
                      items, warnings)
        subs = comp.find("subcomponents")
        if subs is not None:
            _inner_mass(subs, comp, front, length, radius, wall,
                        items, warnings, found)


def _parachute_mass(comp):
    """(mass, cg offset) of a parachute from its own data: the canopy
    plus the shroud lines, exactly as OpenRocket weighs it
    (RecoveryDevice.getComponentMass() = getArea() * surface density,
    Parachute.getComponentMass() adds count * length * line density).
    The canopy area is the flat disc OpenRocket reports, not a
    hemisphere; a weighed chute carries an override."""
    mass = 0.0
    diameter = _num(comp, "diameter", 0.0)
    material = _material(comp)
    if diameter > 0.0 and material is not None and material[1]:
        radius = diameter / 2.0
        mass += math.pi * radius * radius * material[0]
    lines = _num(comp, "linecount", 0.0)
    line_length = _num(comp, "linelength", 0.0)
    element = comp.find("linematerial")
    line_density = 0.0
    if element is not None:
        try:
            line_density = float(element.get("density"))
        except (TypeError, ValueError):
            line_density = 0.0
    if lines > 0.0 and line_length > 0.0 and line_density > 0.0:
        mass += lines * line_length * line_density
    if mass <= 0.0:
        return None
    packed = _num(comp, "packedlength", 0.0)
    return mass, packed / 2.0


def _point_mass(comp, tag, name, front, length, items, warnings):
    """Recovery hardware: a parachute from its canopy and lines, or an
    explicit mass (any other recovery part, like a shock cord, has no
    dimensions to weigh)."""
    geometric = _parachute_mass(comp) if tag == "parachute" else None
    if geometric is None:
        mass_kg = _num(comp, "mass", 0.0)
        if mass_kg > 0.0:
            geometric = (mass_kg, length / 2.0)
    if _override(comp) is None and geometric is None:
        warnings.append("%s '%s' has no mass or override; not counted"
                        % (tag, name))
    _emit(tag.title(), name, comp, front, length, geometric, items, warnings)


def _default_configuration(root):
    """The configid of the motor configuration a simulation flies: the
    one marked default, else the first one."""
    first = ""
    for element in root.iter("motorconfiguration"):
        configid = element.get("configid") or ""
        if (element.get("default") or "").lower() == "true":
            return configid
        if not first:
            first = configid
    return first


def _mounted_motors(root, found, warnings):
    """[(designation, mount centre m)] of the motors the design mounts.

    OpenRocket 1.10 (24.12) keeps them in the component tree, inside
    the mount's <motormount>; older formats kept them in
    <motorconfiguration> and referenced the mount's configid. Motors of
    the other motor configurations are ignored. A .ork names a motor
    but carries no motor mass - that lives in the .eng data - so only
    the identity and the place are read here.

    A design may mount several (the team's hybrid models each
    propellant tank as one), so they are all returned: the consumer
    weighs them with its own data."""
    config = _default_configuration(root)
    motors = []
    for designation, centre, configid in found["motors"]:
        if config and configid and configid != config:
            continue
        motors.append((designation, centre))
    if motors:
        return motors
    # pre-1.10: <motorconfiguration><stage><motor mount="configid">
    for element in root.iter("motor"):
        designation = _text(element, "designation")
        if not designation:
            continue
        frame = found["mounts"].get(element.get("mount") or "")
        if frame is None:
            warnings.append("motor '%s' is mounted in a component this "
                            "import cannot place; its mass is not included"
                            % designation)
            continue
        front, length = frame
        motors.append((designation, front + length / 2.0))
    return motors


def _build(root, stage, nozzle_exit_dia=None):
    rocket = root.find("rocket")
    if rocket is None:
        raise ValueError("not an OpenRocket document (no rocket element)")
    stages = rocket.findall("./subcomponents/stage")
    if not stages:
        raise ValueError("OpenRocket document has no stages")
    if stage < 0 or stage >= len(stages):
        raise ValueError("stage %d not in document (%d stages)"
                         % (stage, len(stages)))
    warnings = []
    if len(stages) > 1:
        warnings.append("multi-stage design: stages 0..%d stacked; OR "
                        "stage order is assumed nose-first (sustainer "
                        "first) - verify against the design" % stage)
    parts = []
    body = _Body()
    cursor = 0.0
    finish = "optimum"
    items = []
    found = {"mounts": {}, "motors": []}
    mass_cursor = 0.0
    mass_radius = None
    mass_wall = 0.0
    for s in range(stage + 1):
        subs = stages[s].find("subcomponents")
        if subs is None:
            continue
        cursor, finish = _walk(subs, cursor, body, parts, warnings, finish)
        mass_cursor, mass_radius, mass_wall = _walk_mass(
            subs, mass_cursor, mass_radius, mass_wall, items, warnings,
            found)
    airframe_kg, airframe_cg_m = summarize(items)
    if parts and not items:
        warnings.append("no component mass could be read: the design "
                        "carries no material densities (OpenRocket 22.02+ "
                        "writes them); the airframe weight is unknown")
    motors = _mounted_motors(root, found, warnings)
    model = RocketModel(parts)
    roughness = FINISH_ROUGHNESS.get((finish or "").lower())
    if roughness is None:
        warnings.append("unknown finish '%s'; roughness left at 0"
                        % finish)
        roughness = 0.0
    model.roughness = roughness
    model.ork_warnings = warnings
    model.mass_items = items
    model.airframe_mass_lb = airframe_kg * KG_TO_LB
    model.airframe_cg_in = airframe_cg_m * IN_PER_M
    model.mounted_motors = [(designation, centre * IN_PER_M)
                            for designation, centre in motors]
    if nozzle_exit_dia is not None:
        # nozzle EXIT diameter (inches), the power-on base-drag scale.
        # OpenRocket has no source for it, so the consumer supplies it
        # here.
        model.boattail_rear_dia = float(nozzle_exit_dia)
    return model


def load_ork(source: Union[str, PathLike[str]], stage: int = 0,
             nozzle_exit_dia: Optional[float] = None) -> RocketModel:
    """Load an OpenRocket .ork file (zip container or plain XML) into a
    RocketModel. stage 0 = the first (sustainer) stage; stage n loads
    stages 0..n stacked. nozzle_exit_dia, when given, is the nozzle
    EXIT diameter in inches (boattail_rear_dia, the power-on base-drag
    scale): OpenRocket designs carry no nozzle data, so this is how a
    consumer sets it; without it the model keeps boattail_rear_dia =
    None (base-drag scale = base diameter)."""
    with open(source, "rb") as fh:
        return load_ork_bytes(fh.read(), stage, nozzle_exit_dia)


def load_ork_string(text: str, stage: int = 0,
                    nozzle_exit_dia: Optional[float] = None) -> RocketModel:
    """load_ork on a plain-XML document string."""
    return load_ork_bytes(text.encode("utf-8"), stage,
                          nozzle_exit_dia)


def load_ork_bytes(data: bytes, stage: int = 0,
                   nozzle_exit_dia: Optional[float] = None) -> RocketModel:
    if zipfile.is_zipfile(io.BytesIO(data)):
        with zipfile.ZipFile(io.BytesIO(data)) as z:
            names = z.namelist()
            entry = "rocket.ork" if "rocket.ork" in names else names[0]
            data = z.read(entry)
    root = ET.fromstring(data)
    if root.tag != "openrocket":
        raise ValueError("not an OpenRocket document (root element %r)"
                         % root.tag)
    return _build(root, stage, nozzle_exit_dia)
