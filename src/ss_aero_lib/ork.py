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
                   points fitted to RASAero's trapezoid by the bounding
                   convention used by the team's ork2cdx1 converter
                   (root chord = x extent, span = max y, sweep = tip
                   LE x - root LE x, tip chord = tip x extent)
  launchlug     -> Part(kind="LaunchLug", dia_front = outer dia)
  railbutton    -> Part(kind="RailGuide") approximation (warning)
  mass components, parachutes, couplers, inner tubes, bulkheads,
  motor mounts  -> skipped (no aerodynamic effect; mass is the
                   consumer's job)
  podset / boosterset / tubefinset -> skipped with a warning (external
                   aero the RASAero model cannot represent)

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
import xml.etree.ElementTree as ET
import zipfile
from os import PathLike
from typing import Optional, Union

from .aero import RocketModel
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

# OpenRocket fin cross-section -> engine cross-section. The engine has
# no airfoil section; Rounded is the closest physical approximation
# (same choice as the team's ork2cdx1 converter).
FIN_SECTIONS = {
    "square": "Square",
    "rounded": "Rounded",
    "airfoil": "Rounded",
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
    (OpenRocket stage-level components stack sequentially)."""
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
        return parent_front + parent_length - value - length
    if ptype == "absolute":
        return value
    return parent_front + value    # top / tip


def _fin_fit(elem, warnings):
    """Fit a fin set to RASAero's trapezoid (bounding convention,
    meters). Returns (count, root, tip, sweep, span, thickness,
    section)."""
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
    xs = [p[0] for p in pts]
    span = max(p[1] for p in pts)
    tip_pts = [p for p in pts if abs(p[1] - span) < 1e-9]
    tip_le = min(p[0] for p in tip_pts)
    tip_te = max(p[0] for p in tip_pts)
    root = max(xs) - min(xs)
    # a clean 4-point trapezoid matches the fit exactly; warn otherwise
    if not (len(pts) == 4 and len(tip_pts) == 2
            and min(root, span, tip_te - tip_le) > 0.0
            and abs(xs[0] - min(xs)) < 1e-9
            and abs(xs[-1] - xs[0] - (tip_te - tip_le) - 0.0) < 1e-9):
        warnings.append("freeform fin '%s' approximated by its bounding "
                        "trapezoid" % _text(elem, "name", "fin set"))
    return (count, root, tip_te - tip_le, tip_le - min(xs), span,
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
    for s in range(stage + 1):
        subs = stages[s].find("subcomponents")
        if subs is None:
            continue
        cursor, finish = _walk(subs, cursor, body, parts, warnings, finish)
    model = RocketModel(parts)
    roughness = FINISH_ROUGHNESS.get((finish or "").lower())
    if roughness is None:
        warnings.append("unknown finish '%s'; roughness left at 0"
                        % finish)
        roughness = 0.0
    model.roughness = roughness
    model.ork_warnings = warnings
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
