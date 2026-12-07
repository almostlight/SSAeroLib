"""Document -> model loader: RASAero II .ras XML files -> RocketModel.

XML schema (per part, inside RocketDesign; all lengths in inches):
  NoseCone: Length, Diameter (base), Shape, BluntRadius, PowerLaw,
            Location (never read - nose is always at station 0)
  BodyTube: Length, Diameter, Location, LaunchLugDiameter,
            LaunchShoeArea, RailGuideDiameter, RailGuideHeight,
            Fin, Protuberance, BoattailLength/BoattailRearDiameter/
            BoattailOffset/Overhang (drawing-only: NOT used by the
            aero loader)
  Transition: Length, Diameter (REAR dia), FrontDiameter, Location.
            NOTE: FrontDiameter is absent from app-written files,
            so they load with front = 0 (-> always the Expansion
            branch). Replicated.
  BoatTail: Length, Diameter (front), RearDiameter, Location, Fin
  FinCan:   Length, Diameter (outer), InsideDiameter, ShoulderLength
            (the shoulder/offset), Location, Fin, Protuberance,
            LaunchLug/LaunchShoe (RailGuide* elements alias the
            InsideDiameter/ShoulderLength fields - same values the
            writer wrote there, harmless)
  Booster:  Length, Diameter (outer), InsideDiameter, ShoulderLength,
            Location, Fin, Protuberance, LaunchShoeArea,
            NozzleDiameter/Boattail* (unused by the aero loader)
  Fin:      Count, Chord (root), TipChord, Span, SweepDistance,
            Thickness, LERadius, Location (from the AFT end of the
            parent part, forward), AirfoilSection, FX1, FX3.
            The .ras format never stores the fin LE/TE body
            diameters -> loaded fins are always treated as
            straight-body fins.
  Protuberance: StreamlinedNoBaseDrag (dia), StreamlinedWithBaseDrag
            (dia), InclinedPlate1Angle, InclinedPlate1FrontalArea,
            InclinedPlate2Angle, InclinedPlate2FrontalArea

Part kind mapping:
  NoseCone  -> "NoseCone"   (dia_front = BASE dia)
  BodyTube  -> "BodyTube"
  Transition front < rear -> "Expansion"
  Transition else          -> "Reducer"
  BoatTail  -> "Reducer"   (the loader never produces kind
              "BoatTail")
  FinCan    -> Expansion + shortened BodyTube
  Booster   -> (shoulder Expansion) + BodyTube
  Fin       -> "Fins"      (dia_rear = LE dia, dia_front = TE dia,
              sweep 0 -> 0.01 clamp)

Model option wiring (per stage):
  SurfaceFinish -> roughness
  barrowman     -> viscous_crossflow
  turbulence    -> forced_turbulent
  NozzleDiameter-> boattail_rear_dia (the base-drag scale diameter =
                  nozzle EXIT diameter; base drag scales with
                  (a2/base_dia)^2)

The stage NozzleDiameter comes from the first Simulation record:
stage 0 ("S") <- SustainerNozzleDiameter (if any simulations),
stage k >= 1 (the k-th "B" stage) <- Booster{k}NozzleDiameter with
NO gating on the total Booster count. Any other value keeps 0
(no base drag).

Deliberate quirks kept (behaviour-matched):
  - FinCan/BoatTail do not advance the running length used for fin
    x stations; BodyTube/Transition/Booster do.
  - Booster fin parts are added UNCONDITIONALLY (no count guard),
    AFTER the protuberances; a Booster with no fins still gets a
    count-0 Fins part as the LAST part (which is what the boattail
    wave-drag scaling sees: it reads the LAST part's rear dia).
  - Launch lugs / rail guides are never added for FinCan or Booster
    parts: the XML readers never populate the fields the guards
    check, so the guards are always false.
  - Part order within a stage is exact (the boattail wave-drag
    scaling reads the LAST part's rear dia).
"""

import re
import xml.etree.ElementTree as ET
from os import PathLike
from typing import IO, Any, Optional, Union

from .aero import RocketModel
from .parts import FinSet, Part

# surface finish combo text -> roughness, ft
SURFACE_ROUGHNESS = {
    "Smooth (Zero Roughness)": 0.0,
    "Polished": 5e-05,
    "Sheet Metal": 0.00016,
    "Smooth Paint": 0.00025,
    "Camouflage Paint": 0.0004,
    "Rough Camouflage Paint": 0.0012,
    "Galvanized Metal": 0.006,
    "Cast Iron (Very Rough)": 0.01,
}

_NUM_RE = re.compile(r"^[+-]?(?:\d+\.?\d*|\.\d+)(?:[eE][+-]?\d+)?")


def _val(text):
    """Locale-tolerant value parse: ',' -> '.', parses the leading
    numeric prefix, returns 0.0 for missing/unparseable text."""
    if text is None:
        return 0.0
    s = text.strip()
    if "," in s:
        s = s.replace(",", ".")
    m = _NUM_RE.match(s)
    return float(m.group(0)) if m else 0.0


def _bool(text):
    """Conversions.ToBoolean: 'True'/'False' (any case) or non-zero."""
    if text is None:
        return False
    s = text.strip().lower()
    if s == "true":
        return True
    if s == "false":
        return False
    return _val(s) != 0.0


def _zero_fin():
    """An all-zero fin dict (no Fin element: fields default to 0/"")."""
    return {"count": 0, "root": 0.0, "tip": 0.0, "span": 0.0, "sweep": 0.0,
            "thickness": 0.0, "le_radius": 0.0, "location": 0.0,
            "xsec": "", "fx1": 0.0, "fx3": 0.0,
            "le_dia": 0.0, "te_dia": 0.0}


def _read_fin(elem):
    """ExtractFins (au.a / ai.a struct). LE/TE dias (l/m) are never in
    the XML and stay 0."""
    fin = _zero_fin()
    for c in elem:
        n = c.tag
        if n == "Count":
            fin["count"] = int(_val(c.text))
        elif n == "Chord":
            fin["root"] = _val(c.text)
        elif n == "Span":
            fin["span"] = _val(c.text)
        elif n == "SweepDistance":
            fin["sweep"] = _val(c.text)
        elif n == "TipChord":
            fin["tip"] = _val(c.text)
        elif n == "Thickness":
            fin["thickness"] = _val(c.text)
        elif n == "LERadius":
            fin["le_radius"] = _val(c.text)
        elif n == "Location":
            fin["location"] = _val(c.text)
        elif n == "AirfoilSection":
            fin["xsec"] = c.text or ""
        elif n == "FX1":
            fin["fx1"] = _val(c.text)
        elif n == "FX3":
            fin["fx3"] = _val(c.text)
    return fin


def _read_prot(elem):
    """ExtractProtuberance (au.b struct)."""
    return {"a": _val_of(elem, "StreamlinedNoBaseDrag"),
            "b": _val_of(elem, "StreamlinedWithBaseDrag"),
            "c": _val_of(elem, "InclinedPlate1Angle"),
            "d": _val_of(elem, "InclinedPlate1FrontalArea"),
            "e": _val_of(elem, "InclinedPlate2Angle"),
            "f": _val_of(elem, "InclinedPlate2FrontalArea")}


def _val_of(elem, tag):
    child = elem.find(tag)
    return _val(child.text) if child is not None else 0.0


def _read_part(elem):
    """One RocketDesign child -> field dict (children processed in
    document order, later elements overwrite earlier ones)."""
    tag = elem.tag
    d = {"tag": tag, "length": 0.0, "dia": 0.0, "x": 0.0,
         "fin": None, "prot": None,
         "shape": "", "blunt": 0.0, "power": 0.0,
         "front": 0.0, "rear": 0.0,
         "inside": 0.0, "offset": 0.0, "shoulder": 0.0,
         "lug_dia": 0.0, "shoe_area": 0.0,
         "rail_dia": 0.0, "rail_height": 0.0, "overhang": 0.0}
    for c in elem:
        n = c.tag
        if tag == "NoseCone":
            # ExtractNC
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["dia"] = _val(c.text)
            elif n == "Shape":
                s = c.text or ""
                if s == "Ogive":
                    s = "Tangent Ogive"
                elif s == "Conic":
                    s = "Conical"
                d["shape"] = s
            elif n == "BluntRadius":
                d["blunt"] = _val(c.text)
            elif n == "PowerLaw":
                d["power"] = _val(c.text)
        elif tag == "BodyTube":
            # Boattail*/PartType/Color are drawing/UI only - the aero
            # loader never reads them. Overhang is used by the fin
            # TE dia pass.
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["dia"] = _val(c.text)
            elif n == "Overhang":
                d["overhang"] = _val(c.text)
            elif n == "RailGuideDiameter":
                d["rail_dia"] = _val(c.text)
            elif n == "RailGuideHeight":
                d["rail_height"] = _val(c.text)
            elif n == "LaunchLugDiameter":
                d["lug_dia"] = _val(c.text)
            elif n == "LaunchShoeArea":
                d["shoe_area"] = _val(c.text)
            elif n == "Location":
                d["x"] = _val(c.text)
            elif n == "Fin":
                d["fin"] = _read_fin(c)
            elif n == "Protuberance":
                d["prot"] = _read_prot(c)
        elif tag == "FinCan":
            # "RailGuideDiameter" aliases InsideDiameter,
            # "RailGuideHeight"/"ShoulderLength" alias the offset -
            # the writer wrote the same values there
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["dia"] = _val(c.text)
            elif n in ("InsideDiameter", "RailGuideDiameter"):
                d["inside"] = _val(c.text)
            elif n in ("RailGuideHeight", "ShoulderLength"):
                d["offset"] = _val(c.text)
            elif n == "LaunchLugDiameter":
                d["lug_dia"] = _val(c.text)
            elif n == "LaunchShoeArea":
                d["shoe_area"] = _val(c.text)
            elif n == "Location":
                d["x"] = _val(c.text)
            elif n == "Fin":
                d["fin"] = _read_fin(c)
            elif n == "Protuberance":
                d["prot"] = _read_prot(c)
        elif tag == "Booster":
            # "RailGuideDiameter" aliases InsideDiameter,
            # "RailGuideHeight"/"ShoulderLength" alias the shoulder;
            # "LaunchLugDiameter"/"NozzleDiameter" land in a field
            # the aero loader never reads (the launch-lug guard
            # checks it and is always false).
            # NOTE: the fin dict ALWAYS exists (all-zero when the
            # file has no Fin element), and the Booster branch adds
            # the fin part unconditionally.
            if d["fin"] is None:
                d["fin"] = _zero_fin()
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["dia"] = _val(c.text)
            elif n == "InsideDiameter":
                # CDX1 v2 files carry the REAL InsideDiameter here and
                # a real (often 0) RailGuideDiameter in its own element;
                # the dedicated element wins over the alias (in
                # writer-written .ras files both hold the same value,
                # so the order there is unobservable).
                d["inside"] = _val(c.text)
                d["inside_set"] = True
            elif n == "RailGuideDiameter":
                d["inside_rail"] = _val(c.text)
            elif n == "ShoulderLength":
                d["shoulder"] = _val(c.text)
                d["shoulder_set"] = True
            elif n == "RailGuideHeight":
                d["shoulder_rail"] = _val(c.text)
            elif n == "LaunchShoeArea":
                d["shoe_area"] = _val(c.text)
            elif n == "Location":
                d["x"] = _val(c.text)
            elif n == "Fin":
                d["fin"] = _read_fin(c)
            elif n == "Protuberance":
                d["prot"] = _read_prot(c)
        elif tag == "BoatTail":
            # ExtractBoat
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["front"] = _val(c.text)
            elif n == "RearDiameter":
                d["rear"] = _val(c.text)
            elif n == "Location":
                d["x"] = _val(c.text)
            elif n == "Fin":
                d["fin"] = _read_fin(c)
        elif tag == "Transition":
            # ExtractTrans: "Diameter" -> a8.b (REAR), "FrontDiameter"
            # -> a8.a (front; never written by the app's own writer)
            if n == "Length":
                d["length"] = _val(c.text)
            elif n == "Diameter":
                d["rear"] = _val(c.text)
            elif n == "FrontDiameter":
                d["front"] = _val(c.text)
            elif n == "Location":
                d["x"] = _val(c.text)
    # alias fallbacks: the dedicated element wins when present
    # (see the Booster branch above); the aliased value only fills
    # the field when the file has no dedicated element.
    if not d.get("inside_set") and d.get("inside_rail") is not None:
        d["inside"] = d["inside_rail"]
    if not d.get("shoulder_set") and d.get("shoulder_rail") is not None:
        d["shoulder"] = d["shoulder_rail"]
    return d


def _ui_fin_dias(part_dicts):
    """The fin leading/trailing-edge body diameters are recomputed
    from the design geometry before every run; they are never
    stored in the .ras XML. The loader runs this pass
    over the FULL design list, in document order (the BodyTube
    overhang scan crosses stage boundaries)."""
    for i, d in enumerate(part_dicts):
        tag = d["tag"]
        if tag == "BodyTube":
            if d["fin"] and d["fin"]["root"] > 0.0:    # au.k()
                _ui_fin_dias_one(part_dicts, i)
        elif tag in ("BoatTail", "FinCan", "Booster"):
            _ui_fin_dias_one(part_dicts, i)


def _ui_fin_dias_one(part_dicts, i):
    """The per-part pass of the fin LE/TE dia derivation (see
    _ui_fin_dias): tube/can/booster diameter vs. boattail length,
    plus the Overhang for the fin TE dia."""
    d = part_dicts[i]
    tag = d["tag"]
    if tag == "BodyTube":
        fin = d["fin"]
        fin["le_dia"] = fin["te_dia"] = d["dia"]    # au.f.l = au.f.m = au.h()
        if d["overhang"] > 0.0:                     # au.q()
            num3 = 0.0
            flag = False
            for j in range(i + 1, len(part_dicts)):
                e = part_dicts[j]
                if e["tag"] == "BodyTube":
                    num3 += e["length"]             # num3 += au2.p()
                    if num3 > d["overhang"]:
                        flag = True                 # au.k = 0: drawing only
                elif e["tag"] == "BoatTail":
                    # au.k/au.i/au.j are drawing fields (skipped)
                    num4 = (e["front"] - e["rear"]) / e["length"]
                    fin["te_dia"] = e["front"] - num4 * d["overhang"]
                elif e["tag"] == "Transition":
                    flag = True
                if flag:
                    break
    elif tag == "BoatTail":
        fin = d["fin"]
        if fin is not None:      # ai.e always exists; unused when None
            num6 = (d["front"] - d["rear"]) / d["length"]
            num7 = d["length"] - fin["location"]    # ai2.p() - ai2.e.e
            num8 = fin["root"] + num7               # ai2.e.a + num7
            fin["le_dia"] = d["front"] - num6 * num7
            fin["te_dia"] = d["front"] - num6 * num8
    elif tag == "FinCan":
        fin = d["fin"]
        if fin is not None:
            fin["le_dia"] = fin["te_dia"] = d["dia"]    # a3.h()
    else:  # Booster
        fin = d["fin"]
        if fin is not None:      # a2.f always exists (reader zero-fills)
            fin["le_dia"] = fin["te_dia"] = d["dia"]


def _fin_part(fin, x_station):
    """Fin dict -> Fins part: x station, LE dia, TE dia, sweep
    clamped 0 -> 0.01, location."""
    sweep = fin["sweep"]
    if sweep == 0.0:
        sweep = 0.01
    return Part(
        kind="Fins", x_station=x_station, length=0.0,
        dia_rear=fin["le_dia"], dia_front=fin["te_dia"],
        fins=FinSet(count=fin["count"], root_chord=fin["root"],
                    tip_chord=fin["tip"], sweep_dist=sweep,
                    span=fin["span"], cross_section=fin["xsec"],
                    fx1=fin["fx1"], fx3=fin["fx3"],
                    thickness=fin["thickness"],
                    le_radius=fin["le_radius"],
                    location=fin["location"]))


def _add_protuberances(parts, d):
    """at / am / plate parts (au.o/m/f/i guards), in a6 order."""
    p = d["prot"]
    if p is None:
        return
    if p["a"] > 0.0:
        parts.append(Part(kind="Streamlined_No_Base_Drag",
                          area_a4=p["a"]))
    if p["b"] > 0.0:
        parts.append(Part(kind="Streamlined_With_Base_Drag",
                          area_a5=p["b"]))
    if p["d"] > 0.0:
        parts.append(Part(kind="Plate", angle_deg=p["c"], area=p["d"]))
    if p["f"] > 0.0:
        parts.append(Part(kind="Plate", angle_deg=p["e"], area=p["f"]))


def _build_stage(part_dicts):
    """Document parts -> model parts, in the document's exact part
    order."""
    parts = []
    num = 0.0            # running length (float local `num` in a6)
    for d in part_dicts:
        tag = d["tag"]
        if tag == "NoseCone":
            # nose: x stays 0 (nose is always at station 0)
            parts.append(Part(kind="NoseCone", x_station=0.0,
                              length=d["length"],
                              dia_front=d["dia"], dia_rear=0.0,
                              nose_shape=d["shape"],
                              nose_power=d["power"],
                              nose_blunt_dia=d["blunt"]))
            num += d["length"]
        elif tag == "BodyTube":
            parts.append(Part(kind="BodyTube", x_station=d["x"],
                              length=d["length"],
                              dia_front=d["dia"], dia_rear=d["dia"]))
            num += d["length"]
            if d["lug_dia"] > 0.0:                      # au.n()
                parts.append(Part(kind="LaunchLug",
                                   dia_front=d["lug_dia"]))
            if d["shoe_area"] > 0.0:
                parts.append(Part(kind="LaunchShoe",
                                  area=d["shoe_area"]))
            if d["rail_dia"] > 0.0:                     # au.e()
                parts.append(Part(kind="RailGuide",
                                  width=d["rail_dia"],
                                  height=d["rail_height"]))
            if d["fin"] and d["fin"]["root"] > 0.0:     # au.k()
                parts.append(_fin_part(d["fin"],
                                       num - d["fin"]["location"]))
            _add_protuberances(parts, d)
        elif tag == "Transition":
            if d["front"] < d["rear"]:
                parts.append(Part(kind="Expansion", x_station=d["x"],
                                  length=d["length"],
                                  dia_front=d["front"],
                                  dia_rear=d["rear"]))
            else:
                parts.append(Part(kind="Reducer", x_station=d["x"],
                                  length=d["length"],
                                  dia_front=d["front"],
                                  dia_rear=d["rear"]))
            num += d["length"]
        elif tag == "BoatTail":
            # loads as "Reducer" (never kind "BoatTail"); does not
            # advance the running length
            parts.append(Part(kind="Reducer", x_station=d["x"],
                              length=d["length"],
                              dia_front=d["front"],
                              dia_rear=d["rear"]))
            if d["fin"] and d["fin"]["count"] > 0:      # ai.e.f > 0
                parts.append(_fin_part(
                    d["fin"],
                    num + d["length"] - d["fin"]["location"]))
        elif tag == "FinCan":
            # shorten the last BodyTube (index >= 1) by
            # (length + offset), then append the shoulder Expansion
            # and the can BodyTube
            shorten = d["length"] + d["offset"]
            for i in range(len(parts) - 1, 0, -1):
                if parts[i].kind == "BodyTube":
                    parts[i].length -= shorten
                    break
            x0 = num - shorten
            parts.append(Part(kind="Expansion", x_station=x0,
                              length=d["offset"],
                              dia_front=d["inside"], dia_rear=d["dia"]))
            parts.append(Part(kind="BodyTube",
                              x_station=x0 + d["offset"],
                              length=d["length"],
                              dia_front=d["dia"], dia_rear=d["dia"]))
            if d["lug_dia"] > 0.0:                      # au.n()
                parts.append(Part(kind="LaunchLug",
                                   dia_front=d["lug_dia"]))
            if d["shoe_area"] > 0.0:
                parts.append(Part(kind="LaunchShoe",
                                  area=d["shoe_area"]))
            # rail guide: the guard reads a field never populated
            # for FinCans -> never added
            if d["fin"] and d["fin"]["count"] > 0:
                parts.append(_fin_part(d["fin"],
                                       num - d["fin"]["location"]))
            _add_protuberances(parts, d)
            # does not advance the running length
        elif tag == "Booster":
            value = 0.0
            if d["dia"] > d["inside"]:                 # a5.h() > a5.a
                # shoulder Expansion
                parts.append(Part(kind="Expansion", x_station=d["x"],
                                  length=d["shoulder"],
                                  dia_front=d["inside"],
                                  dia_rear=d["dia"]))
                num += d["shoulder"]
                value = d["shoulder"]
            parts.append(Part(kind="BodyTube",
                              x_station=d["x"] + value,
                              length=d["length"],
                              dia_front=d["dia"], dia_rear=d["dia"]))
            num += d["length"]
            # booster boattail: built by the app but never added ->
            # skipped
            # launch lug / rail guide: guards read fields never
            # populated for Boosters -> never added
            if d["shoe_area"] > 0.0:
                parts.append(Part(kind="LaunchShoe",
                                  area=d["shoe_area"]))
            _add_protuberances(parts, d)
            # fins LAST and UNCONDITIONAL
            if d["fin"] is not None:
                parts.append(_fin_part(d["fin"],
                                       num - d["fin"]["location"]))
        else:
            raise ValueError(
                "Part %s not handled in LoadRocketParts." % tag)
    return parts


_PART_TAGS = ("NoseCone", "BodyTube", "FinCan", "Booster",
              "BoatTail", "Transition")


def _split_stages(part_dicts):
    """a6.a(ref List<a4>) (token 2030): a clone of the accumulator is
    taken when each Booster is ENCOUNTERED (before the Booster is
    added), and a final clone holds ALL parts.  So stage 0 = the parts
    before the first Booster ("S"); stage k >= 1 = the parts up to and
    including Booster k ("B"); the LAST stage is always the FULL
    design (sustainer + every booster), which is the model the sim
    flies first."""
    stages = []
    current = []
    for d in part_dicts:
        if d["tag"] == "Booster":
            stages.append(list(current))
        current.append(d)
    stages.append(list(current))
    return stages


def _build(root, stage, launch_site):
    design = root.find("RocketDesign")
    if design is None:
        raise ValueError("not a RASAero II document "
                         "(no RocketDesign element)")
    # options (RocketDesign children; ReadXMLFile + the combo handler)
    roughness = 0.0
    barrowman = False
    turbulence = False
    for child in design:
        if child.tag == "Surface":
            roughness = SURFACE_ROUGHNESS.get(
                (child.text or "").strip(), 0.0)
        elif child.tag == "ModifiedBarrowman":
            barrowman = _bool(child.text)
        elif child.tag == "Turbulence":
            turbulence = _bool(child.text)
    # read all design parts once, then run the fin LE/TE dia pass
    # before building - they are recomputed in memory before the
    # model is built from the document
    part_dicts = [_read_part(c) for c in design
                  if c.tag in _PART_TAGS]
    _ui_fin_dias(part_dicts)
    stages = _split_stages(part_dicts)
    if not 0 <= stage < len(stages):
        raise ValueError("stage %d out of range (design has %d stage(s))"
                         % (stage, len(stages)))
    elems = stages[stage]
    # nozzle exit dia per stage (EngineFileIO token 1589: "S" <-
    # SustainerNozzleDiameter, k-th "B" stage <- Booster{k}NozzleDiameter,
    # no Booster-count gating)
    sims = root.findall("SimulationList/Simulation")
    nozzle = None
    if sims:
        s0 = sims[0]
        if stage == 0:
            nozzle = _val(s0.findtext("SustainerNozzleDiameter"))
        else:
            nozzle = _val(s0.findtext(
                "Booster%dNozzleDiameter" % stage))
    parts = _build_stage(elems)
    model = RocketModel(parts)
    if elems:
        # the options apply inside the part loop
        # (skipped entirely for an empty stage)
        model.roughness = roughness
        model.viscous_crossflow = barrowman
        model.forced_turbulent = turbulence
        model.boattail_rear_dia = nozzle if nozzle is not None else 0.0
    # MachAlt table (bn list: "mach, alt" items)
    table = []
    for item in root.findall("MachAlt/Item"):
        text = (item.text or "").strip()
        if "," in text:
            m, a = text.split(",", 1)
        else:
            m, a = text, "0"
        table.append((_val(m), _val(a)))
    model.mach_alt_table = table
    if launch_site:
        # LaunchSite block: applied through the site setters
        # (elevation + pressure in in-Hg, then temperature). The
        # engine matched the flight-sim exports with a zero-
        # correction atmosphere, so this stays opt-in.
        site = root.find("LaunchSite")
        if site is not None:
            model.set_launch_site(_val(site.findtext("Altitude")),
                                  _val(site.findtext("Pressure")))
            model.set_site_temperature(_val(site.findtext("Temperature")))
    return model


def load_ras(source: Union[str, PathLike[str], IO[Any]], stage: int = 0,
             launch_site: bool = False) -> RocketModel:
    """Load a RASAero II .ras file (path or file object) and return a
    RocketModel for the given stage (0 = sustainer, 1 = first booster
    stage, ...). launch_site=True additionally wires the document's
    LaunchSite conditions (altitude/temperature/pressure) into the
    atmosphere; the default (False) keeps the standard day that the
    validated flight-sim exports ran at."""
    return _build(ET.parse(source).getroot(), stage, launch_site)


def load_ras_string(xml_text: str, stage: int = 0,
                    launch_site: bool = False) -> RocketModel:
    """Same as load_ras, from an XML string (for tests)."""
    return _build(ET.fromstring(xml_text), stage, launch_site)


def _sniffs_ork(source):
    """True when the file looks like an OpenRocket .ork: a zip
    container (PK magic) or a plain-XML document with an
    <openrocket> root element."""
    with open(source, "rb") as fh:
        if fh.read(2) == b"PK":
            return True
    try:
        return ET.parse(source).getroot().tag == "openrocket"
    except ET.ParseError:
        return False


def load_design(source: Union[str, PathLike[str]], stage: int = 0,
                launch_site: bool = False,
                nozzle_exit_dia: Optional[float] = None) -> RocketModel:
    """Load a rocket design, sniffing the format: OpenRocket .ork (zip
    container or <openrocket> XML) via load_ork, RASAero .ras/.CDX1 via
    load_ras. The entry point the rasaero-validate CLI uses; also the
    convenient one for GUI consumers. source is a file path.

    launch_site applies to .ras documents only (an .ork carries no
    launch-site data; ignored). nozzle_exit_dia, when given, is the
    nozzle EXIT diameter in inches (RocketModel a2, the power-on
    base-drag scale) and overrides both loaders' own wiring: .ras
    would otherwise take it from the document's Simulation record,
    and .ork has no source for it at all (this is how a consumer
    sets it there)."""
    from .ork import load_ork
    if _sniffs_ork(source):
        return load_ork(source, stage,
                        nozzle_exit_dia=nozzle_exit_dia)
    model = load_ras(source, stage, launch_site)
    if nozzle_exit_dia is not None:
        model.boattail_rear_dia = float(nozzle_exit_dia)
    return model
