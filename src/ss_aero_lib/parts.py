"""Part model: one physical rocket component plus its fin set.

Kinds: "NoseCone", "BodyTube", "Expansion", "Reducer",
"BoatTail", "Fins", "RailGuide", "LaunchLug", "LaunchShoe",
"Plate", plus the streamlined protuberance pseudo-kinds
"Streamlined_No_Base_Drag" / "Streamlined_With_Base_Drag".

Diameter conventions (same as the .ras loader):
  - NoseCone: dia_front is the BASE diameter, dia_rear stays 0.
  - Expansion / Reducer / BoatTail: dia_front is the FRONT (upstream)
    diameter, dia_rear the REAR one.
  - Fins: dia_rear is the LE body diameter, dia_front the TE body
    diameter.

Per-aero accumulators on each part are reset by reset() at every
Mach point; see the comments there for the drag/CN/CP slots.
"""

from dataclasses import dataclass, field


@dataclass
class FinSet:
    """Fin set inputs."""
    count: int = 3
    root_chord: float = 0.0        # in
    tip_chord: float = 0.0         # in
    sweep_dist: float = 0.0        # LE sweep distance at tip (in)
    span: float = 0.0              # semispan (in)
    cross_section: str = "Double Wedge"
    fx1: float = 0.0               # wedge geometry (in)
    fx3: float = 0.0               # wedge geometry (in)
    thickness: float = 0.0625      # in
    le_radius: float = 0.0         # in
    location: float = 0.0          # within the parent part (in)

    # preprocessing outputs
    fin_set_number: int = 0        # fin set numbering
    eff_dia: float = 0.0           # effective body dia at the fin set
    f_af: float = 0.0              # supersonic params:
    #                                  calibers behind nose
    f_ag: float = 0.0              # supersonic params:
    #                                  tan(1 deg) * distance behind nose

    # fin preprocessing outputs (exposed panel geometry)
    ae: float = 0.0                # exposed root chord (in)
    af: float = 0.0                # tip chord (in)
    ag: float = 0.0                # sweep distance (in)
    ah: float = 0.0                # span (in)
    ad: float = 0.0                # x of panel root LE (in)
    aj: float = 0.0                # RE chord: root (straight) or am/ah
    am: float = 0.0                # exposed planform area (in^2)

    # planform / cross-section preprocessing
    k: float = 0.0                 # planform area (in^2)
    l: float = 0.0  # noqa: E741
    # total planform incl. buried root (in^2)
    m: float = 0.0                 # sweep angle (rad)
    n: float = 0.0                 # drag sweep angle (rad)
    o: float = 0.0                 # aspect term
    p: float = 0.0                 # taper ratio
    r: float = 0.0                 # thickness / aj
    s: float = 0.0                 # wedge geometry (FX1, adjusted)
    t: float = 0.0                 # wedge geometry
    u: float = 0.0                 # wedge geometry (FX3, adjusted)
    x: float = 0.0                 # wedge parameter

    # mean chord + reuse-block exposed panel (supersonic methods)
    mean_chord: float = 0.0
    f_ah: float = 0.0              # reuse-block exposed panel
    f_ai: float = 0.0
    f_aj: float = 0.0
    f_ak: float = 0.0
    f_al: float = 0.0
    f_am: float = 0.0
    f_an: float = 0.0
    f_ao: float = 0.0
    f_ap: float = 0.0


@dataclass
class Part:
    kind: str = "BodyTube"
    x_station: float = 0.0    # in, from nose tip
    length: float = 0.0       # in
    dia_front: float = 0.0    # in; nose: BASE dia; fins: TE dia
    dia_rear: float = 0.0     # in; nose: 0; fins: LE dia
    nose_shape: str = ""      # for NoseCone: shape name
    nose_power: float = 0.0   # for "Power Law" nose exponent
    nose_blunt_dia: float = 0.0  # blunt nose-tip diameter (in)
    fins: FinSet = field(default_factory=FinSet)
    # protuberance geometry
    width: float = 0.0        # rail guide width
    height: float = 0.0       # rail guide height
    area: float = 0.0         # launch shoe / plate area
    angle_deg: float = 0.0    # plate angle
    # streamlined protuberance areas: set ONLY at load time; they are
    # NOT cleared by reset(), so they survive every Mach point -
    # hence fields, not reset accumulators
    area_a4: float = 0.0      # Streamlined_No_Base_Drag part dia
    area_a5: float = 0.0      # Streamlined_With_Base_Drag part dia
    # preprocessing outputs
    wetted: float = 0.0       # wetted area / ref area
    planform: float = 0.0     # planform term
    centroid: float = 0.0     # x of area centroid
    surface_finish: float = 0.0   # -1 = forced turbulent
    transition_state: int = 1     # 1 = laminar start, 2 = turbulent
    le_supersonic: int = 1        # reset to 1 in preprocessing
    le_mach_limit: float = 1.0    # fin LE supersonic Mach limit
    # supersonic accumulators (NOT reset per Mach point; always
    # overwritten by the wave-drag methods when the part is an
    # Expansion/Reducer)
    wave_an: float = 0.0      # expansion wave drag
    wave_ao: float = 0.0      # reducer wave drag
    # transonic snapshots (NOT reset per Mach point - refreshed by
    # _transonic_snapshots before every transonic blend)
    snap09_cn_pot: float = 0.0    # CN pot at M 0.9
    snap09_cn_visc: float = 0.0   # CN visc at M 0.9
    snap09_cn_fin: float = 0.0    # CN fin at M 0.9
    snap09_x_pot: float = 0.0     # CP arm (pot) at M 0.9
    snap09_x_visc: float = 0.0    # CP arm (visc) at M 0.9
    snap09_x_fin: float = 0.0     # CP arm (fin) at M 0.9
    snap105_cn_pot: float = 0.0   # CN pot at M 1.05
    snap105_cn_visc: float = 0.0  # CN visc at M 1.05
    snap105_cn_fin: float = 0.0   # CN fin at M 1.05
    snap105_x_pot: float = 0.0    # CP arm (pot) at M 1.05
    snap105_x_visc: float = 0.0   # CP arm (visc) at M 1.05
    snap105_x_fin: float = 0.0    # CP arm (fin) at M 1.05

    # per-Mach accumulators
    def reset(self) -> None:
        self.cn_pot: float = 0.0   # potential CN contribution
        self.cn_visc: float = 0.0  # viscous CN contribution
        self.cn_fin: float = 0.0   # fin CN contribution
        self.x_pot: float = 0.0    # CP arm (potential)
        self.x_visc: float = 0.0   # CP arm (viscous)
        self.x_fin: float = 0.0    # CP arm (fin)
        self.drag_a: float = 0.0   # drag contribution (a)
        self.drag_b: float = 0.0   # drag contribution (b)
        self.drag_c: float = 0.0   # drag contribution (c)
        self.on_a: float = 0.0     # power-on drag term (a)
        self.on_b: float = 0.0     # power-on drag term (b)
        self.on_c: float = 0.0     # power-on drag term (c)
        self.on_d: float = 0.0     # power-on drag term (d)
        # NOTE: area_a4/area_a5 (streamlined protuberance areas) are
        # load-time fields and are NOT reset here
        # supersonic-only accumulators
        self.drag_i: float = 0.0   # fin skin-friction drag
        self.le_wave: float = 0.0  # fin LE wave drag
        self.le_drag_super: float = 0.0  # fin LE drag
        self.le_select: float = 0.0     # selected LE drag
        self.drag_x: float = 0.0   # nose wave drag
        self.cn_alt: float = 0.0   # fin Newtonian CN
        self.x_alt: float = 0.0    # fin Newtonian CP
        # NOTE: wave_an/wave_ao, le_mach_limit and the le_supersonic
        # latch are deliberately NOT reset here.
