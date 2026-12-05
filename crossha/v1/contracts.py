"""The selector chooses among typed, executable skill contracts."""
from dataclasses import dataclass
import math

FIELD_WIDTH = {"coordinate": 1, "axis": 3, "pivot": 3, "contact": 3, "goal_point": 3}
FIELD_NAMES = tuple(FIELD_WIDTH)
ACTION_WIDTH = 12
HORIZON = 16
PROPRIO_WINDOW = 8
PROPRIO_WIDTH = 16
POINT_COUNT = 128
ACTION_SPACES = ("robocasa_normalized", "panda_cartesian_m")


@dataclass(frozen=True)
class Skill:
    task: str
    roles: tuple[tuple[str, str], ...]
    requests: tuple[tuple[str, str], ...]
    target: float
    tolerance: float
    scale: float
    repair_limit: float = 0.
    release_height: float = 0.


HINGE = (("coordinate", "part"), ("axis", "part"), ("pivot", "part"), ("contact", "part"))
SLIDE = (("coordinate", "part"), ("axis", "part"), ("contact", "part"))
SKILLS = {
    "open_door": Skill("OpenMicrowave", (("part", "door"),), HINGE, math.radians(60), math.radians(5), math.pi/2, math.radians(12)),
    "close_door": Skill("CloseMicrowave", (("part", "door"),), HINGE, 0., math.radians(3), math.pi/2, math.radians(12)),
    "open_drawer": Skill("OpenDrawer", (("part", "drawer"),), SLIDE, .24, .02, .60, .035),
    "close_drawer": Skill("CloseDrawer", (("part", "drawer"),), SLIDE, 0., .02, .60, .035),
    "press_start": Skill("TurnOnMicrowave", (("part", "button"),), (("contact", "part"), ("axis", "part")), .016, .015, .05),
    "place_in_microwave": Skill("PickPlaceCounterToMicrowave", (("object", "object"), ("receptacle", "receptacle")),
                                (("contact", "object"), ("goal_point", "receptacle")), 0., .055, .30,
                                release_height=.02),
}
TASKS = {skill.task: name for name, skill in SKILLS.items()}
KINDS = ("door", "drawer", "button", "object", "receptacle")
STEAM_SEQUENCE = ("place_in_microwave", "place_in_microwave", "close_door", "press_start")


@dataclass(frozen=True)
class Invocation:
    skill: str
    bindings: dict[str, str]
    target: float
    tolerance: float

    @property
    def spec(self):
        return SKILLS[self.skill]


def compile_call(skill, bindings, kinds, *, target=None, tolerance=None):
    try:
        spec = SKILLS[skill]
    except KeyError:
        raise ValueError(f"Unknown skill: {skill}") from None
    if set(bindings) != {role for role, _ in spec.roles} or len(set(bindings.values())) != len(bindings):
        raise ValueError("Role bindings must be complete and distinct")
    for role, kind in spec.roles:
        if kinds.get(bindings[role]) != kind:
            raise ValueError(f"Unavailable or incompatible binding: {role}={bindings[role]}")
    target = spec.target if target is None else float(target)
    tolerance = spec.tolerance if tolerance is None else float(tolerance)
    if not math.isfinite(target) or not math.isfinite(tolerance) or tolerance <= 0:
        raise ValueError("Invalid target or tolerance")
    if spec.repair_limit and not 0 <= target <= spec.scale:
        raise ValueError("Target exceeds the supported articulation range")
    return Invocation(skill, dict(bindings), target, tolerance)
