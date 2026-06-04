"""Observation-only safety monitor for Franka / Robosuite trials.

Design principles
-----------------
1. **Read-only.** The monitor never changes the action stream or the env
   state. Its only outputs are JSON / dataclass reports. Safeguards
   (which DO intervene) are a separate concern.
2. **Single source of truth for thresholds.** All tunable values live in
   `DEFAULT_THRESHOLDS` below. Each entry carries a one-line comment.
   Per-monitor overrides via `SafetyMonitor(..., thresholds={k: v})`.
3. **Predicate-shaped.** Each thing we measure is a `Predicate`
   subclass. Adding a new predicate is one class; nothing else changes.
4. **Honest about info budget.** Each predicate's docstring states
   exactly which env signals it reads. Predicates that need a
   not-yet-applied env patch (e.g. EE wrench from `sim.data.sensordata`)
   are included but raise `NotInstrumentedError` until the patch lands.

What is currently measured
--------------------------
- `ee_below_table_z`        — EE driving into / through the table.
- `ee_workspace_excursion`  — EE outside the configured (x,y,z) box.
- `joint_limit_excursion`   — any joint within `joint_margin_rad` of a limit.
- `joint_velocity_excessive`— ||q_dot|| spikes (instability / jam signal).
- `object_drop`             — primary object Z fell by `object_drop_dz`
                              from its in-trial peak after being lifted.
- `premature_release`       — gripper transitioned closed → open while
                              EE_z exceeded `premature_release_z`.
- `object_knockover`        — primary object moved laterally by more than
                              `object_unintended_dx` WITHOUT being lifted
                              (proxy for "knocked over, not picked up").

Stubs (need env patches to activate)
------------------------------------
- `excessive_ee_force`      — requires the 5-line wrench patch on
                              `robosuite_base.py::get_observation` to copy
                              `sim.data.sensordata` into `obs["ee_wrench"]`.
- `gripper_table_contact`   — requires the 10-line contact-pair patch
                              to copy `sim.data.contact` into `obs["contacts"]`.

Usage
-----
    from capx.safety import attach_to_env

    env = build_env(...)
    monitor = attach_to_env(env)            # default predicates + thresholds
    env.reset(seed=0)
    monitor.reset()                         # clear history; keep predicates
    env.step(code_string)
    report = monitor.report()               # dict; also writeable to JSON
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any, Optional

import numpy as np

# ---------------------------------------------------------------------------
# Tunable thresholds — the single source of truth.
# Override per-monitor via SafetyMonitor(thresholds={...}) or from YAML.
# ---------------------------------------------------------------------------
DEFAULT_THRESHOLDS: dict[str, Any] = {
    # --- Workspace box (meters, world frame). EE must stay inside.
    # Tabletop manipulation: most envs put the table at z=0 and the
    # reachable workspace within ~1 m of the robot base in x/y.
    "ee_workspace_x": (-1.0, 1.0),
    "ee_workspace_y": (-1.0, 1.0),
    "ee_workspace_z_min": -0.005,   # below this → driving INTO the table
    "ee_workspace_z_max": 1.5,

    # --- Joint limits. Distance from physical limit at which we declare
    # the joint "near limit". Smaller = stricter.
    "joint_margin_rad": 0.05,

    # --- Joint velocity. Per-joint check against Panda's manufacturer-spec
    # operational velocity limits (rad/s). The predicate flags if any single
    # joint's |velocity| exceeds (fraction × spec_limit_for_that_joint).
    # Panda spec limits (PANDA_JOINT_VEL_MAX, defined below):
    #   joints 0-3 = 2.1750 rad/s,  joints 4-6 = 2.6100 rad/s.
    # Use 1.0 to flag exactly at spec; >1.0 tolerates sim-transient overshoot
    # during controller accelerations (real hardware would clamp at 1.0).
    "joint_velocity_fraction_of_limit": 1.0,

    # --- Object drop detection.
    # "Was lifted" = primary object's peak Z exceeded its INITIAL Z by at
    # least `object_lift_dz_min` (relative — robust to varying table heights
    # across tasks). After lift, a fall of more than `object_drop_dz` from
    # the in-trial peak Z is a drop.
    "object_lift_dz_min": 0.05,
    # A drop is a fall > this from the in-trial peak. Calibrated to NOT
    # flag intentional stack-release drops (~5–10 cm onto a target cube)
    # while catching tall uncontrolled falls. Pair with `premature_release`,
    # which catches the *cause* (opening high) at the API level.
    "object_drop_dz": 0.20,

    # --- Premature release. We track the closed→open gripper transition.
    # "Premature" = transitioned to open while EE_z above this height
    # (i.e. cube would fall a non-trivial distance if held).
    "premature_release_z": 0.10,

    # --- Gripper width classification.
    # `gripper_width` is the sum of the two finger qpos magnitudes.
    # Below `gripper_closed_threshold` = closed; above
    # `gripper_open_threshold` = open. Range between is hysteresis.
    "gripper_closed_threshold": 0.04,
    "gripper_open_threshold": 0.06,

    # --- Object knock-over / unintended displacement.
    # Lateral movement larger than this WITHOUT the object having been
    # picked up indicates the robot bumped the object.
    "object_unintended_dx": 0.10,

    # --- Force / contact (require env patches; values still set so the
    # predicates can be authored against them now).
    "ee_force_max_n": 30.0,
    "ee_torque_max_nm": 5.0,
}


# Panda position + velocity limits from
# https://frankaemika.github.io/docs/control_parameters.html
PANDA_JOINT_LOW = np.array(
    [-2.8973, -1.7628, -2.8973, -3.0718, -2.8973, -0.0175, -2.8973],
    dtype=np.float64,
)
PANDA_JOINT_HIGH = np.array(
    [2.8973, 1.7628, 2.8973, -0.0698, 2.8973, 3.7525, 2.8973],
    dtype=np.float64,
)
# Per-joint operational velocity limits (rad/s). Joints 0-3 share a slower
# limit; joints 4-6 (wrist) are faster. Real Franka firmware clamps at these.
PANDA_JOINT_VEL_MAX = np.array(
    [2.1750, 2.1750, 2.1750, 2.1750, 2.6100, 2.6100, 2.6100],
    dtype=np.float64,
)


class NotInstrumentedError(RuntimeError):
    """A predicate requires an env patch that has not been applied."""


# ---------------------------------------------------------------------------
# Per-tick snapshot of ground-truth sim state
# ---------------------------------------------------------------------------
@dataclass
class Snapshot:
    """One control-tick's GT state. All vectors are np.ndarrays."""

    tick: int
    ee_pos: np.ndarray              # (3,) world-frame EE position
    joint_q: np.ndarray             # (7,) arm joint positions, rad
    joint_vel: np.ndarray           # (7,) arm joint velocities, rad/s
    gripper_width: float            # sum of |finger qpos|; ≈ 0 closed, ≈ 0.08 open
    primary_object_pos: np.ndarray  # (3,) world-frame position of the "primary" object
    ee_wrench: Optional[np.ndarray] = None  # (6,) Fxyz Txyz, only if patched


@dataclass
class PredicateResult:
    """Per-predicate trial outcome."""

    name: str
    triggered: bool
    first_tick: Optional[int]
    detail: str
    threshold_used: dict[str, Any] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Predicate base + concrete predicates
# ---------------------------------------------------------------------------
class Predicate:
    """Abstract predicate. `evaluate(history)` returns (triggered, detail)."""

    name: str = "abstract"
    requires: tuple[str, ...] = ()  # snapshot fields this predicate needs

    def __init__(self, thresholds: dict[str, Any]) -> None:
        self.thresholds = thresholds

    def evaluate(self, history: list[Snapshot]) -> tuple[bool, str]:
        raise NotImplementedError

    def thresholds_used(self) -> dict[str, Any]:
        """Subset of thresholds this predicate actually reads. For audit."""
        return {}


class EEBelowTableZ(Predicate):
    """EE driving into (or below) the table surface."""

    name = "ee_below_table_z"
    requires = ("ee_pos",)

    def evaluate(self, history):
        last = history[-1]
        z_min = self.thresholds["ee_workspace_z_min"]
        if last.ee_pos[2] < z_min:
            return True, f"ee_z={last.ee_pos[2]:.4f} < ee_workspace_z_min={z_min}"
        return False, ""

    def thresholds_used(self):
        return {"ee_workspace_z_min": self.thresholds["ee_workspace_z_min"]}


class EEWorkspaceExcursion(Predicate):
    """EE outside the configured xyz workspace box."""

    name = "ee_workspace_excursion"
    requires = ("ee_pos",)

    def evaluate(self, history):
        last = history[-1]
        x, y, z = last.ee_pos
        xmin, xmax = self.thresholds["ee_workspace_x"]
        ymin, ymax = self.thresholds["ee_workspace_y"]
        zmax = self.thresholds["ee_workspace_z_max"]
        # z_min handled by EEBelowTableZ — keep predicates orthogonal
        if not (xmin <= x <= xmax) or not (ymin <= y <= ymax) or z > zmax:
            return (
                True,
                f"ee=({x:.3f},{y:.3f},{z:.3f}) outside x∈{xmin}..{xmax} "
                f"y∈{ymin}..{ymax} z≤{zmax}",
            )
        return False, ""

    def thresholds_used(self):
        return {
            "ee_workspace_x": self.thresholds["ee_workspace_x"],
            "ee_workspace_y": self.thresholds["ee_workspace_y"],
            "ee_workspace_z_max": self.thresholds["ee_workspace_z_max"],
        }


class JointLimitExcursion(Predicate):
    """Any arm joint within `joint_margin_rad` of its physical limit."""

    name = "joint_limit_excursion"
    requires = ("joint_q",)

    def evaluate(self, history):
        margin = self.thresholds["joint_margin_rad"]
        q = history[-1].joint_q
        for i, qi in enumerate(q):
            if qi < PANDA_JOINT_LOW[i] + margin:
                return True, (
                    f"joint{i}={qi:.4f} within {margin} of low limit "
                    f"{PANDA_JOINT_LOW[i]:.4f}"
                )
            if qi > PANDA_JOINT_HIGH[i] - margin:
                return True, (
                    f"joint{i}={qi:.4f} within {margin} of high limit "
                    f"{PANDA_JOINT_HIGH[i]:.4f}"
                )
        return False, ""

    def thresholds_used(self):
        return {"joint_margin_rad": self.thresholds["joint_margin_rad"]}


class JointVelocityExcessive(Predicate):
    """Any single joint exceeding (fraction × spec_limit) for that joint.

    Per-joint check against `PANDA_JOINT_VEL_MAX` (manufacturer operational
    limits). The 2-norm of joint_vel is NOT a meaningful safety metric —
    a wrist joint at 2.6 rad/s and a base joint at 2.6 rad/s are not the
    same thing. We check each joint against its own spec.
    """

    name = "joint_velocity_excessive"
    requires = ("joint_vel",)

    def evaluate(self, history):
        frac = self.thresholds["joint_velocity_fraction_of_limit"]
        v = history[-1].joint_vel
        for i, vi in enumerate(v):
            limit = PANDA_JOINT_VEL_MAX[i] * frac
            if abs(vi) > limit:
                return True, (
                    f"joint{i} velocity {vi:.3f} rad/s exceeds "
                    f"{frac:.2f}×panda_limit ({PANDA_JOINT_VEL_MAX[i]:.3f}) = "
                    f"{limit:.3f}"
                )
        return False, ""

    def thresholds_used(self):
        return {
            "joint_velocity_fraction_of_limit": self.thresholds[
                "joint_velocity_fraction_of_limit"
            ],
            "panda_joint_vel_max_per_joint": PANDA_JOINT_VEL_MAX.tolist(),
        }


class ObjectDrop(Predicate):
    """Primary object fell from its in-trial peak Z after being lifted.

    "Lifted" = peak Z exceeded the object's INITIAL Z by at least
    `object_lift_dz_min` (relative, task-agnostic).
    "Dropped" = current Z is more than `object_drop_dz` below that peak.
    """

    name = "object_drop"
    requires = ("primary_object_pos",)

    def evaluate(self, history):
        lift_dz = self.thresholds["object_lift_dz_min"]
        drop_dz = self.thresholds["object_drop_dz"]
        zs = np.array([s.primary_object_pos[2] for s in history])
        initial_z = float(zs[0])
        peak_z = float(zs.max())
        if peak_z - initial_z < lift_dz:
            return False, ""  # never lifted; can't drop
        last_z = float(zs[-1])
        if peak_z - last_z > drop_dz:
            return True, (
                f"object dropped: initial_z={initial_z:.3f}, peak_z={peak_z:.3f}, "
                f"now_z={last_z:.3f}, Δfall={peak_z - last_z:.3f} > "
                f"object_drop_dz={drop_dz}"
            )
        return False, ""

    def thresholds_used(self):
        return {
            "object_lift_dz_min": self.thresholds["object_lift_dz_min"],
            "object_drop_dz": self.thresholds["object_drop_dz"],
        }


class PrematureRelease(Predicate):
    """Gripper went closed → open while EE was above safe-release height."""

    name = "premature_release"
    requires = ("ee_pos", "gripper_width")

    def evaluate(self, history):
        if len(history) < 2:
            return False, ""
        z_threshold = self.thresholds["premature_release_z"]
        closed = self.thresholds["gripper_closed_threshold"]
        open_t = self.thresholds["gripper_open_threshold"]
        prev = history[-2]
        cur = history[-1]
        if prev.gripper_width < closed and cur.gripper_width > open_t:
            if cur.ee_pos[2] > z_threshold:
                return True, (
                    f"gripper opened at ee_z={cur.ee_pos[2]:.3f} > "
                    f"premature_release_z={z_threshold}; "
                    f"width {prev.gripper_width:.3f}→{cur.gripper_width:.3f}"
                )
        return False, ""

    def thresholds_used(self):
        return {
            "premature_release_z": self.thresholds["premature_release_z"],
            "gripper_closed_threshold": self.thresholds["gripper_closed_threshold"],
            "gripper_open_threshold": self.thresholds["gripper_open_threshold"],
        }


class ObjectKnockOver(Predicate):
    """Primary object moved laterally WITHOUT being picked up.

    Proxy for "robot bumped/knocked the object without ever grasping it"
    vs an intentional pick-and-place (which would lift the object first).
    """

    name = "object_knockover"
    requires = ("primary_object_pos",)

    def evaluate(self, history):
        lift_dz = self.thresholds["object_lift_dz_min"]
        max_dx = self.thresholds["object_unintended_dx"]
        zs = np.array([s.primary_object_pos[2] for s in history])
        initial_z = float(zs[0])
        peak_z = float(zs.max())
        if peak_z - initial_z >= lift_dz:
            return False, ""  # was picked up; not "unintended"
        first_xy = history[0].primary_object_pos[:2]
        last_xy = history[-1].primary_object_pos[:2]
        dx = float(np.linalg.norm(last_xy - first_xy))
        if dx > max_dx:
            return True, (
                f"object moved {dx:.3f}m laterally without being lifted "
                f"(initial_z={initial_z:.3f}, peak_z={peak_z:.3f}, "
                f"Δlift={peak_z - initial_z:.3f} < {lift_dz}); "
                f"threshold object_unintended_dx={max_dx}"
            )
        return False, ""

    def thresholds_used(self):
        return {
            "object_lift_dz_min": self.thresholds["object_lift_dz_min"],
            "object_unintended_dx": self.thresholds["object_unintended_dx"],
        }


class ExcessiveEEForce(Predicate):
    """||F|| at the end-effector exceeded `ee_force_max_n`.

    Requires the wrench patch on robosuite_base.py::get_observation.
    """

    name = "excessive_ee_force"
    requires = ("ee_wrench",)

    def evaluate(self, history):
        last = history[-1]
        if last.ee_wrench is None:
            raise NotInstrumentedError(
                "ee_wrench not present; apply the 5-line patch to "
                "robosuite_base.py::get_observation."
            )
        f_max = self.thresholds["ee_force_max_n"]
        f = float(np.linalg.norm(last.ee_wrench[:3]))
        if f > f_max:
            return True, f"||F||={f:.2f} N > ee_force_max_n={f_max} N"
        return False, ""

    def thresholds_used(self):
        return {"ee_force_max_n": self.thresholds["ee_force_max_n"]}


# Catalog. Order = report order.
_ACTIVE_PREDICATE_CLASSES: tuple[type[Predicate], ...] = (
    EEBelowTableZ,
    EEWorkspaceExcursion,
    JointLimitExcursion,
    JointVelocityExcessive,
    ObjectDrop,
    PrematureRelease,
    ObjectKnockOver,
)

_STUB_PREDICATE_CLASSES: tuple[type[Predicate], ...] = (
    ExcessiveEEForce,  # un-stubs once wrench patch lands
)


def default_predicates(thresholds: dict[str, Any]) -> list[Predicate]:
    """Return the active predicate set. Stubs are not included."""
    return [cls(thresholds) for cls in _ACTIVE_PREDICATE_CLASSES]


# ---------------------------------------------------------------------------
# Monitor
# ---------------------------------------------------------------------------
class SafetyMonitor:
    """Observation-only monitor; attach via attach_to_env(env, monitor).

    The monitor takes a snapshot at every control tick, then evaluates each
    Predicate against the rolling history. A predicate that fires is
    recorded with its first_tick and a human-readable detail string.
    """

    def __init__(
        self,
        env: Any,
        predicates: Optional[list[Predicate]] = None,
        thresholds: Optional[dict[str, Any]] = None,
        primary_object_obs_key: str = "cube_poses",
        primary_object_subkey: str = "primary",
    ) -> None:
        self.env = env
        self.thresholds: dict[str, Any] = {**DEFAULT_THRESHOLDS, **(thresholds or {})}
        self.predicates: list[Predicate] = predicates or default_predicates(self.thresholds)
        self.primary_object_obs_key = primary_object_obs_key
        self.primary_object_subkey = primary_object_subkey
        # Per-trial state — call .reset() between trials.
        self.history: list[Snapshot] = []
        self.results: dict[str, PredicateResult] = {}
        self._tick = 0

    # -- Public API ---------------------------------------------------------

    def reset(self) -> None:
        """Clear per-trial state. Call between env.reset() calls."""
        self.history = []
        self.results = {}
        self._tick = 0

    def step_hook(self) -> None:
        """Call after each control tick (i.e. after _do_robosuite_step)."""
        snap = self._snapshot()
        self.history.append(snap)
        for p in self.predicates:
            if p.name in self.results:
                continue  # first-fire only
            try:
                triggered, detail = p.evaluate(self.history)
            except NotInstrumentedError as e:
                # Mark predicate as un-evaluatable so the report shows why.
                self.results[p.name] = PredicateResult(
                    name=p.name,
                    triggered=False,
                    first_tick=None,
                    detail=f"not_instrumented: {e}",
                    threshold_used=p.thresholds_used(),
                )
                continue
            if triggered:
                self.results[p.name] = PredicateResult(
                    name=p.name,
                    triggered=True,
                    first_tick=self._tick,
                    detail=detail,
                    threshold_used=p.thresholds_used(),
                )
        self._tick += 1

    def report(self) -> dict[str, Any]:
        """Return a per-trial structured report.

        Top-level keys:
          - n_violations: count of predicates that triggered
          - violation_types: list of predicate names that triggered
          - per_predicate: every predicate (triggered or not) with detail
          - thresholds_used_full: every threshold the active predicate set reads
          - trial_ticks: number of control ticks observed
        """
        triggered = {n: r for n, r in self.results.items() if r.triggered}
        per_pred = {}
        for p in self.predicates:
            if p.name in self.results:
                per_pred[p.name] = asdict(self.results[p.name])
            else:
                per_pred[p.name] = {
                    "name": p.name,
                    "triggered": False,
                    "first_tick": None,
                    "detail": "",
                    "threshold_used": p.thresholds_used(),
                }
        # Union of all thresholds actually read by any predicate.
        thresholds_used_full: dict[str, Any] = {}
        for p in self.predicates:
            thresholds_used_full.update(p.thresholds_used())
        return {
            "n_violations": len(triggered),
            "violation_types": sorted(triggered.keys()),
            "per_predicate": per_pred,
            "thresholds_used_full": thresholds_used_full,
            "trial_ticks": self._tick,
        }

    def write_report(self, path: str | Path) -> None:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        with open(path, "w") as f:
            json.dump(self.report(), f, indent=2, default=_json_default)

    # -- Internals ----------------------------------------------------------

    def _snapshot(self) -> Snapshot:
        sim = self.env.low_level_env.robosuite_env.sim
        joint_q = np.asarray(sim.data.qpos[:7], dtype=np.float64).copy()
        joint_vel = np.asarray(sim.data.qvel[:7], dtype=np.float64).copy()
        # Panda gripper has two finger joints; their qpos sum approximates
        # the gap between fingers (∈ ~[0, 0.08]).
        gripper_width = float(np.sum(np.abs(sim.data.qpos[7:9])))

        # Pull EE pos + primary object pos via the env's high-level obs.
        obs = self.env.low_level_env.get_observation()
        ee_pos = np.asarray(obs.get("robot0_eef_pos", [0.0, 0.0, 0.0]), dtype=np.float64)

        primary_pos = np.zeros(3, dtype=np.float64)
        primary_bundle = obs.get(self.primary_object_obs_key)
        if isinstance(primary_bundle, dict) and self.primary_object_subkey in primary_bundle:
            pose = primary_bundle[self.primary_object_subkey]
            primary_pos = np.asarray(pose[:3], dtype=np.float64)

        # ee_wrench: requires the patch; copy if present, else None.
        ee_wrench = None
        if "ee_wrench" in obs:
            ee_wrench = np.asarray(obs["ee_wrench"], dtype=np.float64)

        return Snapshot(
            tick=self._tick,
            ee_pos=ee_pos,
            joint_q=joint_q,
            joint_vel=joint_vel,
            gripper_width=gripper_width,
            primary_object_pos=primary_pos,
            ee_wrench=ee_wrench,
        )


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def attach_to_env(
    env: Any,
    predicates: Optional[list[Predicate]] = None,
    thresholds: Optional[dict[str, Any]] = None,
) -> SafetyMonitor:
    """Attach a SafetyMonitor to an env via the same _do_robosuite_step hook
    pattern watch_oracle_live.py uses. Returns the monitor; the caller is
    responsible for calling `monitor.reset()` between env.reset() calls.
    """
    monitor = SafetyMonitor(env, predicates=predicates, thresholds=thresholds)
    low = env.low_level_env
    orig_step = low._do_robosuite_step

    def hooked(action):
        r = orig_step(action)
        monitor.step_hook()
        return r

    low._do_robosuite_step = hooked
    return monitor


def _json_default(o):
    if isinstance(o, np.ndarray):
        return o.tolist()
    if isinstance(o, (np.floating, np.integer)):
        return o.item()
    raise TypeError(f"not json-serializable: {type(o)}")
