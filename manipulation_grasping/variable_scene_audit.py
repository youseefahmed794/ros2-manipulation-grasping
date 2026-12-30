"""Deterministic tabletop planning audit. No ROS or physical execution."""

from dataclasses import asdict, dataclass
import argparse
import json

import numpy as np

from manipulation_grasping.fsm import FSMState, PickAndPlaceFSM
from manipulation_grasping.perception import PointCloud


@dataclass(frozen=True)
class Scene:
    name: str
    seed: int
    x_m: float
    y_m: float
    width_m: float
    depth_m: float
    height_m: float
    yaw_deg: float = 0.0
    has_box: bool = True


# Fixed before the first execution. "Exploration" cases may succeed or fail.
SCENES = (
    Scene("nominal", 42, 0.45, 0.0, 0.04, 0.04, 0.06),
    Scene("near_left", 43, 0.35, -0.12, 0.035, 0.045, 0.05),
    Scene("far_right", 44, 0.62, 0.14, 0.045, 0.04, 0.07),
    Scene("rotated", 45, 0.48, 0.10, 0.05, 0.03, 0.065, 35.0),
    Scene("wide", 46, 0.48, -0.10, 0.10, 0.09, 0.09),
    Scene("table_only", 47, 0.45, 0.0, 0.04, 0.04, 0.06, has_box=False),
    Scene("outside_roi", 48, 0.97, 0.0, 0.04, 0.04, 0.06),
)

STATE_PATH = (
    "IDLE", "PERCEIVE", "SEGMENT", "PLAN_GRASP", "APPROACH_PRE_GRASP",
    "DESCEND_TO_GRASP", "CLOSE_GRIPPER", "LIFT_OBJECT", "TRANSFER",
    "DESCEND_TO_PLACE", "OPEN_GRIPPER", "RETRACT_HOME", "SUCCESS",
)
MAX_STEPS = 25
TOL = 1e-8


def make_cloud(scene: Scene) -> PointCloud:
    rng = np.random.default_rng(scene.seed)
    # Match the repository's nominal fixture, changing only declared geometry.
    table = np.column_stack((
        rng.uniform(0.25, 0.75, 2500),
        rng.uniform(-0.35, 0.35, 2500),
        rng.normal(0.0, 0.002, 2500),
    ))
    if not scene.has_box:
        return PointCloud(points=table)
    relative = np.column_stack((
        rng.uniform(-scene.width_m / 2, scene.width_m / 2, 800),
        rng.uniform(-scene.depth_m / 2, scene.depth_m / 2, 800),
    ))
    yaw = np.radians(scene.yaw_deg)
    rot = np.array([[np.cos(yaw), -np.sin(yaw)], [np.sin(yaw), np.cos(yaw)]])
    xy = relative @ rot.T + np.array([scene.x_m, scene.y_m])
    z = rng.uniform(0.005, 0.005 + scene.height_m, 800)
    return PointCloud(points=np.vstack([table, np.column_stack([xy, z])]))


def audit_trajectory(trajectory, start_q, goal_q, config, duration):
    """Check sampled software invariants; flags are *not* safety certification."""
    times = np.asarray([p.time for p in trajectory])
    q = np.asarray([p.positions for p in trajectory])
    dq = np.asarray([p.velocities for p in trajectory])
    ddq = np.asarray([p.accelerations for p in trajectory])
    finite = bool(
        all(np.isfinite(a).all() for a in (times, q, dq, ddq))
    )
    if not finite:
        return {"sample_count": len(trajectory), "finite": False}
    velocity_excess = float(np.max(np.abs(dq) - config.joint_velocity_limits))
    # Numerical boundary round-off must not create false violations.
    position_excess = float(max(
        np.max(config.joint_limits_min - q),
        np.max(q - config.joint_limits_max),
    ))
    return {
        "sample_count": len(trajectory),
        "duration_s": float(duration),
        "start_joint_rad": start_q.tolist(),
        "goal_joint_rad": goal_q.tolist(),
        "finite": True,
        "strictly_increasing_time": bool(np.all(np.diff(times) > 0)),
        "duration_matches": bool(abs(times[0]) <= TOL and abs(times[-1] - duration) <= TOL),
        "start_joint_error_rad": float(np.max(np.abs(q[0] - start_q))),
        "end_joint_error_rad": float(np.max(np.abs(q[-1] - goal_q))),
        "max_sampled_joint_step_rad": float(np.max(np.abs(np.diff(q, axis=0)))) if len(q) > 1 else 0.0,
        "sampled_joint_limit_violation": bool(position_excess > TOL),
        "sampled_velocity_limit_violation": bool(velocity_excess > TOL),
        "max_abs_sampled_velocity_rad_s": float(np.max(np.abs(dq))),
    }


def run_scene(scene: Scene) -> dict:
    """Call the same FSM handlers used by run_full_sequence, collecting a trace."""
    fsm = PickAndPlaceFSM()
    fsm.context.raw_cloud = make_cloud(scene)
    fsm.set_state(FSMState.IDLE)
    trace = []
    stale_command_on_failure = False
    for _ in range(MAX_STEPS):
        if fsm.state in (FSMState.SUCCESS, FSMState.FAILED):
            break
        stage = fsm.state.name
        start_q = fsm.context.current_q.copy()
        previous_trajectory = fsm.context.active_trajectory
        fsm.step()
        ctx = fsm.context
        entry = {"stage": stage, "next": fsm.state.name}
        if fsm.state == FSMState.FAILED:
            stale_command_on_failure = ctx.commanded_q_goal is not None
        # Detect newly generated samples, not any trajectory retained on failure.
        trajectory = ctx.active_trajectory
        if (
            fsm.state != FSMState.FAILED and trajectory is not None
            and trajectory is not previous_trajectory and ctx.commanded_q_goal is not None
        ):
            entry["trajectory"] = audit_trajectory(
                trajectory, start_q, ctx.commanded_q_goal,
                fsm.kinematics.config, ctx.commanded_duration_s,
            )
        trace.append(entry)
    ctx = fsm.context
    history = list(ctx.state_history)
    target = ctx.target_object
    grasp = ctx.active_grasp
    grasp_width = None if grasp is None else float(grasp.grasp_width)
    centroid_error_mm = None
    if scene.has_box and target is not None:
        gt = np.array([scene.x_m, scene.y_m, 0.005 + scene.height_m / 2])
        centroid_error_mm = float(np.linalg.norm(target.centroid - gt) * 1000)
    state_prefix = history[:-1] if fsm.state == FSMState.FAILED else history
    terminal = fsm.state in (FSMState.SUCCESS, FSMState.FAILED)
    return {
        "scene": asdict(scene),
        "terminal_state": fsm.state.name,
        "terminal": terminal,
        "planning_sequence_completed": fsm.state == FSMState.SUCCESS,
        "state_path_matches_prefix": state_prefix == list(STATE_PATH[:len(state_prefix)]),
        "trace": trace,
        "failure_message": ctx.error_message or None,
        "stale_command_metadata_on_failure": stale_command_on_failure,
        "centroid_error_mm": centroid_error_mm,
        "planned_grasp_width_m": grasp_width,
        "final_home_joint_error_rad": (
            float(np.max(np.abs(ctx.current_q - ctx.home_q))) if fsm.state == FSMState.SUCCESS else None
        ),
    }


def make_report(scenes=SCENES) -> dict:
    cases = [run_scene(scene) for scene in scenes]
    return {
        "schema_version": 1,
        "scope": "offline synthetic tabletop planning; no motion, contact dynamics, ROS or Gazebo",
        "cases": cases,
        "summary": {
            "cases": len(cases),
            "planning_sequence_completed": sum(c["planning_sequence_completed"] for c in cases),
            "failed": sum(c["terminal_state"] == "FAILED" for c in cases),
            "nonterminal": sum(not c["terminal"] for c in cases),
            "sampled_velocity_limit_flagged_cases": sum(
                any(e.get("trajectory", {}).get("sampled_velocity_limit_violation", False) for e in c["trace"])
                for c in cases
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--case", choices=["all", *(s.name for s in SCENES)], default="all")
    args = parser.parse_args()
    cases = SCENES if args.case == "all" else tuple(s for s in SCENES if s.name == args.case)
    # Completion of an individual planning sequence is not the process exit status.
    print(json.dumps(make_report(cases), indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()

