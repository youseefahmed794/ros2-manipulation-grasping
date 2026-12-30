import numpy as np
import pytest

from manipulation_grasping.variable_scene_audit import SCENES, make_cloud, make_report


def test_scene_fixtures_reproducible_and_varied():
    assert len({s.name for s in SCENES}) == len(SCENES) == 7
    for scene in SCENES:
        a, b = make_cloud(scene).points, make_cloud(scene).points
        assert np.array_equal(a, b)
        assert a.shape == ((3300 if scene.has_box else 2500), 3)
    assert not np.array_equal(make_cloud(SCENES[0]).points, make_cloud(SCENES[1]).points)


def test_variable_audit_nominal_and_negative_controls():
    report = make_report()
    nominal, near, far, rotated, wide, table, outside = report["cases"]
    assert "offline synthetic" in report["scope"]
    assert nominal["planning_sequence_completed"]
    assert nominal["terminal"] and nominal["state_path_matches_prefix"]
    assert nominal["final_home_joint_error_rad"] == 0.0
    trajectories = [row["trajectory"] for row in nominal["trace"] if "trajectory" in row]
    assert len(trajectories) == 6
    assert all(t["finite"] and t["strictly_increasing_time"] and t["duration_matches"] for t in trajectories)
    assert all(t["end_joint_error_rad"] < 1e-8 for t in trajectories)
    for negative in (table, outside):
        assert negative["terminal_state"] == "FAILED"
        assert negative["state_path_matches_prefix"]
        assert negative["failure_message"]
        assert not negative["planning_sequence_completed"]
        assert not negative["stale_command_metadata_on_failure"]
    for case in (nominal, near, far, rotated, wide):
        assert case["planning_sequence_completed"] and case["terminal"]
        assert case["state_path_matches_prefix"]
        assert case["final_home_joint_error_rad"] == 0.0
        motions = [r for r in case["trace"] if "trajectory" in r]
        assert len(motions) == 6
        for motion in motions:
            audit = motion["trajectory"]
            assert not audit["sampled_joint_limit_violation"]
            assert not audit["sampled_velocity_limit_violation"]
            assert audit["finite"] and audit["duration_matches"]
            if motion["stage"] == "TRANSFER":
                assert 3.0 <= audit["duration_s"] <= 8.0
                assert audit["max_abs_sampled_velocity_rad_s"] <= 0.98 * 3.14 + 1e-8
    assert report["summary"]["planning_sequence_completed"] == 5
    assert report["summary"]["failed"] == 2


def test_audit_flags_sampled_velocity_limit_without_claiming_failure():
    from manipulation_grasping.kinematics import KinematicsEngine
    from manipulation_grasping.trajectory import TrajectoryPoint
    from manipulation_grasping.variable_scene_audit import audit_trajectory

    cfg = KinematicsEngine().config
    q = np.zeros(6)
    points = [TrajectoryPoint(0.0, q, np.zeros(6), np.zeros(6)),
              TrajectoryPoint(1.0, q, cfg.joint_velocity_limits + 0.1, np.zeros(6))]
    audit = audit_trajectory(points, q, q, cfg, 1.0)
    assert audit["sampled_velocity_limit_violation"]
    assert not audit["sampled_joint_limit_violation"]
    assert audit["finite"] and audit["duration_matches"]



@pytest.mark.parametrize("limit,expected_error", [
    (0.0, "Invalid transfer velocity limit"),
    (0.001, "Required transfer duration exceeds"),
])
def test_transfer_rejects_invalid_or_unbounded_timing(monkeypatch, limit, expected_error):
    from manipulation_grasping.fsm import PickAndPlaceFSM, FSMState

    fsm = PickAndPlaceFSM()
    fsm.set_state(FSMState.TRANSFER)
    fsm.context.commanded_q_goal = fsm.context.current_q.copy()
    fsm.context.commanded_duration_s = 1.0
    fsm.kinematics.config.joint_velocity_limits[:] = limit
    monkeypatch.setattr(
        fsm.kinematics, "inverse_kinematics",
        lambda **kwargs: (True, kwargs["q_init"] + 0.2, 1, 0.0)
    )
    assert fsm.step() == FSMState.FAILED
    assert fsm.context.error_message.startswith(expected_error)
    assert fsm.context.commanded_q_goal is None
    assert fsm.context.active_trajectory is None
    assert fsm.context.commanded_duration_s == 0.0
