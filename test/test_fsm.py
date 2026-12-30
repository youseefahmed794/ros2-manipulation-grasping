import pytest
import numpy as np

from manipulation_grasping.fsm import PickAndPlaceFSM, FSMState
from manipulation_grasping.perception import PointCloud


def test_fsm_initial_state():
    fsm = PickAndPlaceFSM()
    assert fsm.state == FSMState.IDLE
    assert fsm.context.cycle_count == 0


def test_fsm_full_successful_execution():
    fsm = PickAndPlaceFSM()
    success, history, elapsed = fsm.run_full_sequence()

    assert success, f"FSM failed to complete successfully! Error: {fsm.context.error_message}"
    assert fsm.state == FSMState.SUCCESS
    assert elapsed > 0.0

    # Ensure key manipulation states are traversed in correct order
    expected_states = [
        "PERCEIVE",
        "SEGMENT",
        "PLAN_GRASP",
        "APPROACH_PRE_GRASP",
        "DESCEND_TO_GRASP",
        "CLOSE_GRIPPER",
        "LIFT_OBJECT",
        "TRANSFER",
        "DESCEND_TO_PLACE",
        "OPEN_GRIPPER",
        "RETRACT_HOME",
        "SUCCESS"
    ]
    for state_name in expected_states:
        assert state_name in history, f"Expected state {state_name} not found in history: {history}"


def test_fsm_error_handling_empty_scene():
    fsm = PickAndPlaceFSM()
    # Provide empty point cloud to trigger perception failure
    empty_cloud = PointCloud(points=np.empty((0, 3)))
    success, history, _ = fsm.run_full_sequence(point_cloud=empty_cloud)

    assert not success
    assert fsm.state == FSMState.FAILED
    assert len(fsm.context.error_message) > 0


def test_fsm_motion_convergence_feedback():
    fsm = PickAndPlaceFSM()
    q_goal = fsm.context.home_q.copy()

    converged, max_q_err, tcp_err = fsm.check_motion_converged(
        q_goal, q_goal + 0.01, joint_tol_rad=0.06, tcp_tol_m=0.05
    )
    assert converged
    assert max_q_err == pytest.approx(0.01)
    assert tcp_err < 0.05

    converged_far, max_q_err_far, _ = fsm.check_motion_converged(
        q_goal, q_goal + 0.25, joint_tol_rad=0.06, tcp_tol_m=0.015
    )
    assert not converged_far
    assert max_q_err_far == pytest.approx(0.25)


def test_fsm_grasp_and_lift_check():
    fsm = PickAndPlaceFSM()
    fsm.context.pre_lift_object_z = 0.775

    fsm.update_feedback(measured_object_pos=np.array([0.45, 0.0, 0.895]))
    assert fsm.check_grasp_and_lift(min_lift_m=0.04)

    fsm.update_feedback(measured_object_pos=np.array([0.45, 0.0, 0.778]))
    assert not fsm.check_grasp_and_lift(min_lift_m=0.04)

