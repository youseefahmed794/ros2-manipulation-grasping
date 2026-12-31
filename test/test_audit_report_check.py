"""Saved-report accounting regressions. Synthetic records, no planning or ROS."""
import copy
import io
import json
import unittest
from contextlib import redirect_stdout, redirect_stderr
from unittest.mock import patch

from manipulation_grasping import audit_report_check as checker


def fixture():
    record = {
        "sample_count": 2, "duration_s": 1.0, "finite": True,
        "strictly_increasing_time": True, "duration_matches": True,
        "start_joint_rad": [0.0] * 6, "goal_joint_rad": [0.0] * 6,
        "start_joint_error_rad": 0.0, "end_joint_error_rad": 0.0,
        "max_sampled_joint_step_rad": 0.0,
        "sampled_joint_limit_violation": False, "sampled_velocity_limit_violation": False,
        "max_abs_sampled_velocity_rad_s": 0.0,
    }
    trace = []
    for stage, nxt in zip(checker.STATE_PATH, checker.STATE_PATH[1:]):
        row = {"stage": stage, "next": nxt}
        if stage in checker.MOTION_STAGES:
            row["trajectory"] = copy.deepcopy(record)
        trace.append(row)
    case = {"scene": {"name": "synthetic_case"}, "terminal_state": "SUCCESS",
            "terminal": True, "planning_sequence_completed": True,
            "state_path_matches_prefix": True, "stale_command_metadata_on_failure": False,
            "trace": trace}
    summary = {"cases": 1, "failed": 0, "nonterminal": 0,
               "planning_sequence_completed": 1, "sampled_velocity_limit_flagged_cases": 0}
    return {"schema_version": 1, "scope": "synthetic fixture", "cases": [case], "summary": summary}


def transfer(report):
    return next(row for row in report["cases"][0]["trace"]
                if row["stage"] == "TRANSFER")


def invoke_json(raw):
    result, error = io.StringIO(), io.StringIO()
    with patch("sys.stdin", io.StringIO(raw)), redirect_stdout(result), redirect_stderr(error):
        status = checker.main(["-"])
    return status, result.getvalue(), error.getvalue()


class TestAuditReport(unittest.TestCase):
    def test_consistent_report(self):
        report = fixture()
        status, out, err = invoke_json(json.dumps(report))
        self.assertEqual(status, 0)
        self.assertEqual(err, "")
        result = json.loads(out)
        self.assertEqual(result["finite_trajectory_records"], 6)
        self.assertEqual(result["trajectory_metric_coverage"], "complete_for_reported_transitions")

    def test_missing_trajectory_is_incomplete_not_zero_violations(self):
        report = fixture()
        transfer(report).pop("trajectory")
        status, out, _ = invoke_json(json.dumps(report))
        self.assertEqual(status, 3)
        result = json.loads(out)
        self.assertEqual(result["source_summary"]["sampled_velocity_limit_flagged_cases"], 0)
        self.assertEqual(result["finite_trajectory_records"], 5)
        self.assertEqual(result["missing_trajectory_stage_ids"], ["synthetic_case:TRANSFER"])

    def test_nonfinite_record_is_incomplete_not_zero_violations(self):
        report = fixture()
        transfer(report)["trajectory"] = {"sample_count": 2, "finite": False}
        status, out, _ = invoke_json(json.dumps(report))
        self.assertEqual(status, 3)
        self.assertEqual(json.loads(out)["nonfinite_trajectory_stage_ids"], ["synthetic_case:TRANSFER"])

    def test_flag_recomputed_and_summary_mismatch_rejected(self):
        report = fixture()
        transfer(report)["trajectory"]["sampled_velocity_limit_violation"] = True
        self.assertEqual(invoke_json(json.dumps(report))[0], 2)
        report["summary"]["sampled_velocity_limit_flagged_cases"] = 1
        status, out, _ = invoke_json(json.dumps(report))
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out)["flagged_finite_trajectory_records"], 1)

    def test_required_boolean_and_sample_shape(self):
        for key, value in (("sample_count", 1), ("finite", 1),
                           ("max_abs_sampled_velocity_rad_s", "0"),
                           ("start_joint_rad", [0] * 5),
                           ("sampled_velocity_limit_violation", None)):
            with self.subTest(key=key):
                report = fixture()
                transfer(report)["trajectory"][key] = value
                self.assertEqual(invoke_json(json.dumps(report))[0], 2)

    def test_duplicate_scene_key_nan_and_nonfinite_overflow_rejected(self):
        report = fixture()
        report["cases"].append(copy.deepcopy(report["cases"][0]))
        self.assertEqual(invoke_json(json.dumps(report))[0], 2)
        self.assertEqual(invoke_json('{"schema_version":1,"schema_version":1}')[0], 2)
        self.assertEqual(invoke_json('{"schema_version":NaN}')[0], 2)
        self.assertEqual(invoke_json('{"schema_version":1e999}')[0], 2)

    def test_invalid_state_chain_rejected(self):
        report = fixture()
        transfer(report)["next"] = "SUCCESS"
        self.assertEqual(invoke_json(json.dumps(report))[0], 2)

    def test_failed_before_motion_does_not_claim_metrics(self):
        report = fixture()
        report["cases"][0].update(terminal_state="FAILED", planning_sequence_completed=False,
                                  trace=[{"stage": "IDLE", "next": "PERCEIVE"},
                                         {"stage": "PERCEIVE", "next": "SEGMENT"},
                                         {"stage": "SEGMENT", "next": "FAILED"}])
        report["summary"].update(failed=1, planning_sequence_completed=0)
        status, out, _ = invoke_json(json.dumps(report))
        self.assertEqual(status, 0)
        self.assertEqual(json.loads(out)["trajectory_metric_coverage"],
                         "not_applicable_no_motion_records")


if __name__ == "__main__":
    unittest.main()
