"""Inspect saved variable_scene_audit schema-v1 JSON (offline; no ROS or robot).

This checks report structure and accounting, not the truth of the source
measurements. A zero reported violation count is not evidence for samples
that are absent, nonfinite, or not measured.
"""
import argparse
import json
import math
import sys


class ReportError(ValueError):
    """Malformed or inconsistent saved audit report."""


def checked(condition, message):
    if not condition:
        raise ReportError(message)


def unique_object(pairs):
    result = {}
    for key, value in pairs:
        checked(key not in result, f"duplicate key: {key}")
        result[key] = value
    return result


def reject_constant(value):
    raise ReportError(f"non-standard JSON constant: {value}")


def finite_number(value):
    return type(value) in (int, float) and math.isfinite(value)


MOTION_STAGES = frozenset((
    "APPROACH_PRE_GRASP", "DESCEND_TO_GRASP", "LIFT_OBJECT", "TRANSFER",
    "DESCEND_TO_PLACE", "RETRACT_HOME",
))
STATE_PATH = (
    "IDLE", "PERCEIVE", "SEGMENT", "PLAN_GRASP", "APPROACH_PRE_GRASP",
    "DESCEND_TO_GRASP", "CLOSE_GRIPPER", "LIFT_OBJECT", "TRANSFER",
    "DESCEND_TO_PLACE", "OPEN_GRIPPER", "RETRACT_HOME", "SUCCESS",
)


def inspect_report(report):
    checked(isinstance(report, dict) and type(report.get("schema_version")) is int
            and report["schema_version"] == 1, "expected schema_version 1")
    checked(isinstance(report.get("scope"), str), "missing scope")
    cases = report.get("cases")
    checked(isinstance(cases, list) and cases, "expected nonempty cases")
    counts = dict(cases=len(cases), failed=0, nonterminal=0,
                  planning_sequence_completed=0, sampled_velocity_limit_flagged_cases=0)
    names, missing, nonfinite, flags = set(), [], [], []
    audited, reported_flags = 0, 0
    for idx, case in enumerate(cases):
        prefix = f"cases[{idx}]"
        checked(isinstance(case, dict), f"{prefix} must be object")
        scene = case.get("scene")
        checked(isinstance(scene, dict), f"{prefix}.scene must be object")
        name = scene.get("name")
        checked(isinstance(name, str) and name and name not in names,
                f"{prefix} invalid or duplicate scene name")
        names.add(name)
        terminal = case.get("terminal_state")
        checked(terminal in (*STATE_PATH, "FAILED"),
                f"{name} invalid terminal_state")
        complete = terminal == "SUCCESS"
        for key, expected in (("terminal", terminal in ("SUCCESS", "FAILED")),
                              ("planning_sequence_completed", complete)):
            checked(type(case.get(key)) is bool and case[key] == expected,
                    f"{name} inconsistent {key}")
        for key in ("state_path_matches_prefix", "stale_command_metadata_on_failure"):
            checked(type(case.get(key)) is bool, f"{name} missing boolean {key}")
        counts["failed"] += terminal == "FAILED"
        counts["nonterminal"] += not case["terminal"]
        counts["planning_sequence_completed"] += complete
        trace = case.get("trace")
        checked(isinstance(trace, list) and trace, f"{name} missing trace")
        transition = "IDLE"
        flagged = False
        for i, row in enumerate(trace):
            checked(isinstance(row, dict), f"{name} trace[{i}] must be object")
            stage, nxt = row.get("stage"), row.get("next")
            checked(stage == transition and stage in STATE_PATH[:-1]
                    and nxt in (*STATE_PATH, "FAILED"), f"{name} invalid trace transition {i}")
            checked(nxt in (STATE_PATH[STATE_PATH.index(stage) + 1], "FAILED"),
                    f"{name} unexpected trace transition {stage}->{nxt}")
            transition = nxt
            if "trajectory" not in row:
                if stage in MOTION_STAGES and nxt != "FAILED":
                    missing.append(f"{name}:{stage}")
                continue
            checked(stage in MOTION_STAGES and nxt != "FAILED",
                    f"{name}:{stage} unexpected trajectory record")
            traj = row["trajectory"]
            checked(isinstance(traj, dict), f"{name}:{stage} trajectory must be object")
            sample_count = traj.get("sample_count")
            checked(type(sample_count) is int and sample_count >= 0,
                    f"{name}:{stage} invalid sample_count")
            finite = traj.get("finite")
            checked(type(finite) is bool, f"{name}:{stage} missing finite boolean")
            if not finite:
                # Schema v1 intentionally omits all metrics in this branch.
                checked(set(traj) == {"finite", "sample_count"},
                        f"{name}:{stage} nonfinite record supplies unsupported metrics")
                nonfinite.append(f"{name}:{stage}")
                continue
            checked(sample_count >= 2, f"{name}:{stage} fewer than two audited samples")
            for key in ("strictly_increasing_time", "duration_matches",
                        "sampled_joint_limit_violation", "sampled_velocity_limit_violation"):
                checked(type(traj.get(key)) is bool, f"{name}:{stage} invalid {key}")
            for key in ("duration_s", "start_joint_error_rad", "end_joint_error_rad",
                        "max_sampled_joint_step_rad", "max_abs_sampled_velocity_rad_s"):
                val = traj.get(key)
                checked(finite_number(val) and val >= 0 and (key != "duration_s" or val > 0),
                        f"{name}:{stage} invalid {key}")
            for key in ("start_joint_rad", "goal_joint_rad"):
                vals = traj.get(key)
                checked(isinstance(vals, list) and len(vals) == 6
                        and all(finite_number(v) for v in vals), f"{name}:{stage} invalid {key}")
            audited += 1
            flagged |= traj["sampled_velocity_limit_violation"]
            if traj["sampled_joint_limit_violation"] or traj["sampled_velocity_limit_violation"]:
                flags.append(f"{name}:{stage}")
                reported_flags += 1
        checked(transition == terminal, f"{name} inconsistent terminal and trace")
        checked(case["state_path_matches_prefix"],
                f"{name} valid trace disagrees with reported state prefix")
        counts["sampled_velocity_limit_flagged_cases"] += flagged
    summary = report.get("summary")
    checked(isinstance(summary, dict), "missing summary")
    for key, expected in counts.items():
        checked(type(summary.get(key)) is int and summary[key] == expected,
                f"summary.{key} disagrees with cases")
    return {
        "scope": "saved report accounting only; no physical or safety validation",
        "schema_version": 1,
        "source_summary": counts,
        "finite_trajectory_records": audited,
        "flagged_finite_trajectory_records": reported_flags,
        "flagged_stage_ids": flags,
        "missing_trajectory_stage_ids": missing,
        "nonfinite_trajectory_stage_ids": nonfinite,
        "trajectory_metric_coverage": (
            "incomplete" if missing or nonfinite else
            "complete_for_reported_transitions" if audited else "not_applicable_no_motion_records"
        ),
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", help="Saved JSON report, or '-' for stdin")
    args = parser.parse_args(argv)
    try:
        if args.report == "-":
            report = json.load(sys.stdin, object_pairs_hook=unique_object,
                               parse_constant=reject_constant)
        else:
            with open(args.report, encoding="utf-8") as stream:
                report = json.load(stream, object_pairs_hook=unique_object,
                                   parse_constant=reject_constant)
        result = inspect_report(report)
    except (OSError, ValueError, TypeError, OverflowError) as exc:
        print(f"Report rejected: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(result, sort_keys=True, indent=2, allow_nan=False))
    # Incomplete coverage is materially different from a malformed report.
    return 3 if result["trajectory_metric_coverage"] == "incomplete" else 0


if __name__ == "__main__":
    sys.exit(main())
