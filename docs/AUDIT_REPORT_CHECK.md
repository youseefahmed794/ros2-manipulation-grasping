# Saved synthetic audit report coverage checker (schema v1)

This standalone, standard-library checker inspects saved JSON produced by the
existing offline `manipulation_grasping.variable_scene_audit` CLI. It does not
run the planner, robot, Gazebo, ROS, or physical experiment. It does not
authenticate the source, independently reproduce the underlying measurements,
verify collision/contact/actuation, or certify safety.

The historical report counts cases containing a reported velocity-limit flag.
An absent trajectory record or the schema-v1 `finite: false` minimal record does
not contain a reported flag. Thus zero flags by itself is not evidence that
every expected record was measured. This reader preserves source counts,
recomputes their consistency, and separates finite records, reported flags,
missing records and nonfinite records. A failed case before any motion-stage
transition has no trajectory metrics, rather than a zero-violation measurement.

To inspect a saved file without changing it:

```sh
python -m manipulation_grasping.audit_report_check /path/to/report.json
```

Or pair the original, synthetic/offline producer with the reader:

```sh
set -o pipefail
PYTHONPATH=. python -m manipulation_grasping.variable_scene_audit --case all |
  PYTHONPATH=. python -m manipulation_grasping.audit_report_check -
```

Exit codes:
- 0: structurally consistent source accounting; includes reports where no motion
  records are applicable. **Not** a grasp-success or safety verdict; the JSON
  output separately reports any recorded constraint flags.
- 2: malformed or inconsistent report (diagnostic on stderr).
- 3: structurally consistent accounting, but missing/nonfinite trajectory
  metrics; inspect the explicit stage IDs.

The checker is intentionally tied to the present schema v1 and fixed
successful state sequence. It rejects unsupported schemas, malformed keys and
duplicate scene names, count discrepancies, trace contradictions, and
incomplete finite metric records. It does not overwrite the source report,
remove failures, adjust durations or change the existing FSM.
Output is a second, standalone JSON report.

Run the synthetic reader regressions from the repository root:
```sh
PYTHONPATH=. python -m unittest discover -s test -p 'test_audit_report_check.py' -v
```

On the unchanged PR #3 source, the seven-case offline report contained five
software sequence completions, two expected segmentation failures, 30 finite
trajectory records and zero reported joint/velocity-limit flagged records.
These are existing synthetic sample records, not a verified physical grasp or a
claim about contact, torque, collision or measured hardware velocity.
