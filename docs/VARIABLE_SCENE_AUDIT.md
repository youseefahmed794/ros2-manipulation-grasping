# Fixed synthetic tabletop planning and transfer velocity audit

This is a software-only audit of the Python pick-and-place state machine. It is
**not a physical grasp success rate, Gazebo test, collision check, or a safety
certification**. No ROS node or robot command is involved. Joint velocities are
planned values, not measured velocities.

Run from the repository root (Python and NumPy, pytest for tests):

```sh
PYTHONPATH=. python -m manipulation_grasping.variable_scene_audit --case all
PYTHONPATH=. pytest test/test_variable_scene_audit.py -q
```

The CLI prints JSON to standard output. It never overwrites a tracked report.
Each scenario has fixed geometry and RNG seed; the six sampled motion stages
include timestamps, endpoints, joint-limit flags, and maximum planned velocity.
Negative controls are not success requirements: the table-only and
outside-ROI cases should fail before grasp planning; the invalid/over-budget
velocity policy cases are isolated unit tests. Exploratory geometry is not a
claim of generalization. A complete FSM denotes software stage completion,
not object contact or placement.

## Results on the reviewed code

Pinned baseline: `62d95eb43ab4d990e22b4f8afb659e5a8d91502d`.
All five box planning cases completed on both versions; the two no-visible-box
controls failed at segmentation. Position constraints remained unflagged on
sampled points. The 3.14 rad/s configured velocity limit was exceeded in 3 of 5
baseline transfer trajectories.

| Case | Baseline transfer duration (s) | Corrected duration (s) | Baseline peak (rad/s) | Corrected peak (rad/s) |
|---|---:|---:|---:|---:|
| nominal | 3.000 | 3.114 | 3.194 | 3.077 |
| near_left | 3.000 | 3.000 | 2.998 | 2.998 |
| far_right | 3.000 | 3.359 | 3.446 | 3.077 |
| rotated | 3.000 | 3.251 | 3.335 | 3.077 |
| wide | 3.000 | 3.000 | 3.026 | 3.026 |

The correction is confined to the transfer time law. A quintic with zero
endpoint velocity and acceleration has normalized position
`10u^3 - 15u^4 + 6u^5`, u=t/T. The derivative peaks at u=0.5, giving
`max |dq_j| = 1.875 * |q_goal_j - q_start_j| / T`. Select T at least 3 s,
large enough for 98% of every declared joint velocity limit; reject invalid
limits or an over-8-s duration budget, leaving margin under the ROS node's
default 10-s wait timeout. This is specific to this transfer quintic, not every
trajectory generator. It does not guarantee acceleration, torque, contact,
collision avoidance, or tracking performance, and a custom execution timeout
may differ. All tested motion-stage start/goal joint vectors, target grasp
widths, and state transitions were exactly equal before/after. The points along
the same normalized quintic are resampled at their adjusted times.

On the cloud review copy, all 26 Python tests passed and repeated JSON output
was byte-identical. Full ROS/Gazebo, C++ and hardware tests were not run locally.

