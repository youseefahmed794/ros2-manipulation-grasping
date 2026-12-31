# TCP Offset Verification Guide

## 1. Defect and Fix

- **Defect:** The TCP offset was previously added along world Z after forward kinematics, which produces an incorrect TCP position whenever the wrist flange is tilted.
- **Fix:** [src/kinematics_engine.cpp](../src/kinematics_engine.cpp) transforms the TCP offset through the flange orientation `R_flange` (commit `f366d96`).
- **Regression test:** [test/test_tcp_offset_verification.cpp](../test/test_tcp_offset_verification.cpp) fails on the parent implementation with a `0.170453 m` position error and passes on this branch (`Error norm: 0.000000 m`); it is registered with CTest in [CMakeLists.txt](../CMakeLists.txt).

## 2. Reproduction Commands

From a ROS 2 Jazzy workspace root containing this package:

```bash
source /opt/ros/jazzy/setup.bash
colcon build --packages-select manipulation_grasping --event-handlers console_direct+
colcon test --packages-select manipulation_grasping
colcon test-result --verbose
```

Standalone Python test suite from the package directory:

```bash
PYTHONPATH=. python3 -m pytest -c /dev/null --noconftest -o addopts= -p no:cacheprovider -v test
```

## 3. Recorded Verification

- **Recorded 2026-12-09 (TCP fix branch):** `colcon test-result` 24 entries, 0 errors, 0 failures, 0 skipped (17 Python tests via six ament pytest wrappers plus the C++ TCP regression, error norm `0.000000 m`); standalone `pytest` 17 passed in 23.83 s.
- **Added 2026-12-20 (closed-loop feedback & `PointCloud2` branch):**
  - `manipulation_grasping/perception.py`: added `unpack_pointcloud2_xyz` (handles offsets, `point_step`, `row_step`, endianness, non-finite filtering, deterministic subsampling); verified by 2 new unit tests in `test/test_perception.py`.
  - `manipulation_grasping/fsm.py` & `scripts/pick_and_place_node.py`: added optional feedback tracking (`update_feedback`, `check_motion_converged`, `check_grasp_and_lift`), single-shot 8-joint trajectory publishing, external `/joint_states` suppression, `/camera/points` unpacking, and `/measure/cube` post-lift verification; verified by 2 new unit tests in `test/test_fsm.py`.
  - Updated test total: **21 Python tests + 1 C++ TCP regression = 22 tests** (plus ament wrappers under `colcon test`).
- The earlier README figure of 23 tests could not be reproduced and was corrected to match the verified count.

- **Recorded 2026-12-31 (merged main):** [GitHub Actions run 52985328519](https://github.com/youseefahmed794/ros2-manipulation-grasping/actions/runs/52985328519), commit `0c4df4d006872176429b665d22a997fe028feae3`, passed 34 standalone Python tests, the ROS 2 Jazzy colcon build and 8/8 CTest targets. The colcon summary reported 34 test entries, 0 errors, 0 failures and 0 skipped. The CTest target count includes wrappers and the standalone C++ TCP check; it is not an additional count of eight independent C++ tests. The December 20 count above is historical and is not the current suite count.

## 4. Scope and Non-Claims

- Offline Python tests verify kinematics/trajectory/perception/grasp math, `PointCloud2` unpacking, and FSM feedback helpers without ROS/Gazebo.
- C++ CTest regression verifies the tilted-flange TCP forward-transform fix only.
- Recorded single-run Gazebo Harmonic pick-and-place demo: [`demo-cloud-simulation-2026-12`](https://github.com/youseefahmed794/ros2-manipulation-grasping/releases/tag/demo-cloud-simulation-2026-12) (fixed target, `1.19 mm` horizontal pad offset, simulation only).
- Gripper contact physics benchmarks across randomized objects, vision-guided closed-loop Gazebo success rates, and physical hardware calibration are not established by these checks.
- The benchmark figures in [README.md](../README.md) and [docs/BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) were not rerun as part of the earlier fix PR or the 31 December CI. The current CI is software verification, not evidence of physical robot performance.
