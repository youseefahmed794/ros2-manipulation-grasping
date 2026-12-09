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

- **Recorded 2026-12-09:** `colcon test-result` 24 entries, 0 errors, 0 failures, 0 skipped (17 Python tests via six ament pytest wrappers plus the C++ TCP regression, error norm `0.000000 m`); standalone `pytest` 17 passed in 23.83 s.
- The earlier README figure of 23 tests could not be reproduced and was corrected to the observed count.

## 4. Scope and Non-Claims

- Verifies the kinematic forward-transform fix only.
- Gripper contact mechanics, Gazebo pick-and-place grasp success, and physical hardware calibration are not established by these checks.
- The benchmark figures in [README.md](../README.md) and [docs/BENCHMARK_REPORT.md](BENCHMARK_REPORT.md) were not rerun as part of this fix.
