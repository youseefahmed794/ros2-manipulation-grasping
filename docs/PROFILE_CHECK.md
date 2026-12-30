# Joint trajectory comparison under common limits

## Correction to the archived benchmark

The original single-axis run used 1.5708 rad. Its linear and quintic motions
lasted 2 s. The trapezoid finished at 1.909 s. The sampled linear baseline sets
the endpoint velocities to zero and takes two numerical gradients. The trapezoid
uses a numerical gradient of acceleration, and the quintic uses analytical jerk.
The 5 ms endpoint-inclusive quintic sum was **56.214214 rad²/s⁵**. Relative to
that particular linear sample grid it was 99.999% lower after rounding to three
decimals. The [archived table](BENCHMARK_REPORT.md) rounded the difference to
100.0%. That percentage is unsuitable for comparing actuator wear or vibration.

For displacement h over time T, the rest-to-rest quintic has physical-time jerk

    j(t) = (60 h / T³) (1 − 6u + 6u²),    u = t / T

At both ends of the original positive move this is +11.781 rad/s³. Acceleration
is zero there. A stationary hold has zero jerk, so these joins are C². Integrating
the square of the polynomial within the motion gives 720 h²/T⁵, or 55.5167844
rad²/s⁵ for the original example. The sampled sum weights both endpoints fully.

## Equal-duration test

Move the same joint by 1.5708 rad in **3 s** with a common speed cap of 1.2 rad/s
and acceleration cap of 2 rad/s². Check the analytical extrema before scoring.
Use equal 0.75 s acceleration and deceleration ramps for the trapezoid.
For the comparison, the seventh-degree reference uses normalized displacement
35u⁴ − 84u⁵ + 70u⁶ − 20u⁷, with zero boundary jerk. It only runs in this
offline experiment. No production trajectory commands have changed.

Measure acceleration at each bin centre. Append one zero-acceleration hold
on each side. For all three methods compute the sum of squared consecutive
acceleration increments divided by the time step. The table reports rad²/s⁵
in the three sampled columns.

| Motion | Peak speed (rad/s) | Peak acceleration (rad/s²) | 10 ms | 5 ms | 2.5 ms |
| --- | ---: | ---: | ---: | ---: | ---: |
| Trapezoid | 0.698133 | 0.930844 | 346.588552 | 693.177104 | 1386.354208 |
| Quintic | 0.981750 | 1.007669 | 7.250132 | 7.280441 | 7.295634 |
| Seventh degree | 1.145375 | 1.311302 | 11.371497 | 11.372201 | 11.372378 |

The trapezoid has four acceleration jumps. Its sampled cost doubles each time
the step halves. The ideal jumps have no finite squared-jerk integral.
The quintic and seventh-degree costs approach 7.310852 and 11.372437 rad²/s⁵.
The latter equals 1120 h²/T⁵. Zero boundary jerk and minimum total squared jerk
are different design goals. Meeting these single-joint caps says nothing about
multi-axis torque limits, payloads or physical tracking.

## Reproduction

From a source checkout with Python 3 and NumPy, run

```bash
python3 -m manipulation_grasping.profile_study
python3 -m unittest discover -s test -p 'test_profile_study.py' -v
```

The [test suite](../test/test_profile_study.py) cross-checks both continuous
costs using five-point Gauss–Legendre quadrature, checks endpoint signs and
zero motion, and tests step refinement and kinematic limits. The archived
run and the matched experiment use different metrics and durations.
