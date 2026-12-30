"""Run under unittest or pytest with the source checkout on the Python path."""
import unittest
import numpy as np

from manipulation_grasping.benchmarks import ManipulationBenchmarkSuite
from manipulation_grasping.profile_study import (
    ACCEL_CAP, DISTANCE, DURATION, SPEED_CAP, compare, septic,
)
from manipulation_grasping.trajectory import QuinticPolynomial


class ProfileChecks(unittest.TestCase):
    def test_signed_endpoint_jerk(self):
        for q0, q1, t in [(0, 1.5708, 2), (.2, -.8, 1.5), (1., 1., 3.)]:
            poly = QuinticPolynomial(q0, q1, duration=t)
            for time, target in [(0, q0), (t, q1)]:
                np.testing.assert_allclose(poly.eval(time),
                                           [target, 0., 0., 60*(q1-q0)/t**3], atol=1e-11)

    def test_seventh_degree_reference_rest_conditions(self):
        for t, q in [(0, 0.), (DURATION, DISTANCE)]:
            np.testing.assert_allclose(septic(t), [q, 0., 0., 0.], atol=1e-12)

    def test_exact_cost_by_quadrature(self):
        # Five points integrate degree eight exactly up to floating point roundoff.
        nodes, weights = np.polynomial.legendre.leggauss(5)
        poly = QuinticPolynomial(0, DISTANCE, duration=DURATION)
        for evaluate, factor in ((poly.eval, 720), (septic, 1120)):
            values = [evaluate((x+1)*DURATION/2)[3]**2 for x in nodes]
            self.assertAlmostEqual(float(np.dot(weights, values))*DURATION/2,
                                   factor*DISTANCE**2/DURATION**5, places=10)

    def test_step_refinement(self):
        coarse, fine = compare(300), compare(1200)
        for name, factor in [('quintic', 720), ('septic', 1120)]:
            exact = factor*DISTANCE**2/DURATION**5
            self.assertLess(abs(fine[name][2]-exact), abs(coarse[name][2]-exact))
        self.assertAlmostEqual(fine['trapezoid'][2], 4*coarse['trapezoid'][2])

    def test_shared_limits(self):
        for v, a, cost in compare(600).values():
            self.assertLessEqual(v, SPEED_CAP)
            self.assertLessEqual(a, ACCEL_CAP)
            self.assertGreater(cost, 0.)

    def test_grid_requires_aligned_switches(self):
        for n in (0, -4, 999, 4.5, True):
            with self.assertRaises(ValueError):
                compare(n)

    def test_legacy_durations_and_sample_convention(self):
        rows = ManipulationBenchmarkSuite().run_trajectory_benchmark()
        np.testing.assert_allclose([r.duration_s for r in rows], [2., 1.909, 2.])
        self.assertAlmostEqual(rows[-1].integrated_squared_jerk, 56.214213991, places=8)
        self.assertGreater(rows[-1].integrated_squared_jerk, 720*1.5708**2/2**5)
