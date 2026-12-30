"""Offline single-axis reference curves under shared speed and acceleration caps."""
import math

import numpy as np

from .trajectory import QuinticPolynomial, TrapezoidalProfile

DISTANCE = 1.5708  # rad
DURATION = 3.0     # s
SPEED_CAP = 1.2    # rad/s
ACCEL_CAP = 2.0    # rad/s^2


def septic(t):
    """Reference seventh-degree rest-to-rest curve with zero boundary jerk."""
    u = t/DURATION
    q = DISTANCE * u**4 * (35 - 84*u + 70*u**2 - 20*u**3)
    v = 140 * u**3 * (1-u)**3
    a = 420 * u**2 * (1-u)**2 * (1-2*u)
    j = 840 * u * (1-u) * (1 - 5*u + 5*u**2)
    return q, DISTANCE*v/DURATION, DISTANCE*a/DURATION**2, DISTANCE*j/DURATION**3


def compare(intervals):
    """Use acceleration at bin centres and zero acceleration in adjacent holds."""
    if type(intervals) is not int or intervals < 4 or intervals % 4:
        raise ValueError('Use a positive multiple of four to align all ramp boundaries')
    d, t = DISTANCE, DURATION
    step = t/intervals
    ramp = t/4
    plateau = d/(t-ramp)
    trap = TrapezoidalProfile(0, d, v_max=plateau, a_max=plateau/ramp)
    quintic = QuinticPolynomial(0, d, duration=t)
    if not math.isclose(trap.T, t):
        raise ValueError('Trapezoid duration mismatch')
    curves = (
        ('trapezoid', trap.eval, plateau, plateau/ramp),
        ('quintic', quintic.eval, 15*d/(8*t), 10*math.sqrt(3)*d/(3*t*t)),
        ('septic', septic, 35*d/(16*t), 420*d/(25*math.sqrt(5)*t*t)),
    )
    results = {}
    for name, evaluate, vmax, amax in curves:
        if vmax > SPEED_CAP or amax > ACCEL_CAP:
            raise ValueError(f'{name} violates the common kinematic caps')
        if not np.allclose([evaluate(0)[:2], evaluate(t)[:2]], [[0, 0], [d, 0]], atol=1e-12, rtol=0):
            raise ValueError(f'{name} has inconsistent endpoints')
        a = [evaluate((i+.5)*step)[2] for i in range(intervals)]
        delta = np.diff([0.0, *a, 0.0])
        results[name] = (vmax, amax, float(delta@delta)/step)
    return results


if __name__ == '__main__':
    print('profile,dt_ms,v_peak_rad_s,a_peak_rad_s2,sampled_squared_jerk_rad2_s5')
    for n in (300, 600, 1200):
        for label, (v, a, cost) in compare(n).items():
            print(f'{label},{1000*DURATION/n:g},{v:.6f},{a:.6f},{cost:.6f}')
