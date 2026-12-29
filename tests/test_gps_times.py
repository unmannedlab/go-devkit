"""GPS measurement times instead of arrival stamps."""

import numpy as np

from go_devkit.io.bag import steady_gps_times


def test_jitter_is_removed_and_the_median_delay_kept():
    rng = np.random.default_rng(0)
    utc = 1.7377e9 + np.arange(400) * 0.25
    arrival = utc + 0.1 + rng.uniform(-0.03, 0.03, utc.size)
    out = steady_gps_times(arrival[5:], arrival[:-1], utc[:-1])
    delay = np.median((arrival - utc)[5:-1])
    np.testing.assert_allclose(out[:-1], utc[5:-1] + delay, atol=2e-3)
    assert np.std(np.diff(out[:-1])) < 1e-5
    assert np.std(np.diff(arrival)) > 1e-2
    assert out[-1] == arrival[-1]  # no reference for the last fix


def test_unusable_references_change_nothing():
    arrival = 1.7377e9 + np.arange(50) * 0.25
    np.testing.assert_array_equal(steady_gps_times(arrival, [], []), arrival)
    np.testing.assert_array_equal(steady_gps_times(arrival, arrival + 0.1, arrival), arrival)
    np.testing.assert_array_equal(steady_gps_times(arrival, arrival, arrival - 18.0), arrival)


def test_median_delay_comes_from_all_fixes_not_from_the_good_ones():
    """Good fixes arrive sooner than poor ones; calibrated offsets refer to the median of all."""
    rng = np.random.default_rng(1)
    utc = 1.7377e9 + np.arange(600) * 0.25
    good = rng.random(utc.size) < 0.3
    arrival = utc + np.where(good, 0.085, 0.105) + rng.uniform(-0.002, 0.002, utc.size)
    subset = steady_gps_times(arrival[good], arrival, utc)
    np.testing.assert_allclose(subset - utc[good], 0.085, atol=2e-3)  # median of the survivors
    fixed = steady_gps_times(arrival[good], arrival, utc, arrival)
    np.testing.assert_allclose(fixed - utc[good], 0.105, atol=2e-3)  # median of all fixes
    np.testing.assert_array_equal(steady_gps_times(arrival, arrival, utc, arrival),
                                  steady_gps_times(arrival, arrival, utc))
