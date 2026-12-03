"""Unit tests for strict causality, normalized depth curve geometry, and level notional volatility."""
import numpy as np
from lob_predict import N_LEVELS, extract_book_features, rolling_mean_std, sample_asof_chunk, flush_asof_tail


def _make_book(n, bid_notional_profile, ask_notional_profile, mid0=100.0, tick=0.01):
    arr = np.zeros((n, 100), dtype=np.float64)
    for t in range(n):
        for l in range(N_LEVELS):
            ap = mid0 + (l + 0.5) * tick
            bp = mid0 - (l + 0.5) * tick
            arr[t, 2 * l] = ap
            arr[t, 2 * l + 1] = ask_notional_profile[t, l] / ap
            arr[t, 50 + 2 * l] = bp
            arr[t, 50 + 2 * l + 1] = bid_notional_profile[t, l] / bp
    return arr


def test_asof_strict_causality():
    grid_vis = np.array([1000, 2000, 3000, 4000], dtype=np.int64)
    ts = np.array([500, 1000, 2500, 3001], dtype=np.int64)
    vals = np.array([[1.0], [2.0], [3.0], [999.0]], dtype=np.float64)
    out = np.full((4, 1), np.nan)
    valid = np.zeros(4, dtype=np.int8)
    cur = np.full(1, np.nan)
    gp, hc = sample_asof_chunk(ts, vals, grid_vis, 0, cur, False, out, valid)
    flush_asof_tail(grid_vis, gp, cur, hc, out, valid)
    assert np.all(valid == 1)
    assert np.allclose(out[:, 0], [2.0, 2.0, 3.0, 999.0]), out[:, 0]


def test_depth_curve_slope_and_curvature():
    l_idx = np.arange(N_LEVELS, dtype=np.float64)
    b_prof = np.tile(100.0 + 50.0 * l_idx, (5, 1))
    a_prof = np.tile(100.0 + 50.0 * (N_LEVELS - 1 - l_idx), (5, 1))
    res = extract_book_features(_make_book(5, b_prof, a_prof))
    assert res[8][0] > 0 and res[9][0] < 0
    assert res[12][0] > res[13][0]
    assert res[18][0] > res[19][0]


def test_notional_volatility_static_vs_flicker():
    n = 100
    static_wall = np.full(n, 50_000.0)
    flicker_wall = np.where(np.arange(n) % 2 == 0, 90_000.0, 10_000.0)
    ms, ss = rolling_mean_std(static_wall, 20)
    mf, sf = rolling_mean_std(flicker_wall, 20)
    assert ss[-1] < 1e-6
    assert (sf[-1] / mf[-1]) > 0.75
    flicker_mod = flicker_wall.copy(); flicker_mod[99] = 1e9
    _, sf2 = rolling_mean_std(flicker_mod, 20)
    assert abs(sf2[50] - sf[50]) == 0.0


if __name__ == "__main__":
    test_asof_strict_causality()
    test_depth_curve_slope_and_curvature()
    test_notional_volatility_static_vs_flicker()
    print("ALL LOB_ALPHA UNIT TESTS PASSED")
