"""Asymmetric-Intensity GLFT Base Market-Making Model (Separate Buy/Sell Arrival Fitting).

Mathematical formulation (Gueant-Lehalle-Fernandez-Tapia 2013 / Gueant 2017, extended to
separate bid/ask order-flow arrival intensities):
- Bid-side arrival intensity (market SELL orders hitting our resting BID at depth delta_b >= 0):
      lambda_b(delta_b) = A_b * exp(-k_b * delta_b)
- Ask-side arrival intensity (market BUY orders lifting our resting ASK at depth delta_a >= 0):
      lambda_a(delta_a) = A_a * exp(-k_a * delta_a)

Units:
- Prices & spreads : ticks
- Time             : seconds
- Volatility sigma : ticks / sqrt(second)
- Arrival A_b, A_a : arrivals / second at depth 0
- Decay   k_b, k_a : 1 / tick
- Inventory q      : order-size units (delta_qty = 1.0)
"""
import math
import numpy as np

try:
    from numba import njit
except ImportError:  # pragma: no cover - graceful pure-Python fallback
    def njit(*args, **kwargs):
        def _wrap(fn):
            return fn
        return _wrap


# =============================================================================
# 1. Separate Buy/Sell Arrival Intensity & Volatility Parameter Fitting
# =============================================================================

@njit(cache=False)
def push_depth(ring, idx, filled, counts, depth_bin):
    """Causal O(depth) ring buffer tracking cumulative penetration counts[j] = #{steps: depth >= j}."""
    n = ring.shape[0]
    max_b = counts.shape[0] - 1
    d = depth_bin
    if d < 0:
        d = 0
    elif d > max_b:
        d = max_b

    if filled == n:
        old = ring[idx]
        for j in range(1, old + 1):
            counts[j] -= 1
    else:
        filled += 1

    ring[idx] = d
    for j in range(1, d + 1):
        counts[j] += 1
    return (idx + 1) % n, filled


@njit(cache=False)
def push_mid_change(ring, idx, filled, s1, s2, dx):
    """Causal O(1) ring buffer tracking rolling sum & sum-of-squares of mid-price changes."""
    n = ring.shape[0]
    if filled == n:
        old = ring[idx]
        s1 -= old
        s2 -= old * old
    else:
        filled += 1
    ring[idx] = dx
    s1 += dx
    s2 += dx * dx
    return (idx + 1) % n, filled, s1, s2


@njit(cache=False)
def compute_sigma(filled, s1, s2, step_s):
    """Convert rolling mid-change moments (in ticks) to sigma in ticks / sqrt(second)."""
    if filled < 2 or step_s <= 0.0:
        return 0.0
    mean = s1 / filled
    var = s2 / filled - mean * mean
    if var <= 0.0:
        return 0.0
    return math.sqrt(var / step_s)


@njit(cache=False)
def fit_side_intensity(counts, n_steps, step_s, grid_ticks, min_count=10, min_bins=3):
    """Fit one side's exponential arrival intensity lambda(d) = A * exp(-k * d).

    Combines:
    1) Exact Poisson discrete-step hazard inversion:
           p_j = counts[j] / n_steps  =>  lambda_hat(d_j) = -ln(1 - p_j) / step_s
       removing high-rate saturation bias when multiple trades arrive in one step_s.
    2) Inverse-variance weighted least squares (w_j = counts[j], since Var(ln lambda_hat) ~ 1/c_j),
       preventing sparse noisy tail bins from distorting A and k.

    Returns
    -------
    (A_per_sec, k_per_tick, ok)
    """
    if n_steps <= 0 or step_s <= 0.0 or grid_ticks <= 0.0:
        return 0.0, 0.0, False
    sw = 0.0
    sx = 0.0
    sy = 0.0
    sxx = 0.0
    sxy = 0.0
    m = 0
    for j in range(1, counts.shape[0]):
        c = counts[j]
        if c < min_count:
            break
        p = float(c) / float(n_steps)
        if p >= 0.9999:
            p = 0.9999
        rate = -math.log(1.0 - p) / step_s
        x = float(j) * grid_ticks
        y = math.log(rate)
        w = float(c)
        sw += w
        sx += w * x
        sy += w * y
        sxx += w * x * x
        sxy += w * x * y
        m += 1
    if m < min_bins or sw <= 0.0:
        return 0.0, 0.0, False
    den = sw * sxx - sx * sx
    if den <= 0.0:
        return 0.0, 0.0, False
    slope = (sw * sxy - sx * sy) / den
    k = -slope
    if not (k > 0.0 and math.isfinite(k)):
        return 0.0, 0.0, False
    a = math.exp((sy - slope * sx) / sw)
    if not (a > 0.0 and math.isfinite(a)):
        return 0.0, 0.0, False
    return a, k, True


class AsymmetricGLFTFitter:
    """Streaming causal fitter for (sigma, A_b, k_b, A_a, k_a).

    Convention (matches Binance aggTrades `is_buyer_maker`):
    - Market SELL trade (`is_buyer_maker=True`, px < prev_mid) hits resting BIDs
      => downward penetration `prev_mid - px` feeds BID-side intensity (A_b, k_b).
    - Market BUY  trade (`is_buyer_maker=False`, px > prev_mid) lifts resting ASKs
      => upward penetration   `px - prev_mid` feeds ASK-side intensity (A_a, k_a).
    """

    def __init__(self, window_steps=6000, step_s=0.1, grid_ticks=1.0,
                 max_bins=500, min_count=10, min_bins=3):
        self.window_steps = int(window_steps)
        self.step_s = float(step_s)
        self.grid_ticks = float(grid_ticks)
        self.max_bins = int(max_bins)
        self.min_count = int(min_count)
        self.min_bins = int(min_bins)

        self.dx_ring = np.zeros(self.window_steps, dtype=np.float64)
        self.dx_idx = 0
        self.dx_filled = 0
        self.dx_s1 = 0.0
        self.dx_s2 = 0.0
        self.prev_mid = np.nan

        self.bid_ring = np.zeros(self.window_steps, dtype=np.int32)
        self.bid_counts = np.zeros(self.max_bins + 1, dtype=np.int64)
        self.bid_idx = 0
        self.bid_filled = 0

        self.ask_ring = np.zeros(self.window_steps, dtype=np.int32)
        self.ask_counts = np.zeros(self.max_bins + 1, dtype=np.int64)
        self.ask_idx = 0
        self.ask_filled = 0

        self.pool_ring = np.zeros(self.window_steps, dtype=np.int32)
        self.pool_counts = np.zeros(self.max_bins + 1, dtype=np.int64)
        self.pool_idx = 0
        self.pool_filled = 0

    def update_step(self, mid_tick, max_sell_pen_ticks=0.0, max_buy_pen_ticks=0.0):
        """Advance one fixed time step of length `step_s`."""
        if math.isfinite(self.prev_mid) and math.isfinite(mid_tick):
            dx = mid_tick - self.prev_mid
            self.dx_idx, self.dx_filled, self.dx_s1, self.dx_s2 = push_mid_change(
                self.dx_ring, self.dx_idx, self.dx_filled, self.dx_s1, self.dx_s2, dx
            )
        self.prev_mid = mid_tick

        b_bin = int(math.floor(max(0.0, max_sell_pen_ticks) / self.grid_ticks))
        a_bin = int(math.floor(max(0.0, max_buy_pen_ticks) / self.grid_ticks))
        p_bin = b_bin if b_bin >= a_bin else a_bin

        self.bid_idx, self.bid_filled = push_depth(
            self.bid_ring, self.bid_idx, self.bid_filled, self.bid_counts, b_bin
        )
        self.ask_idx, self.ask_filled = push_depth(
            self.ask_ring, self.ask_idx, self.ask_filled, self.ask_counts, a_bin
        )
        self.pool_idx, self.pool_filled = push_depth(
            self.pool_ring, self.pool_idx, self.pool_filled, self.pool_counts, p_bin
        )

    def fit(self, fallback_to_pooled=True):
        """Return dict with (sigma, A_b, k_b, A_a, k_a, ok_b, ok_a, used_fallback, ok)."""
        n_steps = max(self.bid_filled, 1)
        sigma = compute_sigma(self.dx_filled, self.dx_s1, self.dx_s2, self.step_s)

        a_b, k_b, ok_b = fit_side_intensity(
            self.bid_counts, n_steps, self.step_s, self.grid_ticks, self.min_count, self.min_bins
        )
        a_a, k_a, ok_a = fit_side_intensity(
            self.ask_counts, n_steps, self.step_s, self.grid_ticks, self.min_count, self.min_bins
        )

        used_fallback = False
        if fallback_to_pooled and (not ok_b or not ok_a):
            a_p, k_p, ok_p = fit_side_intensity(
                self.pool_counts, n_steps, self.step_s, self.grid_ticks, self.min_count, self.min_bins
            )
            if ok_p:
                if not ok_b:
                    a_b, k_b, ok_b = 0.5 * a_p, k_p, True
                    used_fallback = True
                if not ok_a:
                    a_a, k_a, ok_a = 0.5 * a_p, k_p, True
                    used_fallback = True

        return {
            "sigma": sigma,
            "A_b": a_b,
            "k_b": k_b,
            "A_a": a_a,
            "k_a": k_a,
            "ok_b": bool(ok_b),
            "ok_a": bool(ok_a),
            "used_fallback": used_fallback,
            "ok": bool(ok_b and ok_a and sigma > 0.0),
        }


# =============================================================================
# 2. Asymmetric GLFT Pricing: Closed-Form Approximation & Exact Finite-Cap HJB
# =============================================================================

@njit(cache=False)
def _eta_side(a, k, gamma, delta=1.0):
    """Side-specific Hamiltonian liquidity constant eta = (A*delta/k) * (1 + gamma*delta/k)^(-(1 + k/(gamma*delta)))."""
    ratio = gamma * delta / k
    return (a * delta / k) * ((1.0 + ratio) ** (-(1.0 + 1.0 / ratio)))


@njit(cache=False)
def asymmetric_glft_coefficients(a_b, k_b, a_a, k_a, sigma, gamma, delta=1.0):
    """Closed-form asymptotic asymmetric GLFT pricing parameters (generalizes Gueant 2017).

    Returns (half_b0, half_a0, skew_q) in ticks:
        delta_b*(q) = half_b0 + skew_q * q
        delta_a*(q) = half_a0 - skew_q * q
    """
    c1_b = math.log(1.0 + gamma * delta / k_b) / (gamma * delta)
    c1_a = math.log(1.0 + gamma * delta / k_a) / (gamma * delta)

    eta_b = _eta_side(a_b, k_b, gamma, delta)
    eta_a = _eta_side(a_a, k_a, gamma, delta)

    denom = eta_b * k_b * k_b + eta_a * k_a * k_a
    if denom <= 0.0:
        return c1_b, c1_a, 0.0

    alpha = sigma * math.sqrt(gamma / denom)
    beta = (eta_b * k_b - eta_a * k_a) / denom

    half_b0 = c1_b + 0.5 * alpha * delta + beta
    half_a0 = c1_a + 0.5 * alpha * delta - beta
    return half_b0, half_a0, alpha


@njit(cache=False)
def solve_asymmetric_glft_hjb(a_b, k_b, a_a, k_a, sigma, gamma, max_q=10,
                              delta=1.0, max_iter=20000, tol=1e-9):
    """Exact stationary HJB solver for finite inventory q in [-max_q, +max_q] with asymmetric (A_b,k_b,A_a,k_a).

    Returns (delta_b, delta_a, theta) arrays of length 2*max_q + 1 indexed by (q + max_q).
    """
    n = 2 * max_q + 1
    theta = np.zeros(n, dtype=np.float64)
    c1_b = math.log(1.0 + gamma * delta / k_b) / (gamma * delta)
    c1_a = math.log(1.0 + gamma * delta / k_a) / (gamma * delta)
    eta_b = _eta_side(a_b, k_b, gamma, delta)
    eta_a = _eta_side(a_a, k_a, gamma, delta)

    _, _, alpha = asymmetric_glft_coefficients(a_b, k_b, a_a, k_a, sigma, gamma, delta)
    denom = eta_b * k_b * k_b + eta_a * k_a * k_a
    beta = (eta_b * k_b - eta_a * k_a) / denom if denom > 0.0 else 0.0
    for idx in range(n):
        q = float(idx - max_q) * delta
        theta[idx] = -0.5 * alpha * q * q - beta * q

    lip = (eta_b * k_b + eta_a * k_a) / delta * 4.0 + 1.0
    dt = 0.25 / lip
    rhs = np.zeros(n, dtype=np.float64)

    for _ in range(max_iter):
        for idx in range(n):
            q = float(idx - max_q) * delta
            val = -0.5 * gamma * sigma * sigma * q * q
            if idx < n - 1:
                arg_b = (k_b / delta) * (theta[idx + 1] - theta[idx])
                if arg_b > 20.0:
                    arg_b = 20.0
                val += eta_b * math.exp(arg_b)
            if idx > 0:
                arg_a = (k_a / delta) * (theta[idx - 1] - theta[idx])
                if arg_a > 20.0:
                    arg_a = 20.0
                val += eta_a * math.exp(arg_a)
            rhs[idx] = val

        mu_star = rhs[max_q]
        max_diff = 0.0
        for idx in range(n):
            upd = dt * (rhs[idx] - mu_star)
            theta[idx] += upd
            ad = abs(upd)
            if ad > max_diff:
                max_diff = ad
        theta[max_q] = 0.0
        if max_diff < tol:
            break

    delta_b = np.full(n, np.nan, dtype=np.float64)
    delta_a = np.full(n, np.nan, dtype=np.float64)
    for idx in range(n):
        if idx < n - 1:
            delta_b[idx] = c1_b + (theta[idx] - theta[idx + 1]) / delta
        if idx > 0:
            delta_a[idx] = c1_a + (theta[idx] - theta[idx - 1]) / delta
    return delta_b, delta_a, theta


@njit(cache=False)
def asymmetric_glft_quotes(fair_tick, q_units, half_b0, half_a0, skew_q,
                           best_bid_tick, best_ask_tick, allow_inside=False):
    """Compute strictly passive (post-only) bid/ask quote ticks from asymmetric GLFT parameters."""
    bid = math.floor(fair_tick - (half_b0 + skew_q * q_units))
    ask = math.ceil(fair_tick + (half_a0 - skew_q * q_units))
    if allow_inside:
        if bid > best_ask_tick - 1:
            bid = best_ask_tick - 1
        if ask < best_bid_tick + 1:
            ask = best_bid_tick + 1
    else:
        if bid > best_bid_tick:
            bid = best_bid_tick
        if ask < best_ask_tick:
            ask = best_ask_tick
    if bid >= ask:
        bid = best_bid_tick
        ask = best_ask_tick
    return int(bid), int(ask)


# =============================================================================
# 3. Offline Batch Fitting Helper (for Binance aggTrades + BBO/mid arrays)
# =============================================================================

def fit_asymmetric_params_batch(mid_ticks, step_s, sell_pen_ticks, buy_pen_ticks,
                                grid_ticks=1.0, min_count=10, min_bins=3):
    """Fit (sigma, A_b, k_b, A_a, k_a) over a batch window of fixed-step observations."""
    n = len(mid_ticks)
    fitter = AsymmetricGLFTFitter(
        window_steps=n, step_s=step_s, grid_ticks=grid_ticks,
        min_count=min_count, min_bins=min_bins,
    )
    for i in range(n):
        fitter.update_step(float(mid_ticks[i]), float(sell_pen_ticks[i]), float(buy_pen_ticks[i]))
    return fitter.fit(fallback_to_pooled=True)


# =============================================================================
# 4. Built-in Verification & Self-Tests
# =============================================================================

def _run_self_tests():
    # Test 1: Exact reduction to symmetric GLFT when A_b == A_a and k_b == k_a
    a, k, sigma, gamma = 1.5, 0.25, 2.0, 0.05
    hb, ha, sk = asymmetric_glft_coefficients(a, k, a, k, sigma, gamma, 1.0)
    c1_ref = math.log(1.0 + gamma / k) / gamma
    c2_ref = math.sqrt(gamma / (2.0 * a * k) * (1.0 + gamma / k) ** (k / gamma + 1.0))
    assert abs(hb - (c1_ref + 0.5 * sigma * c2_ref)) < 1e-12
    assert abs(ha - (c1_ref + 0.5 * sigma * c2_ref)) < 1e-12
    assert abs(sk - sigma * c2_ref) < 1e-12

    # Test 2: Asymmetric sell-heavy flow widens bid & tightens ask at q=0
    a_b_t, k_b_t = 2.0, 0.15
    a_a_t, k_a_t = 0.8, 0.30
    hb2, ha2, sk2 = asymmetric_glft_coefficients(a_b_t, k_b_t, a_a_t, k_a_t, sigma, gamma, 1.0)
    db_hjb, da_hjb, _ = solve_asymmetric_glft_hjb(a_b_t, k_b_t, a_a_t, k_a_t, sigma, gamma, max_q=10)
    assert hb2 > ha2 and db_hjb[10] > da_hjb[10]
    assert abs(hb2 - db_hjb[10]) < 0.5 and abs(ha2 - da_hjb[10]) < 0.5
    assert np.all(np.diff(db_hjb[:-1]) > 0.0) and np.all(np.diff(da_hjb[1:]) < 0.0)

    # Test 3: Synthetic Poisson arrival + Brownian mid recovery via WLS + Poisson hazard inversion
    rng = np.random.default_rng(2026)
    step_s = 0.1
    n_steps = 30_000
    true_sigma = 1.8
    true_ab, true_kb = 1.6, 0.22
    true_aa, true_ka = 0.7, 0.38

    mid = 10000.0 + np.cumsum(rng.normal(0.0, true_sigma * math.sqrt(step_s), size=n_steps))
    n_sell = rng.poisson(true_ab * step_s, size=n_steps)
    n_buy = rng.poisson(true_aa * step_s, size=n_steps)
    sell_pen = np.zeros(n_steps)
    buy_pen = np.zeros(n_steps)
    for i in range(n_steps):
        if n_sell[i] > 0:
            sell_pen[i] = float(np.max(rng.exponential(1.0 / true_kb, size=n_sell[i])))
        if n_buy[i] > 0:
            buy_pen[i] = float(np.max(rng.exponential(1.0 / true_ka, size=n_buy[i])))

    fit = fit_asymmetric_params_batch(mid, step_s, sell_pen, buy_pen, grid_ticks=1.0, min_count=15)
    assert fit["ok"] and not fit["used_fallback"], fit
    assert abs(fit["sigma"] - true_sigma) / true_sigma < 0.05, fit
    assert abs(fit["k_b"] - true_kb) / true_kb < 0.05, fit
    assert abs(fit["k_a"] - true_ka) / true_ka < 0.05, fit
    assert abs(fit["A_b"] - true_ab) / true_ab < 0.05, fit
    assert abs(fit["A_a"] - true_aa) / true_aa < 0.05, fit

    print("ALL ASYMMETRIC GLFT SELF-TESTS PASSED (<5% recovery error!)")
    print(
        f"  Recovered: sigma={fit['sigma']:.3f} ({true_sigma}), "
        f"A_b={fit['A_b']:.3f} ({true_ab}), k_b={fit['k_b']:.3f} ({true_kb}), "
        f"A_a={fit['A_a']:.3f} ({true_aa}), k_a={fit['k_a']:.3f} ({true_ka})"
    )


if __name__ == "__main__":
    _run_self_tests()
