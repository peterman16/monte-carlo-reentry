"""Compiled (Numba) RK45 for the reentry equations of motion: the same model as reentry.f.

A line-by-line port of scipy's solve_ivp(method="RK45") for this one problem, so the
whole flight runs as machine code instead of ~600-2000 Python calls of f per run:

  * Dormand-Prince 5(4) tableau, error control, step-size factors and initial step
    exactly as scipy.integrate._ivp.rk.RK45 and common.select_initial_step.
  * Dense output: scipy's quartic interpolant, Q = K^T P per step.
  * Terminal events, falling through the ground and through an optional altitude
    (direction -1, as reentry.fly_from uses them). The crossing is found on the
    step's dense output, by bisection to scipy's brentq tolerance (4 eps (1 + |t|)).

Results match scipy to within the solver tolerance, not bit for bit (sums are taken
in a different order); tests/test_reentry.py pins them together.

Layout and frames as reentry.py: state REENTRY_X (r_BN_N, v_BN_N) in N, w_EN_N is
Earth's angular velocity in N, the atmosphere co-rotates with E.
"""
from __future__ import annotations

import math

import numpy as np
from numba import njit

# Dormand-Prince 5(4), as scipy's RK45.
_C = np.array([0, 1 / 5, 3 / 10, 4 / 5, 8 / 9, 1])
_A = np.array([
    [0, 0, 0, 0, 0],
    [1 / 5, 0, 0, 0, 0],
    [3 / 40, 9 / 40, 0, 0, 0],
    [44 / 45, -56 / 15, 32 / 9, 0, 0],
    [19372 / 6561, -25360 / 2187, 64448 / 6561, -212 / 729, 0],
    [9017 / 3168, -355 / 33, 46732 / 5247, 49 / 176, -5103 / 18656],
])
_B = np.array([35 / 384, 0, 500 / 1113, 125 / 192, -2187 / 6784, 11 / 84])
_E = np.array([-71 / 57600, 0, 71 / 16695, -71 / 1920, 17253 / 339200, -22 / 525, 1 / 40])
_P = np.array([
    [1, -8048581381 / 2820520608, 8663915743 / 2820520608, -12715105075 / 11282082432],
    [0, 0, 0, 0],
    [0, 131558114200 / 32700410799, -68118460800 / 10900136933, 87487479700 / 32700410799],
    [0, -1754552775 / 470086768, 14199869525 / 1410260304, -10690763975 / 1880347072],
    [0, 127303824393 / 49829197408, -318862633887 / 49829197408, 701980252875 / 199316789632],
    [0, -282668133 / 205662961, 2019193451 / 616988883, -1453857185 / 822651844],
    [0, 40617522 / 29380423, -110615467 / 29380423, 69997945 / 29380423],
])
SAFETY = 0.9
MIN_FACTOR = 0.2
MAX_FACTOR = 10.0
ERROR_EXPONENT = -1 / 5  # -1 / (error estimator order + 1)
EPS = np.finfo(float).eps

STATUS_END = 0  # reached t_bound
STATUS_EVENT = 1  # a terminal event
STATUS_FAILED = -1  # step size underflow
EVENT_NONE, EVENT_GROUND, EVENT_STOP = -1, 0, 1


@njit(cache=True)
def f_kernel(x_reentry, xdot_reentry, mu, r_earth, rho_surface, scale_height, beta, w_EN_N):
    """reentry.f for one state, written into xdot_reentry. rho_surface = density_factor * rho0."""
    r_BN_N = x_reentry[0:3]
    v_BN_N = x_reentry[3:6]
    rmag_BN = math.sqrt(r_BN_N[0] ** 2 + r_BN_N[1] ** 2 + r_BN_N[2] ** 2)
    rho = rho_surface * math.exp(-(rmag_BN - r_earth) / scale_height)
    gravity = -mu / rmag_BN**3
    # Velocity relative to the co-rotating air: v_BE_N__dE = v_BN_N - w_EN_N x r_BN_N.
    v_BE_N__dE = np.empty(3)
    v_BE_N__dE[0] = v_BN_N[0] - (w_EN_N[1] * r_BN_N[2] - w_EN_N[2] * r_BN_N[1])
    v_BE_N__dE[1] = v_BN_N[1] - (w_EN_N[2] * r_BN_N[0] - w_EN_N[0] * r_BN_N[2])
    v_BE_N__dE[2] = v_BN_N[2] - (w_EN_N[0] * r_BN_N[1] - w_EN_N[1] * r_BN_N[0])
    vmag_BE__dE = math.sqrt(v_BE_N__dE[0] ** 2 + v_BE_N__dE[1] ** 2 + v_BE_N__dE[2] ** 2)
    drag = -rho * vmag_BE__dE / (2 * beta)
    for k in range(3):
        xdot_reentry[k] = v_BN_N[k]
        xdot_reentry[3 + k] = gravity * r_BN_N[k] + drag * v_BE_N__dE[k]


@njit(cache=True)
def _rms(x, scale):
    total = 0.0
    for k in range(x.size):
        total += (x[k] / scale[k]) ** 2
    return math.sqrt(total / x.size)


@njit(cache=True)
def _dense(t, t_old, h, y_old, Q):
    """scipy's RkDenseOutput at one t inside the step from t_old (length h)."""
    x = (t - t_old) / h
    y = y_old.copy()
    p = x
    for j in range(4):
        for k in range(y.size):
            y[k] += h * Q[k, j] * p
        p *= x
    return y


@njit(cache=True)
def _altitude(y, r_earth):
    return math.sqrt(y[0] ** 2 + y[1] ** 2 + y[2] ** 2) - r_earth


@njit(cache=True)
def _event_time(t_old, t_new, h, y_old, Q, r_earth, level):
    """Instant where the altitude falls through level inside the step: bisection on the dense output."""
    a, b = t_old, t_new
    while b - a > 4 * EPS * (1 + abs(b)):
        m = 0.5 * (a + b)
        if m <= a or m >= b:
            break
        if _altitude(_dense(m, t_old, h, y_old, Q), r_earth) - level > 0:
            a = m
        else:
            b = m
    return b


@njit(cache=True)
def integrate(t0, y0, t_bound, rtol, atol, mu, r_earth, rho_surface, scale_height, beta, w_EN_N, altitude_stop):
    """Integrate from (t0, y0) until t_bound, the ground or altitude_stop (nan: none), falling.

    Returns (ts (n+1,), ys (n+1, 6), hs (n,), Qs (n, 6, 4), status, event). Step k's
    interpolant starts at ts[k] and was built for length hs[k]; the last step's
    stored end ts[n] is the event instant when an event ended the flight.
    """
    n_state = y0.size
    capacity = 256
    ts = np.empty(capacity)
    ys = np.empty((capacity, n_state))
    Qs = np.empty((capacity, n_state, 4))
    hs = np.empty(capacity)
    ts[0] = t0
    ys[0] = y0
    n_steps = 0

    f = np.empty(n_state)
    f_kernel(y0, f, mu, r_earth, rho_surface, scale_height, beta, w_EN_N)
    K = np.empty((7, n_state))
    y_stage = np.empty(n_state)
    error = np.empty(n_state)
    scale = np.empty(n_state)

    # Initial step (scipy common.select_initial_step, order 4).
    interval_length = abs(t_bound - t0)
    for k in range(n_state):
        scale[k] = atol + abs(y0[k]) * rtol
    d0, d1 = _rms(y0, scale), _rms(f, scale)
    h0 = 1e-6 if (d0 < 1e-5 or d1 < 1e-5) else 0.01 * d0 / d1
    h0 = min(h0, interval_length)
    for k in range(n_state):
        y_stage[k] = y0[k] + h0 * f[k]
    f1 = np.empty(n_state)
    f_kernel(y_stage, f1, mu, r_earth, rho_surface, scale_height, beta, w_EN_N)
    for k in range(n_state):
        error[k] = f1[k] - f[k]
    d2 = _rms(error, scale) / h0
    if d1 <= 1e-15 and d2 <= 1e-15:
        h1 = max(1e-6, h0 * 1e-3)
    else:
        h1 = (0.01 / max(d1, d2)) ** (1 / 5)
    h_abs = min(100 * h0, h1, interval_length)

    t = t0
    y = y0.copy()
    stop = not math.isnan(altitude_stop)
    g_ground = _altitude(y, r_earth)
    g_stop = g_ground - altitude_stop if stop else 0.0
    status, event = STATUS_END, EVENT_NONE
    y_new = np.empty(n_state)
    f_new = np.empty(n_state)

    while True:
        # --- one accepted step (scipy RungeKutta._step_impl) ---
        min_step = 10 * abs(np.nextafter(t, np.inf) - t)
        if h_abs < min_step:
            h_abs = min_step
        step_rejected = False
        while True:
            if h_abs < min_step:
                status = STATUS_FAILED
                break
            t_new = t + h_abs
            if t_new - t_bound > 0:
                t_new = t_bound
            h = t_new - t
            h_abs = abs(h)

            for k in range(n_state):
                K[0, k] = f[k]
            for s in range(1, 6):
                for k in range(n_state):
                    dy = 0.0
                    for j in range(s):
                        dy += K[j, k] * _A[s, j]
                    y_stage[k] = y[k] + dy * h
                f_kernel(y_stage, K[s], mu, r_earth, rho_surface, scale_height, beta, w_EN_N)
            for k in range(n_state):
                total = 0.0
                for j in range(6):
                    total += K[j, k] * _B[j]
                y_new[k] = y[k] + h * total
            f_kernel(y_new, f_new, mu, r_earth, rho_surface, scale_height, beta, w_EN_N)
            for k in range(n_state):
                K[6, k] = f_new[k]
                total = 0.0
                for j in range(7):
                    total += K[j, k] * _E[j]
                error[k] = total * h
                scale[k] = atol + max(abs(y[k]), abs(y_new[k])) * rtol
            error_norm = _rms(error, scale)

            if error_norm < 1:
                factor = MAX_FACTOR if error_norm == 0 else min(MAX_FACTOR, SAFETY * error_norm**ERROR_EXPONENT)
                if step_rejected:
                    factor = min(1.0, factor)
                h_abs *= factor
                break
            h_abs *= max(MIN_FACTOR, SAFETY * error_norm**ERROR_EXPONENT)
            step_rejected = True
        if status == STATUS_FAILED:
            break

        # --- store the step and its dense output ---
        if n_steps + 1 >= capacity:
            capacity *= 2
            ts_more, ys_more = np.empty(capacity), np.empty((capacity, n_state))
            hs_more, Qs_more = np.empty(capacity), np.empty((capacity, n_state, 4))
            ts_more[:n_steps + 1], ys_more[:n_steps + 1] = ts[:n_steps + 1], ys[:n_steps + 1]
            hs_more[:n_steps], Qs_more[:n_steps] = hs[:n_steps], Qs[:n_steps]
            ts, ys, hs, Qs = ts_more, ys_more, hs_more, Qs_more
        hs[n_steps] = h
        Q = Qs[n_steps]
        for k in range(n_state):
            for j in range(4):
                total = 0.0
                for i in range(7):
                    total += K[i, k] * _P[i, j]
                Q[k, j] = total

        # --- terminal events, falling through the level (scipy find_active_events, direction -1) ---
        g_ground_new = _altitude(y_new, r_earth)
        g_stop_new = g_ground_new - altitude_stop if stop else 0.0
        t_event, level = np.inf, 0.0
        if g_ground >= 0 and g_ground_new <= 0:
            t_event, level, event = _event_time(t, t_new, h, y, Q, r_earth, 0.0), 0.0, EVENT_GROUND
        if stop and g_stop >= 0 and g_stop_new <= 0:
            t_stop = _event_time(t, t_new, h, y, Q, r_earth, altitude_stop)
            if t_stop < t_event:
                t_event, event = t_stop, EVENT_STOP
        n_steps += 1
        if event != EVENT_NONE:
            ts[n_steps] = t_event
            ys[n_steps] = _dense(t_event, t, h, y, Q)
            status = STATUS_EVENT
            break
        ts[n_steps] = t_new
        ys[n_steps] = y_new
        t = t_new
        y[:] = y_new
        f[:] = f_new
        g_ground, g_stop = g_ground_new, g_stop_new
        if t == t_bound:
            break

    return ts[:n_steps + 1].copy(), ys[:n_steps + 1].copy(), hs[:n_steps].copy(), Qs[:n_steps].copy(), status, event


@njit(cache=True)
def dense_many(ts, ys, hs, Qs, ts_query):
    """Dense output at each of ts_query, shape (6, m), as scipy's OdeSolution (segment by searchsorted, side left)."""
    n_segments = Qs.shape[0]
    out = np.empty((ys.shape[1], ts_query.size))
    for q in range(ts_query.size):
        segment = np.searchsorted(ts, ts_query[q]) - 1
        segment = min(max(segment, 0), n_segments - 1)
        out[:, q] = _dense(ts_query[q], ts[segment], hs[segment], ys[segment], Qs[segment])
    return out
