import warnings
from types import SimpleNamespace

import numpy as np
import yfinance as yf
from scipy.optimize import minimize

# Silence yfinance's noisy FutureWarnings; leave other warnings visible.
warnings.filterwarnings("ignore", category=FutureWarning, module="yfinance")

# Fix random state so Monte Carlo results are reproducible across runs.
np.random.seed(42)

# ── Theme ─────────────────────────────────────────────────────────────────────
THEME = "light"  # switch to "dark" for the dark theme

if THEME == "light":
    BG      = "#f8f9fb"
    SURFACE = "#ffffff"
    BORDER  = "#e2e6ef"
    TEXT    = "#1a1d27"
    MUTED   = "#64748b"
    GOLD    = "#d4a017"
    CYAN    = "#0077b6"
    GREEN   = "#2d6a4f"
    ACCENT  = "#4361ee"
    LOSS    = "#dc2626"
else:
    BG      = "#0d0f14"
    SURFACE = "#13161d"
    BORDER  = "#2a2d36"
    TEXT    = "#e2e8f0"
    MUTED   = "#64748b"
    GOLD    = "#f5c518"
    CYAN    = "#00e5ff"
    GREEN   = "#39ff14"
    ACCENT  = "#7c6af7"
    LOSS    = "#f87171"


# ── Config ────────────────────────────────────────────────────────────────────
TICKERS      = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "XOM"]
START        = "2014-01-01"
END          = "2024-12-31"
N_PORTFOLIOS = 6_000
RISK_FREE    = 0.045  # ~10Y US Treasury yield as of 2026-04


# ── Data & calculations ───────────────────────────────────────────────────────

def load_data():
    raw = yf.download(
        TICKERS,
        start=START,
        end=END,
        auto_adjust=True,
        progress=False,
    )["Close"]

    raw.dropna(how="all", inplace=True)
    if raw.empty:
        raise RuntimeError(
            f"No usable price data returned for {TICKERS}. "
            "Check tickers, network connection, or yfinance status."
        )

    raw.ffill(inplace=True)
    raw.dropna(inplace=True)
    if raw.empty:
        raise RuntimeError("Price data exists, but no complete usable rows remain after cleaning.")

    log_ret = np.log(raw / raw.shift(1)).dropna()
    if log_ret.empty:
        raise RuntimeError("Not enough price observations to calculate returns.")

    ann_ret = log_ret.mean() * 252
    ann_cov = log_ret.cov() * 252
    return raw, ann_ret, ann_cov, log_ret


def monte_carlo(ann_ret, ann_cov):
    n = len(ann_ret)
    rets, vols, sharpes, weights = [], [], [], []
    for _ in range(N_PORTFOLIOS):
        # Dirichlet over ones gives weights that sum to 1 by construction —
        # avoids rejection sampling.
        w = np.random.dirichlet(np.ones(n))
        r = w @ ann_ret.values
        v = np.sqrt(w @ ann_cov.values @ w)
        s = (r - RISK_FREE) / v
        rets.append(r); vols.append(v); sharpes.append(s); weights.append(w)
    return np.array(rets), np.array(vols), np.array(sharpes), np.array(weights)


def optimize(ann_ret, ann_cov):
    """Returns (max_sharpe_weights, min_vol_weights) — both via SLSQP under
    long-only, fully-invested constraints."""
    n   = len(ann_ret)
    w0  = np.ones(n) / n
    bnd = [(0, 1)] * n
    con = {"type": "eq", "fun": lambda w: w.sum() - 1}
    ws = minimize(
        lambda w: -(w @ ann_ret.values - RISK_FREE) / np.sqrt(w @ ann_cov.values @ w),
        w0, method="SLSQP", bounds=bnd, constraints=con,
    ).x
    wm = minimize(
        lambda w: np.sqrt(w @ ann_cov.values @ w),
        w0, method="SLSQP", bounds=bnd, constraints=con,
    ).x
    return ws, wm


def frontier_curve(ann_ret, ann_cov, n_pts=100):
    """Trace the full frontier curve by sweeping target returns from min to max
    asset return. The lower arm (below MVP return) is the inefficient region."""
    n   = len(ann_ret)
    bnd = [(0, 1)] * n
    con = {"type": "eq", "fun": lambda w: w.sum() - 1}

    tgts = np.linspace(ann_ret.min(), ann_ret.max(), n_pts)
    fvols = []
    for t in tgts:
        res = minimize(
            lambda w: np.sqrt(w @ ann_cov.values @ w),
            np.ones(n) / n,
            method="SLSQP",
            bounds=bnd,
            constraints=[con, {"type": "eq", "fun": lambda w, t=t: w @ ann_ret.values - t}],
        )
        fvols.append(res.fun if res.success else np.nan)
    return tgts, np.array(fvols)


def pf_stats(w, ann_ret, ann_cov):
    """Returns (annual_return, annual_vol, sharpe) for a given weight vector."""
    r = w @ ann_ret.values
    v = np.sqrt(w @ ann_cov.values @ w)
    return r, v, (r - RISK_FREE) / v


def cum_returns(log_ret, w):
    """Cumulative simple return of a daily-rebalanced portfolio with weights w.

    Converts log returns to simple returns first, then takes the weighted sum
    per day, then compounds. Using log returns directly with cumsum + exp would
    silently understate portfolio return by the convexity gap.
    """
    simple_ret = np.expm1(log_ret)
    daily_port = (simple_ret * w).sum(axis=1)
    return (1 + daily_port).cumprod() - 1


# ── Single-call orchestrator ──────────────────────────────────────────────────

def compute_all():
    """Run the full pipeline once and return all derived quantities.

    Called once at app startup (not at module import) so that import errors
    in yfinance don't prevent the Dash app from starting and surfacing a
    sensible error to the user.
    """
    prices, ann_ret, ann_cov, log_ret = load_data()
    mc_rets, mc_vols, mc_sharpe, mc_weights = monte_carlo(ann_ret, ann_cov)
    w_sharpe, w_minvol = optimize(ann_ret, ann_cov)
    ef_rets, ef_vols = frontier_curve(ann_ret, ann_cov)

    ret_s, vol_s, srp_s = pf_stats(w_sharpe, ann_ret, ann_cov)
    ret_m, vol_m, srp_m = pf_stats(w_minvol, ann_ret, ann_cov)

    corr   = log_ret.corr()
    cum_eq = cum_returns(log_ret, np.ones(len(TICKERS)) / len(TICKERS))
    cum_ms = cum_returns(log_ret, w_sharpe)
    cum_mv = cum_returns(log_ret, w_minvol)

    return SimpleNamespace(
        prices=prices, ann_ret=ann_ret, ann_cov=ann_cov, log_ret=log_ret,
        mc_rets=mc_rets, mc_vols=mc_vols, mc_sharpe=mc_sharpe, mc_weights=mc_weights,
        w_sharpe=w_sharpe, w_minvol=w_minvol,
        ef_rets=ef_rets, ef_vols=ef_vols,
        ret_s=ret_s, vol_s=vol_s, srp_s=srp_s,
        ret_m=ret_m, vol_m=vol_m, srp_m=srp_m,
        corr=corr, cum_eq=cum_eq, cum_ms=cum_ms, cum_mv=cum_mv,
    )
