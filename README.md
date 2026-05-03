# Portfolio Optimizer

An interactive dashboard implementing **Modern Portfolio Theory (MPT)** in Python. Originally built on portfolio optimization concepts from the *Principles of Finance* course (Univ.Prof. Dr. Christian Wagner, WU Vienna) and refactored as a standalone project.

![Dashboard Preview](screenshot.png)

## What it does

Given a configurable set of tickers and a date range, the app:

1. Downloads daily price data via Yahoo Finance
2. Computes annualised log returns and a covariance matrix
3. Runs a **Monte Carlo simulation** (6,000 random portfolios) to map the opportunity set
4. Uses **numerical optimization (SLSQP)** to find:
   - The **Max Sharpe** portfolio: best risk-adjusted return
   - The **Min Volatility** portfolio: lowest possible portfolio risk
5. Traces the **Efficient Frontier**: the set of portfolios that maximise return for a given level of risk. The inefficient lower arm of the frontier (returns below the minimum-variance portfolio) is shown as a dashed grey line for completeness
6. Displays everything in an interactive **Plotly Dash** dashboard, with a single-flag light/dark theme switch

## Theory background

The project is grounded in Markowitz (1952) mean-variance optimization:

- **Expected return**: `μ_p = wᵀ μ`
- **Portfolio variance**: `σ²_p = wᵀ Σ w`
- **Sharpe Ratio**: `S = (μ_p - r_f) / σ_p`

Where `w` is the vector of portfolio weights, `μ` is the vector of annualised expected returns, `Σ` is the annualised covariance matrix, and `r_f` is the risk-free rate.

The efficient frontier is found by solving:

```
minimise  σ_p = √(wᵀΣw)
subject to  wᵀμ = target_return
            Σwᵢ = 1
            0 ≤ wᵢ ≤ 1  (long-only)
```

This is repeated for 100 target return levels to trace the full frontier.

> **Limitation:** all inputs are derived from historical data. The optimizer is backward-looking, so past returns and correlations are not guaranteed to persist. In practice, expected returns are notoriously difficult to estimate forward-looking, and small changes in inputs can produce very different optimal weights.

## Sample output

For the configured universe (Jan 2014 – Dec 2024):

- **Max Sharpe**: SR = 1.074, dominant weights NVDA and AAPL
- **Min Volatility**: σ ≈ 20.6% annualised, dominant XOM (lower correlation to tech)
- Equal-weight benchmark SR ≈ 0.838 — the optimizer meaningfully improves risk-adjusted returns by exploiting low correlation between energy (XOM) and tech

## Project structure

```
portfolio-optimizer/
├── data.py          # Data loading, Monte Carlo simulation, optimization, compute_all()
├── charts.py        # Plotly figure definitions (pure functions of results)
├── app.py           # Dash layout and callbacks
├── requirements.txt # Pinned dependency versions
├── screenshot.png   # Dashboard preview shown in this README
├── .gitignore
├── LICENSE
└── README.md
```

## How to run

```bash
# Install dependencies
pip install -r requirements.txt

# Run the dashboard
python app.py
```

Then open `http://localhost:8050` in your browser.

## Configuration

All parameters are set at the top of `data.py`:

```python
THEME        = "light"  # or "dark"
TICKERS      = ["AAPL", "MSFT", "GOOGL", "AMZN", "NVDA", "XOM"]
START        = "2014-01-01"
END          = "2024-12-31"
N_PORTFOLIOS = 6_000
RISK_FREE    = 0.045  # ~10Y US Treasury yield as of 2026-04
```

To change the universe, edit `TICKERS`. To switch themes, change `THEME` to `"dark"`.

## Requirements

See `requirements.txt` for pinned versions. Core dependencies:

```txt
dash==4.1.0
plotly==6.7.0
yfinance==0.2.66
numpy==2.3.3
pandas==2.3.2
scipy==1.17.1
```

## References

- Markowitz, H. (1952). *Portfolio Selection*. Journal of Finance, 7(1), 77–91.
- Sharpe, W. F. (1966). *Mutual Fund Performance*. Journal of Business, 39(1), 119–138.
