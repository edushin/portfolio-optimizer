import dash
from dash import dcc, html, Input, Output

from data import (
    compute_all,
    TICKERS, START, END, N_PORTFOLIOS, RISK_FREE,
    BG, SURFACE, BORDER, TEXT, MUTED,
    GOLD, CYAN, GREEN, ACCENT, LOSS,
)
from charts import fig_frontier, fig_weights, fig_cumulative, fig_corr


# Compute the full pipeline once at startup. If yfinance fails, the user gets
# a clear traceback here rather than a confusing partial Dash render.
results = compute_all()


# ── Layout helpers ────────────────────────────────────────────────────────────

def metric_card(label, value, color=TEXT):
    return html.Div(
        [
            html.Div(label, style={
                "fontSize": "11px", "color": MUTED, "marginBottom": "6px",
                "letterSpacing": "0.08em", "textTransform": "uppercase",
            }),
            html.Div(value, style={
                "fontSize": "26px", "fontWeight": "600",
                "color": color, "fontFamily": "monospace",
            }),
        ],
        style={
            "background": SURFACE,
            "border": f"1px solid {BORDER}",
            "borderRadius": "10px",
            "padding": "18px 20px",
            "flex": "1",
        },
    )


def chart_card(title, subtitle, figure, graph_id=None, flex="1", height="360px"):
    """Reusable card wrapper: title + subtitle + graph."""
    graph_kwargs = dict(figure=figure, style={"height": height}, config={"displayModeBar": False})
    if graph_id:
        graph_kwargs["id"] = graph_id
    return html.Div(
        [
            html.Div(title, style={
                "fontSize": "12px", "color": MUTED, "marginBottom": "4px",
                "letterSpacing": "0.06em", "textTransform": "uppercase",
            }),
            html.Div(subtitle, style={"fontSize": "11px", "color": MUTED, "marginBottom": "8px"}),
            dcc.Graph(**graph_kwargs),
        ],
        style={
            "flex": flex,
            "background": SURFACE,
            "border": f"1px solid {BORDER}",
            "borderRadius": "12px",
            "padding": "16px",
        },
    )


# ── App layout ────────────────────────────────────────────────────────────────

app = dash.Dash(__name__, title="Portfolio Optimizer")

app.layout = html.Div(
    style={
        "background": BG,
        "minHeight": "100vh",
        "padding": "28px 32px",
        "fontFamily": "monospace",
        "color": TEXT,
    },
    children=[
        # Header
        html.Div(
            [
                html.Div([
                    html.H1("Portfolio Optimizer", style={
                        "margin": "0", "fontSize": "22px",
                        "fontWeight": "600", "letterSpacing": "0.04em",
                    }),
                    html.Div(
                        f"{' · '.join(TICKERS)}  ·  {START} → {END}  ·  {N_PORTFOLIOS:,} simulations",
                        style={"fontSize": "12px", "color": MUTED, "marginTop": "4px"},
                    ),
                ]),
                html.Div("Modern Portfolio Theory", style={
                    "fontSize": "11px", "color": ACCENT,
                    "border": f"1px solid {ACCENT}",
                    "padding": "4px 12px", "borderRadius": "20px",
                }),
            ],
            style={
                "display": "flex",
                "justifyContent": "space-between",
                "alignItems": "center",
                "marginBottom": "28px",
            },
        ),

        # Toggle
        html.Div(
            [
                html.Span("View: ", style={"color": MUTED, "fontSize": "13px", "marginRight": "10px"}),
                dcc.RadioItems(
                    id="mode-toggle",
                    options=[
                        {"label": "Max Sharpe", "value": "sharpe"},
                        {"label": "Min Volatility", "value": "minvol"},
                    ],
                    value="sharpe",
                    inline=True,
                    labelStyle={"marginRight": "20px", "fontSize": "13px", "cursor": "pointer"},
                ),
            ],
            style={"marginBottom": "20px"},
        ),

        # Metric cards
        html.Div(id="metric-cards", style={"display": "flex", "gap": "12px", "marginBottom": "24px"}),

        # Row 1: Frontier + Weights
        html.Div(
            [
                chart_card(
                    "Efficient Frontier",
                    "The solid curve is the best return achievable at each level of risk. "
                    "The dashed segment is the inefficient lower arm of the frontier.",
                    figure=fig_frontier(results),
                    graph_id="frontier-chart",
                    flex="2",
                    height="360px",
                ),
                chart_card(
                    "Optimal Weights",
                    "How the dollar splits across the universe under the selected strategy.",
                    figure=fig_weights(results),
                    graph_id="weights-chart",
                    flex="1",
                    height="360px",
                ),
            ],
            style={"display": "flex", "gap": "16px", "marginBottom": "16px"},
        ),

        # Row 2: Cumulative + Correlation
        html.Div(
            [
                chart_card(
                    "Cumulative Returns vs Equal Weight",
                    "Max-Sharpe vs Min-Vol vs Equal-Weight, indexed to 0% on day 1.",
                    figure=fig_cumulative(results),
                    flex="2",
                    height="300px",
                ),
                chart_card(
                    "Correlation Matrix",
                    "Pairwise daily-return correlation. Diversification is hardest when this map is mostly red.",
                    figure=fig_corr(results),
                    flex="1",
                    height="300px",
                ),
            ],
            style={"display": "flex", "gap": "16px"},
        ),
    ],
)


# ── Callbacks ─────────────────────────────────────────────────────────────────

@app.callback(
    Output("metric-cards", "children"),
    Output("weights-chart", "figure"),
    Output("frontier-chart", "figure"),
    Input("mode-toggle", "value"),
)
def update(mode):
    if mode == "sharpe":
        r, v, s, label = results.ret_s, results.vol_s, results.srp_s, "Max Sharpe"
    else:
        r, v, s, label = results.ret_m, results.vol_m, results.srp_m, "Min Volatility"

    cards = [
        metric_card("Strategy",       label,                GOLD if mode == "sharpe" else GREEN),
        metric_card("Annual Return",  f"{r*100:+.1f}%",     GREEN if r > 0 else LOSS),
        metric_card("Volatility",     f"{v*100:.1f}%",      TEXT),
        metric_card("Sharpe Ratio",   f"{s:.3f}",           CYAN),
        metric_card("Risk-Free Rate", f"{RISK_FREE*100:.1f}%", MUTED),
    ]
    return cards, fig_weights(results, mode), fig_frontier(results, mode)


# ── Run ───────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("\nDashboard running at  http://localhost:8050\n")
    app.run(debug=False)
