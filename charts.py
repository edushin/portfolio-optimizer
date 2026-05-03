import numpy as np
import plotly.graph_objects as go
import plotly.express as px

from data import (
    THEME, TICKERS,
    SURFACE, BORDER, TEXT, MUTED,
    GOLD, CYAN, GREEN,
)

# ── Shared style constants ────────────────────────────────────────────────────
_legend_bg      = "rgba(248,249,251,0.92)" if THEME == "light" else "rgba(19,22,29,0.85)"
LEGEND_STYLE    = dict(bgcolor=_legend_bg, bordercolor=BORDER, borderwidth=1, font=dict(size=11))
HOVER_STYLE     = dict(bgcolor=SURFACE, font=dict(color=TEXT))
CHART_MARGIN    = dict(l=50, r=30, t=20, b=40)
# Frontier needs extra right margin for the Sharpe colourbar.
FRONTIER_MARGIN = dict(l=50, r=80, t=20, b=50)


# ── Plotly figures ────────────────────────────────────────────────────────────

def fig_frontier(r, highlight="sharpe"):
    fig = go.Figure()

    # Higher opacity floor on light theme so dimmed markers stay visible.
    inactive_opacity = 0.5 if THEME == "light" else 0.3
    sharpe_opacity = 1.0 if highlight == "sharpe" else inactive_opacity
    minvol_opacity = 1.0 if highlight == "minvol" else inactive_opacity

    scatter_colorscale = "Blues" if THEME == "light" else "Plasma"
    fig.add_trace(go.Scatter(
        x=r.mc_vols * 100, y=r.mc_rets * 100,
        mode="markers",
        marker=dict(
            color=r.mc_sharpe, colorscale=scatter_colorscale,
            size=4, opacity=0.4,
            colorbar=dict(
                title=dict(text="Sharpe", font=dict(color=TEXT, size=11)),
                thickness=12,
                tickfont=dict(color=TEXT, size=10),
            ),
        ),
        hovertemplate="Vol: %{x:.1f}%<br>Return: %{y:.1f}%<extra></extra>",
        name="Portfolios",
    ))

    # Split frontier into inefficient lower arm and efficient upper arm.
    # Boundaries use <=/>= so the MVP point belongs to both traces — visually
    # joins the dashed and solid segments without a gap.
    mask = ~np.isnan(r.ef_vols)
    mvp_return = r.ret_m
    inefficient_mask = mask & (r.ef_rets <= mvp_return)
    efficient_mask   = mask & (r.ef_rets >= mvp_return)

    fig.add_trace(go.Scatter(
        x=r.ef_vols[inefficient_mask] * 100,
        y=r.ef_rets[inefficient_mask] * 100,
        mode="lines",
        line=dict(color=MUTED, width=2, dash="dash"),
        name="Inefficient Region",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=r.ef_vols[efficient_mask] * 100,
        y=r.ef_rets[efficient_mask] * 100,
        mode="lines",
        line=dict(color=CYAN, width=2.5),
        name="Efficient Frontier",
        hoverinfo="skip",
    ))

    fig.add_trace(go.Scatter(
        x=[r.vol_s * 100], y=[r.ret_s * 100],
        mode="markers",
        opacity=sharpe_opacity,
        marker=dict(symbol="star", size=18, color=GOLD,
                    line=dict(color="white", width=1)),
        name=f"Max Sharpe  (SR={r.srp_s:.2f})",
        hovertemplate=(
            f"Max Sharpe<br>Return: {r.ret_s*100:.1f}%<br>"
            f"Vol: {r.vol_s*100:.1f}%<extra></extra>"
        ),
    ))

    fig.add_trace(go.Scatter(
        x=[r.vol_m * 100], y=[r.ret_m * 100],
        mode="markers",
        opacity=minvol_opacity,
        marker=dict(symbol="diamond", size=13, color=GREEN,
                    line=dict(color="white", width=1)),
        name=f"Min Volatility  (SR={r.srp_m:.2f})",
        hovertemplate=(
            f"Min Vol<br>Return: {r.ret_m*100:.1f}%<br>"
            f"Vol: {r.vol_m*100:.1f}%<extra></extra>"
        ),
    ))

    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="monospace"),
        xaxis=dict(
            title="Annual Volatility (%)",
            gridcolor=BORDER, zerolinecolor=BORDER,
            range=[r.mc_vols.min() * 100 - 2, r.mc_vols.max() * 100 + 2],
        ),
        yaxis=dict(title="Annual Return (%)", gridcolor=BORDER, zerolinecolor=BORDER),
        legend=dict(**LEGEND_STYLE, x=0.01, y=0.99, xanchor="left", yanchor="top"),
        hoverlabel=HOVER_STYLE,
        margin=FRONTIER_MARGIN,
        hovermode="closest",
    )
    return fig


def fig_weights(r, mode="sharpe"):
    w = r.w_sharpe if mode == "sharpe" else r.w_minvol
    order = np.argsort(w)[::-1]
    ticks = [TICKERS[i] for i in order]
    vals  = [w[i] * 100 for i in order]
    palette = px.colors.sequential.Blues_r if THEME == "light" else px.colors.sequential.Plasma_r
    colors = palette[:len(TICKERS)]

    fig = go.Figure(go.Bar(
        x=ticks, y=vals,
        marker_color=colors,
        text=[f"{v:.1f}%" for v in vals],
        textposition="outside",
        textfont=dict(color=TEXT, size=12),
        hovertemplate="%{x}: %{y:.1f}%<extra></extra>",
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="monospace"),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(title="Weight (%)", gridcolor=BORDER, zerolinecolor=BORDER, range=[0, max(vals) * 1.3]),
        hoverlabel=HOVER_STYLE,
        margin=CHART_MARGIN,
        showlegend=False,
    )
    return fig


def fig_cumulative(r):
    fig = go.Figure()
    for label, series, color in [
        ("Equal Weight", r.cum_eq, MUTED),
        ("Max Sharpe",   r.cum_ms, GOLD),
        ("Min Vol",      r.cum_mv, GREEN),
    ]:
        fig.add_trace(go.Scatter(
            x=series.index, y=series.values * 100,
            mode="lines", name=label,
            line=dict(color=color, width=2),
            hovertemplate="%{y:.1f}%<extra>" + label + "</extra>",
        ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="monospace"),
        xaxis=dict(gridcolor=BORDER, zerolinecolor=BORDER),
        yaxis=dict(
            title="Cumulative Return (%)",
            gridcolor=BORDER, zerolinecolor=BORDER,
            ticksuffix="%", tickformat=".0f",
        ),
        legend=dict(**LEGEND_STYLE),
        hoverlabel=HOVER_STYLE,
        margin=CHART_MARGIN,
        hovermode="x unified",
    )
    return fig


def fig_corr(r):
    fig = go.Figure(go.Heatmap(
        z=r.corr.values, x=TICKERS, y=TICKERS,
        colorscale="RdBu_r", zmid=0,
        text=[[f"{v:.2f}" for v in row] for row in r.corr.values],
        texttemplate="%{text}",
        textfont=dict(color=TEXT, size=11),
        hovertemplate="(%{x}, %{y}): %{z:.2f}<extra></extra>",
        colorbar=dict(thickness=12, tickfont=dict(color=TEXT)),
    ))
    fig.update_layout(
        paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor=SURFACE,
        font=dict(color=TEXT, family="monospace"),
        hoverlabel=HOVER_STYLE,
        margin=CHART_MARGIN,
        xaxis=dict(side="bottom"),
    )
    return fig
