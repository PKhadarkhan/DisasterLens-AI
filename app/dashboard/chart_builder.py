from __future__ import annotations

from typing import Any

import plotly.graph_objects as go

DARK_BG = "#0d1117"
GRID_COL = "#1e2d3d"
TEXT_COL = "#8b949e"


def _base_layout(title: str, height: int = 240, showlegend: bool = False) -> dict:
    return dict(
        title=dict(
            text=title,
            font=dict(family="JetBrains Mono", size=11, color=TEXT_COL),
        ),
        paper_bgcolor=DARK_BG,
        plot_bgcolor=DARK_BG,
        font=dict(family="JetBrains Mono", size=10, color=TEXT_COL),
        margin=dict(l=40, r=20, t=38, b=36),
        height=height,
        showlegend=showlegend,
    )


def stacked_contribution_chart(zone_props: dict[str, Any]) -> go.Figure:
    """Stacked horizontal bar showing exact additive Visual + Text + Geo = S_fused."""
    img_c = float(zone_props.get("img_contribution", 0.0))
    txt_c = float(zone_props.get("txt_contribution", 0.0))
    geo_c = float(zone_props.get("geo_contribution", 0.0))
    s_fused = float(zone_props.get("S_fused", img_c + txt_c + geo_c))
    unc = zone_props.get("uncertainty_interval", [s_fused, s_fused])

    fig = go.Figure()
    fig.add_trace(
        go.Bar(
            name="Visual (CLIP)",
            y=["S_fused"],
            x=[img_c],
            orientation="h",
            marker_color="#58a6ff",
            text=[f"{img_c:.1f}" if img_c >= 4 else ""],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Text (MiniLM)",
            y=["S_fused"],
            x=[txt_c],
            orientation="h",
            marker_color="#3fb950",
            text=[f"{txt_c:.1f}" if txt_c >= 4 else ""],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Bar(
            name="Geo (K_geo)",
            y=["S_fused"],
            x=[geo_c],
            orientation="h",
            marker_color="#d29922",
            text=[f"{geo_c:.1f}" if geo_c >= 4 else ""],
            textposition="inside",
        )
    )
    fig.add_trace(
        go.Scatter(
            name="Uncertainty Band",
            x=[float(unc[0]), float(unc[1])],
            y=["S_fused", "S_fused"],
            mode="lines+markers",
            line=dict(color="#f85149", width=2, dash="dot"),
            marker=dict(size=7, symbol="line-ns-open", color="#f85149"),
        )
    )

    fig.update_layout(
        **_base_layout(
            f"MODALITY CONTRIBUTION STACK (TOTAL = {s_fused:.1f} / 100)",
            height=155,
            showlegend=True,
        ),
        barmode="stack",
        legend=dict(
            orientation="h", yanchor="bottom", y=-0.52, xanchor="center", x=0.5, font=dict(size=9)
        ),
        xaxis=dict(range=[0, 102], gridcolor=GRID_COL, zeroline=False),
        yaxis=dict(showticklabels=False),
    )
    return fig


def disagreement_bar_chart(zone_props: dict[str, Any]) -> go.Figure:
    """Visual comparison of S_img vs S_txt vs S_fused with Delta callout."""
    s_img = float(zone_props.get("S_img", 0.0))
    s_txt = float(zone_props.get("S_txt", 0.0))
    s_fused = float(zone_props.get("S_fused", 0.0))
    delta = float(zone_props.get("delta", abs(s_img - s_txt)))

    fig = go.Figure(
        go.Bar(
            x=["Vision S_img", "Text S_txt", "Fused S_fused"],
            y=[s_img, s_txt, s_fused],
            marker_color=[
                "#58a6ff",
                "#3fb950",
                "#f85149" if s_fused >= 75 else "#d29922" if s_fused >= 50 else "#a371f7",
            ],
            text=[f"{s_img:.1f}", f"{s_txt:.1f}", f"{s_fused:.1f}"],
            textposition="outside",
        )
    )
    fig.update_layout(
        **_base_layout(f"MODALITY DISAGREEMENT (Δ = {delta:.1f})", height=220),
        xaxis=dict(gridcolor=GRID_COL, zeroline=False),
        yaxis=dict(range=[0, 114], gridcolor=GRID_COL, zeroline=False),
    )
    return fig


def disagreement_gauge_chart(zone_props: dict[str, Any]) -> go.Figure:
    """Gauge displaying |S_img - S_txt| disagreement relative to the 35-pt conflict threshold."""
    s_img = float(zone_props.get("S_img", 0.0))
    s_txt = float(zone_props.get("S_txt", 0.0))
    delta = float(zone_props.get("delta", abs(s_img - s_txt)))
    bar_col = "#f85149" if delta > 35 else "#d29922" if delta > 20 else "#3fb950"
    fig = go.Figure(
        go.Indicator(
            mode="gauge+number",
            value=delta,
            number=dict(suffix=" pts", font=dict(family="JetBrains Mono", size=22, color="#e6edf3")),
            title=dict(text="Δ = |S_img - S_txt| GAUGE", font=dict(family="JetBrains Mono", size=10, color=TEXT_COL)),
            gauge=dict(
                axis=dict(range=[0, 100], tickcolor=TEXT_COL),
                bar=dict(color=bar_col),
                bgcolor="#161b22",
                borderwidth=1,
                bordercolor=GRID_COL,
                steps=[
                    dict(range=[0, 20], color="#10261b"),
                    dict(range=[20, 35], color="#332910"),
                    dict(range=[35, 100], color="#3d1a1a"),
                ],
                threshold=dict(line=dict(color="#f85149", width=3), thickness=0.8, value=35),
            ),
        )
    )
    fig.update_layout(
        paper_bgcolor=DARK_BG,
        font=dict(family="JetBrains Mono", size=10, color=TEXT_COL),
        margin=dict(l=24, r=24, t=42, b=16),
        height=220,
    )
    return fig


def clip_probs_chart(class_probs: dict[str, float]) -> go.Figure:
    """Horizontal bar chart showing CLIP zero-shot class probabilities."""
    if not class_probs:
        fig = go.Figure()
        fig.update_layout(**_base_layout("CLIP CLASS PROBABILITIES", height=220))
        return fig
    order = ["Structural Collapse", "Flooded", "Minor Damage", "Cloud Occluded", "Intact"]
    color_map = {
        "Structural Collapse": "#f85149",
        "Flooded": "#58a6ff",
        "Minor Damage": "#d29922",
        "Cloud Occluded": "#a371f7",
        "Intact": "#3fb950",
    }
    labels = [k for k in order if k in class_probs]
    values = [round(float(class_probs[k]) * 100.0, 1) for k in labels]
    colors = [color_map.get(k, "#8b949e") for k in labels]

    fig = go.Figure(
        go.Bar(
            x=values,
            y=labels,
            orientation="h",
            marker_color=colors,
            text=[f"{v:.1f}%" for v in values],
            textposition="outside",
        )
    )
    layout = _base_layout("CLIP ZERO-SHOT PROBABILITIES (%)", height=220)
    layout["margin"] = dict(l=125, r=30, t=36, b=28)
    fig.update_layout(
        **layout,
        xaxis=dict(range=[0, 115], gridcolor=GRID_COL, zeroline=False),
        yaxis=dict(autorange="reversed"),
    )
    return fig


def evaluation_grouped_bar(metrics: dict[str, dict[str, float]]) -> go.Figure:
    """Grouped bar chart comparing Multimodal Fusion vs Vision-Only vs Text-Only."""
    metric_keys = [
        ("precision", "Precision"),
        ("recall", "Recall"),
        ("f1_score", "F1-Score"),
        ("spearman_rho", "Spearman ρ"),
        ("ndcg_at_10", "NDCG@10"),
    ]
    model_colors = {
        "Multimodal Fusion": "#3fb950",
        "Vision-Only (CLIP)": "#58a6ff",
        "Text-Only (MiniLM)": "#d29922",
    }
    fig = go.Figure()
    for model_name, vals in metrics.items():
        y_vals = [float(vals.get(k, 0.0)) for k, _ in metric_keys]
        fig.add_trace(
            go.Bar(
                name=model_name,
                x=[label for _, label in metric_keys],
                y=y_vals,
                marker_color=model_colors.get(model_name, "#8b949e"),
                text=[f"{v:.2f}" for v in y_vals],
                textposition="outside",
            )
        )
    fig.update_layout(
        **_base_layout(
            "SYNTHETIC DEMO BENCHMARK: MULTIMODAL FUSION VS. SINGLE-MODALITY BASELINES",
            height=340,
            showlegend=True,
        ),
        barmode="group",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10)
        ),
        xaxis=dict(gridcolor=GRID_COL, zeroline=False),
        yaxis=dict(range=[0, 1.18], gridcolor=GRID_COL, zeroline=False),
    )
    return fig


def sandbox_before_after_chart(before: dict[str, Any], after: dict[str, Any]) -> go.Figure:
    """Grouped bar chart illustrating live before-vs-after inference shifts."""
    cats = ["Vision S_img", "Text S_txt", "Fused S_fused"]
    b_vals = [float(before["S_img"]), float(before["S_txt"]), float(before["S_fused"])]
    a_vals = [float(after["S_img"]), float(after["S_txt"]), float(after["S_fused"])]
    fig = go.Figure(
        data=[
            go.Bar(
                name="Before",
                x=cats,
                y=b_vals,
                marker_color="#64748b",
                text=[f"{v:.1f}" for v in b_vals],
                textposition="outside",
            ),
            go.Bar(
                name="After (Live AI)",
                x=cats,
                y=a_vals,
                marker_color="#58a6ff",
                text=[f"{v:.1f}" for v in a_vals],
                textposition="outside",
            ),
        ]
    )
    fig.update_layout(
        **_base_layout("LIVE SANDBOX: BEFORE VS. AFTER SCORES", height=250, showlegend=True),
        barmode="group",
        legend=dict(
            orientation="h", yanchor="bottom", y=1.02, xanchor="center", x=0.5, font=dict(size=10)
        ),
        yaxis=dict(range=[0, 115], gridcolor=GRID_COL, zeroline=False),
    )
    return fig
