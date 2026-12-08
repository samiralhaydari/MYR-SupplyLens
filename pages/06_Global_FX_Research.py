"""Static ForexAI V2.1 research results inside MYR SupplyLens.

This page deliberately does not load the PyTorch checkpoints or feed ForexAI
outputs into the BNM/MYR procurement forecast engine. It is a research report.
"""
import json
from pathlib import Path

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

from src.supplylens import ui

ROOT = Path(__file__).resolve().parents[1]
RESEARCH_DIR = ROOT / "research" / "forexai_v2_1"

HORIZON_ORDER = [
    "D1_24_H1_BARS",
    "W1_120_H1_BARS",
    "M1_480_H1_BARS",
    "Q1_1440_H1_BARS",
]
HORIZON_LABELS = {
    "D1_24_H1_BARS": "Daily · 24 H1 bars",
    "W1_120_H1_BARS": "Weekly · 120 H1 bars",
    "M1_480_H1_BARS": "Monthly · 480 H1 bars",
    "Q1_1440_H1_BARS": "Quarterly · 1,440 H1 bars",
}
HORIZON_SHORT = {
    "D1_24_H1_BARS": "Daily",
    "W1_120_H1_BARS": "Weekly",
    "M1_480_H1_BARS": "Monthly",
    "Q1_1440_H1_BARS": "Quarterly",
}

ui.masthead(
    "Global FX research",
    "ForexAI V2.1 · final research snapshot",
    "A transparent review of the completed H1 multi-pair experiment: what worked, what did not, "
    "and why the results remain separate from MYR procurement forecasts.",
)


@st.cache_data(show_spinner=False)
def load_research():
    required = [
        "summary.csv",
        "walk_forward_folds.csv",
        "per_pair.csv",
        "fold_splits.csv",
        "metadata.json",
    ]
    missing = [name for name in required if not (RESEARCH_DIR / name).is_file()]
    if missing:
        raise FileNotFoundError(f"Missing ForexAI research files: {', '.join(missing)}")

    summary = pd.read_csv(RESEARCH_DIR / "summary.csv")
    folds = pd.read_csv(RESEARCH_DIR / "walk_forward_folds.csv")
    pairs = pd.read_csv(RESEARCH_DIR / "per_pair.csv")
    splits = pd.read_csv(RESEARCH_DIR / "fold_splits.csv")
    metadata = json.loads((RESEARCH_DIR / "metadata.json").read_text(encoding="utf-8"))

    for frame in (summary, folds, pairs):
        frame["Horizon"] = pd.Categorical(
            frame["Horizon"], categories=HORIZON_ORDER, ordered=True
        )
    summary = summary.sort_values("Horizon").reset_index(drop=True)
    folds = folds.sort_values(["Horizon", "Fold"]).reset_index(drop=True)
    pairs = pairs.sort_values(["Horizon", "Pair"]).reset_index(drop=True)
    return summary, folds, pairs, splits, metadata


try:
    summary, folds, pairs, splits, metadata = load_research()
except Exception as exc:
    ui.note(
        f"The ForexAI research report could not be loaded: {ui.esc(exc)}",
        tag="Research files unavailable",
        kind="caution",
    )
    st.stop()

ui.note(
    "<b>Research-only component.</b> This screen displays completed historical test results. "
    "It does not generate live ForexAI forecasts, place trades, or feed signals into invoice-cost "
    "calculations. The existing BNM daily-rate source and active MYR SupplyLens V2.2 model remain unchanged.",
    tag="Separate from the MYR forecast engine",
    kind="caution",
)

weekly = summary.loc[summary["Horizon"] == "W1_120_H1_BARS"].iloc[0]
daily = summary.loc[summary["Horizon"] == "D1_24_H1_BARS"].iloc[0]
mae_wins = int((summary["ModelSlope_MAE_ImprovementVsZeroPct"] > 0).sum())

ui.tiles([
    {
        "label": "Pairs evaluated",
        "value": str(len(metadata.get("pairs", []))),
        "note": "Seven major FX pairs · H1 candles",
    },
    {
        "label": "Walk-forward folds",
        "value": str(len(splits)),
        "note": "Three chronological out-of-sample periods",
    },
    {
        "label": "Daily / weekly direction",
        "value": f"{daily['ModelSlope_DirectionalAccuracyPct']:.2f}% / {weekly['ModelSlope_DirectionalAccuracyPct']:.2f}%",
        "small": True,
        "note": "460 daily and 94 weekly non-overlapping origins",
    },
    {
        "label": "Horizons beating zero MAE",
        "value": f"{mae_wins} of 4",
        "kind": "warn" if mae_wins == 0 else "",
        "note": "The model's pooled slope MAE is higher than zero baseline at all four horizons",
    },
])

performance_tab, walkforward_tab, pairs_tab, method_tab = st.tabs([
    "Performance",
    "Walk-forward stability",
    "Currency pairs",
    "Method & limitations",
])

# ---- Overall performance ---------------------------------------------------------
with performance_tab:
    st.subheader("Pooled non-overlapping test results")

    labels = [HORIZON_SHORT[str(h)] for h in summary["Horizon"]]
    fig = go.Figure()
    fig.add_hline(
        y=50,
        line=dict(color=ui.NEUTRAL, width=1.5, dash="dash"),
        annotation_text="50% reference",
        annotation_position="top left",
    )
    fig.add_trace(go.Scatter(
        x=labels,
        y=summary["ModelSlope_DirectionalAccuracyPct"],
        mode="lines+markers+text",
        name="Directional accuracy",
        text=[f"{v:.1f}%" for v in summary["ModelSlope_DirectionalAccuracyPct"]],
        textposition="top center",
        marker=dict(color=ui.BLUE, size=10),
        line=dict(color=ui.BLUE, width=2),
        error_y=dict(
            type="data",
            symmetric=False,
            array=(
                summary["ModelDirectionalAccuracy_BlockBootstrapCI_High"]
                - summary["ModelSlope_DirectionalAccuracyPct"]
            ),
            arrayminus=(
                summary["ModelSlope_DirectionalAccuracyPct"]
                - summary["ModelDirectionalAccuracy_BlockBootstrapCI_Low"]
            ),
            visible=True,
        ),
        hovertemplate="%{x}<br>Direction %{y:.2f}%<extra></extra>",
    ))
    ui.style_figure(fig, height=340, legend=False)
    fig.update_yaxes(title_text="Directional accuracy (%)", ticksuffix="%", range=[30, 75])
    fig.update_xaxes(title_text="Forecast horizon")
    ui.chart(fig, key="forexai_overall_direction")
    st.caption(
        "Error bars are 95% moving-block bootstrap intervals. The quarterly estimate has only 10 "
        "non-overlapping forecast origins; its interval is especially wide."
    )

    mae_fig = go.Figure()
    mae_fig.add_hline(y=0, line=dict(color=ui.INK, width=1))
    mae_fig.add_trace(go.Bar(
        x=labels,
        y=summary["ModelSlope_MAE_ImprovementVsZeroPct"],
        marker_color=ui.ORANGE,
        text=[f"{v:+.2f}%" for v in summary["ModelSlope_MAE_ImprovementVsZeroPct"]],
        textposition="outside",
        hovertemplate="%{x}<br>MAE improvement vs zero %{y:+.2f}%<extra></extra>",
    ))
    ui.style_figure(mae_fig, height=320, legend=False)
    mae_fig.update_yaxes(title_text="MAE improvement vs zero-slope baseline (%)", ticksuffix="%")
    mae_fig.update_xaxes(title_text="Forecast horizon")
    ui.chart(mae_fig, key="forexai_mae_vs_zero")
    st.caption(
        "Positive means the model has lower MAE than the zero-slope forecast. Negative means the "
        "zero-slope forecast has lower MAE."
    )

    view = summary[[
        "Horizon",
        "ForecastOrigins",
        "PairObservations",
        "ModelSlope_MAE",
        "ZeroSlope_MAE",
        "HistoricalOLSSlope_MAE",
        "ModelSlope_MAE_ImprovementVsZeroPct",
        "ModelSlope_MAE_ImprovementVsOLSPct",
        "ModelSlope_R2",
        "ModelSlope_DirectionalAccuracyPct",
        "ModelClass_BalancedAccuracyPct",
        "ModelClass_MacroF1Pct",
        "ModelClass_MCC",
    ]].copy()
    view["Horizon"] = view["Horizon"].astype(str).map(HORIZON_LABELS)
    view = view.rename(columns={
        "Horizon": "Horizon",
        "ForecastOrigins": "Non-overlap origins",
        "PairObservations": "Pair observations",
        "ModelSlope_MAE": "Model MAE (bps)",
        "ZeroSlope_MAE": "Zero MAE (bps)",
        "HistoricalOLSSlope_MAE": "Trailing OLS MAE (bps)",
        "ModelSlope_MAE_ImprovementVsZeroPct": "MAE vs zero (%)",
        "ModelSlope_MAE_ImprovementVsOLSPct": "MAE vs OLS (%)",
        "ModelSlope_R2": "R²",
        "ModelSlope_DirectionalAccuracyPct": "Direction (%)",
        "ModelClass_BalancedAccuracyPct": "Balanced accuracy (%)",
        "ModelClass_MacroF1Pct": "Macro-F1 (%)",
        "ModelClass_MCC": "MCC",
    })
    for column in [
        "Model MAE (bps)", "Zero MAE (bps)", "Trailing OLS MAE (bps)",
        "MAE vs zero (%)", "MAE vs OLS (%)", "R²", "Direction (%)",
        "Balanced accuracy (%)", "Macro-F1 (%)", "MCC",
    ]:
        view[column] = view[column].astype(float).round(3)
    ui.table(view)
    ui.note(
        "The model beats the trailing OLS slope baseline on pooled MAE at all four horizons, "
        "but it does not beat the simpler zero-slope baseline at any horizon. All four pooled R² "
        "values are negative. This is not evidence of a dependable trading edge.",
        tag="Main finding",
        kind="insight",
    )

    left, right = st.columns(2)
    with left:
        st.download_button(
            "Download pooled summary CSV",
            data=summary.to_csv(index=False).encode("utf-8"),
            file_name="ForexAI_V2_1_pooled_summary.csv",
            mime="text/csv",
            use_container_width=True,
        )
    with right:
        st.download_button(
            "Download pair results CSV",
            data=pairs.to_csv(index=False).encode("utf-8"),
            file_name="ForexAI_V2_1_per_pair_results.csv",
            mime="text/csv",
            use_container_width=True,
        )

# ---- Walk-forward stability ------------------------------------------------------
with walkforward_tab:
    st.subheader("Does performance repeat across test periods?")
    selected_horizon = ui.choose(
        "Forecast horizon",
        HORIZON_ORDER,
        default="W1_120_H1_BARS",
        format_func=lambda h: HORIZON_LABELS[h],
        key="forexai_fold_horizon",
    )
    fold_view = folds.loc[folds["Horizon"] == selected_horizon].copy()
    fold_view["Fold"] = fold_view["Fold"].astype(str)

    fig = go.Figure()
    fig.add_hline(y=50, line=dict(color=ui.NEUTRAL, width=1.5, dash="dash"))
    fig.add_trace(go.Bar(
        x=fold_view["Fold"],
        y=fold_view["ModelSlope_DirectionalAccuracyPct"],
        marker_color=ui.BLUE,
        text=[f"{v:.1f}%" for v in fold_view["ModelSlope_DirectionalAccuracyPct"]],
        textposition="outside",
        hovertemplate="%{x}<br>Direction %{y:.2f}%<extra></extra>",
    ))
    ui.style_figure(fig, height=300, legend=False)
    fig.update_yaxes(title_text="Directional accuracy (%)", ticksuffix="%", range=[0, 100])
    fig.update_xaxes(title_text="Walk-forward fold")
    ui.chart(fig, key="forexai_fold_accuracy")

    fold_table = fold_view[[
        "Fold", "ForecastOrigins", "ModelSlope_MAE",
        "ZeroSlope_MAE", "ModelSlope_MAE_ImprovementVsZeroPct",
        "ModelSlope_R2", "ModelSlope_DirectionalAccuracyPct",
        "ModelClass_MacroF1Pct", "ModelClass_MCC",
    ]].copy().rename(columns={
        "ForecastOrigins": "Origins",
        "ModelSlope_MAE": "Model MAE (bps)",
        "ZeroSlope_MAE": "Zero MAE (bps)",
        "ModelSlope_MAE_ImprovementVsZeroPct": "MAE vs zero (%)",
        "ModelSlope_R2": "R²",
        "ModelSlope_DirectionalAccuracyPct": "Direction (%)",
        "ModelClass_MacroF1Pct": "Macro-F1 (%)",
        "ModelClass_MCC": "MCC",
    })
    ui.table(fold_table.round(3))

    split_view = splits[["Fold", "TestStartUTC", "TestEndUTC", "TestOrigins"]].copy()
    split_view = split_view.rename(columns={
        "TestStartUTC": "Test starts (UTC)",
        "TestEndUTC": "Test ends (UTC)",
        "TestOrigins": "Available H1 test origins",
    })
    with st.expander("Exact chronological test windows"):
        ui.table(split_view)

    if selected_horizon == "W1_120_H1_BARS":
        ui.note(
            "Weekly direction changes materially across folds: WF1 = 58.20%, WF2 = 40.21%, "
            "and WF3 = 50.36%. The pooled 49.70% result therefore does not show stable weekly "
            "directional performance.",
            tag="Weekly stability",
            kind="caution",
        )

# ---- Pair-level results ----------------------------------------------------------
with pairs_tab:
    st.subheader("Performance by currency pair")
    selected_pair_horizon = ui.choose(
        "Forecast horizon",
        HORIZON_ORDER,
        default="W1_120_H1_BARS",
        format_func=lambda h: HORIZON_LABELS[h],
        key="forexai_pair_horizon",
    )
    pair_view = pairs.loc[pairs["Horizon"] == selected_pair_horizon].copy()
    pair_view["MAE_ImprovementVsZeroPct"] = (
        (pair_view["ZeroSlope_MAE"] - pair_view["MAE"])
        / pair_view["ZeroSlope_MAE"].replace(0, pd.NA) * 100
    )
    pair_view = pair_view.sort_values("Pair")

    fig = go.Figure()
    fig.add_hline(y=50, line=dict(color=ui.NEUTRAL, width=1.5, dash="dash"))
    fig.add_trace(go.Bar(
        x=pair_view["Pair"],
        y=pair_view["DirectionalAccuracyPct"],
        marker_color=ui.TEAL,
        text=[f"{v:.1f}%" for v in pair_view["DirectionalAccuracyPct"]],
        textposition="outside",
        hovertemplate="%{x}<br>Direction %{y:.2f}%<extra></extra>",
    ))
    ui.style_figure(fig, height=330, legend=False)
    fig.update_yaxes(title_text="Directional accuracy (%)", ticksuffix="%", range=[0, 100])
    fig.update_xaxes(title_text="Currency pair")
    ui.chart(fig, key="forexai_pair_accuracy")

    pair_table = pair_view[[
        "Pair", "ForecastOrigins", "MAE", "ZeroSlope_MAE",
        "MAE_ImprovementVsZeroPct", "R2", "DirectionalAccuracyPct",
        "ModelClass_MacroF1Pct", "ModelClass_MCC",
    ]].rename(columns={
        "ForecastOrigins": "Origins",
        "MAE": "Model MAE (bps)",
        "ZeroSlope_MAE": "Zero MAE (bps)",
        "MAE_ImprovementVsZeroPct": "MAE vs zero (%)",
        "R2": "R²",
        "DirectionalAccuracyPct": "Direction (%)",
        "ModelClass_MacroF1Pct": "Macro-F1 (%)",
        "ModelClass_MCC": "MCC",
    })
    ui.table(pair_table.round(3))
    if selected_pair_horizon == "Q1_1440_H1_BARS":
        st.caption(
            "Each quarterly pair result uses only 10 non-overlapping origins. Pair rankings at this "
            "horizon are descriptive and highly sample-limited."
        )

# ---- Methodology and limitations -------------------------------------------------
with method_tab:
    st.subheader("Experiment specification")
    pairs_text = ", ".join(metadata.get("pairs", []))
    features = metadata.get("features", [])
    horizons = metadata.get("horizons", {})
    ui.tiles([
        {"label": "Architecture", "value": metadata.get("architecture", "—"), "small": True},
        {"label": "Input lookback", "value": f"{metadata.get('lookback_h1_bars', '—')} H1 bars"},
        {"label": "Features", "value": str(len(features))},
        {"label": "Data window", "value": "Jan 2022 – Nov 2026", "small": True},
    ])
    st.markdown(f"**Pairs:** {pairs_text}")
    st.markdown(
        "**Horizon convention:** "
        + " · ".join(
            f"{HORIZON_SHORT.get(name, name)} = {bars:,} observed H1 bars"
            for name, bars in horizons.items()
        )
    )
    st.caption(
        "These are observed common tradable H1 bars, not fixed calendar-hour durations. "
        "The feature set includes price/return indicators, volatility, momentum, time-of-week "
        "encodings and cross-pair context features."
    )

    st.subheader("Walk-forward test windows")
    ui.table(splits.rename(columns={
        "TestStartUTC": "Test starts (UTC)",
        "TestEndUTC": "Test ends (UTC)",
        "TestOrigins": "Test origins",
        "TrainOrigins": "Training origins",
        "ValidationOrigins": "Validation origins",
    }))

    st.subheader("Interpretation and limitations")
    st.markdown(
        """
- **No reliable edge established.** Pooled directional accuracy is 51.18% daily, 49.70% weekly,
  47.02% monthly and 54.29% quarterly. The quarterly figure uses only 10 origins.
- **Zero baseline remains stronger on MAE.** The model's pooled slope MAE is worse than the
  zero-slope baseline at all four horizons. Its R² is negative at all four horizons.
- **Fold instability.** Weekly directional accuracy ranges from 40.21% to 58.20% across folds.
- **No abstention state.** Validation selected a 0 bps neutral band in every fold and horizon.
  The resulting directional signal coverage is 100%; the model does not have a no-trade filter.
- **Volume limitation.** Dukascopy tick volume is a proxy, not centralized foreign-exchange
  traded volume.
- **MAPE omitted.** Return and trend-slope targets can be zero or negative, making MAPE unstable
  or unsuitable for this experiment.
- **Not a MYR model.** These are major FX cross-pair results, not BNM daily MYR-per-currency
  forecasts. Do not add these outputs to invoice-cost calculations.
- **No live inference.** The three PyTorch fold checkpoints are available in the separately supplied artifact ZIP
  and are not loaded by this Streamlit application.
        """
    )
    st.caption(
        "Research data: Dukascopy H1 BID/ASK candle history, 2 January 2022 to 30 November 2026. "
        "This page is a frozen evaluation report, not a real-time market feed."
    )

st.markdown("---")
st.caption(
    "ForexAI V2.1 research snapshot · completed 8 December 2026 · "
    "MYR SupplyLens production forecasting remains on its existing BNM/V2.2 pipeline."
)
