# ForexAI V2.1 — final walk-forward research results

**Status:** Final research snapshot for the current development phase. This is not a production trading model.

## Experiment scope

- Seven pairs: EUR/USD, GBP/USD, USD/JPY, AUD/USD, USD/CAD, USD/CHF and NZD/USD.
- H1 Dukascopy BID/ASK candles, with data coverage from 2 January 2022 to 30 November 2026.
- 33 input features and a 512-bar lookback.
- CNN-BiGRU-attention multi-horizon regression model.
- Four horizons: 24, 120, 480 and 1,440 observed common tradable H1 bars.
- Three expanding walk-forward folds, each with its own model and scalers.
- Primary evaluation uses non-overlapping forecast origins; rolling-overlap metrics are not used as the headline result.
- Validation selected a zero-basis-point neutral band for every fold and horizon, so directional signal coverage is 100%.

## Pooled non-overlapping results

| Horizon | Origins | Directional accuracy | 95% block-bootstrap interval | Model slope MAE | Zero baseline MAE | MAE improvement vs zero | R² |
|---|---:|---:|---:|---:|---:|---:|---:|
| Daily | 460 | 51.18% | 49.32–53.04% | 42.17 | 42.06 | -0.25% | -0.012 |
| Weekly | 94 | 49.70% | 43.77–55.62% | 94.91 | 93.29 | -1.74% | -0.040 |
| Monthly | 24 | 47.02% | 35.71–58.33% | 199.82 | 189.96 | -5.19% | -0.113 |
| Quarterly | 10 | 54.29% | 39.96–68.57% | 324.97 | 310.37 | -4.70% | -0.129 |

MAE is measured in basis points of the future trend-slope target. Positive MAE improvement means the model beats the zero-slope baseline; negative values mean the zero baseline has lower error.

The model does beat the trailing OLS slope baseline on pooled MAE at all four horizons, but the zero-slope baseline is stronger. Pooled R² is negative at all four horizons. No horizon demonstrates a dependable directional advantage.

## Walk-forward stability

| Horizon | WF1 | WF2 | WF3 |
|---|---:|---:|---:|
| Daily | 50.97% | 49.35% | 52.55% |
| Weekly | 58.20% | 40.21% | 50.36% |
| Monthly | 53.06% | 36.73% | 50.00% |
| Quarterly | 57.14% | 57.14% | 50.00% |

The weekly result is not stable across folds. Monthly and quarterly estimates are especially sample-limited: 24 and 10 pooled origins respectively.

## Important limitations

1. **Not a MYR model:** ForexAI predicts major FX cross-pair targets, not BNM daily MYR-per-currency rates. Its results must not be fed into MYR invoice-cost forecasts.
2. **No live inference:** the deployed Streamlit app displays the frozen research tables only. It does not load the PyTorch fold checkpoints or call Dukascopy at runtime.
3. **No abstention:** all validation-selected neutral bands are zero, so every prediction is treated as a directional call.
4. **Volume:** Dukascopy tick volume is a proxy, not centralized FX traded volume.
5. **MAPE omitted:** return and trend-slope targets can be zero or negative, so MAPE is not suitable.
6. **Trading costs:** this evaluation is not a spread/commission/slippage-aware profitability backtest.

## Deployment decision

Keep this experiment as a completed research record. Do not replace MYR SupplyLens V2.2, alter the BNM data pipeline, or describe ForexAI V2.1 as a profitable or validated trading signal. The purpose of the new app screen is transparency, comparison and research documentation.
