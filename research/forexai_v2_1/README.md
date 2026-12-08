# ForexAI V2.1 static research data

This folder contains compact, static CSV/JSON files used by the MYR SupplyLens
"Global FX Research" screen.

- `summary.csv`: pooled non-overlapping test metrics by horizon.
- `walk_forward_folds.csv`: non-overlapping test metrics for WF1, WF2 and WF3.
- `per_pair.csv`: pair-level test metrics by horizon.
- `fold_splits.csv`: exact UTC test periods and origin counts.
- `metadata.json`: model, feature, pair and horizon metadata.

The Streamlit page reads these files only. It does not load the PyTorch checkpoints,
download market data, or generate live predictions.
