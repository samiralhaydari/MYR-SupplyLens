# Apply the ForexAI V2.1 research-page patch

This patch adds a static Global FX Research screen to MYR SupplyLens. It does not
replace the active V2.2 model, modify existing model bundles, or add PyTorch to
the Streamlit hosting requirements.

## Browser-only GitHub steps

1. Open `https://github.com/samiralhaydari/MYR-SupplyLens`.
2. Use the branch selector and create `feat/forexai-v2-1-research-page` from `main`.
3. Extract this ZIP on your computer.
4. On the new branch, choose **Add file → Upload files**.
5. Upload the extracted files while preserving their folder paths. The existing
   `app.py`, `README.md`, `RELEASE_MANIFEST.json`, and `docs/RELEASE_STATUS.md`
   are replacements. All other files are new.
6. Commit the upload to the feature branch.
7. Open a pull request into `main` and review the diff. Merge only after the
   app starts and the new research page displays correctly.
8. Streamlit Community Cloud is configured to deploy from `main`; it will pick
   up the change after the pull request is merged.

## What this patch changes

- Adds `pages/06_Global_FX_Research.py`.
- Adds compact static research results under `research/forexai_v2_1/`.
- Registers the new page in the app navigation.
- Updates README and release documentation.
- Keeps `MODEL_VERSION = "v2_2"`, `requirements.txt`, BNM data and all production
  model/scaler artifacts unchanged.

## Verify after merge

- Open the app and select **Global FX research** under **Understand the forecast**.
- Confirm all four horizons, three folds and seven pairs load.
- Confirm the page clearly states that the ForexAI research is separate from
  the BNM/MYR forecast engine.
- Confirm FX Outlook and the procurement screens continue to work.

## Checksums

`SHA256SUMS.txt` in the existing repository is the original deployment baseline.
This patch leaves that baseline inventory untouched and supplies
`SHA256SUMS_FOREXAI_V2_1_PATCH.txt` for every file changed or added by this patch.
