# CEC BESS Setback Analysis

California county-by-county Battery Energy Storage System (BESS/ESS) setback and ordinance data, extracted from primary official sources for both residential and commercial installations.

## Contents

- `bess_ordinance_lookup.py` — the extraction pipeline (Gemini search discovery → local fetch/extraction → DeepSeek claim extraction + audit → citation verification). Outputs the four CSVs below.
- `bess_residential.csv`, `bess_commercial.csv` — one row per county, with setback status, verified claims/facts, and source citations.
- `bess_residential_setback_claims.csv`, `bess_commercial_setback_claims.csv` — one row per individual verified setback claim.
- `bess_analysis.ipynb` — exploratory analysis notebook (methodology writeup + a first pass on fire-authority involvement across counties).

## Methodology

For each of the 58 CA counties and both sectors (residential/commercial):

1. **Discovery** — Gemini with live Google Search grounding finds primary official sources (county code/ordinance, county planning/building guidance, local fire authority, state code/agency material). Only real search-grounded results are used, not URLs the model might otherwise guess.
2. **Fetch** — each source is downloaded and text-extracted locally (HTML via `trafilatura`, PDF via `pymupdf`; JS-rendered code hosts like Municode fall back to a headless browser via Playwright).
3. **Extraction** — DeepSeek extracts setback claims/facts strictly from the downloaded source text.
4. **Audit** — a second DeepSeek pass independently re-verifies the extraction against the same text.
5. **Verification** — a claim survives only if its quote appears verbatim on the cited official page and the source/jurisdiction/sector all match.

Every retained claim carries a citation: source URL, page, and verbatim evidence quote.

## Data source

All data comes from primary official sources — county ordinances/code, county planning/building department pages, local fire authority guidance, and California state code/agency material (e.g. OSFM, CEC) — found via live search at run time. No secondhand summaries, news, law-firm, or vendor content.

## Running the pipeline

```
pip install -r requirements.txt
playwright install chromium   # one-time, for JS-rendered code hosts
export GEMINI_API_KEY=...
export DEEPSEEK_API_KEY=...
python3 bess_ordinance_lookup.py
```

CSVs are written incrementally (one county at a time) so an interrupted run keeps completed counties on disk.
