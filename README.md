# Chess move-evaluation benchmark (reproducibility package)

Generates every number, table and figure used in the manuscript.

## Pipeline
1. `run_engine.py`  PGN -> `out/per_ply.csv` + `out/run_manifest.json` (needs Stockfish + python-chess)
2. `analyze.py`     per_ply.csv -> `out/results.json`, `out/tables/*.md`, `out/figures/*.png`, `out/audit_sheet.csv`
3. `../manuscript/build_manuscript.py`  fills the manuscript template from results.json -> .docx

`framework.py` holds the pure rules (win-probability, classification, explanation rules). `config.json` holds all
parameters; nothing is hard-coded elsewhere. `test_framework.py` unit-tests the rules.

## Protocol (do this in order)
1. Install: `pip install -r requirements.txt`; install Stockfish and set `engine_path` in config.json.
   Record the exact Stockfish version (printed in run_manifest.json) and keep threads = 1.
2. Games: download a monthly file from https://database.lichess.org (use games WITH analysis: `[%eval]` comments),
   or any public PGN set. Put the Kasparov-Topalov (Hoogovens 1999) game in `games/00_kasparov_topalov_1999.pgn`
   so it becomes G0001 (its `[%eval]` tags will be absent; that is fine).
   Draw a random sample (seed 42) of 50-100 games, stratified by mean rating band
   (<1600, 1600-1999, 2000-2399, >=2400), e.g. 15-25 per band; exclude games under 20 plies and abandoned games.
   Save the sampled PGNs and the sampling script in the repository.
3. `python run_engine.py --pgn games/ --out out/ --determinism-check 5`
   (about 1-3 minutes per game at depth 18 on a laptop; reduce depth_primary in config.json if needed, but then
   state the depth in the paper).
4. Optional Chess.com labels: run Game Review on 20-30 of the sampled games, transcribe the labels into
   `chesscom_labels.csv` (columns `game_id,ply,label`, labels Blunder/Mistake/Inaccuracy/other) and pass `--chesscom`.
5. `python analyze.py --in out/ --case-game G0001`
6. Explanation audit: two people independently fill `auditor1_correct` / `auditor2_correct` (1 = the explanation is
   true and relevant, 0 = not) in `out/audit_sheet.csv`; save as `audit_filled.csv` and re-run analyze with
   `--audit-filled audit_filled.csv`.
7. Publish: GitHub repo + Zenodo DOI containing code, config, sampled PGNs, per_ply.csv, manifest, audit sheets.

## Notes on what is computed
- Mover-relative loss: `loss_cp = max(0, E_before - E_after)` from the mover's view, evaluations clipped at +/-1000 cp.
- Win-probability: Lichess model, `Win% = 50 + 50*(2/(1+exp(-0.00368208*cp)) - 1)` (https://lichess.org/page/accuracy).
  Default thresholds 5 / 10 / 15 win-% points correspond to Lichess's 0.1 / 0.2 / 0.3 winning-chance thresholds
  (verify against the current lila source before citing).
- Fallback evaluator: quiescence material search (captures only, depth `qsearch_depth`). A *static* material count
  can never flag an error because a move cannot reduce the mover's own material.
- Wilcoxon tests: paired, two-sided, zero differences dropped, Holm correction across the tests reported,
  effect size = matched-pairs rank-biserial correlation, bootstrap 95% CI for the median difference.
- Kappa: Cohen's kappa (unweighted and linear-weighted) between classifier labels and Lichess/Chess.com labels
  (collapsed to OK / Inaccuracy / Mistake / Blunder).
- Limitation: Lichess server labels are produced with a different engine depth/version; agreement measures
  convergence, not correctness.



## Source data
Games were sampled from the Lichess open database file
`lichess_db_standard_rated_2026-11.pgn.zst` (games played in November 2026,
CC0 licence, https://database.lichess.org).
SHA-256: 6e38c29d29932374257debcf3cf8aab1c19d4aa4f5cccb798a370b9771530774
The sampled games analysed in the paper are in `games/`. The sampler read only
the beginning of the file, so the sample covers the earliest games of the month.
