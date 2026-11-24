# Fake-event rule study

Multi-criteria search for a rule that tags fake events (noise clusters) with the highest certainty, combining every
per-event score of a dbclust database: SpectroCNN v20 class probabilities, silence score, batch MLv and its quality
class, magnitude noise score, location quality.

Status: **study only**. The production label is still `events.spectrocnn_fake_reason` (injectdb `noise_rule`).

## Ground truth without the fake label

An agency (RENASS, LDG, ...) only catalogues real events. Among credible real events (not fake, magnitude quality
A/B, SpectroCNN class not NO), the agency rate `p` is measured per MLv bin x working hours x PhaseNet station bin
(`feature_study.agency_rate_sta`). In a group of events, real events = agency events / sum of p (A / Σp).
Hypotheses (p constant inside a cell, credible reference, ...) are listed in the explainer; the rate is higher at
night and on weekends (quarry blasts in working hours are rarely catalogued).

## Leaks and the PhaseNet view

Every stored feature carries the agency picks merged into the event (manual picks have probability 1, their
stations count in the silence, SpectroCNN and MLv). The study rebuilds each event as PhaseNet alone saw it:
automatic picks plus the manual picks confirmed by a raw PhaseNet pick (same station, P/Pg/Pn or S/Sg/Sn, P <= 1.0 s,
S <= 1.5 s; silence_score `match-manual-picks`). Features with suffix `_a` or prefix `auto_` are this view.

The manual picks also enter dbclust's clustering, so an event failing min_station_count 4 / min_station_score 5 on
its PhaseNet picks exists through the agency (`feature_study.phasenet_built`): left out (29 227 events).

## Scripts

| Script | Role |
|---|---|
| `build_table.py` | one row per event with every stored score → pickle (`--review`, `--renass-match` optional) |
| `auto_pick_features.py` | location features and dbclust acceptance flags from the PhaseNet-view picks (`--confirmed`) |
| `clean_features.py` | SpectroCNN, MLv and silence features in the PhaseNet view |
| `plot_pick_match.py` | manual vs PhaseNet pick time differences, P and S, against chance |
| `feature_study.py` | common loading (p, folds by month), leak AUC, out-of-fold gradient boosting, frontier |
| `clean_study.py` | leak check, importance, frontier, profiles, tree on the PhaseNet-view features |
| `catboost_study.py` | CatBoost P(real) (Poisson, baseline log p), out-of-fold scores |
| `period_study.py` | stability of one threshold over 2010-2014 / 2015-2019 / 2020-2023 |
| `calib_study.py` | p with/without the station bins, month-bootstrap 95 % intervals |
| `select_review.py`, `select_small_review.py` | blind review selections with SHAP reasons (fake_model.cbm) |
| `fake_tree.py`, `hist_non_fake.py`, `bar_non_fake_by_class.py` | first study (stored features) |

Reviews are built with spectrocnn `scripts/build_fake_rule_review.py` from the API waveform caches.

## Results on Alceste 2010-2023 (601 576 PhaseNet-built events)

| Rule | Tagged fake | Real lost, agency estimate (95 %) | Real small events lost (review) |
|---|---|---|---|
| current rule | 252 309 | 0.34 % (0.28-0.40) | ≈ 680 |
| T1 (PhaseNet view) | 242 161 | 0.67 % (0.58-0.78) | |
| CatBoost, P(real) <= 1.13 % | 240 000 | 0.24 % (0.19-0.29) | ≈ 345 |

Reviews (spectrocnn `Data/reviews/fake-rule-catboost`, `fake-rule-small-events`, 192 decisions): no real ordinary
event among the tagged; small events (MLv < 0.5, 4-6 stations) are real in 38-88 % of the cases where the score said
0.3-7 % (agencies catalogue almost none of them).

**Conclusion**: never tag small events (MLv_a < 0.5 and <= 6 PhaseNet stations) fake, mark them doubtful.
Total real lost: current rule ≈ 1 500 → ≈ 770 (0.31 %) with the protection, CatBoost ≈ 925 → ≈ 570 (0.24 %).
