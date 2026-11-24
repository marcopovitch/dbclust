# Fake-event rule study

Multi-criteria search for a rule that tags fake events (noise clusters) with the highest certainty, combining every
per-event score of a dbclust database: SpectroCNN v20 class probabilities, silence score, batch MLv and its quality
class, magnitude noise score, location quality.

Status: **study only**. The production label is still `events.spectrocnn_fake_reason` (injectdb `noise_rule`); the
rule below is not implemented in dbclust yet.

## Ground truth without the fake label

An agency (RENASS, LDG, ...) only catalogues real events. Among credible real events (not fake, magnitude quality
A/B, SpectroCNN class not NO), the agency detection rate `p` depends on MLv and day/night. A regression tree fitted
on `z = agency / p(MLv, day)` estimates P(real) in each leaf; a Clopper-Pearson bound gives its 95 % upper limit.
It is a lower bound: a real event wrongly flagged fake is weaker than a credible one of the same MLv.

Location features (`median_prob_p/s`, `station_score`, `S_count`, ...) **leak** the agency picks (manual picks have
probability 1) and must be left out (`--groups spectrocnn,silence,magnitude`).

## Scripts

| Script | Role |
|---|---|
| `build_table.py` | one row per event with every score → pickle (`--review`, `--renass-match` optional) |
| `fake_tree.py` | agency-calibrated regression tree, leaf table with P(real) and the manual review counts |
| `hist_non_fake.py` | MLv histogram of the events kept as real by a rule (`--rule T1, T1T2 or current`) |
| `bar_non_fake_by_class.py` | non-fake events per v20 class, current rule vs T1 |

```bash
python build_table.py alceste-2010_2023.db events_scores.pkl \
    --review ~/gitlab/spectrocnn/Data/reviews/alceste-no-v18 --renass-match studies/magnitude/matched.csv
python fake_tree.py events_scores.pkl --groups spectrocnn,silence,magnitude
python hist_non_fake.py events_scores.pkl --rule T1
python bar_non_fake_by_class.py events_scores.pkl
```

## Results on Alceste 2010-2023 (MLv run mlv-2026-11, noise score noise-mlv-2026-11)

| Rule | Events tagged fake | P(real) | Manual review (NOISE / EVENT) |
|---|---|---|---|
| **T1**: silence > 0.7 and noise score > 0.5 and frac_NO ≥ 0.5 | 242 493 | 0.46 % (up95 0.49 %) | 11 / 0 |
| current rule (`spectrocnn_fake_reason`) | 255 833 | 0.99 % | |
| T2 (not T1): noise score > 0.4 and silence > 0.4 | 37 839 | 9.4 % | |
| current fakes in neither T1 nor T2 | 18 128 | 7.2 % | |

The manual review alceste-no-v18 has 30 NOISE / 24 EVENT / 6 UNSURE; every EVENT has a noise score ≤ 0.21.

Next: stratified visual review of T1-only, T2 and current-only fakes before turning T1 into an injectdb rule.
