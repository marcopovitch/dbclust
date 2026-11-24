"""SpectroCNN and magnitude event features recomputed as PhaseNet alone saw the event.

An event an agency catalogued has the agency's manual picks merged into it; the stations of those picks enter the
SpectroCNN traces, the MLv stations and the silence score, so these features reveal the agency (the ground truth of
the fake-rule study). But dbclust also puts the manual pick in place of PhaseNet's own pick at the same station, so
dropping every manual pick removes stations PhaseNet did see. Here a station counts if the event has an automatic
pick on it, or a manual pick CONFIRMED by a raw PhaseNet pick (--confirmed: CSV of pick ids from silence_score's
match-manual-picks, same station and phase family, P <= 1.0 s, S <= 1.5 s):
- SpectroCNN (active run): classified traces at such a station, or with no pick at all (their choice does not depend
  on the agency); same aggregation as spectrocnn scripts/classify_cached_events.py;
- MLv: station rows of the batch run whose pick is automatic or confirmed; MLv_a = mean of the kept stations
  (weight 1, the run's trimming is not redone), plus the magnitude-noise-score station features;
- silence: computed by silence-score --used-picks automatic --confirmed-picks (silence_score repository), joined
  from its CSV.
Suffix "_a" = PhaseNet view (automatic-only without --confirmed).

Usage: python clean_features.py <db> <mlv stations.csv> <out.pkl> [--confirmed confirmed.csv] [--silence s.csv]
"""
import argparse
import sqlite3

import numpy as np
import pandas as pd

from dbclust.magnitude_noise_score import STATION_COLUMNS, station_features

OK_COVERAGE, OK_FLAT = 0.9, 0.1      # as spectrocnn classify_cached_events.py

USED_PICKS = """
SELECT o.event_id, p.station_name, p.id AS pick_id, COALESCE(p.evaluation_mode, '') = 'manual' AS manual
FROM origins o JOIN arrivals a ON a.origin_id = o.id JOIN picks p ON p.id = a.pick_id
WHERE o.preferred = 1
"""
TRACES = """
SELECT t.event_id, t.network || '.' || t.station AS station_name, t.predicted_label, t.p_NO, t.distance_km,
       t.has_pick, t.coverage, t.coverage_model, t.flat_frac, t.flat_frac_model
FROM spectrocnn_traces t JOIN events e ON e.event_id = t.event_id AND t.run_id = e.spectrocnn_run_id
WHERE t.status = 'classified'
"""


def spectrocnn_auto(t: pd.DataFrame, auto: pd.DataFrame) -> pd.DataFrame:
    t = t.merge(auto.assign(auto=True), on=["event_id", "station_name"], how="left")
    t = t[t.auto.fillna(False).astype(bool) | (t.has_pick.fillna(0) == 0)].copy()
    t["is_no"] = t.predicted_label == "NO"
    cov = np.minimum(t.coverage, t.coverage_model)
    t["ok"] = cov.notna() & (cov >= OK_COVERAGE) & (np.maximum(t.flat_frac, t.flat_frac_model) < OK_FLAT)
    t["ok_no"] = t.ok & t.is_no
    t = t.sort_values(["event_id", "distance_km"], na_position="last")
    t["rank"] = t.groupby("event_id").cumcount()
    g = t.groupby("event_id")
    return pd.DataFrame({
        "n_traces_a": g.size(),
        "frac_NO_a": g.is_no.mean(),
        "p_NO_median_a": g.p_NO.median(),
        "n_ok_a": g.ok.sum(),
        "n_ok_NO_a": g.ok_no.sum(),
        "nearest3_NO_a": t[t["rank"] < 3].groupby("event_id").is_no.sum(),
        "cnn_dmin_km_a": g.distance_km.min(),
    })


def magnitude_auto(stations_csv: str, manual_picks: set) -> pd.DataFrame:
    s = pd.read_csv(stations_csv, usecols=STATION_COLUMNS + ["pick_id", "weight", "status"])
    s = s[~s.pick_id.isin(manual_picks)]
    kept = s[(s.status == "ok") & (s.weight == 1)]
    g = kept.groupby("event_id").MLv
    m = pd.DataFrame({"MLv_a": g.mean(), "MLv_std_a": g.std(), "mag_n_used_a": g.size()})
    f = station_features(s[s.status == "ok"]).set_index("event_id").add_suffix("_a")
    return m.join(f, how="outer")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("stations")
    ap.add_argument("out")
    ap.add_argument("--confirmed", help="CSV of manual pick ids confirmed by PhaseNet (column pick_id)")
    ap.add_argument("--silence", help="silence-score CSV computed with --used-picks automatic [--confirmed-picks]")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    used = pd.read_sql(USED_PICKS, con)
    traces = pd.read_sql(TRACES, con)
    manual = set(pd.read_sql("SELECT id FROM picks WHERE evaluation_mode = 'manual'", con).id)
    con.close()
    if a.confirmed:
        ok = set(pd.read_csv(a.confirmed).pick_id)
        print(len(ok & manual), "confirmed manual picks of", len(manual))
        manual -= ok
    auto = used[~used.pick_id.isin(manual)][["event_id", "station_name"]].drop_duplicates()
    f = spectrocnn_auto(traces, auto).join(magnitude_auto(a.stations, manual), how="outer")
    if a.silence:
        s = pd.read_csv(a.silence, usecols=["event_id", "score", "n_active", "n_active_missing", "missing_weight",
                                            "effective_radius_km"]).drop_duplicates("event_id").set_index("event_id")
        s.columns = ["silence_a", "silence_n_active_a", "silence_n_missing_a", "silence_missing_weight_a",
                     "silence_radius_km_a"]
        f = f.join(s, how="outer")
    f.index.name = "event_id"
    f.reset_index().to_pickle(a.out)
    print(len(f), "events"); print(f.describe().T.round(3).to_string())


if __name__ == "__main__":
    main()
