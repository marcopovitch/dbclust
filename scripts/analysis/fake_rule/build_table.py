"""One row per Alceste event with every score we have, for the fake-event rule study.

Sources (dbclust database with the MLv run and the noise score imported):
- spectrocnn v20 (active run): class probabilities, trace counts, NO fractions;
- silence score (stations that should have seen the event and did not);
- batch MLv (magnitude, quality class, spread) and the magnitude noise score + its features;
- location quality of the preferred origin;
- independent references: agency detections (nb_agencies), RENASS match, manual review alceste-no-v18.

Usage: python build_table.py <db> <out.pkl> [--review <review dir>] [--renass-match <matched.csv>]

--review: a spectrocnn review directory (items.csv + labels.json), e.g. Data/reviews/alceste-no-v18;
--renass-match: CSV with an event_id column, the events matched to the RENASS catalogue.
"""
import argparse
import json
import sqlite3
from pathlib import Path

import pandas as pd

SQL = """
SELECT e.event_id, e.event_type, e.event_type_source, e.nb_agencies, e.spectrocnn_fake_reason AS fake_reason,
       e.spectrocnn_class,
       o.time, o.latitude, o.longitude, o.depth / 1000.0 AS depth_km, o.rms, o.erh, o.erz,
       o.used_station_count, o.used_phase_count, o.P_count, o.S_count, o.azimuthal_gap,
       o.secondary_azimuthal_gap, o.minimum_distance * 111.19 AS loc_dmin_km, o.quality_factor, o.station_score,
       o.ps_ratio, o.median_prob_p, o.median_prob_s, o.cpq,
       c.pred_class, c.p_NO, c.p_NO_mean, c.p_NO_median, c.frac_NO, c.hdq50, c.n_traces, c.n_traces_agree,
       c.n_traces_NO, c.n_ok, c.n_ok_NO, c.dist_min_km AS cnn_dmin_km, c.nearest3_NO, c.status AS cnn_status,
       s.score AS silence, s.n_active AS silence_n_active, s.n_active_missing AS silence_n_missing,
       s.missing_weight AS silence_missing_weight, s.effective_radius_km AS silence_radius_km,
       m.magnitude AS MLv, m.quality AS mag_quality, m.uncertainty AS MLv_std, m.station_count AS mag_n_used,
       ns.score AS noise_score, ns.r_loga_logd, ns.slope_mlv_logd, ns.slope_loga_logd, ns.MLv_std_all,
       ns.snr_max, ns.dmin_km AS mag_dmin_km
FROM events e
JOIN origins o ON o.event_id = e.event_id AND o.preferred = 1
LEFT JOIN spectrocnn_events c ON c.event_id = e.event_id AND c.run_id = e.spectrocnn_run_id
LEFT JOIN silence_scores s ON s.origin_id = o.id
LEFT JOIN magnitudes m ON m.origin_id = o.id AND m.preferred = 1
LEFT JOIN event_noise_scores ns ON ns.event_id = e.event_id
     AND ns.score_id = (SELECT score_id FROM noise_score_runs WHERE active = 1)
"""


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("db")
    ap.add_argument("out")
    ap.add_argument("--review", type=Path, help="review directory with items.csv and labels.json")
    ap.add_argument("--renass-match", type=Path, help="CSV of the events matched to RENASS (event_id column)")
    a = ap.parse_args()
    con = sqlite3.connect(a.db)
    d = pd.read_sql(SQL, con)
    con.close()
    d["fake"] = d.fake_reason.notna()
    d["agency"] = d.nb_agencies.fillna(0) > 0
    d["renass"] = (d.event_id.isin(set(pd.read_csv(a.renass_match, usecols=["event_id"]).event_id))
                   if a.renass_match else False)
    d["review"] = None
    if a.review:
        items = pd.read_csv(a.review / "items.csv")
        labels = json.loads((a.review / "labels.json").read_text())
        items["review"] = items.id.map(lambda i: labels.get(i, {}).get("label"))
        d = d.drop(columns="review").merge(items[["event_id", "review"]], on="event_id", how="left")
    d.to_pickle(a.out)
    print(len(d), "events;", d.fake.sum(), "fake;", d.agency.sum(), "with an agency;",
          d.review.value_counts().to_dict())
    print("missing:", d[["pred_class", "silence", "MLv", "noise_score"]].isna().sum().to_dict())


if __name__ == "__main__":
    main()
