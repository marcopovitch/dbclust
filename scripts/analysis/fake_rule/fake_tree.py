"""Decision tree for tagging fake events, judged against agency detections (independent of the fake label).

Idea: an agency (RENASS, LDG, ...) only catalogues real events. Among credible real events (not fake, magnitude
quality A/B, SpectroCNN class not NO), the agency detection rate p depends on MLv and on day/night (quarry blasts,
in working hours, are catalogued less). If p depends only on (MLv, day/night), then
    E[agency / p(MLv, day) | x] = P(real | x),
so a regression tree fitted on z = agency / p estimates, in each leaf, the fraction of real events; the agency count
in the leaf against its expectation if every event were real gives a binomial upper bound. Leaves with P(real) ~ 0
are the fake events tagged with the highest certainty.

Caveat: a real event wrongly flagged fake is weaker or noisier than a credible real event of the same MLv, so its
true agency rate may be lower than p: the estimate is a lower bound of P(real). The manual review alceste-no-v18
(30 NOISE / 24 EVENT among events without agency) is shown per leaf as a check.

Usage: python fake_tree.py events_scores.pkl [--depth 4] [--min-leaf 3000]
"""
import argparse

import numpy as np
import pandas as pd
from scipy.stats import beta
from sklearn.tree import DecisionTreeRegressor, export_text

FEATURES = {
    "spectrocnn": ["p_NO", "p_NO_median", "frac_NO", "hdq50", "n_traces", "n_traces_NO", "n_ok", "n_ok_NO",
                   "cnn_dmin_km", "nearest3_NO"],
    "silence": ["silence", "silence_n_active", "silence_n_missing", "silence_missing_weight", "silence_radius_km"],
    "magnitude": ["MLv", "MLv_std", "mag_n_used", "r_loga_logd", "slope_mlv_logd", "MLv_std_all", "snr_max",
                  "mag_dmin_km", "noise_score"],
    "location": ["rms", "erh", "erz", "used_station_count", "used_phase_count", "P_count", "S_count",
                 "azimuthal_gap", "loc_dmin_km", "quality_factor", "station_score", "ps_ratio", "median_prob_p",
                 "median_prob_s"],
}
MLV_BINS = [-9, 0, 0.5, 1, 1.5, 2, 2.5, 3, 9]
P_FLOOR = 0.15


def add_day(d: pd.DataFrame) -> pd.DataFrame:
    t = pd.to_datetime(d.time, format="mixed")
    lh = (t.dt.hour + 1) % 24                     # UTC+1, close enough for a working-hours flag
    d["day"] = (lh >= 7) & (lh <= 18) & (t.dt.dayofweek < 5)
    d["mlv_bin"] = pd.cut(d.MLv, MLV_BINS)
    return d


def agency_rate(d: pd.DataFrame) -> pd.Series:
    cred = d[~d.fake & d.mag_quality.isin(["A", "B"]) & (d.pred_class != "NO")]
    p = cred.groupby(["mlv_bin", "day"], observed=True).agency.mean()
    return d.set_index(["mlv_bin", "day"]).index.map(p).to_numpy().astype(float)


def leaf_table(d: pd.DataFrame, leaf: np.ndarray) -> pd.DataFrame:
    rows = []
    for lf, g in d.groupby(leaf):
        k, expected = int(g.agency.sum()), float(g.p.sum())
        # 95 % upper bound of P(real): Clopper-Pearson on k agency detections out of `expected` (if all were real)
        up = beta.ppf(0.95, k + 1, max(expected - k, 1)) if expected > 0 else np.nan
        rows.append({"leaf": lf, "n": len(g), "fake_label_%": 100 * g.fake.mean(), "agency": k,
                     "P_real_%": 100 * k / expected, "P_real_up95_%": 100 * up,
                     "MLv_med": g.MLv.median(), "rev_NOISE": int((g.review == "NOISE").sum()),
                     "rev_EVENT": int((g.review == "EVENT").sum())})
    return pd.DataFrame(rows).sort_values("P_real_%").round(2)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("table")
    ap.add_argument("--depth", type=int, default=4)
    ap.add_argument("--min-leaf", type=int, default=3000)
    ap.add_argument("--groups", default="spectrocnn,silence,magnitude,location")
    a = ap.parse_args()
    d = add_day(pd.read_pickle(a.table))
    d = d[d.MLv.notna()].copy()
    d["p"] = np.maximum(agency_rate(d), P_FLOOR)
    d["z"] = d.agency / d.p
    feats = [f for g in a.groups.split(",") for f in FEATURES[g]]
    tree = DecisionTreeRegressor(max_depth=a.depth, min_samples_leaf=a.min_leaf, random_state=0)
    tree.fit(d[feats], d.z)
    print(export_text(tree, feature_names=feats, decimals=2, show_weights=False))
    t = leaf_table(d, tree.apply(d[feats]))
    print(t.to_string(index=False))
    return d, tree, feats, t


if __name__ == "__main__":
    main()
