"""magnitude-noise-score: per-event features from batch MLv station rows and out-of-fold noise score."""
import json
import sqlite3

import numpy as np
import pandas as pd
import pytest

from dbclust import magnitude_noise_score as mns

RNG = np.random.default_rng(0)


def _stations(event_id: str, real: bool, n: int = 8) -> pd.DataFrame:
    d = np.sort(RNG.uniform(10, 200, n))
    logd = np.log10(d)
    if real:   # amplitude decays with distance, station MLv agree
        la = 0.5 - 1.6 * logd + RNG.normal(0, 0.1, n)
    else:      # noise: flat amplitude
        la = -1.5 + RNG.normal(0, 0.1, n)
    mlv = la + 1.11 * logd + 0.00189 * d - 2.09 + 3.0
    return pd.DataFrame({"event_id": event_id, "distance_km": d, "amplitude_mm": 10 ** la,
                         "period_s": RNG.uniform(0.3, 1.5, n), "snr": RNG.uniform(1, 10, n), "window_begin": -5.0,
                         "window_end": 60.0, "amp_time_rel": RNG.uniform(0, 30, n), "MLv": mlv})


def _loop_features(g: pd.DataFrame) -> dict:
    """Straightforward per-event version (the study script), the reference for the vectorised one."""
    x = np.log10(np.maximum(g.distance_km.to_numpy(), 1.0))
    la = np.log10(g.amplitude_mm.to_numpy())
    m = g.MLv.to_numpy()
    ok = len(x) >= 3 and np.ptp(x) >= mns.MIN_LOGD_SPAN
    return {"slope_loga_logd": np.polyfit(x, la, 1)[0] if ok else np.nan,
            "slope_mlv_logd": np.polyfit(x, m, 1)[0] if ok else np.nan,
            "r_loga_logd": np.corrcoef(x, la)[0, 1] if ok else np.nan,
            "MLv_std_all": np.std(m, ddof=1), "snr_med": np.median(g.snr), "dmin_km": g.distance_km.min(),
            "tmax_frac_med": np.median((g.amp_time_rel - g.window_begin) / (g.window_end - g.window_begin))}


def test_vectorised_features_match_the_loop():
    st = pd.concat([_stations(f"e{i}", real=i % 2 == 0, n=3 + i) for i in range(6)]
                   + [_stations("same_dist", True, 4).assign(distance_km=50.0)], ignore_index=True)
    f = mns.station_features(st).set_index("event_id")
    for eid, g in st.groupby("event_id"):
        ref = _loop_features(g)
        for k, v in ref.items():
            assert f.loc[eid, k] == pytest.approx(v, nan_ok=True, abs=1e-9), (eid, k)
    assert np.isnan(f.loc["same_dist", "slope_loga_logd"])          # one distance: no slope


def test_noise_has_flat_amplitude_and_rising_mlv():
    st = pd.concat([_stations("real", True, 10), _stations("noise", False, 10)])
    f = mns.station_features(st).set_index("event_id")
    assert f.loc["real", "r_loga_logd"] < -0.8 < 0.5 < abs(f.loc["noise", "slope_mlv_logd"])
    assert f.loc["real", "slope_mlv_logd"] == pytest.approx(0.0, abs=0.4)


def test_chunked_reading(tmp_path, monkeypatch):
    st = pd.concat([_stations(f"e{i}", i % 2 == 0, 7) for i in range(10)], ignore_index=True)
    st.to_csv(tmp_path / "s.csv", index=False)
    monkeypatch.setattr(mns, "CHUNK", 9)                              # events straddle chunks
    f = mns.read_station_features(str(tmp_path / "s.csv"))
    pd.testing.assert_frame_equal(f.sort_values("event_id").reset_index(drop=True),
                                  mns.station_features(st).sort_values("event_id").reset_index(drop=True))


def test_month_folds():
    t = pd.Series(["2020-01-03", "2020-01-20", "2020-02-01", "2020-03-01 10:00:00.5", "2020-04-01"])
    assert list(mns.month_folds(t, 2)) == [0, 0, 1, 0, 1]


def test_end_to_end(tmp_path):
    rows, ev, db_rows = [], [], []
    for i in range(240):
        fake = i % 3 == 0
        eid = f"ev{i:03d}"
        st = _stations(eid, real=not fake, n=6)
        rows.append(st)
        ev.append({"event_id": eid, "status": "ok", "MLv": st.MLv.mean(), "MLv_std": st.MLv.std(), "n_used": 6})
        db_rows.append((eid, f"2020-{1 + i % 12:02d}-10 00:00:00", "noise_silent" if fake else None))
    ev.append({"event_id": "skipped", "status": "skipped", "MLv": None, "MLv_std": None, "n_used": None})
    pd.concat(rows).to_csv(tmp_path / "r.stations.csv", index=False)
    pd.DataFrame(ev).to_csv(tmp_path / "r.events.csv", index=False)
    pd.DataFrame({"event_id": ["ev001", "ev000"]}).to_csv(tmp_path / "ref.csv", index=False)
    db = tmp_path / "db.sqlite"
    c = sqlite3.connect(db)
    c.executescript("CREATE TABLE events (event_id TEXT, event_type TEXT, spectrocnn_fake_reason TEXT);"
                    "CREATE TABLE origins (id TEXT, event_id TEXT, time TEXT, preferred INTEGER);")
    for eid, t, fr in db_rows:
        c.execute("INSERT INTO events VALUES (?, 'earthquake', ?)", (eid, fr))
        c.execute("INSERT INTO origins VALUES (?, ?, ?, 1)", (eid + "/o", eid, t))
    c.commit()
    c.close()
    out = tmp_path / "score.csv"
    assert mns.main(["--events", str(tmp_path / "r.events.csv"), "--stations", str(tmp_path / "r.stations.csv"),
                     "--db", str(db), "--out", str(out), "--reference", str(tmp_path / "ref.csv")]) == 0
    s = pd.read_csv(out)
    assert len(s) == 240 and s.score.between(0, 1).all()
    meta = json.loads(out.with_suffix(".json").read_text())
    assert meta["n_fake"] == 80 and meta["auc_fake_vs_real"] > 0.95 and meta["reference_fakes"] == 1
    with pytest.raises(SystemExit):                                       # never overwrite
        mns.main(["--events", "x", "--stations", "x", "--db", str(db), "--out", str(out)])
