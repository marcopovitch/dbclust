# DBClust Agent Guide

This guide provides essential information for working with the DBClust seismic processing toolkit to avoid common pitfalls and accelerate onboarding.

## Core Commands

- `dbclust -c config.yml` - Main processing pipeline
- `nll-locate -c config.yml picks.csv output.qml` - Single event localization
- `injectdb -d events.db input.xml` - Import QuakeML into SQLite database
- `relocate -c config.yml input.qml output.qml` - Relocate existing events
- `fdsnws-server --db events.db` - Run FDSN web service
- `csv2parquet -i picks.csv -o picks.parquet` - Convert CSV to Parquet

## Project Structure

- Main modules: `dbclust/`, `fdsnws/`, `Utils/`
- Configuration: YAML files (e.g., `config.yml`)
- Data formats: Parquet, CSV, QuakeML, SQLite
- Parallel execution backends: Dask, Ray, Parsl

## Key Requirements

### NonLinLoc Installation
DBClust requires NonLinLoc binaries (NLLoc and scat2latlon) which must be built manually or via the provided script:
```bash
./nll_install.sh  # Builds NonLinLoc in $HOME/github/nll/bin
```

### Environment Setup
- Python 3.11+ required (3.12 recommended)
- Use `uv` for installation: `uv pip install -e .`
- For macOS: Set environment variables to avoid multiprocessing crashes:
  ```bash
  export OMP_NUM_THREADS=1
  export OPENBLAS_NUM_THREADS=1
  export MKL_NUM_THREADS=1
  export VECLIB_MAXIMUM_THREADS=1
  export NUMEXPR_NUM_THREADS=1
  ```

## Testing

Single test execution:
```bash
python test.py  # Run basic multiprocessing test
```

## Parallel Execution

### Executor Types
- `dask` - Best performance on local machines
- `ray` - Good performance with dashboard
- `parsl_hte` - Multi-process parallelism
- `parsl_thread` - Limited by Python GIL
- `parsl_slurm` - Experimental HPC support

### macOS Considerations
Due to platform limitations, macOS users should:
1. Run inside Docker for reliable parallel execution
2. Or use environment variables to limit internal threading
3. Avoid multiprocessing-based runtimes (Ray, Dask, Parsl HTE) with multithreaded numerical libraries

## Docker Usage

Build and run with Docker:
```bash
docker build -t dbclust:latest .
docker run -it --rm -v $(pwd):/app dbclust dbclust -c config.yml
```

Or use Docker Compose:
```bash
docker-compose up -d dbclust
```

## Important Notes

- DBClust uses a small SQLite database for intermediate storage
- The main processing pipeline follows: Data Loading → Pick Preprocessing → Station Processing → Time Window Processing → Clustering → Association (PyOcto, event_id merges) → First Pass Localization → Pick Filtering → Pick Relabeling → Second Pass Location → Third Pass Location (outlier removal) → Output Generation
- Configuration is managed through YAML files with extensive options for parallel processing
- The system requires specific patches for NonLinLoc and ObsPy to work correctly with the processing pipeline
- Load SpatiaLite through `inject_spatialite.load_spatialite`: it keeps one
  in-memory SpatiaLite connection open for the process. Closing the last
  SpatiaLite connection makes every later `fork()` segfault (Homebrew
  mod_spatialite 5.1.0; crashed the test suite after the fdsnws tests).

## Known tuning decisions (Leiden)

- `leiden_fallback_sp_guard` and `leiden_moveout_dt_tol` were implemented and
  reverted (bf761ec, f8e6e78, 2026-11-20): both measured neutral on
  2014-07-09 and the close_in_time_not_in_space batch. Re-adding them is not
  a regression fix.
- The Leiden PS-boost intentionally has no upper S-P delay bound: a cap was
  tested ("cap" mode) and degrades dense swarms — large coarse communities
  help PyOcto.
- `cluster_stability` mixes two scales (Leiden weighted edge density in
  [0,1]: sum of internal non-boosted weights / n(n-1)/2 possible pairs, so a
  sparse community scores low; vs HDBSCAN persistence, window-normalized).
  Neither is a probability;
  values default to ORPHAN_STABILITY (0.0) when the parent is unknown —
  never default to 1.0.
- `_merge_ps_split_clusters` (HDBSCAN P-S split repair) keeps its
  one-directional size guard. A symmetric guard is not worth adding: on
  2014-07-09 and the close_in_time_not_in_space batch it performed 0 unions,
  both in Leiden + HDBSCAN-fallback and in pure HDBSCAN mode (review
  2026-11-23). In the same runs, pure HDBSCAN found fewer A–C events than
  Leiden (day: 68 vs 80 events), so Leiden stays the default.
- The Leiden branch of `get_clusters()` calls `_absorb_noise_s_picks` before
  returning (review 2026-11-27), for symmetry with the HDBSCAN path. On
  2014-07-09 it absorbed 0 picks and the catalogue was identical (77/77
  events 1:1, Jaccard 1.0); the Leiden P-S union-find also fired 0 times.
  Its missing size guard is therefore not worth adding without evidence.

## Cross-cluster pick dedup and orphan picks after PyOcto (2026-12-01)

`_dedup_cross_cluster_picks` (= former `_merge_cross_cluster_duplicates`)
removes cross-cluster duplicate picks before PyOcto instead of merging: one
pick shared by two carried-over clusters went to PyOcto twice and fostered
spurious splits. The duplicate goes to the fragile (all-shared) cluster; a
fragile carrier beats a robust one, then the larger carrier wins. With this
rule `sihex2012BMtUruAPEA` (2012-10-05 19:14:38, B) is found by PyOcto
itself.

The post-PyOcto **grid reconstruction** of "lost" events from orphan picks
(983cdcb) was **removed**: measured ON vs OFF on 2012-10-05 pair/half and
2014-07-09, it produced 0 event in any final catalogue. Orphans are picks
PyOcto examined and rejected (88-100 % of the re-clustered picks are
rejected again at the second pass; pooling leftovers of several clusters
would yield at most one 4-pick group over the three windows), so rebuilding
them only bypasses PyOcto's criteria. Do not re-add it without an event it
recovers in a final catalogue.

Only the **attachment** of orphan picks to the one emitted event predicting
them remains, as `pyocto.reinject_orphan_picks` (`_attach_orphan_picks`),
**off by default**. ON vs OFF: +1 real event on pair (19:18:45, C, an
aftershock of ISTerre 002875: the attached CT31 P let reserve consolidation
add two S picks, passing the 2 P+S stations rule), but +2 doubtful events on
half (19:18:36 E; `sihex2012BMtUzjLTPA` D, whose only P+S station PY25 fits
the 19:23:24.7 Pyrenees A event within 0.5 s — NOT the "true gain" an
earlier note claimed), and only a reshuffle of PHASENET-only events on
2014-07-09 (same quality counts). Same tolerances retained either way. The
real gain case is an event PyOcto found with too few picks; the intended
fix is extending reserve consolidation, not this attachment.

## Reserve consolidation from orphan picks, travel-time bias (2026-12-01)

`reserve_pick.include_orphan_picks` (+ `complete_p`) feeds PyOcto's orphan
picks to reserve consolidation. Alone it changed no catalogue: on pair the
CT31 P of the 19:18:45 aftershock missed its window by 0.51 s because the
homogeneous vp/vs prediction is offset from NLL's 1D model.

`reserve_pick.tt_bias_correction` (`none` default, `median`, `linear`)
shifts the predictions (and the predicted S-P) by the event's own offset,
measured on its active arrivals. With `tt_bias_min_picks: 2` (the
aftershock has only 2 active P) and the `tt_bias_max_abs_s: 1.5` cap,
both modes give: pair +1 C (19:18:45, same as attachment ON), half 0
gained/lost with 2 quality upgrades (19:16:05 B→A, 19:17:39 C→B),
2014-07-09 identical; witnesses as the reference. Median and linear are
indistinguishable on these windows.

The cap is required: without it, 2014-07-09 showed biases up to 117 s
(bad pass-1 origins) and a −2.4 s offset on a regional (Pn, 30 km)
PHASENET-only event let in a D event (10:36:45, 45.71/4.27) through two
reserve S picks. Do not remove or loosen the cap without that window.
The aftershock is absent from half because PyOcto emits no cluster for it
there (upstream of the reserve).

`_remap_arrivals_to_picks` clones a reserve pick into the pass-1 event
**with its own id** (2026-12-05). The clone used to get a new id, so the
pass-3 time_weight MAD filter never matched its arrival: the reserve pick
was never judged and was left out of the median/MAD, skewing the
threshold (log: "checking 7 arrivals" but "n=6"). "Pass 3 reserve
outliers" now logs the reserve picks removed there (9 on the bench).
Measured: 2014-07-09 74 → 76 (+2 D, 05:02:10 and 19:24:56, both
previously rejected because a native pick was removed instead of the
unseen reserve S), two B events lose an aberrant reserve S, witnesses
37/37; close_in_time 163/163, one PHASENET-only D → E (04:08:15
46.81/9.30, reserve P with a +7.75 s residual now removed).

## PyOcto time slicing and descending tolerance search (2026-12-02)

Why half loses the aftershock: one same-agency conflict rejects a
tolerance for the whole window, and the conflicts come from cluster_merge
event-ID merges (SED/INGV ids), not from inside one PyOcto event. In the
reference, half window #3 ends at 0.30 s, where PyOcto cuts the
aftershock. A per-cluster tolerance (never triggers: all conflicts are
cross-cluster) and an agency veto in cluster_merge (degrades the swarm)
were tried and reverted.

`associator.time_slicing` (default 1200 s) and `associator.n_threads`
(default None = all cores) are now passed to PyOcto. At 1200 s they are
inert: DBClust windows are ≤ 850 s, so each cluster is one block on one
core. Slicing changes PyOcto's output and hence the retained tolerance.
With `time_slicing: 300`, `n_threads: 4` and the default binary search,
half became faster and gained the aftershock, but window #3 fell to
0.20 s: the search assumes success is monotonic, while 0.6 s failed and
1–4 s succeed. That run made 2 P/S splits and lost a B event.

`pyocto.tolerance_search: descending` (default `binary`) tries each lower
tolerance in turn and keeps the first one without conflict. With
S300 + descending:

- pair: identical.
- half: 33 → 35 events, +19:18:45 C (the aftershock) and +19:10:00 C,
  nothing lost, no D/E, three upgrades. 002876 is located correctly
  (witnesses 1/2 vs 0/2). Window #3 ends at 3.0 s. pair + half take
  3 min vs 31 min.
- 2014-07-09: 76 → 74, the only losses are two PHASENET-only E events
  (06:56:23, 3 stations; 11:37:33, 5 stations, P only). The others match
  1:1 (Jaccard ≥ 0.95), witnesses 37/37, time about the same.

Set `n_threads` explicitly when slicing (PyOcto threads × associate_threads
× Parsl workers).

## time_weight MAD filter and phase conflicts (2026-12-04)

`relocation.enable_time_weight_outlier_filter` (`_detect_mad_outliers`)
runs at **pass 0** (preloc picks removed, .obs rewritten) and **after
pass 2** (triggers pass 3). Both are active (2014-07-09: 30 pass-0
removals, 155 MAD pass-3 relocations): do not set the option to false.

It used to run between passes 1 and 2 too (`cleanup_picks_and_relabel_picks`,
pick-zone mode), but a `pick_to_delete = []` reset kept the outlier picks
in the pass-2 .obs, so it never acted. Making it effective contradicts
`use_deactivated_arrivals: True` (the 0.1 absolute threshold catches every
null pass-1 weight) and lost events (2014-07-09 76 → 71, close_in_time
164 → 157). That call was removed; do not re-add a time_weight filter
between passes 1 and 2.

An automatic P/S pick whose zone label is already held on its station
("removed: already set") is now removed before the pass-2 .obs is written
(it was only disabled after pass 2, so it still took part in it), unless
the holder is itself removed. Measured: 2014-07-09 identical (76/76, 0
quality change, witnesses 37/37), close_in_time
3/52 windows (+1 E, 09:35:05 and 19:14:38 B → C).

The kept pick's status "ignored: already set (holder removed)" was still
disabled after pass 2 because `_apply_relabel_info` tested the substring
"removed"; it now matches "removed: already set" exactly (2026-12-05).
Measured neutral: no final arrival carries that status on 2014-07-09 or
close_in_time, and both catalogues are identical (74/74 events 1:1,
Jaccard 1.0; 163/163 events, 0/52 windows differ).

## P-S coherence filter drops both picks (2026-12-06)

`filter_incoherent_ps_pairs` drops both picks of a same-station P/S pair
whose S-P does not fit the PyOcto origin. This is intended. PyOcto gives
an event at most one P and one S per station, so no alternative coherent
pair can exist at that station (review finding CL1 is a false positive).
Keeping only the pick with the larger PyOcto residual was measured and
rejected. Dropped pairs on 2014-07-09 / close_in_time (104 / 79): both
picks end in the same final event 64 / 37, both in another event 15 / 29,
both nowhere 24 / 11, split 1 / 2. A pair almost never holds one good and
one foreign pick, so keeping one would only keep foreign picks. The pairs
that end in the same event are mostly stations beyond 200 km (homogeneous
vp/vs overestimates S-P there); they come back as native picks, so these
false alarms cost nothing today.
