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

## Orphan pick re-injection after PyOcto (commit 983cdcb, 2026-12-01)

`_dedup_cross_cluster_picks` (= former `_merge_cross_cluster_duplicates`)
removes cross-cluster duplicate picks before PyOcto instead of merging: one
pick shared by two carried-over clusters went to PyOcto twice and fostered
spurious splits. The duplicate goes to the fragile (all-shared) cluster; a
fragile carrier beats a robust one, then the larger carrier wins.

After PyOcto, `_reinject_orphan_picks` re-injects unemitted picks by
travel-time/station coherence (two attach passes, then grid
reconstruction). Reconstruction rejects coincidental alignments with TWO
filters, both applied during selection (continue on the bucket), not on
output:
- **P&S filter**: ≥2 stations in the elected group carry BOTH a P and an S
  pick. This is the central discriminant (35/35 real vs 0/8 coincidental on
  2012-10-05 19:00-19:30). Picks from these stations are generated with
  `ps_stations` in the unit tests.
- **spatial majority filter**: median station distance ≤
  `MAX_ORIGIN_STATION_KM` = 150 km (median, not min — a 7-pick group had only
  2/7 ≤ 300 km).
Plus a `_surplus_match` guard that absorbs an already-emitted event's tail
instead of re-emitting it as a ghost.

E2E 2012-10-05 19:00-19:30 (fix branch): catalogue stays at 35 events — 34
match v6 1:1, +`sihex2012BMtUzjLTPA` is a real PyOcto-native event (a true
gain, would not pass the P&S filter on a single station), and
`sihex2012BMtUnkbGhg` is a pre-PyOcto loss identical to v6 (NOT a regression
of the fix — do not over-tune the filters for it). **0 ghost
pseudo-events**: all 35 distinct v9 events have a native PyOcto origin/0.
