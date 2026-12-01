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
