# DBClust - Seismic Phase Association and Event Localization

DBClust is a powerful tool for seismic phase association and event localization. It is designed to process huge pick datasets (parquet, csv) and automatically identify seismic events using advanced clustering algorithms. It integrates with NonLinLoc for earthquake localization and provides a flexible framework for seismic data analysis through a small SQlite database and a FDSN web service.

## Features

- **Advanced Clustering**: Utilizes HDBSCAN, Leiden and PyOcto (OPTICS, DBSCAN can be used as well) algorithms for robust phase association.
- **Seismic Event Localization**: Uses NonLinLoc for precise earthquake localization
- **Flexible Configuration**: Highly configurable through YAML configuration files
- **Parallel Processing**: Supports multiple parallel execution backends (Dask, Ray, Parsl)
- **Multiple Output Formats**: Exports results in various formats including QuakeML and SQLite
- **Pick Preprocessing**: Processes seismic picks removing duplicates and filtering picks based on proximity threshold
- **Pick Filtering**: A posteriori filtering of seismic phase based on time residual threshold and more advanced criteria
- **Pick Relabeling**: Relabels seismic phase picks based on configurable pick zone and score threshold
- **Event Relocation**: Relocates seismic events from quakeml files using NonLinLoc
- **fdsnws event**: Provides a simple fdsnws event service to access seismic events. A builder and a browser are provided.
- **docker support**: A Dockerfile and docker-compose.yml are provided to run DBClust and fdsnws in a container.

## Prerequisites

- Python >= 3.10
- NonLinLoc binaries (NLLoc and scat2latlon)
- NonLinLoc configuration template file
- Time grid files for your region of interest
- Configuration file (yaml)

### NonLinLoc Installation

DBClust requires NonLinLoc for earthquake localization. You can install it using the provided script:

```bash
# Clone and build NonLinLoc
./nll_install.sh
```

The script will:
- Clone the NonLinLoc repository
- Apply necessary patches
- Build the binaries
- Create symlinks to `$HOME/github/nll/bin`

**Manual Installation** (if the script doesn't work):
```bash
# Clone NonLinLoc (DBCLUST = path of this repository)
DBCLUST=$PWD
git clone --depth=1 https://github.com/ut-beg-texnet/NonLinLoc $HOME/github/nll
cd $HOME/github/nll/src

# Apply the patch (required: without it, station elevation is not corrected
# with per-station grids)
patch -p0 < "$DBCLUST/patch/nll/NLLocLib.patch"

# Build
cmake .
make
ln -s $HOME/github/nll/src/bin $HOME/github/nll/bin
```

**NonLinLoc patches** — `patch/nll/NLLocLib.patch` (applied by `nll_install.sh`, or manually as above) holds two independent corrections to `src/NLLocLib.c`:

- **`pi_end_of_input`** — sets the end-of-input flag when the last observation block is reached, so NLLoc does not loop back on the final event at end of file.
- **`elevcorr-v1` (station elevation)** — the time grids are computed for a receiver at `z = 0`, so the station altitude lives in the per-station `.hdr` (line 2) and is corrected afterwards by NLLoc. This hunk enables the `LOCELEVCORR` correction for **per-station** grids too (the stock guard only applied it to `DEFAULT` grids) and syncs `station.depth = station.z`, which is otherwise not done for per-station arrivals.

- **`dbclust-patch` marker** — `NLLoc -v` prints a second line, `dbclust-patch: N (...)`.

**Which NLLoc dbclust uses** — an unpatched NLLoc runs without any error but gives other locations, so dbclust runs `NLLoc -v` when it loads the config and refuses a binary without the `dbclust-patch` line, or built from an older patch (`N` lower than `NLL_PATCH_VERSION` in `dbclust/nll_binary.py`; bump both with every change of the patch, then rebuild everywhere). Set `nll.require_patch: false` to accept stock NLLoc on purpose (warning only); `nll-locate` has `--allow-unpatched-nll`. The binary and patch in use are logged: `NLLoc: <path> [NLLoc (NonLinLoc v7.1.07 ...), dbclust-patch 2]`.

**In configs, always write the same three lines** (`samples/config.yml`):

```yaml
nll:
  nlloc_bin: ~/github/nll/bin/NLLoc
  scat2latlon_bin: ~/github/nll/bin/scat2latlon
  require_patch: true   # false: accept a stock NLLoc, warning only
```

`~/github/nll` is where `nll_install.sh` builds, on the Mac, Linux and the HPC alike, and the Docker image links it to `/opt/nll`: one config is valid everywhere and names one build. Do not point `nlloc_bin` at another build. (Both keys are optional: without `nlloc_bin` dbclust takes the first `NLLoc` in `$DBCLUST_NLL_BIN_DIR`, the `PATH`, then `~/github/nll/bin`; without `scat2latlon_bin`, the one next to NLLoc.)

After installation, ensure the NonLinLoc binaries are in your PATH:
```bash
export PATH=$HOME/github/nll/bin:$PATH
```

## Installation

### Using uv (recommended)

[uv](https://github.com/astral-sh/uv) is a fast Python package installer and resolver written in Rust.

```bash
# Install uv if you haven't already
curl -LsSf https://astral.sh/uv/install.sh | sh

# Create and activate a virtual environment
uv venv
source .venv/bin/activate

# Install the package in development mode with all dependencies
uv pip install -e .
```

### Using pip

```bash
pip install -e .
```

### Using conda

```bash
conda create -n dbclust python=3.10
conda activate dbclust
pip install -e .
```

## Docker Setup

### Building the Docker Image

```bash
docker build -t dbclust:latest .
```

### Running the Container

To run DBClust in a Docker container, you'll need to mount:

1. Your local DBClust directory
2. NonLinLoc time grid files
3. Any additional data files needed

```bash
docker run -it --rm \
    -v $(pwd):/app \
    -v /path/to/nll/times:/nll_times \
    -v /path/to/your/data:/data \
    -w /app \
    dbclust \
    dbclust -c /path/to/your/config.yml
```

### Docker Compose

Use and modify the `docker-compose.yml` file to run DBClust in a Docker container.

The `dbclust` service starts an interactive shell (`command: /usr/bin/bash`), not the
pipeline: `docker-compose up -d dbclust` alone exits at once without processing anything.
Run the pipeline in it:

```bash
docker-compose run --rm dbclust dbclust -c /data/of/dbclust-of-docker.yml
```

or set `command: dbclust -c <config.yml>` in `docker-compose.yml` (the commented line) to
have `docker-compose up -d dbclust` run it.

While the pipeline runs with Ray, its dashboard is at `http://localhost:8265`.

For the fdsnws service, use:

```bash
docker-compose up -d fdsnws
```

and use your browser to access to the fdsnws service at `http://localhost:8000`.


## Updating Git Dependencies with uv

When using `dbclust` as a git dependency in another project (e.g., `dbclust @ git+https://github.com/marcopovitch/dbclust@dbclust2`), `uv sync` will **not** automatically fetch new commits. The `uv.lock` file pins dependencies to specific commit hashes for reproducibility.

To update to the latest version:

```bash
# Update only dbclust
uv lock --upgrade-package dbclust
uv sync

# Or update all packages
uv lock --upgrade
uv sync
```

If you encounter issues, you can reset everything:

```bash
# Nuclear option: delete lock, venv, and cache
rm -rf .venv uv.lock
uv cache clean
uv sync
```

### Command Line Tools

DBClust provides several command-line tools for different seismic data processing tasks:

### Core Tools

| Tool | Description | Command |
|------|-------------|---------|
| **dbclust** | Main seismic event detection and localization pipeline | `dbclust -c config.yml` |
| **nll-locate** | Single event localization using NonLinLoc | `nll-locate -c config.yml picks.csv output.qml` |
| **injectdb** | Import QuakeML files into SQLite database | `injectdb -d events.db input.xml` |
| **relocate** | Relocate events from QuakeML files | `relocate -c config.yml --dir qml/ --output-dir reloc/` |

### Utility Tools

| Tool | Description | Command |
|------|-------------|---------|
| **fdsnws-server** | FDSN Web Service server for event access | `fdsnws-server -d events.db -p 8000` |
| **csv2parquet** | Convert CSV pick files to a new Parquet dataset (one-shot) | `csv2parquet -i input.csv -o output.parquet` |
| **csv2parquet-sync** | Keep a Parquet dataset up to date with a CSV directory (incremental) | `csv2parquet-sync -d csv_dir/ -o output.parquet` |
| **add-event-types** | Enrich the catalog with per-agency event_type columns and a consensus | `add-event-types -c add_event_types.yml` |
| **pick_stats_from_config** | Pick statistics (manual/auto counts, stations) from a YAML config | `python Utils/pick_stats_from_config.py -c config.yml` |
| **nll-station-delays** | Compute NonLinLoc station corrections (LOCDELAY) from dbclust residuals | `nll-station-delays --db dbclust.db --template t.conf --output t-delay.conf` |

### Utility Scripts

Scripts run directly with `python Utils/...` (not installed as CLI entry points):

| Script                           | Description                                                                | Command                                                |
| -------------------------------- | -------------------------------------------------------------------------- | ------------------------------------------------------ |
| **detect_operator_duplicates**   | Detect events picked independently by two operators on the same earthquake | `python Utils/detect_operator_duplicates.py events.db` |
| **detect_suspicious_duplicates** | Detect intra-window Leiden fragment duplicates (auto/manual pick conflict) | Called automatically during `merge_databases()`        |

### dbclust - Main Processing Pipeline

The main tool processes seismic picks to detect and locate events:

```bash
# Basic usage
dbclust -c config.yml

# With a log level
dbclust -c config.yml -l DEBUG

# Example configuration file structure
cat config.yml
catalog:
  sqlite_db_fullpath: "seismic_events.db"
  picks_file: "picks.parquet"
  keep_temp_db: false

time:
  partition_duration: "1D"

parallel:
  executor: "dask"
  local:
    n_workers: 12

localization:
  nll_template: "nll_template.in"
  time_grid: "times.grid"
```

### nll-locate - Single Event Localization

Localize individual events using NonLinLoc:

```bash
# Basic localization
nll-locate -c config.yml picks.csv output.qml

# With custom uncertainties
nll-locate -c config.yml -p 0.1 -s 0.2 picks.csv output.qml

# Using specific NonLinLoc template
nll-locate -c config.yml -t custom_template.in picks.csv output.qml
```

### injectdb - QuakeML Database Import

Import QuakeML files into a SpatiaLite-enabled SQLite database:

```bash
# Import single file
injectdb -d events.db input.xml

# Import multiple files
injectdb -d events.db input1.xml input2.xml input3.xml

# Import from file list (for large numbers of files)
injectdb -d events.db --input-list filelist.txt

# Fast import mode (for initial bulk loading)
injectdb -d events.db --input-list filelist.txt --fast-import

# With batching for large datasets
injectdb -d events.db --input-list filelist.txt --batch-size 10000 --sqlite-batch-size 10000

# Store full QuakeML data
injectdb -d events.db input.xml -q

# Enable database enhancements
injectdb -d events.db input.xml --compute-ps-ratio --compute-station_scores
```

#### Database Enhancement Options

The `injectdb` tool supports various database enhancement options:

```bash
# Compute station scores and ps_ratio
injectdb -d events.db --compute-station-scores --compute-ps-ratio

# Add spectrocnn discrimination info from predictions CSV
injectdb -d events.db --add-discrimination event-predictions.csv

# Add full multi-agency event_type enrichment from enriched alceste CSV
injectdb -d events.db --add-event-type-enrichment alceste-with_event_types.csv

# Compute localization quality metrics (also populates nll_epicenters_diff_km)
injectdb -d events.db --add-localization-quality

# Import silence scores from a silence-score CSV
injectdb -d events.db --add-silence-score silence.csv

# Add agency names
injectdb -d events.db --add-agency-names

# Compute GT5 metrics
injectdb -d events.db --gt5

# Compute median probabilities
injectdb -d events.db --compute-prob-median

# Refresh views
injectdb -d events.db --refresh-view
```

#### Recommended order for full event_type enrichment

Both enhancement steps are required and **neither is optional or obsolete**:
`--add-discrimination` is the only step that populates the quantitative
spectrocnn columns (`spectrocnn_probability`, `spectrocnn_station_count`,
`spectrocnn_certainty`). These are essential to assess discrimination quality
for PHASENET-only events (no contributing agency bulletin), since for those
events spectrocnn is the only source of an `event_type` classification.

```bash
# 1. Generate enriched CSV (spectrocnn + agency bulletins)
add-event-types -c add_event_types.yml

# 2. Multi-source final classification (event_type, event_type_source,
#    event_type_consensus, event_type_agencies_json) — does not touch the
#    spectrocnn_* columns.
injectdb -d events.db --add-event-type-enrichment alceste-with_event_types.csv

# 3. Spectrocnn quantitative metrics (spectrocnn_probability,
#    spectrocnn_station_count, spectrocnn_certainty) — always written,
#    regardless of whether event_type was already set in step 2.
injectdb -d events.db --add-discrimination event-predictions.csv
```

The two `injectdb` calls can be run in either order: each one only ever writes
its own set of columns and never re-reads the other's output.

- `--add-discrimination` always populates `spectrocnn_probability`,
  `spectrocnn_station_count`, and `spectrocnn_certainty` from the spectrocnn
  predictions CSV, for every event present in that CSV — whether or not
  `event_type` is already set. It additionally sets `event_type` (and
  `event_type_source = 'spectrocnn'`, `event_type_agencies_json`) but **only**
  when `event_type` is still NULL, so it never overwrites a value already set
  by `--add-event-type-enrichment`.

- `--add-event-type-enrichment` always overwrites `event_type`,
  `event_type_source`, `event_type_consensus`, and `event_type_agencies_json`.
  It requires the enriched alceste CSV produced by `add-event-types` and never
  touches the `spectrocnn_*` columns.

#### silence score (`--add-silence-score`)

Imports pre-computed silence scores from the output CSV of the
[silence-score](https://gitlab.com/marcopovitch/silence_score) tool.
The silence score measures the fraction of active nearby stations that did not
contribute to the event detection (0 = all active stations contributed,
1 = none did). High values indicate suspicious or poorly located events.

dbclust never imports the silence-score code (that package depends on dbclust,
not the other way round): the CSV below is the only interface between the two,
and silence_score's `tests/test_dbclust_contract.py` checks that its output keeps
carrying these columns.

The CSV must contain at least: `event_id`, `score`, `n_candidates`, `n_excluded`,
`n_used`, `n_used_outside_radius`, `n_active`, `n_active_missing`,
`expected_weight`, `missing_weight`, `effective_radius_km`, `reason`,
`radius_km`, `threshold`, `decay_factor`.

Optional columns: `search_radius_km`, `min_active_stations`, `max_radius_km`
(adaptive-radius parameters) and the provenance columns `cache_fingerprint`,
`scored_at`, `exclude_networks`, `exclude_stations` (stored as NULL when
absent). Databases created before these columns existed are migrated automatically
(`ALTER TABLE ... ADD COLUMN`).

When `origin_id` is absent from the CSV, the preferred origin of each event is
used. Results are stored in a dedicated `silence_scores` table (keyed on
`origin_id`) and exposed as `silence_score`, `silence_search_radius_km`,
`silence_n_active` and `silence_effective_radius_km` in `event_coordinates`.

By default rows are upserted. If the table already holds scores with a
`cache_fingerprint` different from the CSV's, the import is refused (exit code
1) to avoid mixing scores from different activity caches; pass
`--replace-silence-scores` to empty the table before importing:

```bash
injectdb -d events.db --add-silence-score silence.csv --replace-silence-scores
```

#### NLL epicenters offset (`nll_epicenters_diff_km`)

Populated automatically during `--add-localization-quality` (and at injection
time for new imports). Stores the horizontal distance (km) between the two
NonLinLoc localizations produced for each origin:

- **scatter centroid** — location derived from the scatter cloud ellipse
- **PDF maximum** — location at the maximum of the probability density function

A large offset indicates an asymmetric or multimodal location PDF. The column
is stored in the `origins` table and exposed in `event_coordinates` just after
`scatter_volume`.

#### ML vs expectation hypocenter

With `LOCSEARCH OCT`, the saved NLLoc origin is the **maximum likelihood**
hypocenter: the center of the best octree cell. When the octree's
`min_node_size` is coarse relative to the event's actual resolution, nearby
events can share identical coordinates (a visible "grid" in GIS). The
**expectation** hypocenter (probability-weighted centroid of the scatter
points, sub-cell precision, never quantized) is always available:

- SQLite: `origins.expectation_latitude / expectation_longitude /
  expectation_depth`
- QuakeML: origin comment `{"expectation": {"latitude": ..., "longitude": ...,
  "depth": ...}}`

Use the expectation values when plotting locations. To make NLLoc save the
expectation coordinates (with recomputed residuals/RMS) as the origin itself,
set in the dbclust config:

```yaml
nll:
  hypout: SAVE_NLLOC_EXPECTATION
```

(default: `SAVE_NLLOC_ALL`, i.e. the ML hypocenter; any other value is
rejected when the config is loaded). The value is rendered into `LOCHYPOUT`
of every NLL template via the `{{ HYPOUT }}` placeholder.

In `SAVE_NLLOC_EXPECTATION` mode the maximum-likelihood hypocenter that the
expectation replaced is kept, so that the ML/expectation offset
(`nll_epicenters_diff_km`, `nll_hypocenters_diff_km`, and the `dloch`/`dz`
terms of the quality factor) means the same thing in both modes:

- SQLite: `origins.max_likelihood_latitude / max_likelihood_longitude /
  max_likelihood_depth` (NULL in `SAVE_NLLOC_ALL` mode, where the origin
  itself is the ML hypocenter)
- QuakeML: origin comment `{"maximum_likelihood": {"latitude": ...,
  "longitude": ..., "depth": ...}}`

The origin's `method_id` also encodes the full localization identity as
`<configured method_id>+<NLL location method>+<origin type>`, e.g.
`NonLinLoc+EDT_OT_WT_ML+EXPECTATION` or `NonLinLoc+EDT_OT_WT_ML+MAXIMUM_LIKELIHOOD`
(pass 0 preloc with `GAU_ANALYTIC` reads `NonLinLoc+GAU_ANALYTIC+...`). The
`+` separator appears in none of the components, so `method_id.split("+")`
recovers the three parts unambiguously. The only `/` left in the value is the
SMI prefix, so the SQLite export (and the `event_coordinates` view's
`location_method_id`) store the full `NonLinLoc+<method>+<type>` string while
external origins keep their short name (`LOCSAT`).

#### Export Options

```bash
# Export to CSV
injectdb -d events.db -c events.csv

# Export to QuakeML
injectdb -d events.db --export-quakeml events.qml

# Export specific events
injectdb -d events.db --export-quakeml events.qml -e event1 event2 event3

# Export with time range
injectdb -d events.db --export-quakeml events.qml --start-time 2023-01-01 --end-time 2023-12-31

# Export monthly files
injectdb -d events.db --export-quakeml output_dir/
```

### relocate - Event Relocation

Relocate events from existing QuakeML files with NonLinLoc. The input is one
file (`--event`), an event fetched from an FDSN web service (`-e`), or every
`*.qml` under a directory, searched recursively (`--dir`, parallel threads).

```bash
# One file, written where you choose
relocate -c config.yml --event ev1.qml -o ev1_reloc.qml

# A whole directory
relocate -c config.yml --dir qml/ --output-dir reloc/ --max-workers 4
```

Without `-o`, each event is written to `<output-dir>/<YYYY>/<MM>/<input
name>.<format>`. YYYY/MM come from the **relocated** origin time (UTC), not
from the input path. `--output-dir` defaults to the current directory. With
`--dir`, the per-file status (`OK` or the error) goes to
`<output-dir>/reprocess_event_status.csv`, and:

- `-o` is refused: it names one file, and every event would overwrite it.
- Input file names must be unique (case ignored, as macOS file systems are
  case-insensitive): two `ev1.qml` in different subdirectories would write the
  same output. The run stops before relocating anything and lists them. Only
  names are compared, so the check is instant.

`--event` and `-e` exit with code 1 when the relocation fails.

### fdsnws-server - FDSN Web Service

Run an FDSN event web service:

```bash
# Basic server
fdsnws-server -d events.db

# Custom port
fdsnws-server -d events.db -p 8080

# With custom host
fdsnws-server -d events.db -p 8000 --host 0.0.0.0
```

Access the service at:
- Events: `http://localhost:8000/fdsnws/event/1/query`
- Catalog: `http://localhost:8000/fdsnws/event/1/catalog`
- Built-in browser: `http://localhost:8000`

### csv2parquet and csv2parquet-sync - CSV picks to Parquet

Both tools turn CSV pick files into the Parquet dataset that dbclust reads
(`pick.type: parquet`, `pick.filenames`): a directory partitioned by month
(`year=YYYY/month=M/*.parquet`), with `phase_time` truncated to the
millisecond. They differ in how the dataset is built:

| Aspect | `csv2parquet` | `csv2parquet-sync` |
| --- | --- | --- |
| Builds | a **new** dataset, from all the CSVs at once | an existing dataset, **incrementally** |
| Output already exists | refuses to start | updates it |
| Memory of past runs | none | a manifest, `<output>/.csv2parquet-manifest.json` |
| Cost of adding files | everything is converted again | only new or changed CSVs; only the months they touch are rewritten |
| Row order in a month | sorted by `phase_time` | append order (dbclust sorts its queries itself) |
| Typical use | a fixed catalogue converted once | a growing feed (new picker CSVs every day) |

Input CSV (both tools): a header and 9 columns, `station_id, channel,
phase_type, phase_time, phase_score, phase_evaluation, phase_method, event_id,
agency`.

```bash
# One-shot conversion (files or a whole directory)
csv2parquet -i a.csv b.csv -o picks.parquet
csv2parquet -d csv_dir/ -o picks.parquet -b 500      # 500 CSVs per DuckDB pass

# Incremental: run again whenever CSVs are added or re-exported
csv2parquet-sync -d csv_dir/ -o picks.parquet
csv2parquet-sync -d csv_dir/ -o picks.parquet --dry-run   # show what would change
csv2parquet-sync -d csv_dir/ -o picks.parquet --sync      # mirror: also drop deleted CSVs
```

How `csv2parquet-sync` decides what to do, per CSV of the input:

- **new**: converted and added;
- **changed** (different SHA-256): its previous rows are replaced by the
  current content. A re-exported CSV therefore never leaves stale picks;
- **unchanged** (same size and mtime, or same SHA-256): skipped. `--verify`
  recomputes the SHA-256 even when size and mtime match;
- **moved or renamed** (same content found under a new path): skipped, not re-imported;
- **deleted**: its rows are removed only with `--sync` (with `-d`). Without
  it, the dataset only grows.
- **Empty CSVs**: a CSV with a header but no row is accepted and reported
  (`WARNING … have a header but no row`, with the rows it had before). It is
  legitimate but suspect, often a failed export. A CSV without even a header
  (0 bytes) stops the run before anything is written.

Every row carries an extra `_csv_id` column (the source CSV), which dbclust
ignores. A sync output and a `csv2parquet` output can be listed together in
`pick.filenames`. A run writes nothing until every CSV is converted, then
replaces each month atomically and saves the manifest last. A lock file
(`.csv2parquet.lock`) refuses a second concurrent run on the same output. After
a crash, remove it by hand.

Do not run `csv2parquet` on a `csv2parquet-sync` output, or the reverse:
`csv2parquet` refuses an existing output, and `csv2parquet-sync` refuses a
directory that holds Parquet data but no manifest.

### add-event-types - Multi-source Event Type Enrichment

Produce an enriched catalog CSV with per-agency and spectrocnn `event_type` columns,
a consensus, and a final canonical value with full provenance tracking.

```bash
add-event-types -c add_event_types.yml
```

**Per-agency columns** (`event_type_<AGENCY>`) are derived from each agency's bulletin
CSV (joined via `agencies_list`/`agency_names`) or from a fixed value for agencies that
only contribute one event type (e.g. `earthquake` for ISTERRE).

**Spectrocnn column** (`event_type_SPECTROCNN`) is populated directly from the raw
predictions file (`spectrocnn_predictions_file` in the config: `predhdq50` 0=earthquake,
1=quarry blast). This avoids contamination from a previously enriched `event_type` column
in the catalog CSV.

**Output CSV columns** (produced by `add-event-types`, consumed by `--add-event-type-enrichment`):

| CSV column               | DB column (after enrichment) | Description                                                                                                     |
| ------------------------ | ---------------------------- | --------------------------------------------------------------------------------------------------------------- |
| `event_type_<AGENCY>`    | `event_type_agencies` table  | Per-agency classification                                                                                       |
| `event_type_SPECTROCNN`  | `event_type_agencies` table  | Spectrocnn classification (earthquake / quarry blast)                                                           |
| `event_type_consensus`   | `event_type_consensus`       | Inter-agency agreement: `consensus` / `conflict` / `no_data` / `NULL` (NULL = spectrocnn-only, no agency data) |
| `event_type_final`       | `event_type`                 | Canonical QuakeML event type — final value combining all sources                                                |
| `event_type_final_source` | `event_type_source`          | Provenance of the final value (see table below)                                                                 |

> Note: `event_type_final` in the CSV becomes `event_type` in the database (QuakeML field name).
> Similarly `event_type_final_source` → `event_type_source`.

**`event_type_source` provenance values:**

| Value | Meaning |
| ----- | ------- |
| `spectrocnn` | spectrocnn only, no compatible agency refinement |
| `spectrocnn+consensus` | spectrocnn category, refined by agency consensus |
| `spectrocnn+single:<AGENCY>` | spectrocnn category, refined by single agency |
| `spectrocnn+conflict:<AGENCY>` | spectrocnn category, refined after conflict resolution |
| `consensus` | multiple agencies agreed, no spectrocnn |
| `single:<AGENCY>` | only one agency had a value, no spectrocnn |
| `conflict:<AGENCY>` | agencies disagreed, `<AGENCY>` resolved it |

**Priority rules:**

- spectrocnn always takes priority over agency values
- when the agency value is a compatible refinement of the spectrocnn category (e.g.
  `induced or triggered event` is a refinement of `earthquake`), the more precise
  agency label is used
- inter-agency conflicts are resolved by `agency_priority` (config key: ordered list,
  e.g. `[RENASS, LDG]`, then config order)

The config file (`add_event_types.yml`) specifies `input_file`, `output_file`,
`spectrocnn_predictions_file`, `agency_priority`, `spectrocnn_compatibility`,
`event_type_groups` (normalization map), and the `agencies` list.
See `Utils/add_event_types.yml` for a full example.

### pick_stats_from_config - Pick Statistics

Compute pick statistics from the parquet pick files declared in a DBClust YAML config,
applying the same P/S probability thresholds, station blacklist, and rename rules as the pipeline.

```bash
python Utils/pick_stats_from_config.py -c config.yml \
    --stations-csv stations.csv \
    --missing-stations-csv missing.csv \
    --suggest-rename-yaml suggested_renames.yml
```

Options:

| Option | Description |
|--------|-------------|
| `-c` | Path to DBClust YAML config (required) |
| `--stations-csv FILE` | Export stations with coordinates, `manual_picks`, and `auto_picks` columns |
| `--missing-stations-csv FILE` | Export stations found in picks but absent from inventory/fallback, with `pick_count`, `agencies`, and `suggested_rename` columns |
| `--suggest-rename-yaml FILE` | Write suggested `!extend`-ready rename rules for missing stations that exist under a different network code |

The suggested rename YAML can be included directly in the config via `!extend`:

```yaml
station:
  rename:
    before:
      - ^(FR\..*?\..*?)\.XXZ: \1.SH
      - !extend suggested_renames.yml   # merged inline
```

### nll-station-delays - NonLinLoc Station Corrections

Compute static station corrections (`LOCDELAY`) from the residuals of one or
more dbclust runs, and write them into a copy of an NLL template.

For each station code and phase, the delay is the median time residual of
the weighted arrivals (`time_weight` > `--min-weight`) of preferred origins.
Station/phase pairs with fewer than `--min-n` readings get no delay. Use a
period of good locations, ideally a dense, well-recorded sequence, and the
velocity model the delays are meant for. The delays depend on the model and
on the source region: a template with delays is only valid for that zone.

```bash
# First pass: from a run located WITHOUT delays
nll-station-delays --db runs/base/db/dbclust.db \
    --start 2024-05-07 --end 2024-05-08 --earth-model rittershoffen \
    --template nll_template/nll_rittershoffen_template.conf \
    --output nll_template/nll_rittershoffen-delay_template.conf \
    --csv delays.csv

# Further pass: from a run located WITH those delays
nll-station-delays --db runs/delay/db/dbclust.db \
    --start 2024-05-07 --end 2024-05-08 --earth-model rittershoffen \
    --applied-delays nll_template/nll_rittershoffen-delay_template.conf \
    --template nll_template/nll_rittershoffen_template.conf \
    --output nll_template/nll_rittershoffen-delay2_template.conf
```

NLLoc subtracts the delay from the observed time before computing the
residual. Residuals of a run located with delays are therefore relative to the
corrected times: always pass the delays that run used with `--applied-delays`.
The new delay is then the applied delay plus the median residual, and a
station/phase with too few readings keeps its applied delay. Without
`--applied-delays`, the residuals are read as uncorrected; the tool warns when
`--template` already holds `LOCDELAY` lines.

The delays are written at the end of the template between
`# >>> dbclust station delays ... >>>` and `# <<< dbclust station delays <<<`
markers, with a header recording the databases, period and filters. Active
`LOCDELAY` lines already in the template are removed, so regenerating from a
template with delays replaces them instead of duplicating them. Without
`--output`, the `LOCDELAY` block is printed. To use the new template, add it
as a `velocity_profiles` entry in the config.

Options:

| Option | Description |
|--------|-------------|
| `--db FILE [FILE ...]` | dbclust SQLite database(s), pooled (required) |
| `--start`, `--end` | Origin time window, `[start, end)`, ISO, UTC |
| `--earth-model NAME` | Keep only origins located with this NLL model |
| `--quality A B C` | Keep only origins of these quality classes (default: all) |
| `--min-weight W` | Minimum arrival `time_weight` (default 0.01) |
| `--min-n N` | Minimum readings per station/phase (default 20) |
| `--applied-delays FILE` | NLL control file with the `LOCDELAY` lines the run was located with |
| `--template FILE` | NLL template to copy the delays into |
| `--output FILE` | Output template (requires `--template`, must differ from it) |
| `--csv FILE` | Per-station/phase table: `n`, `median_residual`, `mad`, `applied_delay`, `delay`, `status` (`computed`, `kept`, `dropped`) |
| `--comment TEXT` | Extra line in the generated header |

### detect_operator_duplicates - Operator Duplicate Detection

Detect events that were independently picked by two operators on the same earthquake.
These events have all-manual picks on the same stations/phases but with slightly
different timestamps (typically < 1s). They require manual review and correction.

```bash
# Basic usage — scans full database, writes JSON report
python Utils/detect_operator_duplicates.py events.db

# Custom thresholds
python Utils/detect_operator_duplicates.py events.db \
    --max-origin-dt 5.0 \   # max time between origins (s)
    --max-dist-km 15.0 \    # max distance between hypocentres (km)
    --max-pick-dt 1.0 \     # max time diff between matching picks (s)
    --min-stations 3        # min shared stations to flag

# With CSV output for spreadsheet review
python Utils/detect_operator_duplicates.py events.db \
    --output duplicates.json \
    --csv duplicates.csv
```

Output JSON structure:

```json
{
  "summary": {"n_duplicates": 17, "db": "...", "generated_at": "..."},
  "duplicates": [
    {
      "event_id_1": "...", "origin_time_1": "...", "phases_1": 33,
      "event_id_2": "...", "origin_time_2": "...", "phases_2": 14,
      "dt_s": 0.163, "dist_km": 6.5,
      "n_shared_stations": 9, "max_pick_dt_s": 0.612,
      "note": "Operator duplicate suspected — manual review recommended"
    }
  ]
}
```

Detection uses an O(n log n) sliding-window scan on the origins table sorted by time,
so performance scales well even on large catalogues (15 years / 150K events in ~15s).

### detect_suspicious_duplicates - Intra-window Fragment Detection

Detects same-window Leiden fragment duplicates caused by co-existing automatic DL picks
and manual picks on the same stations (picks differ by 0.1–0.5s, just above the
deduplication threshold). Unlike operator duplicates these cannot be safely removed
automatically — a WARNING is logged and they appear in the merge report.

This function is called automatically at the end of `merge_databases()` and its results
are included in the `.dedup_report.json` report written alongside the final database.

```json
{
  "suspicious_duplicates": [
    {
      "event_id_1": "...", "phases_1": 8,
      "event_id_2": "...", "phases_2": 28,
      "n_conflict_stations": 5, "dist_km": 4.5, "dt_s": 0.66,
      "note": "Auto/manual pick conflict on shared stations — manual review recommended"
    }
  ]
}
```

## Performance Optimization

### Large Dataset Import Performance

When importing large numbers of QuakeML files, use these optimization strategies:

#### Fast Import Mode

For initial bulk loading of reliable data:
```bash
injectdb -d events.db --input-list filelist.txt --fast-import
```

Fast import mode:
- Disables foreign key constraints during import
- Uses aggressive SQLite pragmas (MEMORY journal, OFF synchronous)
- Significantly improves import speed for large datasets
- **Warning**: Reduces durability, use only for initial bulk loading

#### Batching Strategies

For optimal performance with large datasets:
```bash
# Large batch sizes for better throughput
injectdb -d events.db --input-list filelist.txt \
  --batch-size 10000 \
  --sqlite-batch-size 10000 \
  --fast-import
```

- `--batch-size`: Events accumulated in memory before database insertion
- `--sqlite-batch-size`: Events per SQLite transaction commit
- Larger batches reduce transaction overhead but use more memory

#### Database Enhancements

Compute performance metrics after import:
```bash
# Compute station scores and ps_ratio for better analysis
injectdb -d events.db --compute-station-scores --compute-ps-ratio

# Add agency names for better event categorization
injectdb -d events.db --add-agency-names
```

### Parallel Processing Configuration

Configure parallel execution based on your system:

```yaml
# For local machines (best performance)
time:
  partition_duration: "1D"
parallel:
  executor: "dask"
  local:
    n_workers: 12  # Number of CPU cores

# For HPC clusters
time:
  partition_duration: "6H"
parallel:
  executor: "parsl_slurm"
  slurm:
    partition: "compute"
    cores_per_node: 32
    walltime: "72:00:00"
```

### Memory Optimization

For memory-constrained systems:
```yaml
# Reduce memory usage
time:
  partition_duration: "6H"  # Shorter windows
parallel:
  local:
    n_workers: 4  # Fewer workers

catalog:
  keep_temp_db: false  # Clean up temporary databases
```

## Processing Pipeline

1. **Data Loading**: Load seismic phase picks from parquet, csv or obspy stream files
2. **Pick Preprocessing**: Remove duplicate picks and filter picks based on proximity threshold
3. **Station Processing**: Fetch station metadata and apply any renaming rules
4. **Time Window Processing**: Process data in configurable time windows
5. **Clustering**: Apply clustering algorithms to identify seismic events
6. **Association**: Split/validate clusters with PyOcto, merge clusters sharing picks or a catalog event_id (see [Event-ID merge guard](#event-id-merge-guard)) and aggregate the picks of each known event_id into a single owner cluster
7. **First Pass localization**: Use NonLinLoc to locate identified events
8. **Pick Filtering**: A posteriori filtering of seismic phase based on time residual threshold and more advanced criteria
9. **Pick Relabeling**: Relabel seismic phase picks based on configurable pick zone and score threshold
10. **Second Pass location**: Use NonLinLoc to relocate identified events
11. **Third Pass location**: Remove the arrivals that remain outliers after pass 2 (MAD on NLL time weights, or outside every zone polygon with the pass-2 geometry) and relocate. If too few consistent picks remain and the pass-2 solution relied on outliers, the event is rejected
12. **Output**: Generate QuakeML files and update SQLite database

### Event-ID merge guard

Two PyOcto clusters sharing a catalog event_id but no picks are merged by default. A single
mis-associated catalog pick can then merge two distinct earthquakes. The guard, in the
`cluster` section, refuses such a merge when the two PyOcto prelocations are far apart,
unless the picks themselves show that they come from the same earthquake:

```yaml
cluster:
  eventid_merge_max_tt_s: 30               # null (default) disables the guard
  eventid_merge_moveout_min_fraction: 0.95
  eventid_merge_moveout_min_picks: 3
  eventid_merge_moveout_vp: 6.0             # km/s
  eventid_merge_moveout_vs: 3.5             # km/s
```

- The prelocations are compared with the pseudo travel time
  `sqrt(dt_origin^2 + (epicentral_distance / average_velocity)^2)`. It is not comparable with
  `max_search_dist`, which bounds the distance between two *picks* spread over the network
  aperture; two prelocations of the same earthquake only differ by the location error.
- Moveout check: for each cross pair of picks of the same family (P-P, S-S) at stations
  `d` km apart, a single wavefront satisfies `|dt| <= d / v`. A refusal is overruled when at
  least `min_fraction` of the pairs satisfy it, with at least `min_picks` checkable picks on
  each side. The moveout never vetoes a merge whose prelocations are close.

## Output

DBClust generates the following outputs:

- **QuakeML files**: Standardized earthquake catalog in QuakeML format
- **SQLite database**: Complete event catalog in a queryable SQLite database
- **Log files**: Detailed processing logs

## Parallel Execution

DBClust supports multiple parallel execution backends, configurable via the `parallel.executor` option in the YAML configuration file.

### Available Executors

| Executor | Description | Use Case |
|----------|-------------|----------|
| `dask` | Dask LocalCluster | Best performance on local machines |
| `ray` | Ray distributed computing | Good performance, includes dashboard |
| `parsl_hte` | Parsl HighThroughputExecutor | Multi-process parallelism |
| `parsl_thread` | Parsl ThreadPoolExecutor | Limited by Python GIL |
| `parsl_slurm` | Parsl with SLURM provider | HPC clusters (experimental) |

`sequential` runs every time partition one after the other in the main
process (no checkpoint, no worker).

### Resume and re-runs

Each job (one time partition) writes its events to its own temporary DB;
at the end they are merged into the final DB (`catalog.sqlite_db_*`). The
parallel executors record completed jobs in a checkpoint,
`<task_profiles>.completed.json`, together with a fingerprint of the
result-affecting config (everything except output locations, logging and
executor settings).

- **Resume** (same fingerprint): only the missing jobs run, and their
  results are merged into the existing final DB, which holds the jobs merged
  before the interruption.
- **Fresh run** (sequential executor, or checkpoint missing, from another
  config or unreadable): every job runs. An existing final DB comes from an
  earlier run: it is moved to `<db>.prev` (replacing an older one) and
  rebuilt from this run only, so two configurations never mix in one
  catalogue.
- **Input files changed during an interruption**: the fingerprint does not
  cover file contents. A fresh run records the size and modification time of
  its inputs in `<task_profiles>.inputs.json`; a resume compares them and
  logs a warning listing the files changed, added or removed, then resumes.
  To start afresh instead, delete the checkpoint. Covered: `pick.filenames`
  (for a dataset partitioned by `year=/month=`, only the months of the run),
  `station.inventory_files`, `station.fallback`, `nll.template_path`. Not
  covered: the NLL travel-time grids (`nll.time_path`).

### Configuration Example

```yaml
time:
  partition_duration: "1D"   # length of one task

file:
  worker_log_dir: "/tmp/dbclust_logs"   # dbclust_task_*.log

parallel:
  # sequential, parsl_thread, parsl_hte, ray, dask or parsl_slurm
  executor: "dask"
  local:                     # sequential: unused; parsl_slurm: unused
    n_workers: 12
    oversubscription_factor: 5
  parsl:                     # parsl_thread, parsl_hte, parsl_slurm
    run_dir: "/tmp/parsl"    # keep short (socket path limit)
  ray:                       # ray only
    temp_dir: "/tmp/ray"
    dashboard: false
```

Each executor reads only its own sub-sections; the others are ignored with a
warning. Unknown keys are rejected with their full path, and keys of the
former layout (`parallel.n_workers`, `parallel.partition_duration`, a
top-level `slurm:` section...) are rejected with their new place. Convert an
old config with:

```bash
python Utils/migrate_config.py --dry-run my_config.yml   # show the diff
python Utils/migrate_config.py my_config.yml             # keeps a .bak-<date>
```

### macOS Considerations

On macOS, using multiprocessing-based parallelism runtimes (Ray, Dask, Parsl HTE) in combination with multithreaded numerical libraries (NumPy/SciPy/ObsPy using OpenBLAS, MKL, or Accelerate) can cause native crashes (Bus error, Segmentation fault).

This issue is due to unsafe interactions between fork/spawn and BLAS libraries, which are not fully fork-safe on macOS. This is not a Python bug but a platform limitation.

**Running DBClust inside Docker is strongly recommended on macOS** for reliable parallel execution.

#### Recommended Setup for macOS

1. Use Docker (see [Docker Setup](#docker-setup))
2. Choose one of the following executors (ordered by performance):
   - `dask` - Best performance
   - `ray` - Good performance with monitoring dashboard
   - `parsl_hte` - Good multi-process parallelism

The `parsl_thread` executor is limited by Python's Global Interpreter Lock (GIL) and is not recommended for CPU-intensive workloads.

#### Environment Variables for Native macOS Execution

If you need to run outside Docker on macOS, these environment variables limit internal multithreading in numerical libraries to avoid unsafe interactions with multiprocessing on macOS, but they do not guarantee full stability in all cases.

```bash
export OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
export NUMEXPR_NUM_THREADS=1
```

These settings restrict internal threading in OpenMP, OpenBLAS, MKL, Apple’s vecLib, and NumExpr, helping to reduce thread contention and the risk of native crashes.

### SLURM Support (Experimental)

The `parsl_slurm` executor enables execution on HPC clusters with SLURM workload manager. This feature is **experimental and not yet fully tested**.

```yaml
parallel:
  executor: "parsl_slurm"
  parsl:
    run_dir: "/tmp/parsl"
  slurm:
    partition: "compute"
    account: "my_project"
    nodes_per_block: 1
    cores_per_node: 32
    max_workers_per_node: 32
    walltime: "72:00:00"
    worker_init: "module load python; conda activate dbclust"
    scheduler_options: ""
    max_blocks: 10
    min_blocks: 0
  # copy pyproj's proj.db to /dev/shm on each node (auto: on for parsl_slurm)
  local_proj_data: auto
```

#### SLURM Configuration Options (`parallel.slurm`)

| Option | Description |
|--------|-------------|
| `partition` | SLURM partition name (e.g., `compute`, `gpu`) |
| `account` | SLURM account for billing (`-A` option), set to `null` if not required |
| `nodes_per_block` | Number of nodes per SLURM job block |
| `cores_per_node` | Number of CPU cores available per node |
| `max_workers_per_node` | Maximum parallel workers per node (typically equals `cores_per_node`) |
| `walltime` | Maximum job duration in `HH:MM:SS` format |
| `worker_init` | Shell commands to initialize the environment on compute nodes (e.g., load modules, activate conda) |
| `scheduler_options` | Additional SBATCH options (e.g., `#SBATCH --mem=128G\n#SBATCH --exclusive`) |
| `max_blocks` | Maximum number of concurrent SLURM job blocks (higher = more parallelism) |
| `min_blocks` | Minimum blocks to keep alive (`0` = scale down to zero when idle) |
| `scale_in_idle_s` | Release blocks with no task for this many seconds once fewer blocks are needed (end of run); `null` keeps every block until the end (default `120`) |

## License

MIT License with Commons Clause.
Commercial use is prohibited without explicit permission from the author.

## Acknowledgements

### Seismology

- [NonLinLoc](http://alomax.free.fr/nlloc/) - Earthquake location algorithm
- [PyOcto](https://github.com/yetinam/pyocto) - Seismic phase associator
- [ObsPy](https://github.com/obspy/obspy) - Python framework for seismology

### Machine Learning

- [HDBSCAN](https://github.com/scikit-learn-contrib/hdbscan) - Hierarchical DBSCAN clustering
- [scikit-learn](https://scikit-learn.org/) - Machine learning in Python

### Parallel Execution Backends

- [Dask](https://www.dask.org/) - Flexible parallel computing library
- [Ray](https://www.ray.io/) - Distributed computing framework
- [Parsl](https://parsl-project.org/) - Parallel scripting library for Python
