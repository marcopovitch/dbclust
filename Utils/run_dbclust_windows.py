#!/usr/bin/env python3
"""Generic dbclust window test harness.

Runs `dbclust` sequentially over a list of arbitrary (start, end) time windows
and validates each output CSV against a set of reference "witness" events.

Inputs (all paths in the YAML test config are resolved against CWD, so the
script can be launched from anywhere):

  test_config (YAML)
      template_config : path to a base dbclust config (anchors like
                        run_id: &RUN_ID are required — see
                        notes/analyses/TEST_HARNESS_METHODOLOGY.md for patching rules)
      dest_dir        : root directory where each window's run is written.
                        Alceste convention (see ORGANISATION.md): typically
                        <DATA>/runs/<campaign>__<scope>__<variant>, each
                        window becoming a run <dest_dir>/<prefix>_<window>/
                        with the internal structure dictated by the template
                        (db/, tmp_db/, qml/, execution_logs/, ...).
      windows_file    : path to a CSV with header  run_id,start,end
      run_id_prefix   : prefix for generated run ids (default: basename of
                        template_config without extension)
      witnesses       : list of reference events to check in each window's
                        output CSV (time window, geographic box, optional
                        quality/RMS/station-count/agency filters)

The windows CSV columns:
      run_id  short name for the window (sanitized into the run id and the
              generated config filename)
      start   window start,  "YYYY-MM-DD HH:MM:SS[.ffffff][Z]"
      end     window end,    "YYYY-MM-DD HH:MM:SS[.ffffff][Z]"

Per window, the harness:
    1. patches the template config (run_id, pick.start, pick.end, output
       paths /runs/ -> dest_dir/<run_id>/) into
       <dest_dir>/generated_configs/<run_id>.yml
    2. refuses to start if a dbclust process for the same run_id is running
    3. runs `dbclust -c <generated_config>`
    4. exports the catalog CSV via `injectdb -d <db> -c <csv>`
    5. validates the CSV against the witnesses and the log for OOM markers

Exit code 0 = all windows ran and all witnesses passed; 1 otherwise.
The harness never deletes a previous run's output directory — a window with
an existing CSV is skipped by default (--force-rerun re-runs it).
"""
from __future__ import annotations

import argparse
import csv
import os
import re
import shlex
import subprocess
import sys
from datetime import datetime
from pathlib import Path

import yaml

DBCLUST_BIN = "dbclust"
INJECTDB_BIN = "injectdb"

# dbclust template config anchors/keys we patch (see notes/analyses/TEST_HARNESS_METHODOLOGY.md)
RUN_ID_RE = re.compile(r'^(\s*run_id:\s*&RUN_ID\s*)"(?P<id>[^"]*)"', re.MULTILINE)
START_RE = re.compile(r'^(\s+start:\s*)\S+\s+\S+', re.MULTILINE)
END_RE = re.compile(r'^(\s+end:\s*)\S+\s+\S+', re.MULTILINE)
RUNS_PATH_RE = re.compile(r'"/runs/"')
# Templates that build output paths as !join [*DATA, "/runs/", *RUN_ID, ...]
# (e.g. dbclust-alceste-mac-test.yml): the whole prefix must be replaced,
# otherwise DATA and RUN_ID end up around the absolute dest_dir/<run_id>.
DATA_RUNS_RUNID_RE = re.compile(r'\*DATA\s*,\s*"/runs/"\s*,\s*\*RUN_ID\b')
# Relative !include / !extend file references (resolved against the config's dir)
INCLUDE_RE = re.compile(r'!\s*(?:include|extend)\s+([^\s"\']+\.yml)')


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def resolve(p: str | Path) -> Path:
    """Resolve a (possibly relative) path against CWD."""
    return Path(p).expanduser().resolve()


def parse_time(s: str) -> datetime:
    s = s.strip()
    if s.endswith("Z"):
        s = s[:-1]
    fmt = "%Y-%m-%d %H:%M:%S.%f" if "." in s.rsplit(" ", 1)[-1] else "%Y-%m-%d %H:%M:%S"
    return datetime.strptime(s, fmt)


def fmt_time(dt: datetime) -> str:
    """Format a time in the template's `start:`/`end:` style (microseconds + Z)."""
    return dt.strftime("%Y-%m-%d %H:%M:%S.%f") + "Z"


def sanitize(s: str) -> str:
    """Make a string safe for use as a run id / path component."""
    return re.sub(r"[^A-Za-z0-9_.-]", "_", s).strip("_") or "win"


# ---------------------------------------------------------------------------
# Config generation
# ---------------------------------------------------------------------------

def generate_config(
    template: Path,
    run_id: str,
    start: datetime,
    end: datetime,
    dest_dir: Path,
) -> Path:
    """Patch the template config into a per-window config under dest_dir."""
    text = template.read_text()

    text, n = RUN_ID_RE.subn(lambda m: f'{m.group(1)}"{run_id}"', text, count=1)
    if n != 1:
        raise RuntimeError(
            "Could not patch run_id (expected `run_id: &RUN_ID \"...\"` in template)"
        )
    text, n = START_RE.subn(lambda m: f"{m.group(1)}{fmt_time(start)}", text, count=1)
    if n != 1:
        raise RuntimeError("Could not patch `start:` in template (expected single line)")
    text, n = END_RE.subn(lambda m: f"{m.group(1)}{fmt_time(end)}", text, count=1)
    if n != 1:
        raise RuntimeError("Could not patch `end:` in template (expected single line)")

    # Redirect all "/runs/" output paths to dest_dir/<run_id>/
    # Two template styles are supported:
    #   run_root: &RUN_ROOT "/runs/"  + !join [*RUN_ROOT, "/db"]
    #   !join [*DATA, "/runs/", *RUN_ID, "/db"]
    # Both must end up as dest_dir/<run_id>/db (see db_path in main()).
    abs_run = str(dest_dir / run_id)
    # A function replacement: a str one would interpret backslashes in the path.
    quoted_run = f'"{abs_run}"'
    text, n_joined = DATA_RUNS_RUNID_RE.subn(lambda _m: quoted_run, text)
    text, n_root = RUNS_PATH_RE.subn(lambda _m: quoted_run, text)
    if n_joined + n_root == 0:
        raise RuntimeError('Could not patch "/runs/" output paths in template')

    out_dir = dest_dir / "generated_configs"
    out_dir.mkdir(parents=True, exist_ok=True)
    # Symlink any relative !include/!extend files next to the generated config
    for name in set(INCLUDE_RE.findall(text)):
        if name.startswith(("/", "~")):
            continue
        src = template.parent / name
        link = out_dir / name
        if not src.exists():
            raise RuntimeError(f"Relative include/extend file missing: {src}")
        if not link.exists():
            os.symlink(src, link)

    out_path = out_dir / f"{sanitize(run_id)}.yml"
    out_path.write_text(text)
    return out_path


# ---------------------------------------------------------------------------
# Run execution
# ---------------------------------------------------------------------------

def dbclust_running(run_id: str) -> bool:
    """Check (via ps) whether a dbclust process for this run_id is running."""
    try:
        out = subprocess.run(
            ["ps", "-Ao", "args"], capture_output=True, text=True, timeout=15
        ).stdout
    except (subprocess.TimeoutExpired, FileNotFoundError):
        return False
    needle = f"dbclust -c"
    for line in out.splitlines():
        if needle in line and run_id in line:
            return True
    return False


def run_window(run_id: str, config_path: Path) -> int:
    cmd = [DBCLUST_BIN, "-c", str(config_path)]
    print(f"  $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.run(cmd).returncode


def find_run_db(run_dir: Path, expected_name: str) -> tuple[Path | None, str]:
    """Return (db_path, "") for the run's SQLite DB, or (None, reason).

    The DB name comes from the template (catalog.sqlite_db_filename), so it
    is looked up in run_dir/db rather than assumed: the only *.db there, or
    expected_name when several exist. No DB (e.g. a run that found no event,
    or a template writing elsewhere) is an error, never a silent skip.
    """
    db_dir = run_dir / "db"
    dbs = sorted(db_dir.glob("*.db"))
    if len(dbs) == 1:
        return dbs[0], ""
    if not dbs:
        return None, (f"no SQLite DB in {db_dir} (no event found, or the "
                      f"template's sqlite_db_path points elsewhere)")
    expected = db_dir / expected_name
    if expected in dbs:
        return expected, ""
    names = ", ".join(p.name for p in dbs)
    return None, f"several DBs in {db_dir} and none named {expected_name}: {names}"


def export_csv(db_path: Path, csv_path: Path) -> int:
    cmd = [INJECTDB_BIN, "-d", str(db_path), "-c", str(csv_path)]
    print(f"  $ {' '.join(shlex.quote(c) for c in cmd)}", flush=True)
    return subprocess.run(cmd).returncode


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------

def load_csv_rows(csv_path: Path) -> list[dict]:
    with open(csv_path, newline="") as f:
        return list(csv.DictReader(f))


def check_witness(name: str, w: dict, rows: list[dict]) -> tuple[bool, str]:
    """Return (passed, detail) for one witness."""
    t_lo = parse_time(w["time_start"])
    t_hi = parse_time(w["time_end"])
    lat_lo, lat_hi = float(w["lat_min"]), float(w["lat_max"])
    lon_lo, lon_hi = float(w["lon_min"]), float(w["lon_max"])
    zmin = float(w.get("depth_min_km", -1e9))
    zmax = float(w.get("depth_max_km", 1e9))
    minq = w.get("min_quality")
    min_sta = int(w.get("min_station_count", 1))
    need_ag = [a for a in (w.get("must_contain_agencies") or []) if a]
    excl_ag = [a for a in (w.get("must_not_contain_agencies") or []) if a]

    def in_box(r: dict) -> bool:
        try:
            lat, lon = float(r["latitude"]), float(r["longitude"])
            z = float(r["depth_km"])
            t = parse_time(r["time"])
        except (KeyError, ValueError):
            return False
        return (
            t_lo <= t <= t_hi
            and lat_lo <= lat <= lat_hi
            and lon_lo <= lon <= lon_hi
            and zmin <= z <= zmax
        )

    matches = [r for r in rows if in_box(r)]
    if not matches:
        return False, "no event in time/geo box"

    # Apply extra filters; if they fail on some match but pass on none,
    # still report the closest candidate for diagnosis.
    good = []
    for r in matches:
        ok = True
        reasons = []
        if minq and r.get("quality", "") not in minq:
            ok = False
            reasons.append(f"quality={r.get('quality')!r} not in {minq}")
        sta = int(r.get("used_station_count", 0) or 0)
        if sta < min_sta:
            ok = False
            reasons.append(f"stations={sta}<{min_sta}")
        for a in need_ag:
            if a not in r.get("agencies_list", ""):
                ok = False
                reasons.append(f"missing agency {a}")
        for a in excl_ag:
            if a in r.get("agencies_list", ""):
                ok = False
                reasons.append(f"forbidden agency {a}")
        if ok:
            good.append(r)
        else:
            reasons.append("(filter fail)")
            if not good:
                print(f"      witness {name}: near-miss {r['time']} "
                      f"{r['latitude']},{r['longitude']} {'; '.join(reasons)}")

    if not good:
        return False, f"{len(matches)} event(s) in box but none passed filters"
    r = good[0]
    detail = (
        f"t={r['time']} lat={r['latitude']} lon={r['longitude']} "
        f"z={r['depth_km']} rms={r['rms']} q={r.get('quality')} "
        f"sta={r.get('used_station_count')} ag={r.get('agencies_list', '')[:80]}"
    )
    return True, detail


def check_log(log_path: Path) -> tuple[bool, str]:
    """Scan a run's execution log for OOM markers and final-window completion."""
    if not log_path.exists():
        return False, f"log not found: {log_path}"
    text = log_path.read_text()
    oom = [
        line for line in text.splitlines()
        if ("Unmanaged memory" in line
            or "FutureCancelledError" in line
            or "memory limit" in line.lower()
            or "killed" in line.lower())
    ]
    if oom:
        return False, f"{len(oom)} OOM marker(s), first: {oom[0].strip()[:120]}"
    return True, "no OOM markers"


def final_window_done(log_path: Path) -> tuple[bool, str]:
    """Check the log for the last internal window extraction marker."""
    if not log_path.exists():
        return False, "log not found"
    text = log_path.read_text()
    found = re.findall(r"Time window extraction with overlap[^\n]*#(\d+)/(\d+)", text)
    if not found:
        return False, "no internal window markers found"
    last_idx, total = max((int(a), int(b)) for a, b in found)
    if last_idx < total:
        return False, f"only reached internal window #{last_idx}/{total}"
    return True, f"reached final internal window #{last_idx}/{total}"


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------

def load_windows(path: Path) -> list[tuple[str, datetime, datetime]]:
    wins = []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            if not row.get("run_id") or not row.get("start") or not row.get("end"):
                continue
            wins.append((row["run_id"].strip(), parse_time(row["start"]),
                         parse_time(row["end"])))
    return wins


def main() -> int:
    ap = argparse.ArgumentParser(description="dbclust window test harness")
    ap.add_argument("--config", required=True, help="YAML test config path")
    ap.add_argument("--windows", type=int, default=0,
                    help="only run the first N windows (0 = all)")
    ap.add_argument("--force-rerun", action="store_true",
                    help="re-run a window even if its CSV already exists")
    ap.add_argument("--no-run", action="store_true",
                    help="skip running dbclust (validate existing outputs only)")
    ap.add_argument("--no-export", action="store_true",
                    help="skip the injectdb CSV export step")
    args = ap.parse_args()

    tc_path = resolve(args.config)
    if not tc_path.exists():
        print(f"ERROR: test config not found: {tc_path}", file=sys.stderr)
        return 1
    tc = yaml.safe_load(tc_path.read_text())

    template = resolve(tc["template_config"])
    if not template.exists():
        print(f"ERROR: template config not found: {template}", file=sys.stderr)
        return 1
    dest_dir = resolve(tc["dest_dir"])
    windows_file = resolve(tc["windows_file"])
    if not windows_file.exists():
        print(f"ERROR: windows file not found: {windows_file}", file=sys.stderr)
        return 1
    witnesses = tc.get("witnesses") or []
    raw_prefix = tc.get("run_id_prefix", "__default__")
    prefix = template.stem if raw_prefix == "__default__" else (
        "" if raw_prefix is None else str(raw_prefix))

    windows = load_windows(windows_file)
    if args.windows:
        windows = windows[: args.windows]
    if not windows:
        print("ERROR: no windows parsed from " + str(windows_file), file=sys.stderr)
        return 1

    dest_dir.mkdir(parents=True, exist_ok=True)
    print(f"{len(windows)} window(s), template={template.name}, dest={dest_dir}")
    for w in windows:
        print(f"  - {w[0]}: {w[1]} -> {w[2]}")

    overall = True
    for i, (rid, start, end) in enumerate(windows, 1):
        run_id = f"{prefix}_{sanitize(rid)}" if prefix else sanitize(rid)
        run_dir = dest_dir / run_id
        csv_path = run_dir / "db" / f"alceste-{run_id}.csv"
        log_path = run_dir / "execution_logs" / "dbclust_task_0.log"

        print(f"\n=== [{i}/{len(windows)}] {rid} "
              f"(start={start}, end={end}, run_id={run_id}) ===")

        if csv_path.exists() and not args.force_rerun:
            print("  already done (CSV exists), skipping run")
        else:
            if not args.no_run:
                if dbclust_running(run_id):
                    print(f"  ERROR: a dbclust process for {run_id} is still "
                          f"running. Kill it first (pkill -f "
                          f'"dbclust -c.*{run_id}"). Aborting this window.',
                          file=sys.stderr)
                    overall = False
                    continue
                config_path = generate_config(template, run_id, start, end, dest_dir)
                print(f"  config: {config_path}")
                # The CSV validated below must come from this run: drop an
                # earlier one first, so that a run without export ends in
                # "output CSV missing" instead of validating stale results.
                csv_path.unlink(missing_ok=True)
                rc = run_window(run_id, config_path)
                if rc != 0:
                    print(f"  ERROR: dbclust exit code {rc}", file=sys.stderr)
                    overall = False
                    continue
            if not args.no_export:
                db_path, why = find_run_db(run_dir, f"alceste-{run_id}.db")
                if db_path is None:
                    print(f"  ERROR: {why}", file=sys.stderr)
                    overall = False
                    continue
                csv_path.unlink(missing_ok=True)
                rc = export_csv(db_path, csv_path)
                if rc != 0:
                    print(f"  ERROR: injectdb exit code {rc}", file=sys.stderr)
                    overall = False
                    continue

        # ---- Validate ----
        if not csv_path.exists():
            print(f"  ERROR: output CSV missing: {csv_path}", file=sys.stderr)
            overall = False
            continue

        rows = load_csv_rows(csv_path)
        print(f"  events in CSV: {len(rows)}")

        log_ok, log_detail = check_log(log_path)
        if not log_ok:
            overall = False
        win_ok, win_detail = final_window_done(log_path)
        if not win_ok:
            overall = False

        wfail = 0
        for w in witnesses:
            name = w.get("name", "?")
            ok, detail = check_witness(name, w, rows)
            mark = "PASS" if ok else "FAIL"
            print(f"  witness {mark}: {name}: {detail}")
            if not ok:
                wfail += 1
                overall = False

        print(f"  window verdict: {'PASS' if (log_ok and win_ok and wfail == 0) else 'FAIL'}"
              f" (log={log_ok} {log_detail}; windows={win_ok} {win_detail}; "
              f"witnesses={len(witnesses) - wfail}/{len(witnesses)})")

    print(f"\nOverall: {'PASS' if overall else 'FAIL'}")
    return 0 if overall else 1


if __name__ == "__main__":
    sys.exit(main())
