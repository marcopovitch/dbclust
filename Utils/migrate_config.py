#!/usr/bin/env python3
"""Migrate dbclust configs to the file/time/parallel layout of 2026-12.

    migrate_config.py [--dry-run] CONFIG_OR_DIR [...]

Moves (see dbclust.config.MOVED_KEYS):
  slurm:                         -> parallel.slurm (enabled: true becomes
                                    parallel.executor: parsl_slurm; enabled
                                    is dropped)
  parallel.n_workers == 1        -> parallel.executor: sequential (no Slurm;
                                    n_workers and oversubscription_factor
                                    are dropped)
  parallel.partition_duration    -> time.partition_duration
  parallel.n_workers, oversubscription_factor -> parallel.local
  parallel.parsl_run_dir         -> parallel.parsl.run_dir
  parallel.ray_temp_dir, dashboard -> parallel.ray.temp_dir, dashboard
  parallel.worker_log_dir, task_profiles_path, task_profiles_reference_path,
  execution_summary_path         -> file.*
  pick.data_path                 -> pick.path (YAML anchor holder, renamed in
                                    place; skipped if pick.path exists)

The file is edited as text: ruamel.yaml only locates the keys, then the
lines of each moved key (with the comment lines just above it and its end of
line comment) are cut and pasted. Every other line stays byte for byte, so
anchors, tags (!join), quoting and date formats do not change.

Two checks before anything is written:
  - equivalence: the old file, resolved (includes, !join) and moved as a
    dict, must equal the new file resolved;
  - strict keys: no moved or unknown key left (dbclust.config_key_errors).
If one fails, the original is left untouched and the reason is printed;
unknown keys were already ignored by the old code and need a decision by
hand. Otherwise the original is kept as <file>.bak-<date> and replaced.

Skipped: test-harness configs (template_config/witnesses), resolved copies
of runs (runs/<run_id>/dbclust-config.yml) and non-dbclust YAML files.
A directory is scanned for *.yml and *.yaml, not recursively.
"""

from __future__ import annotations

import argparse
import copy
import datetime
import difflib
import os
import re
import shutil
import sys
from typing import Dict, List, Optional, Tuple

from ruamel.yaml import YAML
from ruamel.yaml.comments import CommentedMap

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from dbclust.config import config_key_errors  # noqa: E402
from dbclust.read_yml import read_config  # noqa: E402

FILE_KEYS = (
    "worker_log_dir",
    "task_profiles_path",
    "task_profiles_reference_path",
    "execution_summary_path",
)
# parallel.<old key> -> parallel.<sub-section>.<new key>
SUBSECTION_KEYS = {
    "local": {"n_workers": "n_workers", "oversubscription_factor": "oversubscription_factor"},
    "parsl": {"parsl_run_dir": "run_dir"},
    "ray": {"ray_temp_dir": "temp_dir", "dashboard": "dashboard"},
}


class MigrationError(Exception):
    pass


# --- the moves, on a resolved dict (used to check the text edit) -------------


def migrate_resolved(data: dict) -> dict:
    """The moves applied to a resolved config (plain dict)."""
    d = copy.deepcopy(data)
    pick = d.get("pick")
    if isinstance(pick, dict) and "data_path" in pick and "path" not in pick:
        pick["path"] = pick.pop("data_path")
    executor = None
    if isinstance(d.get("slurm"), dict):
        slurm = d.pop("slurm")
        if slurm.pop("enabled", False):
            executor = "parsl_slurm"
        d.setdefault("parallel", {})["slurm"] = slurm
    par = d.get("parallel")
    if not isinstance(par, dict):
        return d
    if executor is None and par.get("n_workers") == 1:
        executor = "sequential"
        par.pop("n_workers")
        par.pop("oversubscription_factor", None)
    if executor is not None:
        par["executor"] = executor
    if "partition_duration" in par:
        d["time"]["partition_duration"] = par.pop("partition_duration")
    for key in FILE_KEYS:
        if key in par:
            d["file"][key] = par.pop(key)
    for sub, keys in SUBSECTION_KEYS.items():
        for old, new in keys.items():
            if old in par:
                par.setdefault(sub, {})[new] = par.pop(old)
    return d


# --- text edit ---------------------------------------------------------------


def _is_comment(line: str) -> bool:
    return line.strip().startswith("#")


def _is_blank_or_comment(line: str) -> bool:
    return not line.strip() or _is_comment(line)


def _indent(line: str) -> int:
    return len(line) - len(line.lstrip(" "))


class Text:
    """Lines of the file, with removals and insertions keyed on the original
    line numbers, so that edits never shift each other."""

    def __init__(self, text: str):
        self.lines = text.splitlines(keepends=True)
        if self.lines and not self.lines[-1].endswith("\n"):
            self.lines[-1] += "\n"
        self.removed = set()
        self.inserted: Dict[int, List[str]] = {}  # after line i (-1: at top)
        self.replaced: Dict[int, str] = {}

    def remove(self, start: int, end: int) -> None:
        self.removed.update(range(start, end))

    def insert_after(self, i: int, lines: List[str]) -> None:
        self.inserted.setdefault(i, []).extend(lines)

    def render(self) -> str:
        out = list(self.inserted.get(-1, []))
        for i, line in enumerate(self.lines):
            if i not in self.removed:
                out.append(self.replaced.get(i, line))
            out.extend(self.inserted.get(i, []))
        return "".join(out)


def _key_line(m: CommentedMap, key: str) -> int:
    return m.lc.key(key)[0]


def _block(text: Text, m: CommentedMap, key: str, mapping_end: int) -> Tuple[int, int]:
    """[start, end) lines of m[key]: the comment lines just above it (same
    indentation, no blank line in between), its line and its value lines.
    Trailing blank and comment lines belong to the next key."""
    lines = text.lines
    keys = list(m.keys())
    line = _key_line(m, key)
    start = line
    while (
        start > 0
        and _is_comment(lines[start - 1])
        and _indent(lines[start - 1]) == _indent(lines[line])
    ):
        start -= 1
    i = keys.index(key)
    end = _key_line(m, keys[i + 1]) if i + 1 < len(keys) else mapping_end
    while end - 1 > line and _is_blank_or_comment(lines[end - 1]):
        end -= 1
    return start, end


def _section_end(text: Text, doc: CommentedMap, name: str) -> int:
    """Index of the last content line of top-level section name."""
    start, end = _block(text, doc, name, len(text.lines))
    return end - 1


def _reindent(lines: List[str], shift: int) -> List[str]:
    pad = " " * shift
    return [pad + ln if ln.strip() else ln for ln in lines]


def _top_level_end(doc: CommentedMap, key: str, n_lines: int) -> int:
    keys = list(doc.keys())
    i = keys.index(key)
    return _key_line(doc, keys[i + 1]) if i + 1 < len(keys) else n_lines


def migrate_text(text: str) -> Tuple[str, List[str]]:
    """Return the migrated text and the list of moves done."""
    doc = YAML().load(text)
    t = Text(text)
    n = len(t.lines)
    done: List[str] = []

    for name in ("file", "time"):
        if not isinstance(doc.get(name), CommentedMap):
            raise MigrationError(f"no '{name}:' section in block style")

    pick = doc.get("pick")
    if isinstance(pick, CommentedMap) and "data_path" in pick and "path" not in pick:
        i = _key_line(pick, "data_path")
        t.replaced[i] = re.sub(r"^(\s*)data_path(\s*:)", r"\g<1>path\2", t.lines[i])
        done.append("pick.data_path -> pick.path")

    par = doc.get("parallel")
    if par is not None and not isinstance(par, CommentedMap):
        raise MigrationError("'parallel:' is not a block mapping")
    par_end = _top_level_end(doc, "parallel", n) if par is not None else None
    child = "  "  # indentation of a key under a top-level section

    executor = None
    new_par_lines: List[str] = []  # lines appended at the end of parallel

    slurm = doc.get("slurm")
    if slurm is not None:
        if not isinstance(slurm, CommentedMap):
            raise MigrationError("'slurm:' is not a block mapping")
        s_start, s_end = _block(t, doc, "slurm", n)
        block = list(t.lines[s_start:s_end])
        if "enabled" in slurm:
            e_line = _key_line(slurm, "enabled")
            e_start, e_end = _block(t, slurm, "enabled", s_end)
            if slurm["enabled"]:
                executor = "parsl_slurm"
            block = [
                ln for j, ln in zip(range(s_start, s_end), block)
                if not (e_start <= j < e_end)
            ]
            del e_line
        t.remove(s_start, s_end)
        new_par_lines += _reindent(block, 2)
        done.append("slurm -> parallel.slurm")

    if par is None and new_par_lines:
        # no parallel section: create one at the end of the file
        t.insert_after(n - 1, ["parallel:\n"])
        par_insert = n - 1
    elif par is not None:
        par_insert = _section_end(t, doc, "parallel")
    else:
        return t.render(), done

    dropped = set()  # parallel keys removed without a new place
    if par is not None:
        if executor is None and par.get("n_workers") == 1:
            executor = "sequential"
            for key in ("n_workers", "oversubscription_factor"):
                if key in par:
                    t.remove(*_block(t, par, key, par_end))
                    dropped.add(key)
            done.append("parallel.n_workers 1 -> parallel.executor: sequential")

        def move_to_section(key: str, section: str) -> None:
            start, end = _block(t, par, key, par_end)
            t.remove(start, end)
            t.insert_after(_section_end(t, doc, section), t.lines[start:end])

        if "partition_duration" in par:
            move_to_section("partition_duration", "time")
            done.append("parallel.partition_duration -> time.partition_duration")
        for key in FILE_KEYS:
            if key in par:
                move_to_section(key, "file")
                done.append(f"parallel.{key} -> file.{key}")

        for sub, keys in SUBSECTION_KEYS.items():
            sub_lines: List[str] = []
            for old, new in keys.items():
                if old in par and old not in dropped:
                    start, end = _block(t, par, old, par_end)
                    t.remove(start, end)
                    moved = _reindent(t.lines[start:end], 2)
                    k = _key_line(par, old) - start  # the key line in moved
                    moved[k] = re.sub(
                        rf"^(\s*){re.escape(old)}(\s*:)", rf"\g<1>{new}\2", moved[k]
                    )
                    sub_lines += moved
                    done.append(f"parallel.{old} -> parallel.{sub}.{new}")
            if sub_lines:
                new_par_lines += [f"{child}{sub}:\n"] + sub_lines

    if executor is not None:
        if par is not None and "executor" in par:
            i = _key_line(par, "executor")
            t.replaced[i] = re.sub(
                r"^(\s*executor\s*:\s*)([^#\n]*?)(\s*(#.*)?\n)$",
                rf"\g<1>{executor}\3",
                t.lines[i],
            )
        elif par is not None:
            t.insert_after(_key_line(doc, "parallel"), [f"{child}executor: {executor}\n"])
        else:
            new_par_lines.insert(0, f"{child}executor: {executor}\n")
        done.append(f"parallel.executor: {executor}")

    if new_par_lines:
        t.insert_after(par_insert, new_par_lines)
    return t.render(), done


# --- files -------------------------------------------------------------------


def skip_reason(path: str, doc) -> Optional[str]:
    parts = os.path.normpath(os.path.abspath(path)).split(os.sep)
    if os.path.basename(path) == "dbclust-config.yml" and "runs" in parts:
        return "resolved copy of a run"
    if not isinstance(doc, dict):
        return "not a mapping"
    if "template_config" in doc or "witnesses" in doc:
        return "test-harness config"
    if "file" not in doc or "pick" not in doc:
        return "not a dbclust config"
    return None


def migrate_file(path: str, dry_run: bool) -> str:
    """Migrate one file; return migrated, unchanged, skipped or failed."""
    with open(path) as f:
        text = f.read()
    try:
        reason = skip_reason(path, YAML().load(text))
    except Exception as e:
        print(f"SKIP {path}: not readable YAML ({e.__class__.__name__})")
        return "skipped"
    if reason:
        print(f"SKIP {path}: {reason}")
        return "skipped"

    try:
        new_text, done = migrate_text(text)
    except MigrationError as e:
        print(f"FAIL {path}: {e}")
        return "failed"

    # Check where the file lives: relative includes resolve from its directory.
    tmp = f"{path}.migrating.tmp"
    with open(tmp, "w") as f:
        f.write(new_text)
    try:
        try:
            old_resolved = read_config(path)
            new_resolved = read_config(tmp)
        except Exception as e:  # missing include, bad alias order...
            print(f"FAIL {path}: cannot read the migrated file: {e}")
            return "failed"
        if migrate_resolved(old_resolved) != new_resolved:
            print(f"FAIL {path}: the migrated file does not resolve to the same values")
            return "failed"
        moved, unknown = config_key_errors(new_resolved)
        if moved or unknown:
            print(f"FAIL {path}: left untouched, keys to handle by hand:")
            for old, new in moved:
                print(f"    {old} -> {new}")
            for key in unknown:
                print(f"    unknown: {key}")
            return "failed"
        if not done:
            print(f"OK   {path}: already in the new format")
            return "unchanged"
        if dry_run:
            print(f"DRY  {path}:")
            sys.stdout.writelines(
                difflib.unified_diff(
                    text.splitlines(keepends=True),
                    new_text.splitlines(keepends=True),
                    fromfile=path,
                    tofile=f"{path} (migrated)",
                )
            )
            return "migrated"
        backup = f"{path}.bak-{datetime.date.today():%Y%m%d}"
        k = 1
        while os.path.exists(backup):
            k += 1
            backup = f"{path}.bak-{datetime.date.today():%Y%m%d}-{k}"
        shutil.copy2(path, backup)
        os.replace(tmp, path)
        print(f"DONE {path} (backup {os.path.basename(backup)}): " + "; ".join(done))
        return "migrated"
    finally:
        if os.path.exists(tmp):
            os.remove(tmp)


def expand(paths: List[str]) -> List[str]:
    files = []
    for p in paths:
        if os.path.isdir(p):
            files += sorted(
                os.path.join(p, f) for f in os.listdir(p) if f.endswith((".yml", ".yaml"))
            )
        else:
            files.append(p)
    return files


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("paths", nargs="+", help="config files or directories")
    ap.add_argument("--dry-run", action="store_true", help="show the diff, write nothing")
    args = ap.parse_args(argv)
    counts: Dict[str, int] = {}
    for path in expand(args.paths):
        status = migrate_file(path, args.dry_run)
        counts[status] = counts.get(status, 0) + 1
    print(", ".join(f"{k}: {v}" for k, v in sorted(counts.items())))
    return 1 if counts.get("failed") else 0


if __name__ == "__main__":
    sys.exit(main())
