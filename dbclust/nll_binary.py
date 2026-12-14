"""Find the NonLinLoc binaries and check that NLLoc carries the dbclust patch.

patch/nll/NLLocLib.patch changes the locations (station elevation correction
for per-station grids, end of input). An unpatched NLLoc runs without any
error and silently gives other locations, and configs pointed to six
different builds. The patch makes ``NLLoc -v`` print a line
``dbclust-patch: <N> (...)``; dbclust runs ``NLLoc -v`` and refuses a binary
without the line or with an older N, unless ``nll.require_patch`` is false.

Search order when ``nll.nlloc_bin`` is not set: the directory in the
environment variable DBCLUST_NLL_BIN_DIR, then the PATH, then
~/github/nll/bin (where nll_install.sh builds). scat2latlon, when not set,
is taken from the directory of NLLoc, so both come from one build.
"""

from __future__ import annotations

import logging
import os
import re
import shutil
import subprocess
from functools import lru_cache
from typing import List, Optional, Tuple

logger = logging.getLogger(__name__)

# Must equal the number printed by patch/nll/NLLocLib.patch ("dbclust-patch:
# N"). Bump both with every change of the patch: older builds are refused.
NLL_PATCH_VERSION = 2

ENV_BIN_DIR = "DBCLUST_NLL_BIN_DIR"
INSTALL_BIN_DIR = os.path.join("~", "github", "nll", "bin")
INSTALL_HINT = "build it with ./nll_install.sh (dbclust repository)"

_MARKER_RE = re.compile(r"dbclust-patch:\s*(\d+)")


class NLLBinaryError(RuntimeError):
    """NLLoc missing, unpatched, or built from an older patch."""


def _candidate_dirs() -> List[Tuple[str, str]]:
    """(directory, where it comes from) in search order."""
    dirs = []
    env_dir = os.environ.get(ENV_BIN_DIR)
    if env_dir:
        dirs.append((os.path.expanduser(env_dir), f"${ENV_BIN_DIR}"))
    on_path = shutil.which("NLLoc")
    if on_path:
        dirs.append((os.path.dirname(on_path), "PATH"))
    dirs.append((os.path.expanduser(INSTALL_BIN_DIR), "nll_install.sh default"))
    return dirs


def find_nlloc(nlloc_bin: Optional[str]) -> str:
    """The given NLLoc path if set, else the first NLLoc found (module doc)."""
    if nlloc_bin:
        nlloc = os.path.expanduser(nlloc_bin)
        if not os.path.isfile(nlloc):
            raise FileNotFoundError(f"nll.nlloc_bin: {nlloc} does not exist")
        return nlloc
    tried = []
    for directory, origin in _candidate_dirs():
        path = os.path.join(directory, "NLLoc")
        tried.append(f"{path} ({origin})")
        if os.path.isfile(path):
            return path
    raise FileNotFoundError(
        "NLLoc not found; set nll.nlloc_bin or " + ENV_BIN_DIR + ", or "
        + INSTALL_HINT + ". Tried: " + ", ".join(tried)
    )


def resolve_nll_binaries(
    nlloc_bin: Optional[str], scat2latlon_bin: Optional[str]
) -> Tuple[str, str]:
    """Return (NLLoc path, scat2latlon path), both existing files."""
    nlloc = find_nlloc(nlloc_bin)

    if scat2latlon_bin:
        scat = os.path.expanduser(scat2latlon_bin)
        if not os.path.isfile(scat):
            raise FileNotFoundError(f"nll.scat2latlon_bin: {scat} does not exist")
    else:
        scat = os.path.join(os.path.dirname(nlloc), "scat2latlon")
        if not os.path.isfile(scat):
            raise FileNotFoundError(
                f"scat2latlon not found next to {nlloc}; set nll.scat2latlon_bin"
            )
    return nlloc, scat


@lru_cache(maxsize=None)
def _nll_version(path: str, mtime_ns: int) -> Tuple[str, Optional[int]]:
    """(first line of ``NLLoc -v``, dbclust patch number or None).

    Cached per binary and modification time: a config is loaded by every
    worker, NLLoc runs once per process.
    """
    try:
        proc = subprocess.run(
            [path, "-v"], capture_output=True, text=True, timeout=30, stdin=subprocess.DEVNULL
        )
        output = (proc.stdout or "") + (proc.stderr or "")
    except (OSError, subprocess.SubprocessError) as e:
        return f"cannot run {path} -v: {e}", None
    lines = [line.strip() for line in output.splitlines() if line.strip()]
    first = lines[0] if lines else "(no output)"
    match = _MARKER_RE.search(output)
    return first, int(match.group(1)) if match else None


def check_nll_patch(nlloc_bin: str, require_patch: bool = True) -> Optional[int]:
    """Check the dbclust patch of NLLoc; return its number (None if absent).

    Raises NLLBinaryError when the patch is absent or older than
    NLL_PATCH_VERSION and require_patch is true; otherwise logs a warning.
    """
    version, patch = _nll_version(nlloc_bin, os.stat(nlloc_bin).st_mtime_ns)
    if patch is not None and patch >= NLL_PATCH_VERSION:
        logger.info(f"NLLoc: {nlloc_bin} [{version}, dbclust-patch {patch}]")
        return patch
    if patch is None:
        problem = "is not patched for dbclust (no dbclust-patch line in NLLoc -v)"
    else:
        problem = f"carries dbclust-patch {patch}, this dbclust needs {NLL_PATCH_VERSION}"
    message = f"NLLoc {nlloc_bin} [{version}] {problem}: {INSTALL_HINT}"
    if require_patch:
        raise NLLBinaryError(message + ", or set nll.require_patch: false to accept it")
    logger.warning(message + " (accepted: nll.require_patch is false)")
    return patch
