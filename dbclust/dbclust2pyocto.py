#!/usr/bin/env python
import copy
import datetime
import logging
import math
import statistics
import sys
import threading
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from itertools import chain
from itertools import combinations
from typing import Dict
from typing import List
from typing import Optional
from typing import Tuple
from typing import Union

import numpy as np
import pandas as pd
import pyocto
import pyocto._core as _pyocto_backend
import pyproj
import pyproj.exceptions
from obspy import UTCDateTime
from obspy.geodetics import gps2dist_azimuth
from dbclust.constants import KM_PER_DEGREE
from dbclust.constants import ORPHAN_STABILITY
from dbclust.clusterize import cluster_share_eventid
from dbclust.clusterize import preloc_pseudo_tt
from dbclust.clusterize import Clusterize
from dbclust.config import Associator
from dbclust.phase import Phase

# import faulthandler
# faulthandler.enable()

# Workaround for pyocto bug: the C++ backend segfaults when associate() is called
# with an empty picks list (e.g. during the second pass when all picks were used in
# the first pass). Patch at the C++ backend level since the empty-list check must
# happen before the C++ code is reached.
_pyocto_backend_associate_orig = _pyocto_backend.OctoAssociator.associate


def _pyocto_backend_associate_safe(self, picks):
    if not picks:
        return []
    return _pyocto_backend_associate_orig(self, picks)


_pyocto_backend.OctoAssociator.associate = _pyocto_backend_associate_safe

"""
Use PyOcto to speed up and better constrain clustering

reference: https://pyocto.readthedocs.io
"""
# default logger (uses hierarchical name for selective level control)
logger = logging.getLogger("dbclust.pyocto")


class _SuppressSecondPassWarning(logging.Filter):
    def filter(self, record):
        return "Did not associate more events after" not in record.getMessage()


logging.getLogger("pyocto").addFilter(_SuppressSecondPassWarning())


# Re-clustering of the picks PyOcto left unassigned in a first-pass cluster
# (dbclust2pyocto, _postprocess). These values were implicit (get_clusters()
# defaults and literals); they differ from the configured clustering on
# purpose, see the comments at the call site.
RECLUSTER_HDBSCAN_MAX_PICKS = 20  # Leiden config: pools up to this size use HDBSCAN
RECLUSTER_HDBSCAN_EPSILON_S = 30.0  # HDBSCAN config: cluster_selection_epsilon (s)
RECLUSTER_HDBSCAN_SELECTION_METHOD = "eom"
RECLUSTER_HDBSCAN_ALLOW_SINGLE_CLUSTER = True


class MultipleEventIDsWithSameAgencyError(Exception):
    """
    Exception raised when multiple event_ids are associated
    with the same agency in the same cluster
    """

    def __init__(self, duplicate_agency_event_ids, partial_result=None, message=None):
        self.duplicate_agency_event_ids = duplicate_agency_event_ids
        self.partial_result = partial_result
        self.message = message or (
            f"Multiple event_ids share the same agency: {duplicate_agency_event_ids}"
        )
        super().__init__(self.message)


def _tolerance_candidates(original_tolerance, tolerance_steps, min_tolerance):
    """Build the descending list of tolerances tried by the linear decay,
    highest (original_tolerance) first, down to min_tolerance.

    tolerance_steps maps a band's lower bound to its step: {1: 1, 0.5: 0.1,
    0: 0.05} steps by 1 above 1 s, by 0.1 in (0.5, 1], by 0.05 in (0, 0.5].
    A step never crosses its band's lower bound (1.5 -> 1.0, not 0.5, which
    skipped the whole 0.1 band), and values are rounded to the hundredth at
    every step (accumulated float error gave 0.5000000001 > 0.5, hence 0.4
    instead of 0.45, and 0.0999 < 0.1 dropped the last candidate).

    A tolerance configured below min_tolerance is tried alone: the search
    never goes below min_tolerance nor above the configured value.
    """
    original = round(original_tolerance, 2)
    if original < min_tolerance:
        return [original]
    bands = sorted(tolerance_steps.items(), reverse=True)  # (lower bound, step)
    candidates = []
    tolerance = original
    while tolerance >= min_tolerance:
        candidates.append(tolerance)
        lower, step = next(((t, s) for t, s in bands if tolerance > t), (0, 0.5))
        tolerance = round(max(tolerance - step, lower), 2)
        if tolerance == candidates[-1]:  # no band below: stop instead of looping
            break
    return candidates


def adjust_associator_tolerance(
    myclust,
    cfg,
    tolerance_steps=None,
    min_tolerance=0.5,
    include_noise_in_aggregation=False,
    log_level=logging.INFO,
):
    """
    Adjust associator.pick_match_tolerance using a binary search over the same
    descending tolerance scale the previous linear decay used.

    Higher tolerance is tried first because it is cheap and the common case;
    once a candidate fails with MultipleEventIDsWithSameAgencyError, success is
    assumed monotonic in the remaining (lower) tolerances, so the search jumps
    straight to the midpoint of the remaining candidates instead of walking
    them one by one. This finds the same highest-tolerance success as the
    linear decay in O(log N) attempts instead of O(N), which matters because
    each attempt re-runs the full (expensive) pyocto association from scratch
    and its cost grows sharply as tolerance decreases. If every candidate the
    search actually probes fails, it falls back to a full linear scan of the
    rest so the "best partial result" still matches what the exhaustive
    linear decay would have found, rather than being limited to whichever
    few candidates the search happened to visit.

    Each attempt runs on its own shallow copy of ``myclust`` (fresh
    ``clusters``/``noise``/``preloc`` lists, same underlying Phase objects —
    not a deepcopy, which would needlessly duplicate each Phase's possibly
    tens-of-MB obspy Inventory): dbclust2pyocto() mutates its argument in
    place and the search may call it more than once, including after a
    success (to probe for an even higher one), so attempts must not corrupt
    each other's or the original's cluster/pick lists.

    Args:
        myclust (Clusterize): The cluster object to process.
        cfg: Configuration object containing associator and other settings.
        tolerance_steps (dict): Dictionary with ranges and step sizes;
                                None means {1: 0.5, 0: 0.1}.
        min_tolerance (float): Minimum allowed pick match tolerance.
        include_noise_in_aggregation (bool): If True, HDBSCAN noise picks are included
            in the pool of picks available for re-injection. Defaults to False.
        log_level (int): Logging level for debug information.

    Returns:
        Clusterize or None: Returns the processed cluster if successful,
                            otherwise returns None.
    """
    if tolerance_steps is None:
        tolerance_steps = {1: 0.5, 0: 0.1}
    # Work on a private copy: cfg (hence its associator) is shared by every
    # task of a thread-based executor (parsl_thread), and two tasks changing
    # pick_match_tolerance on the same object would corrupt each other's
    # search — and could leave a decayed tolerance behind for the whole run.
    associator = copy.copy(cfg.pyocto.current_model.associator)
    original_tolerance = associator.pick_match_tolerance
    candidates = _tolerance_candidates(original_tolerance, tolerance_steps, min_tolerance)
    best_result = None
    best_n_clusters = 0
    tried = set()
    # Highest tolerance at which PyOcto emitted no event at all
    # (dbclust2pyocto() returned None). A lower tolerance only lets fewer
    # picks match an event, so it cannot produce one either: the search
    # skips every tolerance at or below it.
    no_event_max = None

    def no_event_at(tolerance):
        return no_event_max is not None and tolerance <= no_event_max

    def try_tolerance(tolerance):
        nonlocal best_result, best_n_clusters, no_event_max
        tried.add(tolerance)
        logger.info(f"Trying pick_match_tolerance: {tolerance:.2f}")
        associator.pick_match_tolerance = tolerance
        try:
            # See function docstring for why each attempt needs its own
            # shallow copy with fresh clusters/noise/preloc lists.
            # (_deferred_cluster_indices is only ever mutated by Clusterize's
            # own methods, never by dbclust2pyocto(), so it doesn't need the
            # same treatment.)
            myclust_copy = copy.copy(myclust)
            myclust_copy.clusters = [list(c) for c in myclust.clusters]
            myclust_copy.noise = list(myclust.noise)
            if myclust.preloc is not None:
                myclust_copy.preloc = list(myclust.preloc)
            result_myclust = dbclust2pyocto(
                myclust_copy,
                cfg.pyocto.default_model_name,
                associator,
                cfg.pyocto.velocity_model,
                cfg.cluster.min_picks_common,
                delegate_dbclust=cfg.pyocto.delegate_dbclust,
                include_noise_in_aggregation=include_noise_in_aggregation,
                log_level=log_level,
                associate_threads=getattr(cfg.pyocto, "associate_threads", 1),
                reinject_orphan_picks=getattr(cfg.pyocto, "reinject_orphan_picks", False),
                split_clusters_local=getattr(cfg.pyocto, "split_clusters_local", True),
            )
            if result_myclust is None:
                # No PyOcto event (and no delegation): not a conflict, and
                # no lower tolerance can do better.
                logger.info(
                    f"No PyOcto event with pick_match_tolerance: {tolerance:.2f}; "
                    f"lower tolerances are skipped."
                )
                if no_event_max is None or tolerance > no_event_max:
                    no_event_max = tolerance
                return None
            logger.info(
                f"Success with pick_match_tolerance: {tolerance:.2f} "
                f"({result_myclust.n_clusters} clusters, all known event_id conflicts resolved)"
            )
            return result_myclust
        except MultipleEventIDsWithSameAgencyError as e:
            logger.warning(f"Unsuccessful with pick_match_tolerance: {tolerance:.2f}.")
            logger.warning(f"{e}")
            # dbclust2pyocto() may attach myclust_copy, mutated further, to
            # the exception as partial_result. Keep a reference (in
            # best_result) only if it's the new best; otherwise let it go
            # out of scope with this function's other locals on return.
            partial_result = e.partial_result
            e.partial_result = None
            if partial_result is not None:
                n = partial_result.n_clusters
                if n > best_n_clusters:
                    best_n_clusters = n
                    best_result = partial_result
                    logger.info(
                        f"New best partial result: {n} clusters at tolerance {tolerance:.2f}"
                    )
            return None

    try:
        logger.info(
            f"Starting tolerance search over {len(candidates)} candidates: {candidates}"
        )

        # candidates is sorted highest-tolerance-first; success is assumed
        # monotonic from some index onward (low tolerance => success). The
        # highest tolerance (candidates[0]) is the common case (it
        # used to be probed at the binary search's first midpoint instead of
        # first, costing extra full-cost attempts on the very case this
        # search is meant to be cheap for) so it is always tried first;
        # binary search over the remaining, lower candidates only kicks in if
        # it fails.
        success_idx = None
        success_result = None
        attempts = 0
        try:
            result_myclust = try_tolerance(candidates[0])
            attempts += 1
            if result_myclust is not None:
                success_idx = 0
                success_result = result_myclust

            if success_idx is None and getattr(cfg.pyocto, "tolerance_search", "binary") == "descending":
                # Walk down from the highest tolerance and keep the first one
                # without conflict. Success is not monotonic (2012-10-05
                # 19:20-19:30 with time_slicing 300: 0.6 fails, 3.0 passes),
                # so the binary search can skip a high tolerance that works;
                # high tolerances are also the cheap attempts.
                for idx in range(1, len(candidates)):
                    if no_event_at(candidates[idx]):
                        break
                    attempts += 1
                    result_myclust = try_tolerance(candidates[idx])
                    if result_myclust is not None:
                        success_idx = idx
                        success_result = result_myclust
                        break

            if success_idx is None and getattr(cfg.pyocto, "tolerance_search", "binary") != "descending":
                lo, hi = 1, len(candidates) - 1
                while lo <= hi:
                    mid = (lo + hi) // 2
                    if no_event_at(candidates[mid]):
                        hi = mid - 1  # no event here nor lower: only higher can succeed
                        continue
                    attempts += 1
                    result_myclust = try_tolerance(candidates[mid])
                    if result_myclust is not None:
                        success_idx = mid
                        success_result = result_myclust
                        hi = mid - 1  # look for an even higher tolerance that succeeds
                    elif no_event_at(candidates[mid]):
                        hi = mid - 1
                    else:
                        lo = mid + 1  # this tolerance (and higher) fails, go lower
        except pyproj.exceptions.ProjError as e:
            logger.error(f"Projection error, skipping dbclust2pyocto() processing: {e}")
            raise

        if success_idx is not None:
            logger.info(
                f"Tolerance search found success at tolerance={candidates[success_idx]:.2f} "
                f"after {attempts}/{len(candidates)} attempts "
                f"(linear decay would have taken up to {success_idx + 1} attempts)."
            )
            return success_result

        # every candidate the binary search actually probed above
        # failed, but it only probes O(log N) of the N candidates (it prunes
        # ranges based on the monotonicity assumption, which is not
        # guaranteed to hold). Fall back to a full linear scan of the
        # remaining, still-untried candidates so both (a) best_result matches
        # what the old exhaustive linear decay would have found instead of
        # being silently limited to whichever few candidates the binary
        # search happened to visit, and (b) a real success skipped by a
        # monotonicity violation is still found. This only runs in the
        # already-slow all-failed case, so it doesn't affect the common-case
        # cost. try_tolerance() is deterministic per tolerance value, and
        # every candidate the binary search probed failed (and already
        # contributed its partial result to best_result), so re-probing one
        # would only repeat its — most expensive, low-tolerance — attempt.
        for tolerance in candidates[1:]:
            if tolerance in tried or no_event_at(tolerance):
                continue
            attempts += 1
            result_myclust = try_tolerance(tolerance)
            if result_myclust is not None:
                logger.warning(
                    f"Monotonicity assumption violated: tolerance={tolerance:.2f} "
                    f"succeeded after being skipped by the binary search."
                )
                logger.info(
                    f"Tolerance search found success at tolerance={tolerance:.2f} "
                    f"after {attempts}/{len(candidates)} attempts (fallback linear scan)."
                )
                return result_myclust

        if best_result is None and no_event_at(candidates[0]):
            logger.info(
                f"PyOcto found no event (tolerance search stopped after "
                f"{attempts}/{len(candidates)} attempts)."
            )
            return None
        logger.error(f"Exhausted all {len(candidates)} tolerances.")
        if best_result is not None:
            logger.warning(
                f"Returning best partial result with {best_n_clusters} clusters "
                f"despite unresolved agency conflict."
            )
            return best_result
        logger.error("No partial result available. Skipping pyocto processing.")
        return None
    finally:
        # Kept for clarity; the associator is a private copy (see above), so
        # nothing can leak into subsequent time windows or other tasks.
        associator.pick_match_tolerance = original_tolerance


def _dedup_cross_cluster_picks(myclust: Clusterize, min_com_phases: int) -> None:
    """Remove cross-cluster duplicate picks before PyOcto, without merging clusters.

    merge_cluster_with_common_phases() (clusterize.py) absorbs each new-window
    cluster into the first carried-over cluster that matches, then breaks: when
    the same new-window community overlaps several carried-over clusters, the
    losers keep copies of picks that the merged winner also holds. Nothing
    downstream repairs this (neither the promotion append nor this function's
    entry enforced "one pick <= one cluster"), the window overlap re-reads the
    same picks at every boundary, and PyOcto ends up processing the same picks
    twice (notes/analyses/PERF_pyocto_duplicate_picks.md: 478/1622 picks duplicated in one
    window; one attempt cut from 366.8 s to 167.2 s after merging).

    An earlier version MERGED clusters that shared >= ``min_com_phases`` picks
    (union-find over whole clusters) to cut this waste. That is not
    catalogue-neutral: a real small event whose host cluster shares a few picks
    with a larger neighbour had its whole cluster absorbed, and PyOcto never
    re-split it back out — the half window dropped 8 real events (35 -> 27).
    Because a pick shared by exact physical identity (network, station, phase
    family, time) is the *same observation* recorded twice, we only need to
    keep one of its copies; the clusters themselves stay separate.

    For every cluster pair sharing >= ``min_com_phases`` pick identities, each
    shared pick is kept in exactly ONE cluster and removed from the others. It
    is owned by the LARGER cluster carrying it — the robust one that can spare
    the copy — subject to ONE guard: a cluster carrying NO pick unique to
    itself is fragile and is always the owner of its shared picks (a robust
    neighbour survives losing the copy; the fragile one may not, and PyOcto
    must still see its small real event). event_id only breaks a size tie
    between clusters of equal status. A pick that exists in only one cluster
    is never touched, so no event can lose a pick it uniquely carries. Picks
    handed to PyOcto drop to one per physical observation, preserving the
    performance win. Clusters left empty (all their picks were duplicates
    owned elsewhere) are dropped, and ``clusters``, ``n_clusters``,
    ``clusters_stability`` and ``preloc`` stay index-aligned. ``myclust.noise``
    is untouched.
    """
    clusters = myclust.clusters
    n = len(clusters)
    if n < 2:
        return

    def _key(p):
        return (p.network, p.station, p.phase[0].upper(), p.time.datetime)

    keysets = [set(_key(p) for p in c) for c in clusters]

    # which cluster owns each duplicated pick identity? Prefer the LARGER
    # cluster (keep the robust one, shrink the fragile one), with ONE guard:
    # a cluster whose picks are ALL shared (it carries no pick unique to it)
    # must keep its own picks — stripping it of a shared pick would empty it
    # entirely and PyOcto would never see its real (small) event. So the
    # ownership for those shared picks goes to the fragile cluster first.
    # event_id only breaks a size tie.
    sizes = [len(c) for c in clusters]
    # fragile: cluster has no pick key that appears in only this cluster
    global_keys: Dict[Tuple, int] = {}
    for ks in keysets:
        for k in ks:
            global_keys[k] = global_keys.get(k, 0) + 1
    fragile = [False] * n
    for i, c in enumerate(clusters):
        has_unique = any(global_keys[_key(p)] == 1 for p in c)
        fragile[i] = not has_unique

    owners: Dict[Tuple, int] = {}
    owner_id: Dict[Tuple, Optional[str]] = {}
    for i, c in enumerate(clusters):
        fi = fragile[i]
        i_size = sizes[i]
        for p in c:
            k = _key(p)
            cur = owners.get(k)
            if cur is None:
                owners[k] = i
                owner_id[k] = p.event_id
                continue
            cur_size = sizes[cur]
            # fragile carrier always wins over a robust one (a robust cluster
            # survives losing this pick; the fragile one may not). Between two
            # carriers of the same status the larger wins; on a size tie the
            # copy carrying an event_id wins, else the first one stays.
            cur_frag = fragile[cur]
            take = i_size > cur_size
            if fi and not cur_frag:
                take = True
            elif cur_frag and not fi:
                take = False
            if not take and i_size == cur_size and owner_id[k] is None and p.event_id is not None:
                take = True
            if take:
                owners[k] = i
                owner_id[k] = p.event_id

    # ... but only dedup picks that a qualifying pair actually shares
    qual = set()
    for i in range(n):
        ki = keysets[i]
        for j in range(i + 1, n):
            shared = ki & keysets[j]
            if len(shared) >= min_com_phases:
                qual.update(shared)
    if not qual:
        return  # no cross-cluster duplicate above the threshold

    to_remove: List[set] = [set() for _ in range(n)]
    removed = 0
    for i, c in enumerate(clusters):
        own = to_remove[i]
        for p in c:
            k = _key(p)
            if k in qual and owners[k] != i:
                own.add(k)
                removed += 1

    n_before = n
    surviving = [
        [p for p in clusters[i] if _key(p) not in to_remove[i]]
        for i in range(n)
    ]
    keep = [i for i, c in enumerate(surviving) if c]
    dropped = n - len(keep)
    if dropped:
        size_before = [len(clusters[i]) for i in range(n)]
        size_after = [len(surviving[i]) for i in range(n)]
        logger.warning(
            f"Cross-cluster duplicate picks: {n_before} cluster(s) sharing "
            f">= {min_com_phases} picks ({sum(size_before)} -> {sum(size_after)} "
            f"picks, {removed} duplicate pick instance(s) removed); "
            f"{len(keep)} cluster(s) handed to PyOcto "
            f"({dropped} emptied cluster(s) dropped)."
        )
    else:
        n_before_picks = sum(len(c) for c in clusters)
        n_after_picks = sum(len(c) for c in surviving)
        logger.warning(
            f"Cross-cluster duplicate picks: removed {removed} duplicate pick "
            f"instance(s) sharing >= {min_com_phases} picks "
            f"({n_before_picks} -> {n_after_picks} picks); "
            f"{n} cluster(s) handed to PyOcto."
        )

    if not dropped:
        myclust.clusters = surviving
        return

    myclust.clusters = [surviving[i] for i in keep]
    myclust.n_clusters = len(keep)
    stabs = myclust.clusters_stability
    if stabs is not None and len(stabs) == n:
        myclust.clusters_stability = stabs[keep]
    else:
        myclust.clusters_stability = np.array(
            [ORPHAN_STABILITY] * len(keep), dtype=float
        )
    prelocs = myclust.preloc
    if prelocs is not None:
        myclust.preloc = [prelocs[i] for i in keep]


def _attach_orphan_picks(
    pyocto_clusters: List[List[Phase]],
    pyocto_preloc: List[Optional[dict]],
    all_picks_list: List[Phase],
    vp: float,
    vs: float,
    tol_s: float,
    attach_tol_s: Optional[float] = None,
) -> int:
    """Attach picks PyOcto left unassigned to the one emitted event predicting them.

    Orphan picks are those of ``all_picks_list`` (with station coordinates)
    present in no ``pyocto_clusters``. For each, the arrival time predicted by
    every emitted event origin is ``preloc.time + dist(preloc, station) / v``
    (v = ``vs`` for an S pick, else ``vp``). A pick predicted within the window
    by EXACTLY one event is appended to that event's cluster; 0 or >= 2
    candidates leave it orphan (ambiguous). Two passes: ``tol_s`` first, then
    ``attach_tol_s`` (the associator's pick_match_tolerance) when wider.

    This only completes events PyOcto emitted: it never creates one. An earlier
    version also rebuilt "lost" events from the remaining orphans by a grid
    search; it was removed because it produced no event in any final catalogue
    (2012-10-05 pair/half, 2014-07-09) — the orphans are picks PyOcto examined
    and rejected, so rebuilding them only bypassed its criteria — while the
    re-injection as a whole took up to 83 % of the attempt time.

    Mutates ``pyocto_clusters`` in place. Returns the number of attached picks.
    """

    def _key(p: Phase):
        return (p.network, p.station, p.phase[0].upper(), p.time.datetime)

    if tol_s <= 0 or vp <= 0 or vs <= 0:
        return 0

    emitted = {_key(p) for cl in pyocto_clusters for p in cl}
    orphan = [
        p for p in all_picks_list
        if _key(p) not in emitted and p.coord is not None
    ]
    if not orphan:
        return 0

    def _attach_pass(pool: List[Phase], window_s: float) -> "tuple[List[Phase], int]":
        still: List[Phase] = []
        n = 0
        for p in pool:
            v = vs if p.is_s() else vp
            candidates: List[int] = []
            for ci, cl in enumerate(pyocto_clusters):
                pre = pyocto_preloc[ci] if ci < len(pyocto_preloc) and pyocto_preloc[ci] else None
                t0 = pre.get("time") if pre else None
                lat = pre.get("latitude") if pre else None
                lon = pre.get("longitude") if pre else None
                if t0 is None or lat is None or lon is None:
                    continue
                dist_m, _, _ = gps2dist_azimuth(
                    float(lat), float(lon),
                    float(p.coord["latitude"]), float(p.coord["longitude"]),
                )
                # production prelocs carry tz-aware datetimes; p.time is a UTCDateTime
                t_pred = UTCDateTime(t0) + (dist_m / 1000.0) / v
                if abs(p.time - t_pred) <= window_s:
                    candidates.append(ci)
            if len(candidates) == 1:
                pyocto_clusters[candidates[0]].append(p)
                n += 1
            else:
                still.append(p)
        return still, n

    still_orphan, n_attached = _attach_pass(orphan, tol_s)
    if attach_tol_s is not None and attach_tol_s > tol_s:
        _, n2 = _attach_pass(still_orphan, attach_tol_s)
        n_attached += n2
    if n_attached:
        logger.info(
            f"Orphan pick attachment post-PyOcto: {n_attached} pick(s) attached "
            f"to an emitted event ({len(orphan) - n_attached} left orphan)."
        )
    return n_attached


def _with_task_log_routing(fn):
    """Wrap ``fn`` so a worker thread logs where the calling thread does.

    The parsl_thread executor routes each task's log records and stdout by
    thread ident (``_task_streams``); a thread started by the task would
    otherwise write to the console instead of the task log. No-op outside
    that executor.
    """
    routing = sys.modules.get("dbclust.executors.parsl_thread")
    stream = routing._task_streams.get(threading.get_ident()) if routing else None
    if stream is None:
        return fn

    def wrapped(*args, **kwargs):
        ident = threading.get_ident()
        routing._task_streams[ident] = stream
        try:
            return fn(*args, **kwargs)
        finally:
            routing._task_streams.pop(ident, None)

    return wrapped


def _orphan_picks(all_picks_list, clusters) -> List[Phase]:
    """Picks of ``all_picks_list`` in no cluster (one per physical pick).

    Fed to reserve consolidation (ReservePickConfig.include_orphan_picks):
    active picks PyOcto put in no event, which may still complete an event
    it found with too few picks.

    Picks dropped by filter_incoherent_ps_pairs are deliberately kept here:
    that filter only says the pair does not fit *that* PyOcto origin, while
    the reserve re-checks each pick against an NLL location (0.5 s P / 1 s S,
    S-P check, single candidate). Measured 2026-12-09: close_in_time 6 such
    re-additions, 4 of them (GU.SATI, CH.EMBD P+S) moved from the wrong event
    to the closer 23:48:43 one, none back into the dropping event; 2014-07-09
    and Rittershoffen 2013: 0. Excluding them would lose those cases.
    """

    def _key(p):
        return (p.network, p.station, p.phase[0].upper(), p.time.datetime)

    emitted = {_key(p) for c in clusters for p in c}
    unique = {}
    for p in all_picks_list:
        k = _key(p)
        if k not in emitted and k not in unique:
            unique[k] = p
    return list(unique.values())


def _pooled_leftover_groups(leftovers, min_cluster_size, max_gap_s=30.0):
    """Group below-threshold leftovers of DIFFERENT clusters by time proximity.

    ``leftovers`` is a list of (cluster index, pick). Picks sorted by time are
    split wherever two consecutive picks are more than ``max_gap_s`` apart.
    Returns the groups that reach ``min_cluster_size`` picks AND mix picks of
    at least 2 clusters: candidates that pooling the leftovers before
    re-clustering could turn into an event (no cluster alone could). A crude
    time-only proxy, for diagnosis — not a coherence test.
    """
    items = sorted(leftovers, key=lambda ip: ip[1].time)
    groups, cur = [], []
    for ip in items:
        if cur and ip[1].time - cur[-1][1].time > max_gap_s:
            groups.append(cur)
            cur = []
        cur.append(ip)
    if cur:
        groups.append(cur)
    return [
        g for g in groups
        if len(g) >= min_cluster_size and len({i for i, _ in g}) >= 2
    ]


def _log_unassigned_fate(fate, below_min_leftovers, all_picks_list,
                         pyocto_clusters, min_cluster_size, tolerance):
    """Diagnostic log: where the picks PyOcto left unassigned ended up."""

    def _key(p):
        return (p.network, p.station, p.phase[0].upper(), p.time.datetime)

    emitted = {_key(p) for c in pyocto_clusters for p in c}
    n_orphan = sum(1 for p in {_key(q): q for q in all_picks_list}.values()
                   if _key(p) not in emitted)
    pooled = _pooled_leftover_groups(below_min_leftovers, min_cluster_size)
    pooled_desc = ", ".join(
        f"{g[0][1].time.strftime('%H:%M:%S')} {len(g)} picks/"
        f"{len({i for i, _ in g})} clusters/"
        f"{len({(p.network, p.station) for _, p in g})} sta"
        for g in pooled
    ) or "none"
    logger.debug(
        f"Unassigned pick fate [tolerance={tolerance:.2f}]: "
        f"re-clustered={fate['reclustered']}, "
        f"dropped: below_min_cluster_size={fate['below_min_cluster_size_dropped']} "
        f"(min_cluster_size={min_cluster_size}), "
        f"recluster_noise={fate['recluster_noise_dropped']}, "
        f"recluster_other={fate['recluster_other_dropped']}, "
        f"second_level={fate['second_level_dropped']}, "
        f"min_ps_ratio_filtered={fate['min_ps_ratio_filtered']}, "
        f"skipped_cluster={fate['skipped_cluster']}; "
        f"final orphans after merge={n_orphan}/{len(all_picks_list)}; "
        f"pooling candidates (>= {min_cluster_size} leftover picks from >= 2 "
        f"clusters within 30 s): {pooled_desc}"
    )


def _recluster_unassigned(myclust, unassigned: List[Phase]) -> Tuple[list, list]:
    """Re-cluster the picks PyOcto left unassigned in a first-pass cluster.

    Returns (sub-clusters, noise). With a Leiden config, a small pool (up to
    RECLUSTER_HDBSCAN_MAX_PICKS) is re-clustered with HDBSCAN: its density
    criterion separates small isolated events better than Leiden on sparse
    picks; larger pools keep the configured method.
    """
    sp_clustering_method = (
        "hdbscan"
        if len(unassigned) <= RECLUSTER_HDBSCAN_MAX_PICKS
        and myclust.clustering_method == "leiden"
        else myclust.clustering_method
    )
    # Same-station impossible P-S pairs are pushed apart (TT_FAR) for the
    # method actually run on this pool: HDBSCAN yes, Leiden no (PS-boost
    # instead). This used to follow the configured method, so a small pool
    # re-clustered with HDBSCAN under a Leiden config could link the P of
    # one event to the S of another at the same station.
    separate_ps = sp_clustering_method != "leiden"
    pseudo_tt = myclust.numpy_compute_tt_matrix_vectorized(
        unassigned,
        myclust.average_velocity,
        vp=myclust.apparent_vp if separate_ps else None,
        vs=myclust.apparent_vs if separate_ps else None,
        max_search_dist=myclust.max_search_dist,
    )
    sp_epsilon = (
        myclust.max_search_dist
        if myclust.clustering_method == "leiden"
        else RECLUSTER_HDBSCAN_EPSILON_S
    )
    sp_clusters, _sp_stab, sp_noise = myclust.get_clusters(
        unassigned,
        pseudo_tt,
        max_search_dist=sp_epsilon,
        min_cluster_size=myclust.min_cluster_size,
        average_velocity=myclust.average_velocity,
        # Deliberately NOT the configured cluster_selection_method /
        # allow_single_cluster: a residual pool often holds a single small
        # event, which allow_single_cluster=False (Alceste config) would
        # send to noise. Same values as before they were made explicit.
        cluster_selection_method=RECLUSTER_HDBSCAN_SELECTION_METHOD,
        allow_single_cluster=RECLUSTER_HDBSCAN_ALLOW_SINGLE_CLUSTER,
        clustering_method=sp_clustering_method,
        leiden_resolution=myclust.leiden_resolution,
        leiden_edge_weight_scale=myclust.leiden_edge_weight_scale,
        leiden_ps_boost_factor=myclust.leiden_ps_boost_factor,
        leiden_min_edge_weight=myclust.leiden_min_edge_weight,
        leiden_vp=myclust.leiden_vp,
        leiden_vs=myclust.leiden_vs,
        mega_cluster_fallback_leiden=myclust.mega_cluster_fallback_leiden,
        mega_cluster_threshold=myclust.mega_cluster_threshold,
        mega_cluster_min_size=myclust.mega_cluster_min_size,
        mega_cluster_leiden_resolution=myclust.mega_cluster_leiden_resolution,
        leiden_hdbscan_fallback=myclust.leiden_hdbscan_fallback,
        leiden_min_stability=myclust.leiden_min_stability,
        hdbscan_min_samples=getattr(myclust, "hdbscan_min_samples", 1),
        apparent_vp=myclust.apparent_vp,
        apparent_vs=myclust.apparent_vs,
    )
    return list(sp_clusters), list(sp_noise)


def _associate_batch(batch, first_index, prepare, associate, postprocess, n_threads):
    """Process ``batch`` (cluster #first_index onward) with parallel associate().

    prepare() and postprocess() run on the calling thread, in cluster order;
    only associate() runs in up to ``n_threads`` worker threads. Returns the
    concatenated sub-clusters postprocess() produced, in cluster order.
    """
    jobs = []
    for k, cluster in enumerate(batch):
        i = first_index + k
        job = prepare(i, cluster)
        if job is not None:
            jobs.append((i, cluster, job))
    if not jobs:
        return []

    run = _with_task_log_routing(associate)
    with ThreadPoolExecutor(
        max_workers=min(n_threads, len(jobs)), thread_name_prefix="pyocto"
    ) as pool:
        futures = [pool.submit(run, job) for _, _, job in jobs]
        # result() in submission order: re-raises the first failing cluster's
        # error, exactly as the sequential loop would have.
        results = [f.result() for f in futures]

    produced = []
    for (i, cluster, job), (events, assignments) in zip(jobs, results):
        produced.extend(postprocess(i, cluster, job, events, assignments))
    return produced


def dbclust2pyocto(
    myclust: Clusterize,
    model_name: str,
    associator_cfg: Associator,
    velocity_model: pyocto.VelocityModel1D,
    min_com_phases: int,
    delegate_dbclust: bool = False,
    include_noise_in_aggregation: bool = False,
    log_level=logging.INFO,
    associate_threads: int = 1,
    reinject_orphan_picks: bool = False,
    split_clusters_local: bool = True,
) -> Optional[Clusterize]:
    """
    Processes clusters using the pyocto library to check, split, and filter them.

    Args:
        myclust (Clusterize): The input cluster object containing clusters to be processed.
        model_name (str): The name of the model to be used for processing.
        associator_cfg (Associator): Configuration for the pyocto associator.
        velocity_model (pyocto.VelocityModel1D): The velocity model to be used for event association.
        min_com_phases (int): Minimum number of common phases required for merging clusters.
        delegate_dbclust (bool, optional): Return original dbclust clusters if PyOcto finds none. Defaults to False.
        include_noise_in_aggregation (bool, optional): If True, HDBSCAN noise picks are included
            in the pool of picks available for re-injection into clusters via
            aggregate_pick_to_cluster_with_common_event_id(). Useful to recover small events
            whose picks were classified as noise because they overlapped with a larger event.
            Defaults to False.
        log_level (int, optional): Logging level. Defaults to logging.INFO.
        associate_threads (int, optional): Number of clusters whose PyOcto
            associate() call may run at the same time (threads). 1 (default)
            keeps the sequential loop. The result does not depend on it.
        reinject_orphan_picks (bool, optional): Run _attach_orphan_picks()
            after cluster_merge. Defaults to False.
        split_clusters_local (bool, optional): Resolve a same-agency event_id
            conflict inside one cluster by splitting it locally instead of
            rejecting the tolerance attempt for the whole window. The dominant
            event keeps the cluster's prelocation; the other pieces are
            re-associated with PyOcto (see _merge_split_pieces).
            Defaults to True; False raises MultipleEventIDsWithSameAgencyError.

    Returns:
        Clusterize: A new Clusterize object with processed clusters.

    Per-cluster min_node_size is auto-scaled from the cluster's actual search
    volume (station lat/lon span x zlim depth), instead of using
    associator_cfg.min_node_size as-is: PyOcto's octree falls back to slower
    depth-first search once its node queue exceeds
    queue_memory_protection_dfs_size (500000 by default), which a cluster
    spanning hundreds of km (e.g. several real, distant events lumped
    together before PyOcto splits them) can approach or exceed, turning a
    seconds-long search into minutes. The scaling solves for the node size
    that puts the cluster near a fixed target leaf-cell count, symmetric in
    both directions (a small/compact cluster gets a finer resolution for
    free instead of only ever being coarsened), bounded below by
    min_node_size_location (no point going finer than the location-
    refinement resolution) and above by a fixed cap (do not blur events
    closer than that).
    """
    logger.info(
        f"Using pyocto to process clusters ({sum(len(c) for c in myclust.clusters)} picks)"
    )

    # Drop cross-cluster duplicate picks so no pick is handed to PyOcto twice:
    # the cross-window merge in clusterize.py can leave the same pick in two
    # carried-over clusters. Dedup without merging (see _dedup_cross_cluster_picks).
    _dedup_cross_cluster_picks(myclust, min_com_phases)

    noise_picks = list(myclust.noise) if include_noise_in_aggregation else []
    if noise_picks:
        logger.info(
            f"Including {len(noise_picks)} noise picks in aggregation pool"
        )
    all_picks_list = list(chain(*myclust.clusters)) + noise_picks
    pyocto_clusters, pyocto_preloc = [], []
    # Seed with failed clusters carried over from the previous window
    clusters_to_process = list(myclust.clusters)
    if include_noise_in_aggregation and myclust.noise:
        noise_event_ids = set(p.event_id for p in myclust.noise if p.event_id)
        logger.info(
            f"Adding noise ({len(myclust.noise)} picks, "
            f"event_ids: {[e.split('/')[-1] for e in noise_event_ids]}) as additional cluster for PyOcto"
        )
        clusters_to_process.append(myclust.noise)
    n_first_pass_clusters = len(clusters_to_process)  # only first-pass clusters generate a second pass

    # Cross-cluster "last evidence" guard for the P-S coherence check
    # (filter_incoherent_ps_pairs pass 2): per catalog event_id, count in how
    # many first-pass clusters it has picks and how many DISTINCT picks carry
    # it in the window. A manual pick of a RARE event_id (bounds in config)
    # is kept on a geometric mismatch — it may be the last evidence of a real
    # catalog event (ISTerre2017wmmfkh, 2026-12-23). Manual picks of
    # well-covered event_ids keep the historical drop: dropping them from a
    # phantom cluster is safe because the real event holds other copies
    # (avoids the ICGC/89701 A->B regression of the unguarded keep).
    _eid_clusters: Dict[str, set] = defaultdict(set)
    _eid_keys: Dict[str, set] = defaultdict(set)
    for _ci, _c in enumerate(clusters_to_process[:n_first_pass_clusters]):
        for _p in _c:
            if _p.event_id:
                _eid_clusters[_p.event_id].add(_ci)
                _eid_keys[_p.event_id].add(
                    (_p.network, _p.station, _p.phase, str(_p.time))
                )
    protected_event_ids = {
        eid
        for eid in _eid_clusters
        if len(_eid_clusters[eid]) <= associator_cfg.ps_coherence_protect_max_clusters
        and len(_eid_keys[eid]) <= associator_cfg.ps_coherence_protect_max_picks
    }

    # The loop over clusters is split in three steps so that the only
    # expensive one, PyOcto's associate() (C++, releases the GIL, runs on a
    # single core for a short cluster — see PERF_pyocto_tolerance_search.md),
    # can run for several clusters at once: _prepare() and _postprocess()
    # stay on this thread, in cluster order, so the outputs (pyocto_clusters,
    # pyocto_preloc, re-clustered sub-clusters) are appended exactly as the
    # sequential loop did. Each cluster gets its own OctoAssociator; sharing
    # one between threads crashes the C++ backend.
    # Diagnostic only (no effect on the result): what happens to the picks
    # PyOcto leaves unassigned. Counted in picks, per attempt; updated by
    # _prepare/_postprocess, which always run on this thread.
    unassigned_fate = Counter()
    # (cluster index, pick) left unassigned in a first-pass cluster whose
    # leftover is below min_cluster_size, hence never re-clustered
    below_min_leftovers = []

    def _prepare(i, cluster):
        """Build (associator, picks, stations) for cluster #i, or None to skip it."""
        # Extract station and pick data for the cluster
        stations = get_stations_from_cluster(cluster)
        picks = get_picks_from_cluster(cluster)
        picks["_cluster_idx"] = range(len(cluster))

        # Detect multi-event clusters: if multiple distinct event_ids are present,
        # reduce min_pick_fraction to allow PyOcto to find smaller events.
        #
        # min_pick_fraction is a distance-based coverage test: a candidate origin
        # is only accepted if at least this fraction of the stations closer than
        # its farthest contributing station also have a pick for it. A cluster
        # with N genuinely distinct event_ids sharing the same station pool
        # (e.g. a dense swarm) splits that coverage N ways, so each individual
        # event structurally has less station coverage than a single isolated
        # event would — the more event_ids are packed in, the weaker any one
        # of them can look. Scaling the fraction down by event count (not just
        # by pick-quality via median_proba) lets PyOcto still accept those
        # thinner-coverage origins instead of leaving most of the cluster's
        # picks unassigned and falling back to an unresolved multi-event blob.
        cluster_event_ids = set(p.event_id for p in cluster if p.event_id)
        if associator_cfg.adaptive_min_pick_fraction and len(cluster_event_ids) > 1:
            dl_method_ids = {m.upper() for m in associator_cfg.dl_method_ids}
            dl_probas = [
                p.proba
                for p in cluster
                if p.method is not None
                and isinstance(p.method, str)
                and p.method.upper() in dl_method_ids
            ]
            median_proba = statistics.median(dl_probas) if dl_probas else 1.0
            # 1/n^exponent rather than 1/n: a sub-0.5 exponent keeps median_proba's
            # influence visible up to higher event counts (n=8-10 with the default
            # 0.3) instead of saturating at the floor as soon as ~4 events share
            # the cluster (as 1/sqrt(n) does). A lower exponent recovers more
            # thinly-covered events in dense swarms but also raises the risk of
            # PyOcto accepting a low-coverage origin that merges picks from
            # unrelated, distant events — tune min_pick_fraction_event_count_exponent
            # empirically rather than lowering it further than needed.
            exponent = associator_cfg.min_pick_fraction_event_count_exponent
            event_count_factor = 1.0 / (len(cluster_event_ids) ** exponent)
            effective_min_pick_fraction = max(
                associator_cfg.min_pick_fraction_floor,
                associator_cfg.min_pick_fraction * median_proba * event_count_factor,
            )
            logger.info(
                f"Cluster#{i}: {len(cluster_event_ids)} distinct event_ids detected, "
                f"median DL proba={median_proba:.3f} ({len(dl_probas)} DL picks), "
                f"reducing min_pick_fraction: {associator_cfg.min_pick_fraction} -> {effective_min_pick_fraction:.3f} "
                f"(event_count_factor=1/{len(cluster_event_ids)}^{exponent}, floor={associator_cfg.min_pick_fraction_floor})"
            )
        else:
            effective_min_pick_fraction = associator_cfg.min_pick_fraction

        # Step 1: pre-filter stations to max_lat_range/max_lon_range BEFORE computing
        # the range, so that extreme outliers do not corrupt min/max calculations.
        if associator_cfg.max_lat_range is not None:
            mask_out_lat = (stations["latitude"] < associator_cfg.max_lat_range[0]) | (
                stations["latitude"] > associator_cfg.max_lat_range[1]
            )
            for row in stations.loc[mask_out_lat].itertuples():
                logger.warning(
                    f"Station {row.id} at lat: {row.latitude}, lon: {row.longitude} "
                    "is outside max_lat_range and will be excluded."
                )
            stations = stations[~mask_out_lat].reset_index(drop=True)

        if associator_cfg.max_lon_range is not None:
            mask_out_lon = (stations["longitude"] < associator_cfg.max_lon_range[0]) | (
                stations["longitude"] > associator_cfg.max_lon_range[1]
            )
            for row in stations.loc[mask_out_lon].itertuples():
                logger.warning(
                    f"Station {row.id} at lat: {row.latitude}, lon: {row.longitude} "
                    "is outside max_lon_range and will be excluded."
                )
            stations = stations[~mask_out_lon].reset_index(drop=True)

        if stations.empty:
            logger.warning(
                f"Cluster#{i}: no stations left after range filtering, skipping."
            )
            unassigned_fate["skipped_cluster"] += len(cluster)
            return None

        # Filter picks to only keep those whose station is still in the stations df
        valid_station_ids = set(stations["id"])
        picks = picks[picks["station"].isin(valid_station_ids)].reset_index(drop=True)
        if picks.empty:
            logger.warning(
                f"Cluster#{i}: no picks left after station range filtering, skipping."
            )
            unassigned_fate["skipped_cluster"] += len(cluster)
            return None

        # Step 2: define a safe range around the remaining stations coordinates
        range_percent = 0.01  # 1%
        lat_safe_range_deg = range_percent * (
            stations["latitude"].max() - stations["latitude"].min()
        )
        lon_safe_range_deg = range_percent * (
            stations["longitude"].max() - stations["longitude"].min()
        )
        logger.debug(
            f"Cluster#{i} safe range lat: {lat_safe_range_deg} deg, "
            f"lon: {lon_safe_range_deg} deg"
        )

        lat_range = (
            stations["latitude"].min() - lat_safe_range_deg,
            stations["latitude"].max() + lat_safe_range_deg,
        )
        lon_range = (
            stations["longitude"].min() - lon_safe_range_deg,
            stations["longitude"].max() + lon_safe_range_deg,
        )

        logger.debug(f"range lat: {lat_range}, lon: {lon_range}")
        lat_span_km = (lat_range[1] - lat_range[0]) * KM_PER_DEGREE
        lon_span_km = (lon_range[1] - lon_range[0]) * KM_PER_DEGREE * math.cos(
            math.radians((lat_range[0] + lat_range[1]) / 2)
        )
        z_span_km = associator_cfg.zlim[1] - associator_cfg.zlim[0]

        # See dbclust2pyocto() docstring for the rationale. target_leaf_cells
        # keeps a 10x margin below the 5e5 DFS fallback threshold;
        # min_node_size_cap is the "do not blur events closer than this" cap.
        target_leaf_cells = 5.0e4
        min_node_size_cap = 30.0  # km
        search_volume_km3 = lat_span_km * lon_span_km * z_span_km
        if search_volume_km3 <= 0:
            # A degenerate/misconfigured zlim or lat/lon range (e.g.
            # zlim[1] <= zlim[0]) makes this non-positive; a fractional power
            # of a non-positive base silently returns a complex number in
            # Python, which would crash the min()/max() below with a
            # TypeError. Fall back to the configured min_node_size_location.
            logger.warning(
                f"Cluster#{i} has a non-positive search volume "
                f"({lat_span_km:.0f}km x {lon_span_km:.0f}km x {z_span_km:.0f}km) — "
                f"check associator zlim/station coordinates. Falling back to "
                f"min_node_size_location={associator_cfg.min_node_size_location}km."
            )
            effective_min_node_size = associator_cfg.min_node_size_location
        else:
            min_node_size_for_target = (search_volume_km3 / target_leaf_cells) ** (1 / 3)
            effective_min_node_size = min(
                max(min_node_size_for_target, associator_cfg.min_node_size_location),
                min_node_size_cap,
            )
        # min_node_size_location is a floor here, not a ceiling: never finer
        # than the configured resolution, but still coarsened toward
        # effective_min_node_size for big clusters.
        effective_min_node_size_location = max(
            associator_cfg.min_node_size_location,
            min(effective_min_node_size * 0.9, effective_min_node_size),
        )
        approx_leaf_cells = (
            (lat_span_km / effective_min_node_size)
            * (lon_span_km / effective_min_node_size)
            * (z_span_km / effective_min_node_size)
        )
        # Routine (one line per cluster and per tolerance tried, ~5e4 cells by
        # construction): debug, unless the cell count nears PyOcto's DFS
        # fallback threshold or the node size hit its cap.
        volume_log = (
            logger.info
            if approx_leaf_cells > 0.5 * 5.0e5
            or effective_min_node_size >= min_node_size_cap
            else logger.debug
        )
        volume_log(
            f"Cluster#{i} search volume: {lat_span_km:.0f}km x {lon_span_km:.0f}km x "
            f"{z_span_km:.0f}km, {len(stations)} stations, min_node_size_location="
            f"{associator_cfg.min_node_size_location}km -> effective {effective_min_node_size:.1f}km "
            f"=> approx {approx_leaf_cells:.2e} leaf cells at effective resolution "
            f"(queue_memory_protection_dfs_size=500000 default)"
        )

        try:
            associator = pyocto.OctoAssociator.from_area(
                lat=lat_range,
                lon=lon_range,
                zlim=associator_cfg.zlim,
                time_before=associator_cfg.time_before,  # should be greater than dbclust time_window parameter
                max_pick_overlap=associator_cfg.max_pick_overlap,
                min_pick_fraction=effective_min_pick_fraction,
                min_node_size=effective_min_node_size,
                min_node_size_location=effective_min_node_size_location,
                velocity_model=velocity_model,
                pick_match_tolerance=associator_cfg.pick_match_tolerance,
                min_interevent_time=0.4,  # default 3
                time_slicing=associator_cfg.time_slicing,
                n_threads=associator_cfg.n_threads,
                n_picks=associator_cfg.n_picks,
                n_p_picks=associator_cfg.n_p_picks,
                n_s_picks=associator_cfg.n_s_picks,
                n_p_and_s_picks=associator_cfg.n_p_and_s_picks,
                exponential_edt=True,
                location_split_depth=6,  # default 6
                location_split_return=4,  # default 4
                refinement_iterations=3,  # default 3
                second_pass_overwrites={
                    "time_before": associator_cfg.time_before,
                    "n_picks": associator_cfg.n_picks,
                    "n_p_picks": associator_cfg.n_p_picks,
                    "n_s_picks": associator_cfg.n_s_picks,
                    "n_p_and_s_picks": associator_cfg.n_p_and_s_picks,
                    "iterations": 1,
                },
            )
        except pyproj.exceptions.ProjError as e:
            # Skip processing if projection error occurs (e.g. stations too far away)
            logger.error(f"Projection error in OctoAssociator.from_area(): {e}")
            logger.error(
                f"Check stations coordinates ! lat_range: {lat_range}, lon_range: {lon_range}"
            )
            logger.info(f"picks: {picks}")
            raise

        try:
            associator.transform_stations(stations)
        except pyproj.exceptions.ProjError as e:
            logger.error(f"Projection error in transform_stations(): {e}")
            logger.error(
                f"Check stations coordinates ! lat_range: {lat_range}, lon_range: {lon_range}"
            )
            raise

        return associator, picks, stations

    def _associate(job):
        """Run PyOcto on one prepared cluster. Safe to call from a worker thread."""
        associator, picks, stations = job
        # Associate picks and generate events
        events, assignments = associator.associate(picks, stations)
        if len(events):
            associator.transform_events(events)
            events["time"] = events["time"].apply(
                datetime.datetime.fromtimestamp, tz=datetime.timezone.utc
            )
        return events, assignments

    def _postprocess(i, cluster, job, events, assignments):
        """Store cluster #i's PyOcto events; return its re-clustered sub-clusters."""
        _, picks, stations = job
        # Store events and update clusters. event_prelocs is index-aligned
        # with cleaned_clusters (one entry per PyOcto event, same order);
        # both are filtered with the same mask below so that pyocto_preloc[i]
        # stays the prelocation of pyocto_clusters[i].
        event_prelocs = get_events_list(events, assignments, stations, model_name)

        if len(assignments):
            assigned_df_indices = set(assignments["pick_idx"].to_list())
            assigned_cluster_ids = set(
                picks.loc[picks.index.isin(assigned_df_indices), "_cluster_idx"].tolist()
            )
        else:
            assigned_cluster_ids = set()
        pre_filter_unassigned = [
            p for j, p in enumerate(cluster) if j not in assigned_cluster_ids
        ]

        # Drop same-station P/S picks whose local S-P delay is geometrically
        # incompatible with this event's location (see filter_incoherent_ps_pairs
        # docstring): a coincidental travel-time match can let a foreign pick
        # (from another, closer event) slip into a distant origin. Picks left
        # unassigned by PyOcto are checked too, in case only one of a
        # same-station P/S pair was assigned here.
        ps_incoherent_dropped_ids = set()
        event_rows = list(events.iterrows())
        assigned_clusters = get_clusters_from_assignment(cluster, picks, events, assignments)
        cleaned_clusters = []
        for (_, event_row), c in zip(event_rows, assigned_clusters):
            kept, dropped = filter_incoherent_ps_pairs(
                c, event_row["latitude"], event_row["longitude"],
                associator_cfg.zlim,
                vp=myclust.apparent_vp, vs=myclust.apparent_vs,
                epi_err_km=associator_cfg.ps_coherence_epi_err_km,
                vel_err=associator_cfg.ps_coherence_vel_err,
                pick_err_hard=associator_cfg.ps_coherence_pick_err_hard,
                pick_err_soft=associator_cfg.ps_coherence_pick_err_soft,
                external_candidates=pre_filter_unassigned,
                keep_manual=associator_cfg.ps_coherence_keep_manual,
                protected_event_ids=protected_event_ids,
            )
            cleaned_clusters.append(kept)
            ps_incoherent_dropped_ids.update(id(p) for p in dropped)

        if associator_cfg.min_ps_ratio is not None:
            filtered_clusters, filtered_prelocs, n_filtered = _filter_by_min_ps_ratio(
                cleaned_clusters, event_prelocs, associator_cfg.min_ps_ratio, i
            )
            unassigned_fate["min_ps_ratio_filtered"] += n_filtered
            pyocto_clusters.extend(filtered_clusters)
            pyocto_preloc.extend(filtered_prelocs)
        else:
            pyocto_clusters.extend(cleaned_clusters)
            pyocto_preloc.extend(event_prelocs)

        if ps_incoherent_dropped_ids:
            # Picks dropped by the P-S coherence filter go back to the
            # unassigned pool instead of staying counted as assigned.
            dropped_cluster_ids = {
                j for j, p in enumerate(cluster) if id(p) in ps_incoherent_dropped_ids
            }
            assigned_cluster_ids -= dropped_cluster_ids

        n_unassigned = len(cluster) - len(assigned_cluster_ids)
        log_fn = logger.info if len(events) > 0 else logger.debug
        log_fn(
            f"\t[tolerance={associator_cfg.pick_match_tolerance:.2f}, input_cluster#{i}] "
            f"{len(events)} events found with {len(cluster)} picks"
            f" ({n_unassigned} unassigned by PyOcto)"
        )

        if n_unassigned and i >= n_first_pass_clusters:
            unassigned_fate["second_level_dropped"] += n_unassigned
        elif n_unassigned and n_unassigned < myclust.min_cluster_size:
            unassigned_fate["below_min_cluster_size_dropped"] += n_unassigned
            below_min_leftovers.extend(
                (i, p) for j, p in enumerate(cluster) if j not in assigned_cluster_ids
            )

        if n_unassigned >= myclust.min_cluster_size and i < n_first_pass_clusters:
            unassigned = [p for j, p in enumerate(cluster) if j not in assigned_cluster_ids]
            sp_clusters, _sp_noise = _recluster_unassigned(myclust, unassigned)
            n_sub = sum(len(c) for c in sp_clusters)
            unassigned_fate["reclustered"] += n_sub
            unassigned_fate["recluster_noise_dropped"] += len(_sp_noise)
            # picks neither in a sub-cluster nor reported as noise
            unassigned_fate["recluster_other_dropped"] += max(
                0, n_unassigned - n_sub - len(_sp_noise)
            )
            return list(sp_clusters)
        return []

    def _reassociate_pieces(pieces: List[List[Phase]]) -> Tuple[List[List[Phase]], List[dict]]:
        """Run secondary split pieces through PyOcto again (see
        _merge_split_pieces): the same _prepare/_associate/_postprocess steps
        as a second-pass cluster (P-S coherence and min_ps_ratio filters, the
        picks PyOcto leaves out are dropped, not re-clustered: on the
        close_in_time bench they only made D/E events). Returns the events
        found and their prelocs."""
        nonlocal pyocto_clusters, pyocto_preloc
        saved = (pyocto_clusters, pyocto_preloc)
        # _postprocess appends the events it finds to these two lists
        pyocto_clusters, pyocto_preloc = [], []
        try:
            for k, piece in enumerate(pieces, 1):
                # index >= n_first_pass_clusters: never re-clustered
                job = _prepare(n_first_pass_clusters, piece)
                if job is None:
                    continue
                events, assignments = _associate(job)
                n_before = len(pyocto_clusters)
                _postprocess(n_first_pass_clusters, piece, job, events, assignments)
                eids = sorted({p.event_id.split("/")[-1] for p in piece if p.event_id})
                found = len(pyocto_clusters) - n_before
                (logger.info if found else logger.warning)(
                    f"[split piece {k}/{len(pieces)}] re-associated: {found} event(s) "
                    f"from {len(piece)} picks (event_ids {eids})"
                )
            return pyocto_clusters, pyocto_preloc
        finally:
            pyocto_clusters, pyocto_preloc = saved

    if associate_threads <= 1:
        # Sequential: one cluster at a time, prepare -> associate -> postprocess,
        # appending second-pass sub-clusters to the list being iterated.
        for i, cluster in enumerate(clusters_to_process):
            job = _prepare(i, cluster)
            if job is None:
                continue
            events, assignments = _associate(job)
            clusters_to_process.extend(
                _postprocess(i, cluster, job, events, assignments)
            )
    else:
        # Same order of results, in two batches: the first-pass clusters,
        # then every sub-clusters they produced (second-pass clusters never
        # produce more, see n_first_pass_clusters) — the order in which the
        # sequential loop would have reached them.
        second_pass = _associate_batch(
            clusters_to_process, 0, _prepare, _associate, _postprocess,
            associate_threads,
        )
        leftover = _associate_batch(
            second_pass, n_first_pass_clusters, _prepare, _associate, _postprocess,
            associate_threads,
        )
        assert not leftover, "second-pass clusters must not be re-clustered"

    # Merge clusters with common picks or event IDs
    pyocto_clusters, pyocto_preloc = cluster_merge(
        pyocto_clusters,
        pyocto_preloc,
        min_com_phases,
        eventid_shared_min_picks_per_cluster=myclust.eventid_shared_min_picks_per_cluster,
        eventid_shared_min_distinct_ids=myclust.eventid_shared_min_distinct_ids,
        guard=eventid_merge_guard_from(myclust),
    )

    logger.info(
        f"PyOcto found {len(pyocto_clusters)} clusters, dbclust found {myclust.n_clusters} clusters."
    )
    _log_unassigned_fate(
        unassigned_fate, below_min_leftovers, all_picks_list, pyocto_clusters,
        myclust.min_cluster_size, associator_cfg.pick_match_tolerance,
    )

    if len(pyocto_clusters) == 0 and myclust.n_clusters > 0:
        if delegate_dbclust:
            # fixme: for each cluster add a preloc based on the barycenter of the stations
            logger.info(
                "PyOcto did not find any cluster. Returning original dbclust clusters."
            )
            # this early return used to skip the moveout re-fusion
            # entirely, even though myclust.clusters (the original, pre-PyOcto
            # dbclust/Leiden clusters) can carry the exact same moveout
            # fragmentation the re-fusion elsewhere in this function exists to
            # undo. Apply it here too, on myclust.clusters/myclust.preloc,
            # before returning — myclust.preloc may be None (no PyOcto prelocs
            # were ever produced on this path), in which case there is nothing
            # for the fusion to keep aligned, so skip it.
            if _apply_moveout_refusion(myclust, myclust.clusters, myclust.preloc):
                myclust.n_clusters = len(myclust.clusters)
            return myclust
        return None

    # Optionally attach picks PyOcto left unassigned to the one emitted event
    # predicting them (off by default, see _attach_orphan_picks and
    # pyocto.reinject_orphan_picks). Must run AFTER cluster_merge, so the
    # final event origins are known.
    if reinject_orphan_picks:
        _attach_orphan_picks(
            pyocto_clusters,
            pyocto_preloc,
            all_picks_list,
            vp=myclust.apparent_vp,
            vs=myclust.apparent_vs,
            tol_s=2.0,
            attach_tol_s=associator_cfg.pick_match_tolerance,
        )

    # Shallow-copy the Clusterize object: all mutable attributes are immediately
    # overwritten below, so a deepcopy of the original clusters is not needed.
    newclust = copy.copy(myclust)
    newclust.clusters = pyocto_clusters
    newclust.n_clusters = len(newclust.clusters)
    newclust.clusters_stability = [1] * newclust.n_clusters  # placeholder, recomputed below
    newclust.preloc = pyocto_preloc  # used to choose NLL velocity model

    # Aggregate picks into clusters with shared event IDs
    # If multiple event_ids share the same agency, attach the partial result to the
    # exception so that the caller can use it as a fallback.
    try:
        if split_clusters_local:
            split_clusters, origins, secondary = aggregate_and_split_by_event_id(
                pyocto_clusters,
                all_picks_list,
                min_com_phases,
                pick_match_tolerance=associator_cfg.pick_match_tolerance,
                split_clusters_local=True,
            )
            if len(split_clusters) != len(pyocto_clusters) or secondary:
                pyocto_clusters, pyocto_preloc = _merge_split_pieces(
                    split_clusters, pyocto_preloc, origins, secondary,
                    _reassociate_pieces,
                )
            else:
                pyocto_clusters = split_clusters
        else:
            pyocto_clusters = aggregate_pick_to_cluster_with_common_event_id(
                pyocto_clusters,
                all_picks_list,
                min_com_phases,
                pick_match_tolerance=associator_cfg.pick_match_tolerance,
                split_clusters_local=False,
            )
    except MultipleEventIDsWithSameAgencyError as e:
        # Re-fuse moveout fragments on the partial result too. The window that
        # produces a fragment is precisely the one that exhausts all tolerances
        # (an unresolvable same-agency conflict), so without this the fix is dead
        # on the very path the pipeline actually returns. pyocto_clusters is the
        # same list object as newclust.clusters (assigned above; aggregate mutates
        # it in place and never changes the cluster count), so fusing it and
        # refreshing n_clusters yields a valid, fragment-free partial.
        n_fused = _apply_moveout_refusion(myclust, pyocto_clusters, pyocto_preloc)
        if n_fused:
            # a fusion shrinks newclust.clusters but
            # clusters_stability was only ever set to the pre-fusion
            # placeholder [1] * n_clusters (above) and clusters_pyocto_ops
            # is never set at all on this exception path (unlike the
            # success path below, which recomputes both). Re-align both
            # to the post-fusion cluster count so a future consumer that
            # zips clusters with clusters_stability/clusters_pyocto_ops by
            # index does not silently read mismatched data.
            newclust.n_clusters = len(newclust.clusters)
            newclust.clusters_stability = np.array(
                [ORPHAN_STABILITY] * newclust.n_clusters, dtype=float
            )
            newclust.clusters_pyocto_ops = [
                {"op": "passthrough", "parent_stabilities": []}
                for _ in range(newclust.n_clusters)
            ]
        else:
            # No fusion: clusters_stability still holds the 1.0 placeholders,
            # which would read as maximum confidence downstream (P+S stability
            # override). Inherit the parent stabilities as on the success path.
            _inherit_parent_stability_and_ops(myclust, newclust)
        newclust.orphan_picks = _orphan_picks(all_picks_list, newclust.clusters)
        e.partial_result = newclust
        raise

    # Re-fuse moveout fragments: the Leiden moveout edge filter can split the
    # picks of one physical event across two PyOcto events (near stations vs
    # far stations). Runs before the cluster count is taken so a fusion is
    # reflected in newclust.n_clusters. Only meaningful when the moveout
    # filter was active.
    _apply_moveout_refusion(myclust, pyocto_clusters, pyocto_preloc)

    # Cross-event P-S coherence: an S pick held by a cluster whose preloc is
    # too far for the observed S-P delay (with an earlier same-station P
    # outside the cluster) is foreign to that cluster — typically a local
    # event's S stolen by a teleseism-train origin. Dropped picks rejoin the
    # orphan pool below and can be re-attached by reserve consolidation.
    # Gated by ps_coherence_cross_event_enable (default True = active).
    if associator_cfg.ps_coherence_cross_event_enable:
        filter_cross_event_ps_picks(
            pyocto_clusters,
            pyocto_preloc,
            all_picks_list,
            associator_cfg.zlim,
            vp=myclust.apparent_vp,
            vs=myclust.apparent_vs,
            epi_err_km=associator_cfg.ps_coherence_epi_err_km,
            vel_err=associator_cfg.ps_coherence_vel_err,
            pick_err_hard=associator_cfg.ps_coherence_pick_err_hard,
            pick_err_soft=associator_cfg.ps_coherence_pick_err_soft,
            severity_factor=associator_cfg.ps_coherence_cross_event_severity_factor,
            skip_same_event_id=associator_cfg.ps_coherence_cross_event_skip_same_event_id,
            skip_require_dominant_anchor=associator_cfg.ps_coherence_cross_event_skip_require_dominant_anchor,
        )

    # A local split rebuilds pyocto_clusters/pyocto_preloc as new lists:
    # newclust.preloc (assigned above) would point at the old one. Re-point it
    # so clusters and prelocations stay index-aligned.
    newclust.preloc = pyocto_preloc

    newclust.clusters = pyocto_clusters
    newclust.n_clusters = len(newclust.clusters)
    _inherit_parent_stability_and_ops(myclust, newclust)
    newclust.orphan_picks = _orphan_picks(all_picks_list, newclust.clusters)

    # Clean up the original cluster object only after successful processing
    for attr in ["clusters", "clusters_stability", "noise", "zones", "preloc"]:
        if hasattr(myclust, attr):
            delattr(myclust, attr)

    return newclust


def _inherit_parent_stability_and_ops(myclust, newclust) -> None:
    """Set newclust.clusters_stability / clusters_pyocto_ops from the parents.

    Inherit HDBSCAN/Leiden stability into each PyOcto cluster and annotate the
    operation (split / merge / passthrough) by tracking which parent(s)
    contributed picks to it.
    """
    hdbscan_stabs = list(myclust.clusters_stability)
    pick_key_to_hdbscan: dict = {}
    for hi, hc in enumerate(myclust.clusters):
        stab = float(hdbscan_stabs[hi]) if hi < len(hdbscan_stabs) else ORPHAN_STABILITY
        for p in hc:
            # Canonical identity (network, station, phase family, time): a
            # (station, time, exact phase) key merged two networks sharing a
            # station code and missed a pick relabelled within its family.
            pick_key_to_hdbscan[p.identity()] = (hi, stab)

    # Count how many PyOcto clusters each HDBSCAN parent contributed to (for split detection)
    hdbscan_parent_usage: dict = defaultdict(int)
    for pc in newclust.clusters:
        seen_parents: set = set()
        for p in pc:
            k = p.identity()
            if k in pick_key_to_hdbscan:
                seen_parents.add(pick_key_to_hdbscan[k][0])
        for hi in seen_parents:
            hdbscan_parent_usage[hi] += 1

    inherited_stabs = []
    cluster_ops = []
    for pc in newclust.clusters:
        parent_info: dict = {}  # hi → stab, deduplicated by parent index
        for p in pc:
            k = p.identity()
            if k in pick_key_to_hdbscan:
                hi, stab = pick_key_to_hdbscan[k]
                parent_info[hi] = stab
        parent_stabs = list(parent_info.values())
        # A PyOcto cluster with no Leiden/HDBSCAN parent (made of picks that
        # were clustering noise) carries no stability evidence: use 0.0, not
        # 1.0, otherwise it silently bypasses the P+S override
        # (min_station_with_P_and_S_stability_override).
        avg_stab = float(np.mean(parent_stabs)) if parent_stabs else ORPHAN_STABILITY
        inherited_stabs.append(avg_stab)

        parents = set(parent_info.keys())
        if len(parents) > 1:
            op = "merge"
        elif len(parents) == 1 and hdbscan_parent_usage[next(iter(parents))] > 1:
            op = "split"
        else:
            op = "passthrough"
        cluster_ops.append({"op": op, "parent_stabilities": parent_stabs})

    newclust.clusters_stability = np.array(inherited_stabs, dtype=float)
    newclust.clusters_pyocto_ops = cluster_ops


def _apply_moveout_refusion(
    myclust,
    clusters: List[List[Phase]],
    prelocs: Optional[List[dict]],
) -> int:
    """Re-fuse Leiden moveout fragments in ``clusters``, if the moveout filter
    was active for ``myclust``. Returns the number of fusions performed (0 if
    the filter was not active, or if ``prelocs`` is None).

    this wraps the "check _moveout_fusion_params, then call
    _refuse_fragment_events" pattern that used to be duplicated verbatim at
    three call sites (the delegate_dbclust early return, the
    MultipleEventIDsWithSameAgencyError exception path, and the normal
    success path), so a future change to how/when re-fusion runs only needs
    to be made once.
    """
    if prelocs is None:
        return 0
    moveout_vps = _moveout_fusion_params(myclust)
    if moveout_vps is None:
        return 0
    return _refuse_fragment_events(
        clusters,
        prelocs,
        *moveout_vps,
        min_station_count=myclust.min_station_count,
    )


def _moveout_fusion_params(myclust) -> Optional[Tuple[float, float]]:
    """Return (vp, vs) of the Leiden moveout filter if it is active, else None.

    The moveout filter (leiden.py) drops edges whose P-P or S-S travel-time
    difference exceeds dist/vp or dist/vs, which can split the picks of one
    physical event across several PyOcto clusters. The re-fusion below is only
    meaningful when that filter was the thing that caused the split.

    Clusterize always sets leiden_vp/leiden_vs to non-zero
    defaults (6.0/3.5) regardless of clustering_method, so a plain
    getattr(..., None) check cannot tell "the filter ran" from "these
    attributes just hold their defaults". The vp > 0 and vs > 0 check below
    is not a fallback for that — it is the actual activation condition:
    leiden.py's moveout filter is gated by that exact same "vp > 0 and
    vs > 0" test (see leiden_cluster(), dist_km_matrix computation), so this
    mirrors it precisely rather than approximating it. If that gating
    condition in leiden.py ever changes, this must be updated to match.
    """
    if myclust.clustering_method != "leiden":
        return None
    vp = getattr(myclust, "leiden_vp", None)
    vs = getattr(myclust, "leiden_vs", None)
    if not vp or not vs or vp <= 0 or vs <= 0:
        return None
    return (float(vp), float(vs))


# Origin-time bound (seconds, pure dt between the two prelocs) for the
# moveout fragment re-fusion (_refuse_fragment_events). Bench evidence
# (2026-12-26, day 2014-07-09 + close_in_time vs 2502614): legitimate
# fragment fusions observed at dt = 3.1-9.2 s, teleseism-ghost fusions at
# dt = 29-46 s — cleanly separated by this value, which also restores the
# pre-a94df95 hardcoded bound that a94df95 had replaced by max_search_dist
# (70 s, 7x looser, the value that let the 2022-07-24 ghost assemble).
REFUSION_MAX_ORIGIN_DT_S = 10.0


def _refuse_fragment_events(
    clusters: List[List[Phase]],
    prelocs: List[dict],
    vp: float,
    vs: float,
    min_station_count: int,
    max_origin_dt_s: float = REFUSION_MAX_ORIGIN_DT_S,
    station_ratio_max: float = 0.35,
    min_pairs_checked: int = 3,
) -> int:
    """Fuse small PyOcto events back into a compatible larger one after the
    Leiden moveout filter has split them apart.

    The moveout edge filter can remove the pick-to-pick edges that link the
    near stations of one event to its far stations, leaving the near-station
    picks as their own small PyOcto event next to the larger, correct one.
    A pick in such a fragment violates the moveout bound with almost none of
    the main event's picks by construction, so a compatibility test on the
    cross pick-pairs is a safe way to tell "fragment of the same event" from
    "a genuinely separate nearby event": two distinct events that are close
    enough in time to be confused still have first-arrival offsets between
    their stations that exceed the moveout bounds.

    In place: fuses ``clusters[i]`` into ``clusters[j]`` (and vice-versa) by
    concatenating and de-duplicating the picks; the larger event's preloc is
    kept and the smaller one dropped, so ``prelocs`` stays aligned. Returns the
    number of fusions performed.

    Args:
        min_station_count: the pipeline's configured minimum station count
            for a credible event (``Clusterize.min_station_count``). Used to
            derive the fragment/target size gates below instead of
            introducing independent constants — see "size gates" comment.
        max_origin_dt_s: origin-time bound (seconds, pure dt between the two
            prelocs, default ``REFUSION_MAX_ORIGIN_DT_S``). Two fragments of
            one physical event share their origin within preloc location
            error, so this must be a tight time-scale value — not
            max_search_dist, which is a pick-pair search radius whose
            distance term accommodates inter-station moveout (hundreds of
            km), meaningless between two origins of the same event. Reusing
            it there (commit a94df95, previously a hardcoded 10 s) let
            fragments whose prelocs were 29-46 s apart fuse into teleseism
            clusters (2022-07-24 ghost event, sihex2022BeSTFlfJTw; day
            2014-07-09 fusion at dt=46.49 s). The bench (2026-12-26) shows
            legitimate fusions at dt = 3.1-9.2 s and ghost fusions at
            dt = 29-46 s, cleanly separated by the restored 10 s value;
            an intermediate attempt at pick_match_tolerance (5 s, pseudo-TT)
            blocked legitimate fusions at dt = 5.03 s and degraded a
            catalog-anchored A event to B on close_in_time.

    Design note (all remaining tunables were previously independent magic
    numbers; each is now either derived from an existing config value above,
    a structural bound with no free parameter, or reduced to the one ratio
    below that is genuinely an empirical choice, not a symptom of one):
        - frag_max_st / target_min_st (used to be separate hardcoded
          constants 6 and 10): replaced by min_station_count + 1 and
          2 * min_station_count respectively, so they track the pipeline's
          own definition of "enough stations for a credible event" instead
          of drifting independently from it.
        - max_origin_diff_s (hardcoded 10.0 s before a94df95, then
          max_search_dist = 70 s, then pick_match_tolerance on the preloc
          pseudo-TT): now max_origin_dt_s, defaulting to
          REFUSION_MAX_ORIGIN_DT_S = 10 s — the value the bench evidence
          supports (see Args above).
        - min_compat_fraction (used to be a configurable-looking float
          always called with 1.0): removed. cross_moveout_ok() now always
          requires every checked cross pair to be compatible — the
          "fraction" machinery existed for a flexibility nothing ever used.
        - max_rounds (used to be a hardcoded 5): removed from the public
          signature. It was never a real tuning knob — the fusion loop
          already stops as soon as a round performs no fusion — so it is
          now derived locally as len(clusters), the true structural upper
          bound (each round fuses at most one pair, removing one cluster).
    """
    frag_max_st = min_station_count + 1
    target_min_st = 2 * min_station_count
    max_rounds = len(clusters)

    def stations(cluster: List[Phase]) -> set:
        seen = set()
        for p in cluster:
            if p.coord is None:
                continue
            seen.add((p.network, p.station))
        return seen

    def cross_moveout_ok(a: List[Phase], b: List[Phase]) -> Tuple[bool, int, int]:
        """(compatible, n_ok, n_checked) over P-P / S-S cross pairs.

        P-S pairs are exempt (the moveout filter also leaves them unbounded:
        leiden.py documents that a station-pair bound on P-S is too
        restrictive, the valid Δt range depending on the source position
        relative to both stations).

        Every checked pair must satisfy the phase moveout bound:
        dt <= d/vp (P-P) or dt <= d/vs (S-S). STRICT: no slack, no
        fraction. (see design note above: min_compat_fraction used to
        make this a configurable threshold, but every caller passed 1.0, so
        the fraction bookkeeping was complexity with no exercised behavior;
        this now short-circuits on the first incompatible pair instead of
        exhaustively scoring all pairs, which is both simpler and cheaper.)

        Note: an earlier version also vetoed cross pairs whose pseudo-TT
        exceeded max_search_dist ("never linkable in the clustering graph").
        The bench showed this blocks legitimate fusions whose fragment picks
        sit far from the target's picks (a catalog-anchored A event degraded
        to B on close_in_time, sihex2021Bcf6Pa-zKg): the origin-dt bound
        (REFUSION_MAX_ORIGIN_DT_S) already blocks the teleseism-ghost
        fusions (dt = 29-46 s), so the linkability veto is redundant and
        was removed.

        Also requires at least min_pairs_checked cross pairs before deciding
        compatibility. With very few pairs (e.g. a single shared station),
        one coincidentally-compatible pair would otherwise count as 100%
        evidence and fuse two genuinely distinct nearby events, while a
        single noisy pick could otherwise veto a legitimate fusion.
        """
        n_checked = 0
        n_ok = 0
        for pa in a:
            if pa.coord is None:
                continue
            la1, lo1 = pa.coord["latitude"], pa.coord["longitude"]
            for pb in b:
                if pb.coord is None:
                    continue
                la2, lo2 = pb.coord["latitude"], pb.coord["longitude"]
                if pa.is_p() and pb.is_p():
                    v = vp
                elif pa.is_s() and pb.is_s():
                    v = vs
                else:
                    continue
                d = _haversine_km(la1, lo1, la2, lo2)
                dt = abs(float(pa.time) - float(pb.time))
                n_checked += 1
                if dt <= d / v:
                    n_ok += 1
                else:
                    return False, n_ok, n_checked
        if n_checked < min_pairs_checked:
            return False, n_ok, n_checked
        return True, n_ok, n_checked

    n_fused = 0
    for _ in range(max_rounds):
        fused = False
        n_clusters = len(clusters)
        for i in range(n_clusters):
            if fused or len(clusters[i]) < 3:
                continue
            small_stations = stations(clusters[i])
            if len(small_stations) > frag_max_st:
                continue
            small_preloc = prelocs[i]
            if not small_preloc or not small_preloc.get("time"):
                continue
            # Safety: a fragment is made of detector picks; if any pick already
            # belongs to a catalog event, it is not a moveout fragment and is
            # left alone.
            if any(p.event_id for p in clusters[i]):
                continue
            for j in range(n_clusters):
                if j == i or len(clusters[j]) < 2 * len(clusters[i]):
                    continue
                large_stations = stations(clusters[j])
                n_large = len(large_stations)
                if n_large < target_min_st:
                    continue
                if len(small_stations) > station_ratio_max * n_large:
                    continue
                large_preloc = prelocs[j]
                if not large_preloc or not large_preloc.get("time"):
                    continue
                dt = abs(
                    small_preloc["time"].timestamp()
                    - large_preloc["time"].timestamp()
                )
                if dt > max_origin_dt_s:
                    # Origins too far apart in time to be fragments of one
                    # physical event (see Args and REFUSION_MAX_ORIGIN_DT_S).
                    continue
                ok, n_ok, n_pairs = cross_moveout_ok(clusters[i], clusters[j])
                if not ok:
                    continue
                logger.info(
                    f"moveout fragment re-fusion: fusing {len(clusters[i])} picks "
                    f"({len(small_stations)} stations) into {len(clusters[j])} picks "
                    f"({n_large} stations); cross-pair moveout fraction={n_ok / n_pairs:.2f} "
                    f"({n_ok}/{n_pairs}); "
                    f"origin dt={dt:.2f}s"
                )
                clusters[j] = _dedup_picks_prefer_event_id(clusters[j] + clusters[i])
                clusters.pop(i)
                prelocs.pop(i)
                n_fused += 1
                fused = True
                break
        if not fused:
            break
    if n_fused:
        logger.info(f"moveout fragment re-fusion: {n_fused} fusion(s) applied")
    return n_fused


def _dedup_picks_prefer_event_id(picks) -> List[Phase]:
    """De-duplicate picks by physical identity (network, station, phase
    family, time), preferring a pick that carries an event_id over one that
    doesn't when both share that identity. Order of ``picks`` sets which
    duplicate is kept as the non-preferred candidate (first occurrence),
    consistent across every caller.

    Do NOT use set(picks): even though Phase.__hash__ intentionally ignores
    channel/location (see Phase.__hash__ docstring), set() picks an
    arbitrary survivor per hash bucket instead of preferring the pick with
    an event_id, and there is no guarantee the dropped pick was truly
    redundant across e.g. differing agency provenance.
    """
    seen: dict = {}
    for p in picks:
        key = (p.network, p.station, p.phase[0].upper(), p.time.datetime)
        cur = seen.get(key)
        if cur is None or (cur.event_id is None and p.event_id is not None):
            seen[key] = p
    return list(seen.values())


# Upper bound on the picks compared per cluster and phase family by the
# moveout check (stride subsample by time): only bounds the cost.
EVENTID_MERGE_MOVEOUT_MAX_PICKS = 200

MOVEOUT_COMPATIBLE = "compatible"
MOVEOUT_INCOMPATIBLE = "incompatible"
MOVEOUT_UNDETERMINED = "undetermined"

# Ratio dt / (d / v) above which a single moveout violation is severe: the
# delay exceeds twice the inter-station travel time, impossible for one
# wavefront (see EventIdMergeGuard.moveout_verdict).
MOVEOUT_SEVERE_PAIR_RATIO = 2.0


def _moveout_pair_stats(c1: List[Phase], c2: List[Phase], vp: float, vs: float) -> dict:
    """Checked same-family cross-pair moveout statistics between two clusters.

    For each cross pair of picks of the same family (P-P, S-S) recorded at
    stations d km apart (>= 1 km), one wavefront cannot be seen with a delay
    larger than the travel time between the stations: |dt| <= d / v. The
    ratio dt / (d / v) is <= 1 for compatible pairs; violations just above 1
    are marginal (velocity-model mismatch — the bound uses vp/vs while real
    Pg/Sg can be slower — and pick noise), violations far above 1 mean the
    two picks cannot come from a single wavefront (distinct origin times).
    P-S pairs and same-station pairs (< 1 km) are not checked. Each cluster
    is subsampled (stride, by time) to EVENTID_MERGE_MOVEOUT_MAX_PICKS picks
    per family.

    Returns a dict with: ratios (flat numpy array of dt / (d / v) over every
    checked pair), n_ok, n_pairs, n_used1, n_used2 (picks of each cluster
    appearing in at least one checked pair).
    """
    def sample(cluster, family):
        picks = sorted(
            (
                p for p in cluster
                if p.coord is not None and (p.is_p() if family == "P" else p.is_s())
            ),
            key=lambda p: float(p.time),
        )
        step = max(1, math.ceil(len(picks) / EVENTID_MERGE_MOVEOUT_MAX_PICKS))
        return picks[::step]

    ratios = []
    n_ok = n_pairs = n_used1 = n_used2 = 0
    for family, v in (("P", vp), ("S", vs)):
        a, b = sample(c1, family), sample(c2, family)
        if not a or not b:
            continue
        lat_a = np.array([p.coord["latitude"] for p in a])[:, None]
        lon_a = np.array([p.coord["longitude"] for p in a])[:, None]
        lat_b = np.array([p.coord["latitude"] for p in b])[None, :]
        lon_b = np.array([p.coord["longitude"] for p in b])[None, :]
        dist = _haversine_km(lat_a, lon_a, lat_b, lon_b)
        dt = np.abs(
            np.array([float(p.time) for p in a])[:, None]
            - np.array([float(p.time) for p in b])[None, :]
        )
        checked = dist >= 1.0
        n_pairs += int(checked.sum())
        n_ok += int((checked & (dt <= dist / v)).sum())
        n_used1 += int(checked.any(axis=1).sum())
        n_used2 += int(checked.any(axis=0).sum())
        if checked.any():
            ratios.append((dt[checked] / (dist[checked] / v)).ravel())
    return {
        "ratios": np.concatenate(ratios) if ratios else np.array([]),
        "n_ok": n_ok,
        "n_pairs": n_pairs,
        "n_used1": n_used1,
        "n_used2": n_used2,
    }


def clusters_moveout_fraction(
    c1: List[Phase], c2: List[Phase], vp: float, vs: float
) -> Tuple[Optional[float], int, int, int]:
    """Moveout compatibility of two clusters' picks.

    For each cross pair of picks of the same family (P-P, S-S) recorded at
    stations d km apart, one wavefront cannot be seen with a delay larger than
    the travel time between the stations: |dt| <= d / v. Picks of a single
    earthquake satisfy it; two earthquakes with different origin times violate
    it for many pairs. P-S pairs and same-station pairs (< 1 km) are not
    checked. Each cluster is subsampled (stride, by time) to
    EVENTID_MERGE_MOVEOUT_MAX_PICKS picks per family.

    Returns:
        (fraction of compatible pairs or None if no pair, number of pairs,
        picks of c1 in at least one checked pair, same for c2)
    """
    stats = _moveout_pair_stats(c1, c2, vp, vs)
    n_pairs = stats["n_pairs"]
    if not n_pairs:
        return None, 0, stats["n_used1"], stats["n_used2"]
    return stats["n_ok"] / n_pairs, n_pairs, stats["n_used1"], stats["n_used2"]


def clusters_moveout_severity(c1: List[Phase], c2: List[Phase], vp: float, vs: float) -> dict:
    """Severity of the moveout violations between two clusters' picks.

    Companion of clusters_moveout_fraction: where the fraction says HOW MANY
    cross pairs violate the moveout bound, this says HOW BADLY they violate
    it (ratio dt / (d / v) over the bound of 1). Returns a dict with n_pairs,
    n_viol, median_viol, max_viol (None when no violation) and n_gt2 (pairs
    with ratio > 2, i.e. delays more than twice the inter-station travel
    time — impossible for a single wavefront).
    """
    stats = _moveout_pair_stats(c1, c2, vp, vs)
    ratios = stats["ratios"]
    viol = ratios[ratios > 1.0]
    return {
        "n_pairs": stats["n_pairs"],
        "n_viol": int(viol.size),
        "median_viol": float(np.median(viol)) if viol.size else None,
        "max_viol": float(viol.max()) if viol.size else None,
        "n_gt2": int((ratios > 2.0).sum()),
    }


@dataclass
class EventIdMergeGuard:
    """Guard on PyOcto cluster merges driven by a shared event_id only.

    Decision (see ClusterConfig.eventid_merge_* for the parameters):
      - picks moveout-incompatible AND severe (verdict MOVEOUT_INCOMPATIBLE:
        a pair with ratio dt/(d/v) > 2, or a median violating ratio above
        severe_median_ratio): refuse, whatever the prelocation separation.
        Two clusters whose picks cannot come from a single wavefront are
        distinct earthquakes; co-located repeaters are the typical case
        (prelocations close, tt small, but cross-pair delays far exceed
        d/v). Without this veto a single mis-associated catalog pick merges
        two distinct events.
      - picks below min_fraction but only MARGINALLY (verdict degrades to
        MOVEOUT_UNDETERMINED): the violations are within velocity-model
        mismatch and pick noise, the picks remain consistent with one
        wavefront — the prelocation separation decides like any undetermined
        verdict (fragments of one event re-fuse when their prelocations are
        close; e.g. the 2014-07-09 02:45 fragments of sihex2014BP25s02j7Q,
        refused at fraction 0.88-0.94 with median violating ratio 1.02-1.04).
      - otherwise, prelocations close (pseudo travel time <= max_tt_s) or
        missing: merge;
      - prelocations far: merge only if the picks are moveout-compatible
        (verdict MOVEOUT_COMPATIBLE), refuse otherwise.
    """

    max_tt_s: float
    average_velocity: float
    vp: float = 6.0
    vs: float = 3.5
    min_fraction: float = 0.95
    min_picks: int = 3
    severe_median_ratio: float = 1.5

    def moveout_verdict(self, c1: List[Phase], c2: List[Phase]) -> Tuple[str, str]:
        """(verdict, details for the log).

        Below min_fraction, the incompatibility vetoes the merge only when
        it is SEVERE: at least one checked pair with ratio dt/(d/v) > 2
        ( MOVEOUT_SEVERE_PAIR_RATIO, a delay beyond twice the inter-station
        travel time — impossible for a single wavefront) or a median
        violating ratio above severe_median_ratio. Marginal violations
        (ratio just above 1: velocity-model mismatch, pick noise) leave the
        picks consistent with a single wavefront, so the verdict degrades to
        UNDETERMINED and the prelocation separation decides (allowed when
        close, refused when far). Bench evidence in
        ClusterConfig.eventid_merge_moveout_severe_median.
        """
        stats = _moveout_pair_stats(c1, c2, self.vp, self.vs)
        n_pairs = stats["n_pairs"]
        frac = (stats["n_ok"] / n_pairs) if n_pairs else None
        ratios = stats["ratios"]
        viol = ratios[ratios > 1.0]
        n_gt2 = int((ratios > MOVEOUT_SEVERE_PAIR_RATIO).sum())
        med_viol = float(np.median(viol)) if viol.size else None
        if viol.size:
            sev = (
                f"; viol {int(viol.size)}/{n_pairs}"
                f" med={med_viol:.2f}"
                f" max={float(viol.max()):.2f}"
                f" gt2={n_gt2}"
            )
        else:
            sev = f"; viol 0/{n_pairs}"
        details = (
            f"moveout {('n/a' if frac is None else f'{frac:.2f}')} on {n_pairs} pairs, "
            f"{stats['n_used1']}/{stats['n_used2']} checkable picks{sev}"
        )
        if frac is None or min(stats["n_used1"], stats["n_used2"]) < self.min_picks:
            return MOVEOUT_UNDETERMINED, details
        if frac >= self.min_fraction:
            return MOVEOUT_COMPATIBLE, details
        severe = n_gt2 > 0 or (med_viol is not None and med_viol > self.severe_median_ratio)
        if severe:
            return MOVEOUT_INCOMPATIBLE, details
        return MOVEOUT_UNDETERMINED, details + " (marginal)"

    def decide(self, c1, c2, preloc1, preloc2) -> Tuple[bool, str]:
        """(merge allowed, details for the log).

        The moveout verdict is computed for every event-id-only merge and is
        decisive when INCOMPATIBLE (see the class docstring); otherwise the
        prelocation pseudo-TT decides as before. A missing prelocation keeps
        the historical always-merge shortcut.
        """
        sep = preloc_pseudo_tt(preloc1, preloc2, self.average_velocity)
        if sep is None:
            return True, "no prelocation"
        dist_km, dt_s, tt_s = sep
        details = f"preloc dist: {dist_km:.1f} km, dt: {dt_s:.1f} s, tt: {tt_s:.1f} s"
        verdict, moveout = self.moveout_verdict(c1, c2)
        details += f"; {moveout}: {verdict}"
        if verdict == MOVEOUT_INCOMPATIBLE:
            return False, details + f" (max {self.max_tt_s} s)"
        if tt_s <= self.max_tt_s:
            return True, details
        return verdict == MOVEOUT_COMPATIBLE, details + f" (max {self.max_tt_s} s)"


def eventid_merge_guard_from(myclust) -> Optional[EventIdMergeGuard]:
    """EventIdMergeGuard configured from a Clusterize, None when disabled."""
    max_tt_s = getattr(myclust, "eventid_merge_max_tt_s", None)
    if max_tt_s is None:
        return None
    return EventIdMergeGuard(
        max_tt_s=max_tt_s,
        average_velocity=myclust.average_velocity,
        vp=myclust.eventid_merge_moveout_vp,
        vs=myclust.eventid_merge_moveout_vs,
        min_fraction=myclust.eventid_merge_moveout_min_fraction,
        min_picks=myclust.eventid_merge_moveout_min_picks,
        severe_median_ratio=getattr(
            myclust, "eventid_merge_moveout_severe_median", 1.5
        ),
    )


def cluster_merge(
    clusters: List[List[Phase]],
    preloc,
    min_com_phases: int,
    eventid_shared_min_picks_per_cluster: Optional[int] = None,
    eventid_shared_min_distinct_ids: int = 2,
    guard: Optional[EventIdMergeGuard] = None,
) -> Tuple[List[List[Phase]], List]:
    """
    Iteratively merges clusters with shared phases or event IDs
    until no more merges are possible.

    Args:
        clusters (List[List[Phase]]): List of clusters to be merged.
        preloc: Preliminary localization data associated with clusters.
        min_com_phases (int): Minimum number of common phases required for merging clusters.
        guard: EventIdMergeGuard applied to merges driven by a shared event_id
            only (None = disabled, see cluster_merge_one_pass).

    Returns:
        Tuple: Merged clusters and updated preliminary localization data.
    """
    while True:
        clusters, preloc, merge_count = cluster_merge_one_pass(
            clusters,
            preloc,
            min_com_phases,
            eventid_shared_min_picks_per_cluster=eventid_shared_min_picks_per_cluster,
            eventid_shared_min_distinct_ids=eventid_shared_min_distinct_ids,
            guard=guard,
        )
        if merge_count == 0:
            break
    return clusters, preloc


def cluster_merge_one_pass(
    clusters: List[List[Phase]],
    preloc: List,
    min_com_phases: int,
    eventid_shared_min_picks_per_cluster: Optional[int] = None,
    eventid_shared_min_distinct_ids: int = 2,
    guard: Optional[EventIdMergeGuard] = None,
) -> Tuple[List[List[Phase]], List, int]:
    """
    Perform one pass of cluster merging based on shared picks or event IDs.

    Args:
        clusters: List of clusters (each cluster is a list of Phase objects).
        preloc: List of prelocation data corresponding to clusters.
        min_com_phases: Minimum number of shared phases for merging.
        guard: EventIdMergeGuard deciding merges driven by a shared event_id
            only (fewer than min_com_phases common picks): refused when the two
            PyOcto prelocations are far apart, unless the picks are
            moveout-compatible. None = disabled (always merge).

    Returns:
        Tuple: Updated clusters, updated preloc, and count of merges performed.
    """
    logger.info(f"pyocto cluster_merge(): working on {len(clusters)} clusters")

    merge_count = 0
    to_be_merged = []

    # Identify clusters to merge
    for c1_idx, c2_idx in combinations(range(len(clusters)), 2):
        c1, c2 = clusters[c1_idx], clusters[c2_idx]
        # Count common elements (shared picks)
        common_count = sum((Counter(c1) & Counter(c2)).values())

        # Check if clusters share event IDs
        eventid_shared = cluster_share_eventid(
            c1,
            c2,
            shared_threshold=min_com_phases,
            min_picks_per_cluster=eventid_shared_min_picks_per_cluster,
            min_distinct_event_ids=eventid_shared_min_distinct_ids,
        )

        if common_count >= min_com_phases or eventid_shared:
            # A merge driven by a shared event_id alone can join two distinct
            # earthquakes (one mis-associated catalog pick is enough).
            details = ""
            if common_count < min_com_phases and guard is not None:
                allowed, why = guard.decide(c1, c2, preloc[c1_idx], preloc[c2_idx])
                if not allowed:
                    logger.info(f"Refused event-ID merge: picks shared: {common_count}, {why}")
                    continue
                details = f", {why}"
            logger.info(
                f"Merging clusters: picks shared: {common_count}, event ID shared: {eventid_shared}"
                f"{details}"
            )
            to_be_merged.append((c1_idx, c2_idx))

    # Merge identified clusters
    merged_indices = set()
    for c1_idx, c2_idx in to_be_merged:
        if c1_idx in merged_indices or c2_idx in merged_indices:
            continue

        # Merge the clusters
        c1, c2 = clusters[c1_idx], clusters[c2_idx]
        clusters[c1_idx] = _dedup_picks_prefer_event_id(chain(c1, c2))

        # Update prelocation data
        preloc_c1 = preloc[c1_idx]
        preloc_c2 = preloc[c2_idx]
        preloc[c1_idx] = preloc_c1 if len(c1) > len(c2) else preloc_c2

        # Mark the second cluster as merged
        merged_indices.add(c2_idx)

        merge_count += 1

    # Remove merged clusters from the list
    clusters = [clusters[i] for i in range(len(clusters)) if i not in merged_indices]
    preloc = [preloc[i] for i in range(len(preloc)) if i not in merged_indices]

    return clusters, preloc, merge_count


def _merge_split_pieces(
    clusters: List[List[Phase]],
    prelocs: List[dict],
    origins: List[int],
    secondary: List[int],
    reassociate,
) -> Tuple[List[List[Phase]], List[dict]]:
    """(clusters, prelocs) after a local split, index-aligned again.

    ``prelocs`` is aligned with the clusters given to
    aggregate_and_split_by_event_id, ``origins`` maps each of its output
    clusters to that input. A non-secondary piece (the dominant event of a
    split, or an unsplit cluster) keeps the prelocation of its input cluster.
    The secondary pieces have none: ``reassociate(pieces)`` runs them through
    PyOcto again and returns the events found with their own prelocations,
    appended after the kept clusters. A secondary piece where PyOcto finds
    no event yields no cluster, as any PyOcto input would.
    """
    sec = set(secondary)
    kept_clusters = [c for k, c in enumerate(clusters) if k not in sec]
    kept_prelocs = [prelocs[origins[k]] for k in range(len(clusters)) if k not in sec]
    new_clusters, new_prelocs = reassociate([clusters[k] for k in secondary])
    if len(new_clusters) != len(new_prelocs):
        raise ValueError(
            f"re-association returned {len(new_clusters)} clusters "
            f"for {len(new_prelocs)} prelocations"
        )
    return kept_clusters + list(new_clusters), kept_prelocs + list(new_prelocs)


def _station_phase(p: Phase) -> tuple:
    """(network, station, phase family) of a pick."""
    return (p.network, p.station, p.phase[0].upper() if p.phase else "")


def _split_cluster_by_event_id(
    cluster: List[Phase],
    conflicts: Dict[str, set],
    tag: str,
) -> Tuple[List[Phase], List[Phase]]:
    """Split a conflicting cluster into (dominant, remainder).

    ``conflicts`` maps each agency to its event_ids in conflict. The dominant
    event_id is the conflicting one with the most picks (tie: earliest first
    pick). The event_ids of its agency are the references: that agency says
    they are distinct events. The dominant keeps its own picks, the other
    references go to the remainder (which may still conflict: the caller
    splits it again).

    Every other pick (no event_id, or an event_id of another agency, in
    conflict or not) follows the reference event it fits best. The conflicts
    seen on the Rittershoffen 2013 swarm are multiplets: same place,
    0.15-6.5 s apart, the shift between two events constant over their shared
    stations. So a pick goes to the reference event whose own pick at the
    same station and phase is closest in time; the picks of one other-agency
    event_id move together, by majority of their nearest events. A pick (or
    event_id) with no reference at its stations stays with the dominant,
    where PyOcto put it: sent to the remainder, such picks (far stations
    accepted at a large tolerance) made D/E events on the close_in_time bench.

    Returns ``(dominant, remainder)``; the remainder may be empty.
    """
    conflicting = set().union(*conflicts.values())
    counts = Counter(p.event_id for p in cluster if p.event_id in conflicting)
    if not counts:
        raise ValueError(f"{tag} split with no conflicting event_id")

    def rank(eid):
        first = min(float(p.time) for p in cluster if p.event_id == eid)
        return (counts[eid], -first)

    best_eid = max(counts, key=rank)
    ref_ids = next(ids for ids in conflicts.values() if best_eid in ids)

    # reference time of each reference event at each station/phase
    ref: Dict[tuple, Dict[str, float]] = defaultdict(dict)
    for p in cluster:
        if p.event_id in ref_ids:
            key = _station_phase(p)
            t = float(p.time)
            if p.event_id not in ref[key] or t < ref[key][p.event_id]:
                ref[key][p.event_id] = t

    def nearest(p) -> Optional[str]:
        refs = ref.get(_station_phase(p))
        if not refs:
            return None
        return min(refs, key=lambda eid: abs(float(p.time) - refs[eid]))

    to_dominant = set()
    groups: Dict[Optional[str], List[Phase]] = defaultdict(list)
    for p in cluster:
        if p.event_id not in ref_ids:
            groups[p.event_id].append(p)
    for eid, group in groups.items():
        if eid is None or eid == "":
            to_dominant.update(id(p) for p in group if nearest(p) in (best_eid, None))
            continue
        votes = Counter(nearest(p) for p in group)
        votes.pop(None, None)
        if not votes or votes.most_common(1)[0][0] == best_eid:
            to_dominant.update(id(p) for p in group)

    dominant = [p for p in cluster if p.event_id == best_eid or id(p) in to_dominant]
    dominant_ids = {id(p) for p in dominant}
    remainder = [p for p in cluster if id(p) not in dominant_ids]
    logger.info(
        f"{tag} split by event_id: dominant {best_eid.split('/')[-1]} "
        f"({counts[best_eid]} catalogue + {len(dominant) - counts[best_eid]} other picks), "
        f"remainder {len(remainder)} pick(s) "
        f"(event_ids: {sorted(e.split('/')[-1] for e in set(p.event_id for p in remainder if p.event_id))})"
    )
    return dominant, remainder


def aggregate_pick_to_cluster_with_common_event_id(
    clusters: List[List[Phase]],
    picks: List[Phase],
    pick_count_threshold: int = 3,
    pick_match_tolerance: Optional[float] = None,
    split_clusters_local: bool = False,
) -> List[List[Phase]]:
    """
    Aggregates picks into clusters based on common event IDs.
    This function iterates through a list of clusters and adds picks to clusters
    if the event ID of the pick is common within the cluster. A pick is added to
    a cluster if its event ID appears more than pick_count_threshold times in the cluster
    to avoid adding picks if a cluster is contaminated with few picks from other events.

    Each event_id has a single owner cluster: the one holding the most picks of
    that event_id (ties: the largest cluster). Only the owner aggregates the
    remaining picks of the event_id, and picks it takes from another cluster
    are moved, not copied: a pick never belongs to two clusters. Otherwise a
    small cluster with just over pick_count_threshold picks of an event_id
    would copy all the picks of that event_id, including those of the large
    cluster that really holds the event, and both clusters would be localized.

    Args:
        clusters (List[List[Phase]]):
            A list of clusters, where each cluster is a list of Phase objects.
            picks (List[Phase]): A list of Phase objects to be aggregated into clusters.
        pick_count_threshold (int, optional):
            The threshold for the number of picks with the same event ID in a cluster. Defaults to 5.
        split_clusters_local (bool, optional):
            If True, a same-agency conflict inside one cluster splits that
            cluster (see aggregate_and_split_by_event_id) instead of raising
            MultipleEventIDsWithSameAgencyError, which rejects the whole
            tolerance attempt for the window. Defaults to False (raise).

    Returns:
        List[List[Phase]]: The updated list of clusters with aggregated picks.
    """
    result, _origins, _secondary = aggregate_and_split_by_event_id(
        clusters, picks, pick_count_threshold, pick_match_tolerance,
        split_clusters_local=split_clusters_local,
    )
    return result


def aggregate_and_split_by_event_id(
    clusters: List[List[Phase]],
    picks: List[Phase],
    pick_count_threshold: int = 3,
    pick_match_tolerance: Optional[float] = None,
    split_clusters_local: bool = False,
) -> Tuple[List[List[Phase]], List[int], List[int]]:
    """aggregate_pick_to_cluster_with_common_event_id, with the bookkeeping a
    local split needs.

    With split_clusters_local, a cluster holding several event_ids of one
    agency is split (_split_cluster_by_event_id): the dominant event keeps
    the place and the prelocation of the input cluster; the remainder is
    checked again, and split again while it still conflicts. Every piece then
    goes through the usual aggregation, as the input cluster would have.

    Returns ``(clusters, origins, secondary)``:
      - origins[k]: index in the input ``clusters`` of the cluster output k
        comes from, so the caller keeps its prelocations aligned;
      - secondary: indices of the output pieces that are not the dominant
        event of their input cluster (all pieces cut from a remainder); they
        have no prelocation of their own and the caller re-associates them.
    Without a split, origins is range(len(clusters)) and secondary is empty.
    """
    tol_label = (
        f"tolerance={pick_match_tolerance:.2f}"
        if pick_match_tolerance is not None
        else "tolerance=?"
    )
    logger.info(
        f"aggregate_pick_to_cluster_with_common_event_id() [{tol_label}]: "
        f"{len(clusters)} clusters"
    )
    # Owner cluster of each event_id (see docstring), from the clusters as PyOcto
    # left them: aggregation below must not change who the owner is. Indices
    # are input indices; every piece of a split input cluster keeps its index.
    owner_of_event_id: Dict[str, int] = {}
    owner_rank: Dict[str, tuple] = {}
    for idx, cl in enumerate(clusters):
        for eid, count in Counter(p.event_id for p in cl if p.event_id).items():
            rank = (count, len(cl))
            if count > pick_count_threshold and rank > owner_rank.get(eid, (0, 0)):
                owner_of_event_id[eid] = idx
                owner_rank[eid] = rank

    result: List[List[Phase]] = []
    origins: List[int] = []
    secondary: List[int] = []
    for cluster_idx, input_cluster in enumerate(clusters):
        # Pieces still to check for this input cluster: (picks, is_secondary).
        # Without a split there is exactly one piece, the input cluster itself.
        pending: List[Tuple[List[Phase], bool]] = [(input_cluster, False)]
        while pending:
            cluster, is_secondary = pending.pop(0)
            # Note: cluster_idx here indexes `clusters` (PyOcto's output, aggregated
            # picks already merged in) — a different indexing than the input_cluster#i
            # used in dbclust2pyocto()'s "events found" log (PyOcto's input, before
            # splitting/merging). Do not assume the two indices refer to the same cluster.
            tag = f"[{tol_label}, output_cluster#{cluster_idx}{'+' if is_secondary else ''}]"
            # Count the occurrences of event_id in the cluster
            event_id_counts = Counter([p.event_id for p in cluster if p.event_id])
            if event_id_counts:
                counts_str = ", ".join(
                    f"{eid.split('/')[-1]}({count} picks "
                    + (
                        "> threshold, will aggregate"
                        if count > pick_count_threshold and owner_of_event_id.get(eid) == cluster_idx
                        else f"> threshold but owned by cluster#{owner_of_event_id.get(eid)}, kept as is"
                        if count > pick_count_threshold
                        else f"<= threshold({pick_count_threshold}), skipped"
                    )
                    + ")"
                    for eid, count in event_id_counts.most_common()
                )
                logger.info(f"{tag} Cluster has picks from known event(s): {counts_str}")

            # count the number of agency in each event_id in event_id_counts
            # (only for event_ids that actually exceed the threshold and are
            # therefore candidates for aggregation — otherwise a benign trace of
            # picks from an unrelated event_id below the threshold would wrongly
            # trigger a MultipleEventIDsWithSameAgencyError)
            event_id_agency = {}
            for p in picks:
                if p.event_id in event_id_counts and event_id_counts[p.event_id] > pick_count_threshold:
                    if p.event_id not in event_id_agency:
                        event_id_agency[p.event_id] = set()
                    event_id_agency[p.event_id].add(p.agency)

            # Invert the mapping to find agencies associated with multiple event_ids
            agency_event_map = {}
            for event_id, agencies in event_id_agency.items():
                for agency in agencies:
                    if agency not in agency_event_map:
                        agency_event_map[agency] = set()
                    agency_event_map[agency].add(event_id)
            if agency_event_map:
                logger.info(f"{tag} agency_event_map: {agency_event_map}")

            # Detect agencies associated with multiple event_ids
            duplicate_agency_event_ids = {
                agency: event_ids
                for agency, event_ids in agency_event_map.items()
                if len(event_ids) > 1
            }

            if duplicate_agency_event_ids:
                if not split_clusters_local:
                    logger.warning(
                        f"{tag} UNRESOLVED: {sum(len(v) for v in duplicate_agency_event_ids.values())} "
                        f"event_id(s) from the same agency still share this cluster after "
                        f"aggregation — {duplicate_agency_event_ids}. This tolerance attempt "
                        f"will be rejected for the whole window."
                    )
                    raise MultipleEventIDsWithSameAgencyError(duplicate_agency_event_ids)
                # Local split: each piece holds fewer conflicting event_ids than
                # this one, so the loop ends. The dominant piece inherits the
                # secondary flag (a dominant cut from a remainder is secondary).
                dominant, remainder = _split_cluster_by_event_id(
                    cluster, duplicate_agency_event_ids, tag
                )
                pending.insert(0, (dominant, is_secondary))
                if remainder:
                    pending.insert(1, (remainder, True))
                continue
            elif event_id_agency:
                logger.info(
                    f"{tag} RESOLVED: {len(event_id_agency)} known event_id(s) aggregated "
                    f"into this cluster with no same-agency conflict."
                )

            # Event_ids this cluster owns (and may aggregate): above the threshold
            # here AND not held in larger number by another cluster.
            owned_event_ids = {
                eid
                for eid, count in event_id_counts.items()
                if count > pick_count_threshold and owner_of_event_id.get(eid) == cluster_idx
            }
            if owned_event_ids:
                # Partition picks into those added to cluster and those remaining.
                # Exclude picks already in the cluster up front so extend() below
                # cannot introduce duplicates (picks_to_add is drawn from the full
                # `picks` pool, which includes picks already assigned to clusters).
                existing_ids = set(id(p) for p in cluster)
                picks_to_add = [
                    p
                    for p in picks
                    if p.event_id in owned_event_ids and id(p) not in existing_ids
                ]
                cluster.extend(picks_to_add)
                added = set(id(p) for p in picks_to_add)
                picks = [p for p in picks if id(p) not in added]
                # Move, do not copy: drop the aggregated picks from every other
                # live cluster — the input clusters, the pieces already emitted
                # and the pieces still pending (a split piece is a new list,
                # absent from `clusters`).
                n_moved = 0
                seen = {id(cluster)}
                others = list(clusters) + result + [c for c, _ in pending]
                for other in others:
                    if id(other) in seen:
                        continue
                    seen.add(id(other))
                    kept = [p for p in other if id(p) not in added]
                    n_moved += len(other) - len(kept)
                    other[:] = kept
                if n_moved:
                    logger.info(f"{tag} {n_moved} aggregated pick(s) moved from other cluster(s).")

            result.append(cluster)
            origins.append(cluster_idx)
            if is_secondary:
                secondary.append(len(result) - 1)

    return result, origins, secondary


def _filter_by_min_ps_ratio(
    clusters: List[List[Phase]],
    prelocs: List[dict],
    min_ps_ratio: float,
    cluster_num: int = -1,
) -> Tuple[List[List[Phase]], List[dict], int]:
    """Keep the PyOcto events whose ratio of P+S stations reaches min_ps_ratio.

    ``clusters`` and ``prelocs`` are index-aligned (one entry per PyOcto
    event) and are filtered with the same mask, so the returned prelocs stay
    aligned with the returned clusters.

    Returns:
        (kept clusters, kept prelocs, number of picks in rejected clusters)
    """
    if len(clusters) != len(prelocs):
        raise ValueError(
            f"clusters ({len(clusters)}) and prelocs ({len(prelocs)}) are not aligned"
        )
    kept_clusters, kept_prelocs, n_filtered = [], [], 0
    for c, pre in zip(clusters, prelocs):
        station_phases = defaultdict(set)
        for p in c:
            if not p.phase:
                continue
            station_code = f"{p.network}.{p.station}"
            if p.is_p():
                station_phases[station_code].add("P")
            elif p.is_s():
                station_phases[station_code].add("S")
        total_stations = len(station_phases)
        stations_with_both = sum(
            1 for phases in station_phases.values() if "P" in phases and "S" in phases
        )
        ps_ratio = stations_with_both / total_stations if total_stations > 0 else 0.0
        if ps_ratio >= min_ps_ratio:
            kept_clusters.append(c)
            kept_prelocs.append(pre)
        else:
            n_filtered += len(c)
            logger.info(
                f"PyOcto cluster#{cluster_num} filtered: ps_ratio"
                f" {stations_with_both}/{total_stations} stations with P+S"
                f" = {ps_ratio:.2f} < {min_ps_ratio}"
            )
    return kept_clusters, kept_prelocs, n_filtered


def get_events_list(
    events: pd.DataFrame,
    assignments: pd.DataFrame,
    stations: pd.DataFrame,
    model_name_used: str,
) -> List[dict]:
    """Get info on events and picks to populate an event quakeml

    Args:
        events (pd.DataFrame): Dataframe with events
        assignments (pd.DataFrame): Dataframe with picks corresponding to events
        stations (pd.DataFrame): Dataframe with stations coordinates
        model_name (str): model name used by PyOcto to get preliminary location

    Returns:
        List[dict]: simple dict with events information

    The prelocation files keep the full SEED id of each pick (assignments'
    seed_id column, see get_picks_from_cluster), not the NET.STA id PyOcto
    worked with: make_preloc_origin() rebuilds the pick waveform ids from it
    and merges picks with coords on it, so coords are listed per SEED id.
    """
    picks_col_names = ["station", "phase", "time", "residual"]
    coords_col_names = ["id", "latitude", "longitude", "elevation"]
    if "seed_id" in assignments.columns:
        seed_coords = (
            assignments[["seed_id", "station"]]
            .drop_duplicates(subset="seed_id")
            .merge(stations[coords_col_names], left_on="station", right_on="id")
        )
        coords = seed_coords[
            ["seed_id", "latitude", "longitude", "elevation"]
        ].values.tolist()
        pick_columns = ["seed_id", "phase", "time", "residual"]
    else:
        coords = stations[coords_col_names].values.tolist()
        pick_columns = picks_col_names

    hypocenters = []
    for index, row in events.iterrows():
        event_idx = row["idx"]
        picks = assignments[assignments["event_idx"] == event_idx]
        picks = picks[pick_columns].values.tolist()

        hypo = {
            "time": row["time"],
            "latitude": row["latitude"],
            "longitude": row["longitude"],
            "depth_m": row["depth"] * 1000.0,
            "phase_count": row["picks"],
            "model_name_used": model_name_used,
            "picks_col_names": picks_col_names,
            "phases": picks,
            "coords_col_names": coords_col_names,
            "coords": coords,
        }
        hypocenters.append(hypo)
    return hypocenters


def get_clusters_from_assignment(
    cluster: List[Phase], picks: pd.DataFrame, events: pd.DataFrame, assignments: pd.DataFrame
) -> List[List[Phase]]:
    """
    Returns a list of clusters (Phase objects) from PyOcto assignment results.

    Args:
        cluster: Original list of Phase objects for this cluster.
        picks: Filtered picks DataFrame (may have fewer rows than cluster if stations
               were filtered by max_lat_range/max_lon_range). Must have a '_cluster_idx'
               column mapping each row back to its position in cluster.
        events: DataFrame of events found by PyOcto.
        assignments: DataFrame mapping event indices to pick indices (into picks).
    """
    result = []
    for _, row in events.iterrows():
        event_idx = row["idx"]
        df_indices = assignments[assignments["event_idx"] == event_idx]["pick_idx"].to_list()
        cluster_indices = picks.loc[df_indices, "_cluster_idx"].tolist()
        result.append([cluster[j] for j in cluster_indices])
    return result


def _haversine_km(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """Great-circle distance in km between two lat/lon points."""
    R = 6371.0
    lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = np.sin(dlat / 2) ** 2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon / 2) ** 2
    # Clip before sqrt/arcsin: floating-point rounding can push `a` a hair
    # above 1.0 for near-antipodal or identical points, which would make
    # arcsin raise.
    return 2 * R * np.arcsin(np.sqrt(np.clip(a, 0.0, 1.0)))


def _ps_pair_confidence(p_pick: Phase, s_pick: Phase) -> Optional[str]:
    """Classify a same-station P/S pairing as "hard", "soft", or None (not a pair).

    See filter_incoherent_ps_pairs docstring for the decision matrix.
    """
    same_agency = p_pick.agency is not None and p_pick.agency == s_pick.agency
    if p_pick.event_id and s_pick.event_id:
        if p_pick.event_id == s_pick.event_id:
            return "hard"
        if same_agency:
            # Same agency split them into distinct events: not a pair.
            return None
        return "soft"
    return "soft"


def _ps_geometry_mismatch(
    p_pick: Phase, s_pick: Phase, event_lat: float, event_lon: float,
    zlim: Tuple[float, float], sp_inv: float,
    epi_err_km: float, vel_err: float, pick_err_s: float,
) -> Optional[Tuple[float, float, float, float]]:
    """Return (sp_observed, sp_expected_min, sp_expected_max, epi_km) if the
    pair is geometrically incompatible with an epicenter at
    (event_lat, event_lon), else None.

    PyOcto depths are poorly constrained, so the origin depth is not trusted:
    the expected S-P delay is the interval spanned by every source depth in
    `zlim` (km). That interval is then widened by an explicit error budget,
    each term covering one error source:
      - `epi_err_km`: PyOcto epicenter error, shifts the epicentral distance;
      - `vel_err`: relative error on the S-P slowness (Vp/Vs uncertainty);
      - `pick_err_s`: absolute S-P picking error, dominant in the near field
        where the S-P delay is short.
    The pair is only flagged when no admissible source can explain the
    observed delay.
    """
    epi_km = _haversine_km(
        p_pick.coord["latitude"], p_pick.coord["longitude"], event_lat, event_lon,
    )
    # Station elevation (m, above sea level) adds to the vertical path.
    elevation_km = (p_pick.coord.get("elevation") or 0.0) / 1000.0
    z_shallow = max(min(zlim) + elevation_km, 0.0)
    z_deep = max(max(zlim) + elevation_km, 0.0)
    dist_min = float(np.hypot(max(epi_km - epi_err_km, 0.0), z_shallow))
    dist_max = float(np.hypot(epi_km + epi_err_km, z_deep))
    sp_expected_min = max(dist_min * sp_inv * (1 - vel_err) - pick_err_s, 0.0)
    sp_expected_max = dist_max * sp_inv * (1 + vel_err) + pick_err_s
    sp_observed = s_pick.time - p_pick.time

    mismatch = sp_observed > sp_expected_max or sp_observed < sp_expected_min
    return (
        (sp_observed, sp_expected_min, sp_expected_max, epi_km) if mismatch else None
    )


def filter_incoherent_ps_pairs(
    cluster_phases: List[Phase],
    event_lat: float,
    event_lon: float,
    zlim: Tuple[float, float],
    vp: float,
    vs: float,
    epi_err_km: float = 10.0,
    vel_err: float = 0.15,
    pick_err_hard: float = 0.5,
    pick_err_soft: float = 1.0,
    external_candidates: Optional[List[Phase]] = None,
    keep_manual: bool = True,
    protected_event_ids: Optional[set] = None,
) -> Tuple[List[Phase], List[Phase]]:
    """Drop same-station P/S picks whose local S-P delay is incompatible with
    the station's distance to a PyOcto event origin.

    A same-station P and S pair observed close together in time constrains the
    source distance via the S-P delay (dist ~= (t_S - t_P) / (1/vs - 1/vp)).
    If PyOcto assigns both picks to an origin far enough that the implied
    travel-time difference cannot match the observed S-P delay, at least one
    of the two picks does not belong to this origin. Only the origin's
    epicenter is used: its depth is replaced by the admissible `zlim` (km)
    range, since PyOcto depths are unreliable (see _ps_geometry_mismatch).

    The expected S-P interval is widened by an error budget (`epi_err_km`,
    `vel_err`, and a picking error chosen by pairing confidence).

    Confidence in the pairing depends on event_id/agency provenance:
      - same non-null event_id on both picks: catalog-confirmed pair -> hard
        rule, picking error `pick_err_hard`.
      - different non-null event_id from the *same* agency: the agency itself
        distinguished two events -> not a real pair, each pick is judged on
        its own (no S-P coherence check applied).
      - different non-null event_id from different agencies, or either pick
        missing an event_id (automatic picks): unconfirmed pairing -> soft
        rule, larger picking error `pick_err_soft`.
    On a mismatch both picks are dropped: which of the two is the foreign
    one cannot be determined from the pair alone. PyOcto assigns at most
    one P and one S per station (NET.STA) to an event, so a station never
    holds an alternative coherent pair here. Keeping only the pick with the
    smaller PyOcto residual was measured and rejected: the two picks of a
    dropped pair almost always end up together (same event, another event
    or none), so keeping one would mostly keep foreign picks.

    `external_candidates` covers the case where PyOcto assigned only one of
    a same-station P/S pair to this origin (the other stayed unassigned or
    went to a different origin) — the exact failure mode that let a foreign
    P slip into a distant origin while its incompatible S was left out. This
    check is restricted to the hard-confidence case (shared catalog event_id):
    an external candidate was never grouped with the assigned pick by
    Leiden/PyOcto, so "same station, opposite phase" alone is too weak a
    signal in a large pool — an unrelated pick from another event can sit at
    that station by coincidence. Only a shared event_id proves the two picks
    are really a pair; on a mismatch the *assigned* pick alone is dropped
    (the external candidate was never claimed by this origin, so there is
    nothing else to drop from it here), unless `keep_manual` is set and
    either pick is manual: human-validated catalog picks are then kept (they
    are evidence of a real catalog event, and the mismatch may only reflect
    a wrong PyOcto assignment — 2026-12-23, ISTerre2017wmmfkh). When
    `protected_event_ids` is provided, the keep applies only to those rare
    event_ids ("last evidence" guard); manual picks of well-covered event_ids
    keep the historical drop.

    Returns (kept, dropped) — `kept`/`dropped` only ever contain picks from
    `cluster_phases`, never from `external_candidates`.
    """
    if vp <= 0 or vs <= 0:
        return cluster_phases, []

    sp_inv = 1.0 / vs - 1.0 / vp
    by_station: Dict[str, List[Phase]] = defaultdict(list)
    for p in cluster_phases:
        by_station[f"{p.network}.{p.station}"].append(p)

    dropped_ids = set()

    # --- Pass 1: pairs where both P and S were assigned to this origin ---
    for station_code, station_phases in by_station.items():
        p_picks = [p for p in station_phases if p.is_p()]
        s_picks = [p for p in station_phases if p.is_s()]
        if not p_picks or not s_picks:
            continue

        for p_pick in p_picks:
            for s_pick in s_picks:
                if s_pick.time <= p_pick.time:
                    continue

                confidence = _ps_pair_confidence(p_pick, s_pick)
                if confidence is None:
                    continue

                mismatch = _ps_geometry_mismatch(
                    p_pick, s_pick, event_lat, event_lon, zlim,
                    sp_inv, epi_err_km, vel_err,
                    pick_err_hard if confidence == "hard" else pick_err_soft,
                )
                if mismatch is None:
                    continue
                sp_observed, sp_min, sp_max, epi_km = mismatch
                logger.info(
                    f"P-S coherence ({confidence}): {station_code} S-P observed="
                    f"{sp_observed:.2f}s, expected {sp_min:.2f}-{sp_max:.2f}s at "
                    f"epi {epi_km:.0f}km (event_id={p_pick.event_id}) -> "
                    "dropping both picks."
                )
                dropped_ids.add(id(p_pick))
                dropped_ids.add(id(s_pick))

    # --- Pass 2: picks assigned alone, checked against an external same-station
    # candidate of the opposite phase (unassigned, or assigned elsewhere).
    #
    # Restricted to the "hard" case (same catalog event_id) only: unlike Pass 1,
    # an external candidate was never grouped with this pick by Leiden/PyOcto,
    # so "same station, opposite phase" alone is a much weaker signal — in a
    # large cluster pool, an unrelated S from another event can coincidentally
    # sit near a valid P at that station. Only a shared event_id is strong
    # enough evidence that the two picks are really a pair; without it we
    # cannot tell a real match from a coincidental neighbor, so no pick is
    # dropped on the "soft" confidence level here.
    if external_candidates:
        ext_by_station: Dict[str, List[Phase]] = defaultdict(list)
        for p in external_candidates:
            ext_by_station[f"{p.network}.{p.station}"].append(p)

        for station_code, station_phases in by_station.items():
            candidates = ext_by_station.get(station_code)
            if not candidates:
                continue
            for pick in station_phases:
                if id(pick) in dropped_ids or not pick.event_id:
                    continue
                for ext_pick in candidates:
                    if ext_pick.event_id != pick.event_id:
                        continue
                    if pick.is_p() and ext_pick.is_s():
                        p_pick, s_pick = pick, ext_pick
                    elif pick.is_s() and ext_pick.is_p():
                        p_pick, s_pick = ext_pick, pick
                    else:
                        continue
                    if s_pick.time <= p_pick.time:
                        continue

                    mismatch = _ps_geometry_mismatch(
                        p_pick, s_pick, event_lat, event_lon, zlim,
                        sp_inv, epi_err_km, vel_err, pick_err_hard,
                    )
                    if mismatch is None:
                        continue
                    sp_observed, sp_min, sp_max, epi_km = mismatch
                    manual = keep_manual and (
                        pick.evaluation == "manual"
                        or ext_pick.evaluation == "manual"
                    )
                    if manual and protected_event_ids is not None:
                        # "Last evidence" guard: only rare event_ids are
                        # protected; well-covered ones keep the historical drop.
                        manual = pick.event_id in protected_event_ids
                    logger.info(
                        f"P-S coherence (hard, external): {station_code} "
                        f"S-P observed={sp_observed:.2f}s, expected "
                        f"{sp_min:.2f}-{sp_max:.2f}s at epi {epi_km:.0f}km "
                        f"(event_id={pick.event_id}) -> "
                        + (
                            "manual catalog pick kept (not dropped)."
                            if manual
                            else "dropping assigned pick."
                        )
                    )
                    if not manual:
                        dropped_ids.add(id(pick))
                    break

    kept, dropped = [], []
    for p in cluster_phases:
        if id(p) in dropped_ids:
            dropped.append(p)
        else:
            kept.append(p)
    return kept, dropped


def filter_cross_event_ps_picks(
    clusters: List[List[Phase]],
    prelocs: List[dict],
    all_picks: List[Phase],
    zlim: Tuple[float, float],
    vp: float,
    vs: float,
    epi_err_km: float = 10.0,
    vel_err: float = 0.15,
    pick_err_hard: float = 0.5,
    pick_err_soft: float = 1.0,
    severity_factor: float = 0.5,
    skip_same_event_id: bool = True,
    skip_require_dominant_anchor: bool = True,
) -> int:
    """Drop S picks that a same-station earlier P proves foreign to their
    cluster (cross-event P-S coherence, "S too early" direction only).

    PyOcto assigns at most one P and one S per station and per event, so a
    same-station pair split across two events is never checked by
    filter_incoherent_ps_pairs (which only sees one event's picks plus
    unassigned external candidates, hard confidence only). That blind spot
    let a teleseism-train origin steal the S picks of real local events
    whose P picks went to another event (2022-07-24 window: the ghost
    cluster held the MT.SZB / FR.JAUF / FR.ISO / XX.VRNN S picks while
    their P picks belonged to the south-Alpine event or stayed unassigned).

    Rule: for an S pick p of cluster i (preloc available) and a same-station
    P pick q NOT in cluster i (another cluster or unassigned) with
    t_q < t_p (causal), compute the S-P geometry against i's preloc with
    _ps_geometry_mismatch. Veto (drop p from i) only when the observed S-P
    is below the expected minimum — the S arrives too early for i's origin,
    the signature of a stolen pick held by a too-distant origin.

    Directional on purpose:
      - only S picks are vetted, never P picks: a P in i with an external
        earlier S says nothing about the P (the S is foreign to i by
        construction), and prelocs can be bad enough that the symmetric
        rule would strip good P picks (the south-Alpine cluster's PyOcto
        preloc sits ~200 km from its real source in the 2022-07-24 window);
      - only the "too early" direction vetoes: multiplets (same location,
        origins shifted by dt) produce S-P delays that are too LATE, never
        too early, so they are never vetoed; local events have sp_min ~ 0
        and are practically never vetoed either;
      - severity_factor: the veto fires only when the observed S-P is below
        severity_factor * sp_min. Marginal mismatches (preloc error,
        picking error) are left alone — the close_in_time bench showed
        false positives at ratios 0.76-0.94 (FR.CARF 19.3 s vs min 25.3 s,
        FR.PAND 2.09 s vs min 2.22 s) that degraded real events, while
        every confirmed theft of the 2022-07-24 window sits at ratio
        0.12-0.43 (S-P 1.0-3.6 s vs min 13-19 s).
    Pairs from the same agency with different event_ids are skipped (the
    agency itself distinguished two events), and so are pairs sharing the
    SAME event_id when skip_same_event_id is True (the agency itself groups
    them: the external P is not foreign to the S, the cluster preloc is what
    is wrong — ev2, LDG 5014529, where the veto fired on a 120 km preloc and
    dropped a coherent manual Sg with a true S-P of 1.4 s). With
    skip_same_event_id=False the pre-fix behavior is restored (same-event_id
    pairs are vetted like any other).

    Dominant-anchor refinement (skip_require_dominant_anchor, default True):
    the same-event_id skip additionally requires the shared event_id to be
    the DOMINANT catalog anchor of the S pick's cluster — the event_id
    carried by strictly the most picks of that cluster (a tie means no
    unique dominant anchor and the skip does not apply). Rationale
    (2019-04-29 06:14 window): a minority catalog id (fr2019badiem, 2 picks)
    rode along in a cluster dominated by another event (fr2019badids,
    7 picks); the same-event_id skip kept the minority Sg picks, which
    contaminated the cluster and made pass 2 jump ~190 km away. When the
    shared id is only a minority anchor, the agency's grouping does not
    describe this cluster and the veto must fire. All bench-validated gains
    of the skip (ev1/ev2/ev4, LDG 5014364) have the shared id as the unique
    — often only — anchor of their cluster, so they are preserved.
    Dropped picks leave their
    cluster and rejoin the orphan pool, where reserve consolidation can
    re-attach them to the event that really owns them. Clusters are
    modified in place; the cluster count is unchanged so prelocs stay
    aligned. Returns the number of picks dropped.
    """
    if vp <= 0 or vs <= 0:
        return 0
    sp_inv = 1.0 / vs - 1.0 / vp

    def preloc_latlon(preloc) -> Optional[Tuple[float, float]]:
        if not preloc:
            return None
        try:
            return float(preloc["latitude"]), float(preloc["longitude"])
        except (TypeError, KeyError, ValueError):
            return None

    latlons = [preloc_latlon(pr) for pr in prelocs]

    # cluster index of each pick (None = unassigned)
    cluster_of: Dict[int, Optional[int]] = {}
    for i, cluster in enumerate(clusters):
        for p in cluster:
            cluster_of[id(p)] = i

    # Dominant catalog anchor of each cluster: the event_id carried by
    # strictly the most picks (unique maximum). A tie, or no anchored pick
    # at all, means no dominant anchor (None).
    dominant_anchor: List[Optional[str]] = []
    for cluster in clusters:
        counts: Dict[str, int] = defaultdict(int)
        for p in cluster:
            if p.event_id:
                counts[p.event_id] += 1
        dominant = None
        if counts:
            top = max(counts.values())
            leaders = [eid for eid, n in counts.items() if n == top]
            if len(leaders) == 1:
                dominant = leaders[0]
        dominant_anchor.append(dominant)

    # station -> P picks (potential external partners)
    p_by_station: Dict[str, List[Phase]] = defaultdict(list)
    for p in all_picks:
        if p.coord is not None and p.is_p():
            p_by_station[f"{p.network}.{p.station}"].append(p)

    dropped: set = set()
    for i, cluster in enumerate(clusters):
        latlon = latlons[i] if i < len(latlons) else None
        if latlon is None:
            continue
        for p in cluster:
            if not p.is_s() or p.coord is None or id(p) in dropped:
                continue
            station_code = f"{p.network}.{p.station}"
            for q in p_by_station.get(station_code, ()):
                if cluster_of.get(id(q)) == i:
                    continue  # own cluster: handled by filter_incoherent_ps_pairs
                if q.time >= p.time:
                    continue  # causal: the P must precede the S
                if (
                    skip_same_event_id
                    and q.event_id
                    and p.event_id
                    and q.event_id == p.event_id
                    and (
                        not skip_require_dominant_anchor
                        or p.event_id == dominant_anchor[i]
                    )
                ):
                    # Same catalog event: the agency itself groups this P and
                    # this S, so the external P is not foreign to the S — the
                    # cluster preloc is what is wrong, not the pick (ev2,
                    # LDG 5014529: the veto fired on a 120 km preloc and
                    # dropped a coherent manual Sg whose true S-P was 1.4 s,
                    # ~12 km from the station). With
                    # skip_require_dominant_anchor the shared id must also be
                    # the cluster's dominant anchor: a minority id riding
                    # along in another event's cluster does not describe this
                    # cluster (2019-04-29: fr2019badiem Sg kept in the
                    # fr2019badids-dominated cluster 20 made pass 2 jump
                    # ~190 km).
                    continue
                confidence = _ps_pair_confidence(q, p)
                if confidence is None:
                    continue  # same agency, different event_ids
                pick_err = pick_err_hard if confidence == "hard" else pick_err_soft
                mismatch = _ps_geometry_mismatch(
                    q, p, latlon[0], latlon[1], zlim, sp_inv,
                    epi_err_km, vel_err, pick_err,
                )
                if mismatch is None:
                    continue
                sp_observed, sp_min, _sp_max, epi_km = mismatch
                if sp_observed >= severity_factor * sp_min:
                    continue  # only veto a SEVERE too-early S (see docstring)
                logger.info(
                    f"P-S coherence (cross-event): {station_code} S pick at "
                    f"{p.time} in cluster {i} arrives too early for its preloc "
                    f"(S-P={sp_observed:.2f}s < {severity_factor:.2f} x expected min "
                    f"{sp_min:.2f}s at epi {epi_km:.0f}km; external P at {q.time}) -> "
                    f"dropping the S pick from cluster {i}."
                )
                dropped.add(id(p))
                break
    if not dropped:
        return 0
    for i, cluster in enumerate(clusters):
        clusters[i] = [p for p in cluster if id(p) not in dropped]
    return len(dropped)


def pyocto_station_id(p: Phase) -> str:
    """PyOcto station id of a pick: NET.STA, the physical station.

    The channel must not be part of it: Phase._fetch_coordinates() gives a P
    pick the vertical channel and an S pick a horizontal one, so a
    NET.STA.LOC.CHA id made the P and S of one station two PyOcto stations
    and n_p_and_s_picks could never be met. Same notion of station as the
    rest of DBClust (Phase.identity(), station scores).
    """
    return f"{p.network}.{p.station}"


def pick_seed_id(p: Phase) -> str:
    """Full NET.STA.LOC.CHA id of a pick, as written to the prelocation files.

    make_preloc_origin() rebuilds the waveform id from it, and
    NllLoc._remap_arrivals_to_picks() matches the prelocation picks to the
    event picks on that SEED string.
    """
    return ".".join(map(str, [p.network, p.station, p.location, p.channel]))


def get_stations_from_cluster(cluster: List[Phase]) -> pd.DataFrame:
    """
    Station table of a cluster in PyOcto format, one row per physical station.

    Args:
        cluster (List[Phase]): A list of Phase objects, each containing station information.
    Returns:
        pd.DataFrame:
            A DataFrame with columns 'id', 'latitude', 'longitude', and 'elevation',
            where 'id' is pyocto_station_id() (NET.STA). When several picks
            share a station, the coordinates of the first one are kept.
    """
    df = pd.DataFrame(
        {
            "id": [pyocto_station_id(p) for p in cluster],
            "latitude": [p.coord["latitude"] for p in cluster],
            "longitude": [p.coord["longitude"] for p in cluster],
            "elevation": [p.coord["elevation"] for p in cluster],
        }
    )
    return df.drop_duplicates(subset="id", keep="first").reset_index(drop=True)


def get_picks_from_cluster(cluster: List[Phase]) -> pd.DataFrame:
    """
    Returns a DataFrame containing pick information from a given cluster of phases.

    Args:
        cluster (List[Phase]): A list of Phase objects representing the cluster.

    Returns:
        pd.DataFrame: A DataFrame with columns:
            - station: pyocto_station_id() (NET.STA), matching the station table.
            - phase: The phase type, converted to uppercase.
            - time: The time associated with the phase.
            - seed_id: pick_seed_id() (NET.STA.LOC.CHA), ignored by PyOcto and
              carried to the prelocation files (see get_events_list).
    """
    return pd.DataFrame(
        {
            "station": [pyocto_station_id(p) for p in cluster],
            "phase": [p.phase[0].upper() for p in cluster],
            "time": [p.time for p in cluster],
            "seed_id": [pick_seed_id(p) for p in cluster],
        }
    )
