# PERF: picks handed twice to PyOcto (cross-cluster duplicates)

Self-contained study for an LLM asked to review, challenge or implement the
proposal. Companion of `PERF_pyocto_tolerance_search.md` (read it first for the
context of the slow tolerance search). Everything below was measured on
2026-11-30 (HEAD 551517d). Nothing in the repository has been changed for this
study.

## 1. Question studied

Before optimising the tolerance search itself, can the number of (useless)
picks in the clusters given to PyOcto be reduced?

## 2. Answer in one paragraph

Yes, but the useless picks are not noise picks: they are **picks given twice to
PyOcto**. In the slow partition (window `half`, partition 2/6), 478 of the 1622
picks (29 %) are present in two input clusters, because cluster #6 (464 picks)
is almost entirely contained in cluster #5 (1016 picks). Merging the clusters
that share picks before PyOcto cuts one attempt at tolerance 0.60 from 366.8 s
to 167.2 s (measured). It does not change the outcome at tolerance 5.0 (still a
failure), and it is **not catalogue-neutral**: PyOcto finds different events on
the merged cluster. The other pick-reduction ideas that were examined give
little or nothing (section 6).

## 3. How it was measured

Window: 2012-10-05 19:00-19:30 (config "half" of the
`Utils/run_dbclust_windows.py` harness), same config as the run described in
`PERF_pyocto_tolerance_search.md`, except `parallel.executor: parsl_thread`
with 1 worker (so that a monkeypatch applies in-process) and all output paths
redirected to `/tmp`.

Method: a throwaway driver imports `dbclust.core`, replaces
`core.adjust_associator_tolerance` by a wrapper, then calls
`dbclust.runner.main()`. The wrapper lets the first (fast) call through and,
at the first call with more than 1000 picks (window 2/6):

- dumps every pick of every input cluster (`myclust.clusters` and
  `myclust.noise`) to parquet, or
- runs single attempts by calling `dbclust2pyocto()` directly, on a shallow
  copy as `try_tolerance()` does, for a given tolerance and a given variant of
  the input clusters, then exits.

The throwaway scripts and dumps are in `/tmp/devin_pickstudy` (`dump_run.py`,
`analyze.py`, `overlap.py`, `test_dedup.py`, `bench.py`, `call2.parquet`).
This directory is not part of the repository and may disappear.

Pick identity used everywhere below: `(network, station, phase family (first
letter), time)`, the same key as `merge_cluster_with_common_phases` and
`_dedup_picks_prefer_event_id`.

## 4. Findings on the real clusters (partition 2/6)

### 4.1 Input of the slow call

16 input clusters, 1622 picks, plus 5 noise picks. Sizes:
`[1016, 464, 32, 23, 15, 14, 13, 11, 7, 5, 5, 4, 4, 3, 3, 3]`.

| Cluster | Picks | Time span | Physical stations (net.sta) | PyOcto station ids | P / S | Picks with event_id | Distinct event_ids |
|---|---|---|---|---|---|---|---|
| #5 | 1016 | 19:10:04 - 19:19:59 (595 s) | 279 | 419 | 539 / 477 | 390 | 16 |
| #6 | 464 | 19:09:35 - 19:13:53 (258 s) | 254 | 371 | 268 / 196 | 242 | 4 |

Both clusters cover the same box (lat 41.7..51.1, lon -3.8..10.5).

Origin of the picks in #5: RENASS/PHASENET 626 (automatic), ISTERRE 148,
LDG 91, INGV 71, RENASS manual 38, SED 22, LED 20.

### 4.2 Cross-cluster duplicates

| Cluster pair | Common picks |
|---|---|
| #5 (1016) and #6 (464) | 461 |
| #0 (32) and #4 (13) | 13 |
| #0 / #3, #0 / #6, #1 / #6, #3 / #5 | 1 each |

- Total picks in clusters: 1622; unique: 1144; duplicated: 478 (29 %).
- Only 3 picks of #6 are not in #5. The common picks span 19:10:04 - 19:13:53.
- The 4 event_ids of #6 are in #5 with the same pick counts (90, 42, 38, 72).

### 4.3 Probable cause (inferred, not traced)

`merge_cluster_with_common_phases()` (`dbclust/clusterize.py`, lines 294-440)
merges each cluster of the new window (`clusters2`) into the **first** cluster
of the previous round (`clusters1`) that matches (common picks >=
`min_com_phases`, or shared event_id), then stops (`break`, line 420). Other
`clusters1` clusters that share picks with the same new cluster stay separate.

Evidence:

- The log of window 2 says "Promoting 9 temporally-complete cluster(s)". The
  promoted clusters are appended after the previous ones (`core.py`, line
  1318), so in the 16 input clusters, #7-#15 are promoted and #0-#6 are
  clusters carried over from window 1. #5 and #6 are therefore both
  `clusters1` clusters.
- Window 1 covers 19:00:00 - 19:14:10 and window 2 starts at 19:10:00, so the
  picks from 19:10:00 on are read again in window 2. #6 ends at 19:13:53 and
  its picks after 19:10:04 are in #5.
- Consistent scenario: a large window-2 community (19:10:04 - 19:19:59) was
  merged into one carried-over cluster (giving #5) and not into #6.

This was deduced from the code and the dump. It was **not** confirmed with
DEBUG logs of `merge_cluster_with_common_phases` (the function logs
`hash_common` / `spatio_common` per pair at DEBUG level).

### 4.4 Effect of merging the duplicates (measured)

Variant "dedup": union-find over the input clusters, two clusters are united
when they share >= 2 picks (identity key); the union is de-duplicated by
identity, preferring the pick that carries an event_id; stability is the
size-weighted average. Result: 14 clusters, 1148 picks, sizes
`[1019, 32, 23, 15, 14, 11, 7, 5, 5, 4, 4, 3, 3, 3]`.

Variant "dedup+canon": same, and the PyOcto station id is `network.station`
instead of `network.station.location.channel` (see 6.2).

One attempt = one call of `dbclust2pyocto()`:

| Tolerance | Current clusters | dedup | dedup+canon |
|---|---|---|---|
| 5.0 | fail, 14.2 s (21 clusters) | fail, 12.4 s (23 clusters) | fail, 13.3 s (25 clusters) |
| 0.60 | fail, 366.8 s (22 clusters) | fail, 167.2 s (20 clusters) | fail, 191.4 s (18 clusters) |

The baseline reproduces `PERF_pyocto_tolerance_search.md` (13 s and 6 min 08 s).

Details at 0.60:

| Variant | Big cluster | Events found by PyOcto | Unassigned picks |
|---|---|---|---|
| current | #5, 1016 picks | 22 | 394 |
| current | #6, 464 picks | 10 | 162 |
| dedup | 1019 picks | 27 | 300 |
| dedup+canon | 1019 picks | 22 | 345 |

Conflicts reported (`MultipleEventIDsWithSameAgencyError`, agency ISTERRE):

| Attempt | Conflicting event_ids |
|---|---|
| current, 5.0 | ISTerre-SISMALP-2012-002872 / 002873 |
| dedup, 5.0 | 002872 / 002873 |
| dedup+canon, 5.0 | 002872 / 002873 |
| current, 0.60 | 002875 / 002876 |
| dedup, 0.60 | 002872 / 002873 |
| dedup+canon, 0.60 | 002872 / 002873 |

In cluster #5, events 002872 and 002873 have 10 and 6 picks and start 7.8 s
apart; 002875 and 002876 have 6 and 5 picks and start 1.2 s apart. All four
are at about lat 44.5-44.6, lon 6.7-6.9.

### 4.5 What is not known

- Tolerance 0.30 was not run with the merged clusters: it is unknown whether
  the search still ends at 0.30, and the total gain on the partition is
  unknown. Only the 0.60 attempt is measured (-54 %).
- How often cross-cluster duplicates occur on other windows or days.
- The catalogue difference after localisation (only PyOcto event counts were
  compared, on failed attempts).
- Partition 3/6 (the other slow one) was not examined.

## 5. Consequence: this is not a neutral optimisation

With the duplicates merged, PyOcto runs once on 1019 picks instead of once on
1016 and once on 464. The events differ (27 vs 22 events on the big cluster at
0.60, a different conflict reported). Today the events found twice are
reconciled afterwards by `cluster_merge()` (>= `min_com_phases` common picks),
which can also glue together events of #5 through an event of #6. Any fix must
be evaluated with the before/after harness (`Utils/match_events_by_picks.py`),
not assumed identical.

## 6. Other pick-reduction ideas examined

### 6.1 Duplicated station rows: no effect

`get_stations_from_cluster()` returns one row per pick, hence the log line
"Cluster#5 ... 1016 stations". Synthetic benchmark (250 stations, 16 events,
783 picks, `VelocityModel0D`, same associator parameters as dbclust):

| Tolerance | One row per pick (783 rows) | Unique ids (329 rows) | Same assignments |
|---|---|---|---|
| 5.0 | 6.80 s, 21 events | 6.80 s, 21 events | yes |
| 0.6 | 26.56 s, 29 events | 26.45 s, 29 events | yes |
| 0.3 | 76.97 s, 35 events | 77.19 s, 35 events | yes |

De-duplicating the station rows changes neither the time nor the result.

### 6.2 PyOcto station id includes the component: a correctness question, not a speed-up

The id passed to PyOcto is `network.station.location.channel`, and the channel
is the 3-letter code (989 of the 1016 picks of #5). In #5:

| Family | channel ending in Z | E | N | H (2-letter code) | other |
|---|---|---|---|---|---|
| P | 487 | 2 | 32 | 17 | 1 |
| S | 14 | 453 | 0 | 10 | 0 |

- 279 physical stations become 419 PyOcto stations.
- 152 stations have both P and S; for 134 of them the P and the S are on
  different PyOcto station ids.

Consequences to check: `min_pick_fraction` is computed over more "stations"
than exist, and `n_p_and_s_picks` (0 in this config) could not work if enabled.

As a speed lever it does not hold: synthetic test -17 to -23 % with different
events; real data 191.4 s vs 167.2 s at 0.60 (slower) with different events.
To be handled as a separate correctness topic, with its own evaluation.

### 6.3 Near-duplicate picks (same station, same family, close in time)

After the existing `deduplicate_picks_by_time` (P 0.1 s, S 0.2 s):

| Cluster | within 0.3 s | 0.5 s | 1.0 s | 2.0 s |
|---|---|---|---|---|
| #5 (1016) | 25 | 33 | 45 | 52 |
| #6 (464) | 21 | 26 | 35 | 37 |

In #5, of the 45 pairs within 1 s: 2 have the same event_id, 19 have two
different event_ids, 24 involve an automatic pick. About 4 % of the picks:
too small to matter.

### 6.4 Heuristic filters (not recommended without a dedicated evaluation)

In #5 (1016 picks):

| Candidate filter | Picks concerned |
|---|---|
| S pick without a P at the same station in the 150 s before | 87 |
| Stations with a single pick in the cluster | 90 |
| Automatic picks with P proba < 0.7 or S proba < 0.6 | 128 (66 P + 62 S) |

Each one is 9-13 % of the picks, removes potentially real picks, and changes
the catalogue.

### 6.5 Window-level statistics (for reference)

Raw picks of 19:00-19:30 above the thresholds (P >= 0.6, S >= 0.5): 2636 picks,
324 physical stations, 30 distinct event_ids, 740 picks with an event_id,
1896 PhaseNet picks. Picks per minute jump from about 30 (19:00-19:09) to
206 and 257 at 19:10 and 19:11, with further peaks at 19:21 (190) and 19:23
(322).

## 7. Proposed plan

1. **Confirm the cause.** Re-run window 2 with `dbclust.clusterize` at DEBUG
   and check that #5 and #6 both share picks with the same new-window cluster.
2. **Measure the frequency.** Add, at the entry of `dbclust2pyocto()`, a log of
   the number of picks present in more than one input cluster. Run `pair`,
   `half` and the day 2014-07-09. If the case is rare, the gain is limited to
   dense swarms.
3. **Write the failing test.** Two carried-over clusters that each share
   >= `min_com_phases` picks with the same new cluster must end up as a single
   cluster, with no pick present twice.
4. **Fix at the source.** In `merge_cluster_with_common_phases`, also unite the
   carried-over clusters linked by the same new cluster, with the existing
   identity de-duplication and size-weighted stability. Keep the log of step 2
   as a warning.
5. **Evaluate.** `pytest`, then `pair` and `half` before/after with
   `Utils/match_events_by_picks.py`: paired, gained and lost events, tolerance
   retained per partition, time per attempt. Every difference must be examined.
6. **Document.** Update `PERF_pyocto_tolerance_search.md` and `AGENTS.md`.

This comes before the optimisation of the search itself (memoisation,
per-cluster parallelism, speculative attempts): the search will still make
several attempts, each one cheaper.

## 8. Open decision

Where to fix:

- **At the source** (`merge_cluster_with_common_phases`), recommended: the
  duplicate also exists downstream of PyOcto (deferred clusters, stability,
  event_id merges).
- **Defensive merge at the entry of `dbclust2pyocto()`**: more local and less
  risky for the rest of the pipeline, but the anomaly stays upstream. This is
  the variant that was measured in 4.4.

## 9. Constraints (same as the companion document)

- The catalogue must not change unless the change is evaluated with the
  before/after harness on `pair` and `half`.
- No timeout on NLLoc / `safe_subprocess_run`.
- Conventional Commits; no `Co-Authored-By` trailer.
- Never mutate `cfg.pyocto.current_model.associator` in place.
- Leiden tuning decisions recorded in `AGENTS.md` are not to be reverted
  without evidence (large coarse communities are intentional).

## 10. Questions for a complementary analysis

- Is the `break` in `merge_cluster_with_common_phases` really the cause, or is
  there another path that leaves two carried-over clusters with the same picks
  (for example `absorb_deferred_cluster`, or the event_id-based merge)?
- Is uniting the carried-over clusters safe with respect to the "smart overlap
  promotion" (ready vs deferred split) and to the stability bookkeeping?
- Does the current double processing ever help, i.e. does the run on the
  smaller cluster #6 recover events that the run on #5 misses?
- Why does PyOcto return 27 events on 1019 picks and 22 on 1016 picks at 0.60?
  Is it sensitive to pick order, and does that affect reproducibility?
- The whole search of this partition is driven by pairs of small ISTERRE
  events a few seconds apart at the same place (002872/002873,
  002875/002876). Is a window-wide tolerance decrease the right response to
  such a local conflict?
- Should the PyOcto station id be `network.station` (section 6.2), and what is
  the effect on `min_pick_fraction`?

## 11. Post-PyOcto orphan re-injection (cross-cluster duplicate picks, part 2)

The `merge` fix (section 4.4, committed as `a926d73`) removes the duplicates
before PyOcto. This section documents the other half of the cross-cluster
problem, implemented on the same branch: **re-injecting orphan picks that
PyOcto failed to emit, without fabricating ghost events**.

### 11.1 Why orphans exist after the merge fix

Even with the input clusters de-duplicated, PyOcto emits events and leaves
picks unassigned. Two categories stay out of every emitted cluster:

- **surplus** of a big emitted event: picks whose residual vs the emitted
  origin exceeds the strict assoc pass tolerance (2.0 s) but is genuine
  (distant stations in a 1000+ km hull, residuals 2-5 s);
- **lost small events**: picks of a real event that PyOcto never emitted as its
  own cluster (diluted in the big cluster's unassigned pool, or a tail stripped
  by dedup). A "re-injection" pass runs after PyOcto to recover them.

Naive re-injection re-groups the orphans by travel-time coherence toward a new
origin (`_reconstruct_orphan_events`, a grid search maximizing picks sharing a
common origin time within `tol_s`). The surplus group, re-gridded, is
re-emitted as its own event — a GHOST copy of the big event.

### 11.2 Measured failure of the naive loop (v7)

On the 2012-10-05 19:00-19:30 half-window ("half" config), the naive
re-injection loop over the orphan pool fabricated **44 to 69 ghost events per
window** (several copies of the big 19:10:41 event and of every medium event).

### 11.3 The decisive discriminator: P&S station pairs

Reasoning over the real pools showed the pseudo-groups were not like real
events:

| Sample | Stations contributing BOTH a P and an S in the group |
|---|---|
| 35 real events of the base catalogue | all >= 2 (min=2, median=5, max=108) |
| 8 p-seudo re-injection groups elected on the tol-5.0 pool | 0 (each station a lone P or lone S) |

A real event's P and S at one station imply the same origin time
(`t_obs - dist/v`); their co-alignment at a trial origin requires that station
to sit at the right distance, so stations holding both phases are strong
evidence. The selection in `_best_orphan_origin` now **rejects any group with
< 2 P&S stations**. The filter is applied in the *selection* (the group is
skipped, other candidates stay eligible), not at the end (a `return None`
would stop the whole loop and drop a smaller genuine event).

### 11.4 Second barrier: majority-near-origin spatial filter

Applied in the same selection loop (and fused with the travel-time
computation: one `gps2dist_azimuth` per pick per group, so it costs nothing).
Rejects an origin whose **median** group-station distance exceeds 150 km. The
min-only version was insufficient (a 7-pick group with two close stations
passed it: 2/7 = 29 % within 300 km; majority rejects it).

### 11.5 Surplus guard (kept from earlier work)

`_surplus_match` in `_reconstruct_orphan_events`: before emitting, a group
whose picks are almost all predicted by ONE current preloc (all but at most
one, within `attach_tol_s`) is surplus — absorbed back, never emitted.

### 11.6 Results on the real pools (offline replay of the v8 dumps)

| Pool | Orphans | Before (naive) | After (P&S + spatial + guard) |
|---|---|---|---|
| tol-5.0 (`005527`) | 223 | 44 reconstructed | **0 reconstructed, 0 attached** |
| tol-basse (`010127`, emits UnkbGhg preloc[22]) | 197 | — | **0 reconstructed** |

Each replay: single round of `_best_orphan_origin` returns `None` (the pool is
pure noise + surplus, no P&S station pair), so the loop ends immediately.
Cost: **~17 s per round** (fused distance/time computation).

### 11.7 Production signal (E2E v9, window half 19:00-19:30)

The associator sweeps `pick_match_tolerance` (5.00 down to 0.30 and back), and
`_reinject_orphan_picks` runs at every attempt:

```
WARNING dbclust.pyocto: Re-injection post-PyOcto (cohérence temps-station):
17 pick(s) ré-attaché(s) à un event émis, 0 event(s) reconstruit(s)
(223 orphelin(s) non rattaché(s)).   # tol 5.00
... 54 ... 0 ...                      # tol 0.60
... 66 ... 0 ...                      # tol 0.30
... 65 ... 2 ...                      # tol 0.35
... 57 ... 1 ...                      # tol 0.40
... 61 ... 0 ...                      # tol 0.35 (second window)
... 1 ... repeated (1-2 reconstructed) # tol 1.00 / 3.00 / 4.00
```

Every attempt emits **0-2 reconstructed events**. On the *accepted* attempt and
for the final catalogue these reconstructions never survive: all 35 events in
the output DB carry a PyOcto `origin/0` (native emission), i.e. **zero ghost
event**. The framework's downstream localization (NLL pass 3 MAD outlier
filtering, moveout compatibility, gate) absorbs/rejects the reconstructed
pseudo-events before they are written.

**Final catalogue (35 events, all PyOcto-native):**
- 34 events match v6 1:1 (Jaccard per-event unchanged);
- `UruAPEA` ↔ `UruLlJg` preserved 1:1 (n_common 11);
- +`sihex2012BMtUzjLTPA` (Auvergne, P&S pairs present), a real PyOcto event
  absent from both references — a gain, not a ghost;
- `sihex2012BMtUnkbGhg` still missing (pre-PyOcto loss, §11.8).

The cross-cluster duplicate-picks fix is in production: surplus picks are
re-attached to their host, no pseudo-event pollutes the catalogue.

### 11.8 Known limitation: UnkbGhg is not recoverable by re-injection

The base catalogue's `sihex2012BMtUnkbGhg` (19:09:59, 44.618 N 7.193 E, 7
picks, P&S pairs=2) is never in the orphan pool: PyOcto emits it at the
low-tolerance attempt (preloc[22], t=19:10:01, 17 picks) but its picks are
absent from the v6 output DB — eliminated upstream by the association/pick
filtering, before re-injection ever sees them. Re-injection cannot recover
picks that are not orphaned. This is a separate pre-PyOcto and non-reactive
loss, out of scope of the re-injection fix.
