# Session hand-over, 16 December 2026 (about 23:59 UTC)

Status note of the coordinating session ("darksirens") for the session that replaces it. A new session can resume from this
file alone. It lives on the branch `handover/2026-12-16` of this checkout; it is not meant for `main`.

**This repository is public.** So this note holds no result values, no node addresses and no page ids. Those are in a
companion file on the data disk, with a copy of the session's memory:

    /hildafs/projects/phy230054p/magana/darksirens-core-data/handover_2026-12-16/RESULTS_AND_ADDRESSES.md
    /hildafs/projects/phy230054p/magana/darksirens-core-data/handover_2026-12-16/memory_copy/   (start with MEMORY.md)

The memory itself is in `/hildafs/home/magana/.claude/projects/-hildafs-projects-phy230014p-magana-darksirens-core/memory/`.
Its long log is `checkpoint-2026-11-30-restart.md` (section 19, read the LAST entries first: 15 Dec 22:30 UTC to 16 Dec);
the owner's standing rules are the other files listed in `MEMORY.md`. If the new session does not load that memory by
itself, read `memory_copy/MEMORY.md` first.

All times are UTC. Nothing was cancelled for this hand-over; every job below keeps running.

## ADDENDUM, 17 Dec 01:50 UTC: THE HOLDER JOB IS GONE AND ITS SUCCESSOR CANNOT START (read before section 2)

- The holder 1854020 was cancelled on 17 Dec at 01:37:45 UTC (`sacct`: cancelled by the owner's user id). Its successor
  1854687 is PENDING with the reason "Nodes required for job are DOWN, DRAINED or reserved": the node miko is in state
  DRAIN since 15 Dec 22:27:51 UTC, reason `NHC: 1 Lingering CGroups`.
- What lingers: the control group of the OLD holder, job 1851140 (cancelled 15 Dec 22:16 UTC), still holds one process
  of root, pid 3379146 (`sleep 100000000`, started with that job on 8 Dec): Slurm's own placeholder of the job's extern
  step. It is not ours and we cannot remove it. **Only the cluster's administrators can clear it and resume the node**
  (the owner asks them). When the node is resumed, 1854687 starts by itself; do NOT submit another holder.
- Until then the H100 is idle and section 2.2 is paused: the lensing chain `np_s1` was cut at 01:37 (it resumes from its
  checkpoint), its driver `RR/run_real.sh` waits and retries every 10 minutes, the three DESI starters wait behind it.
  Nothing is lost. The chains on the two Jetstream nodes (2.3, 2.4) are not affected.
- Still alive ON miko, outside any Slurm job (they run in an ssh login scope): the lensing driver and its starter, the
  three DESI starters, the home scripts of the node chains, `after_real_done.sh`, and the ring kernel's CPU redo (2.5;
  12 threads, about 11 GB). If the administrators need the node empty, stop them by pid (all can be started again:
  `bash F/restart_after_holder_2026-12-15.sh` and the command in 2.5); if the node is rebooted they die and are started
  again the same way, and the home scripts must run on some host for the node chains to be pulled home
  (`bash F/restart_home_scripts.sh` works on any host with the ssh keys).
- Check: `scontrol show node miko | grep -E 'State|Reason'`, `squeue -u magana -p MIKO`, `nvidia-smi`.

## ADDENDUM 2, 17 Dec 01:57 UTC: THE NEXT SESSION STARTS ON SIRIUS, NOT ON miko

The owner is shutting the sessions on miko down (miko drains, see the addendum above) and starts the next session on
SIRIUS. The session that wrote this note ran ON miko (in an ssh login scope, in no Slurm job); it has stopped its own
watchers and ended. It stopped no Slurm job and none of the processes below. What changes for a session on SIRIUS:

1. **What still runs on miko cannot be seen with `pgrep` from SIRIUS.** The three restart scripts
   (`F/restart_after_holder_2026-12-15.sh`, `F/restart_home_scripts.sh`, `RR/restart_steps56.sh`) decide "already
   running here" with `pgrep` or a pid file, which see only their own host: on SIRIUS they would say "restarted" for
   everything. Every script takes a lock file on the shared disk (Lustre, mounted with `flock`, so a lock is honoured on
   every host): a second copy exits at once and the first one goes on. So nothing is doubled, but TEST THE LOCKS FIRST;
   it is the way to see from any host what is alive on miko:

       for f in RR/run_real.lock RR/start_after_desi.lock RR/logs/after_real_done.lock \
                F/cz_counts_run3/start_after_lensing.lock F/lf_counts_iso_run2/start_after_run3.lock \
                F/prod_iso/start_after_lf_counts_iso_run2.lock F/lf_counts_iso/a100/home_watch.lock \
                F/cz_counts_wide/a100/home_watch.lock F/lf_counts_wide/a100/home_watch.lock \
                F/cz_counts_wide_run2/a100/home_watch.lock RR/gpu56/ring_cond_cpu_2026-12-16/run.lock; do
         flock -n $f true && echo "FREE  $f" || echo "HELD  $f"; done       # with RR and F set as in section 0

   HELD = its process is alive (on miko): leave it, start nothing. FREE = it runs nowhere: start it on SIRIUS with the
   restart scripts (and the command of section 2.5 for the ring kernel's redo). At 01:55 UTC on 17 Dec all eleven were
   HELD. They become FREE if miko is rebooted or cleaned by the administrators: test again after that.
2. **`ssh miko` may be refused** while no job of ours runs there: then the processes on miko cannot be inspected or
   stopped from SIRIUS; the lock test above and the age of the logs (`F/<name>/a100/home_watch*.log` get a line at least
   every hour) are what is left.
3. **Home scripts** (they pull the Jetstream chains home; section 2.3 and 2.4 name them with pids ON miko): if their
   locks are FREE, start them on SIRIUS with `bash F/restart_home_scripts.sh`. NOT VERIFIED: that SIRIUS can open an ssh
   connection to the Jetstream nodes; test one `bash F/lf_counts_iso/a100/status.sh` first. If it cannot, they must run
   on a host that can (a login node, or miko once it is back). A chain that finishes with no home script alive stays
   complete on its node until one runs.
4. **GPU steps** go through `B/lensing_scope_2026-11-07/gpu_run.sh`, which works from any host of the cluster but needs
   a RUNNING holder job on miko: there is none until the administrators resume the node (addendum above). Until then
   the H100 chain order of section 2.2 waits; it needs no action from SIRIUS. `nvidia-smi` on SIRIUS says nothing about
   the H100: use `squeue -p MIKO` and `tail RR/progress.txt`.
5. **On SIRIUS** our work may use at most a quarter of the node (the owner's rule of 9 Nov: 96 CPUs, about 386 GB at
   once); page and paper steps stay small (4 threads). No Slurm job on MIKO, as before.
6. The pids in section 2 are pids on miko. The scratchpad of the old session (`/tmp/...` on miko) is not on SIRIUS;
   nothing in it is needed. The repository, the data disk and the memory are on the shared disk: same paths.

## 0. Paths and names

    B  = /hildafs/projects/phy230054p/magana/darksirens-core-data          (data disk; nothing under it is in git)
    C  = B/phase12_5/completion_scans_2026-12-01                            (DESI chains: jobs/, scripts/, README.md)
    F  = C/full                                                             (one folder per chain; markers FULL_<name>_DONE | _FAILED)
    R  = B/phase12_5/owner_page_absolute/production_2026-11-12/restructure_2026-11-30   (results-page scripts)
    D  = B/desi_paper_2026-12-09/draft/paper_v1                             (DESI paper: main.tex, values.py, CHANGES.md)
    RR = B/lensing_scope_2026-11-07/paper2_real_redo_2026-12-14             (lensing, real data, redo with corrected inputs)
    PY = /hildafs/home/magana/tmp_ondemand_hildafs_phy230014p_symlink/magana/.conda/envs/jax/bin/python3   (page, paper, summaries)

Chain names used below (the page and the papers never show them):

| name | what it is |
|---|---|
| `cz_counts` | the DESI paper's main result: free-form completeness fitted to the galaxy counts, catalog to z = 0.6 |
| `lf_counts` | luminosity function fitted to the galaxy counts |
| `prod` | the catalog taken as complete to z = 0.245 (production analysis) |
| `spec` | the mergers without a galaxy catalog |
| `*_iso` | the same analysis on the catalog whose sky positions are erased |
| `*_wide` | the same analysis with the H0 prior flat on [20, 140] instead of [45, 140] |
| `*_run2`, `*_run3` | further sampler runs (seeds 42, 43) of the same analysis |

Cards: the H100 of the miko holder job, and the Jetstream nodes magana-a100-1 and magana-a100-2 (one A100 each).

## 1. What is done (this session, 15-16 Dec)

- Restart under the new holder job; every starter and home script on miko is alive (they survive a holder change: they
  run in an ssh session scope, not in the job's cgroup; only the GPU steps and the Claude sessions die with a holder).
- `cz_counts_iso_run2` landed, pooled with run 1 (`F/cz_counts_iso/summary.json`, `summary_pooled.txt`), on the page and in
  the paper. `prod_wide_run2` landed, pooled (`F/spec_wide/summary_wide_runs.json`), on the page and in the paper.
- DESI page published twice (personal account; version in the companion file). DESI paper drafts 2.5 and 2.6 built
  (0 TeX errors, 0 overfull, 0 undefined, 15 pages) and sent to the owner; `D/CHANGES.md` has both entries.
- Owner's decisions of 15 Dec, all carried out: (1) three more chains: `cz_counts_wide_run2`, `lf_counts_iso_run2`,
  `prod_iso`: all armed (section 2); (2) the next holder job is queued (section 2.1).
- The lensing limits job on a100-1 came home (`RR/gpu56/HOME_DONE`); limits on the corrected inputs are in
  `RR/flow_apply/res/COMPARE_OLD_NEW.md` and the summaries beside it. Not yet in a draft or on the lensing page.
- Faults found and fixed (each with a dated copy of the old file beside it):
  - `C/jobs/run_full.sh` (H100 chain driver): a cut post-variance step no longer writes the DONE marker (it is repeated;
    three failures give `FULL_<name>_NO_POST_VARIANCE`); `READINGS_GRACE_MIN=<minutes>` ends a chain that still sits in
    its CPU-bound readings step after `result.json` (so the card is not held). Tests and notes: `C/jobs/fixed_2026-12-15/`.
  - `RR/flow_apply/scripts/cached_run.py`: a cached pair table with empty fields could not be read back; the old-inputs
    reproduction of both kernels now passes.
  - `RR/flow_apply/ext/cond_eval.py`: the conditional test did not pass the kernel to its own pair computation, so the
    RING kernel's conditional results of the a100-1 job were the legacy kernel's. Moved aside
    (`RR/flow_apply/res/kcond_chirp_mass_ring_sky/NOTE_2026-12-16.md`); redo running (section 2.5). No limit is affected.
- Page code prepared for the coming landings by two workers and checked by me (today's page is byte-identical):
  `R/make_poserased_section.py` (erased-catalog subsection: `lf_counts_iso` one run then two pooled, `prod_iso`),
  `F/lf_counts_iso/summarise_lf_iso.py` (pools two runs), `R/make_wideprior_section.py` (wide-prior subsection:
  `cz_counts_wide` one run then two pooled, `lf_counts_wide`). Copies `*.before_landings_2026-12-16`.
- The second A100 was lent to the gaia session for four fits (15 Dec 22:43 to 16 Dec 02:15) by pausing `cz_counts_wide`
  at a checkpoint; it resumed by code. Closed.
- All five paper drafts joined into one PDF for the owner (path in the companion file).

## 2. What is running

### 2.1 Slurm (Vera, partition MIKO)

| job | state | what |
|---|---|---|
| 1854020 `miko-darksirens` | RUNNING, ends 22 Dec 22:16:17 | the holder: 32 CPUs, 250 GB, one H100 (GPU index 1; index 0 is another user's). Hosts the sessions and everything on miko. |
| 1854687 `miko-darksirens` | PENDING, `afterany:1854020` | the successor, queued on the owner's word of 15 Dec with the owner's script unchanged. **Never submit another.** |

Check: `squeue -u magana -p MIKO -o '%.10i %.18j %.9T %.12L %.14R %E'`. No other Slurm job is ours; never submit one on
MIKO; GPU steps go only through `B/lensing_scope_2026-11-07/gpu_run.sh` (an `srun --overlap` into the holder, one at a time).
After a holder change the owner starts the sessions; then run `bash F/restart_after_holder_2026-12-15.sh` (safe to run
twice; every line must say restarted / already running / done).

### 2.2 The H100 (order fixed by code; DESI work after the lensing chains)

| order | chain | process on miko | outputs and markers | expected |
|---|---|---|---|---|
| now | lensing real-data chains `mi_s1` (done 16 Dec 20:25), `np_s1` (running since 21:23), `np_s2`, `mi_s2` | `RR/run_real.sh` pid 129668 (started by `RR/start_after_desi.sh` pid 3523469) | `RR/runs/<chain>/`, `RR/RESULTS.md`, `RR/progress.txt`; end markers `RR/REAL_DONE` or `RR/REAL_FAILED` | `REAL_DONE` about 18 Dec 07:00 |
| then | `cz_counts_run3` (seed 43) | starter `F/cz_counts_run3/start_after_lensing.sh` pid 144803 (runs with `READINGS_GRACE_MIN=30 READINGS_MIN=5`) | `F/cz_counts_run3/run/`, `driver.log`; `F/FULL_cz_counts_run3_DONE` | about 35 h: to about 19 Dec 18:00 |
| then | `lf_counts_iso_run2` (seed 42), proof on the card first | starter `F/lf_counts_iso_run2/start_after_run3.sh` pid 144791 | `F/lf_counts_iso_run2/PROOF_OK` or `PROOF_FAILED`, `run/`; `F/FULL_lf_counts_iso_run2_DONE` (a failed proof writes `_FAILED`) | about 20-30 h |
| then | `prod_iso`, proof on the card first | starter `F/prod_iso/start_after_lf_counts_iso_run2.sh` pid 169340 | `F/prod_iso/PROOF_OK`, `run/`; `F/FULL_prod_iso_DONE` | about 13 h; all done about 21 Dec |

Also alive: `RR/after_real_done.sh` pid 3934414 (waits for `REAL_DONE`, then makes the lensing paper's macros in
`RR/macros/out` with `MACRO_DIFF.md`).
Check: `tail -n 5 RR/progress.txt`; `tail -n 3 F/<name>/driver.log`; `nvidia-smi`; cancel a waiting chain with
`touch F/<name>/STOP`. Records: sections `cz_counts_run3` (in memory), `prod_iso` and `lf_counts_iso_run2` of `C/README.md`.

### 2.3 magana-a100-1 (node queue; the next job starts by itself when the one before ends)

| order | chain | home script on miko | markers | state at 23:57 on 16 Dec |
|---|---|---|---|---|
| now | `lf_counts_iso` (run 1) | `F/lf_counts_iso/a100/home_watch.sh` pid 3975101 | `F/FULL_lf_counts_iso_DONE` or `_FAILED`; then `F/lf_counts_iso/summary.json` (written by the home script) | proof passed 16 Dec 09:41; 4.5 million calls, dlogz 11; lands about 17 Dec 14:30 (give it to 18 Dec 10:00) |
| then | `cz_counts_wide_run2` | `F/cz_counts_wide_run2/a100/home_watch.sh` pid 162636 | `F/FULL_cz_counts_wide_run2_DONE`; `F/cz_counts_wide_run2/summary.json` (pools with run 1) | waiting in the queue; about 74 h: to about 20-21 Dec |

Check: `bash F/<name>/a100/status.sh` (one read-only ssh call). Nothing is queued after `cz_counts_wide_run2`.

### 2.4 magana-a100-2

| order | chain | home script on miko | markers | state at 23:57 on 16 Dec |
|---|---|---|---|---|
| now | `cz_counts_wide` (run 1) | `F/cz_counts_wide/a100/home_watch_a100_2.sh` pid 3864754 | `F/FULL_cz_counts_wide_DONE`; `F/cz_counts_wide/summary.json` | 6.0 million calls, dlogz 13; lands about 18 Dec 20:45 |
| then | `lf_counts_wide` (started by a waiter on the node when the card is free) | `F/lf_counts_wide/a100/home_watch_a100_2.sh` pid 3987938 | `F/FULL_lf_counts_wide_DONE`; `F/lf_counts_wide/summary.json` | waiting; about 50 h: to about 21 Dec |

Check: `bash F/cz_counts_wide/a100/status.sh`, `bash F/lf_counts_wide/a100/status.sh`.

### 2.5 miko CPU

- The ring kernel's conditional test, redone with the fixed script: `RR/gpu56/ring_cond_cpu_2026-12-16/run.sh`
  (pid in `run.pid`; 12 threads, nice 19; log `logs/cond_eval.log`). Its check at rotation 0 passed (the right kernel);
  6 of 11 rotations were written at 23:57 on 16 Dec, about 1.8 h each: ends about 17 Dec 09:00. Markers `CPU_DONE` or `CPU_FAILED`.
  It is NOT in the restart script: if it was killed, start it again with
  `{ nohup setsid bash RR/gpu56/ring_cond_cpu_2026-12-16/run.sh >> RR/gpu56/ring_cond_cpu_2026-12-16/logs/run.log 2>&1 < /dev/null & }`
  (finished rotations are kept).

### 2.6 Watchers

The session's watchers (shell loops that report a marker) end with the session. Re-arm them as background shell loops,
one per marker: `F/FULL_lf_counts_iso_*`, `F/FULL_cz_counts_wide_*`, `F/FULL_cz_counts_run3_*`,
`F/FULL_lf_counts_iso_run2_*`, `F/FULL_prod_iso_*`, `F/FULL_cz_counts_wide_run2_*`, `F/FULL_lf_counts_wide_*`,
`RR/REAL_DONE|REAL_FAILED`, `RR/gpu56/ring_cond_cpu_2026-12-16/CPU_DONE|CPU_FAILED`, the file mailbox with the other
model (`python3 -I shared/fable/astra/inbox.py fable` from this checkout; empty at 23:56), and a reminder on 22 Dec 16:00
for the holder change. Never write a loop whose `pgrep` pattern appears in its own command line.

## 3. Waiting on a decision

Nothing blocks the running work. The owner's decisions that will come up (ask each as a multiple-choice question, with a
short where-we-are first):

1. **What runs after about 21 Dec** on the three cards (a100-1 after `cz_counts_wide_run2`, a100-2 after
   `lf_counts_wide`, the H100 after `prod_iso`). The cards must not idle: ask by 19-20 Dec.
2. **Where the new erased-catalog and wide-prior results go in the DESI paper** (so far the owner chose "conclusions
   only" for the erased pair of the main result). Ask when `lf_counts_iso` and `cz_counts_wide` have landed.
3. **The main result with three sampler runs**: when `cz_counts_run3` lands the pooled headline number changes slightly;
   the owner should see old and new side by side before it replaces the two-run value in the abstract.
4. **Pull requests**: merges are always the owner's. Core #90 stays a draft by the owner's word. This hand-over branch is
   not for `main`: keep it or delete it as the owner says.
5. **The results page on the new account**: the session that wrote this was signed in with the personal account. Which
   page a session can reach depends on its account; see the companion file before the first publish.

## 4. Exact next steps

In the order of the clock. PY as in section 0; CPU only, `nice -n 19`, at most 4 threads for page and paper steps.

1. **Now**: load the memory (or `memory_copy/`), run `squeue` (2.1), `bash F/restart_after_holder_2026-12-15.sh` and read
   its output, re-arm the watchers (2.6), read the last lines of `RR/progress.txt`.
2. **About 17 Dec 09:00, `RR/gpu56/ring_cond_cpu_2026-12-16/CPU_DONE`**:
   `mkdir -p RR/gpu56/pull/run/kcond_ring/cond && cp -p RR/gpu56/ring_cond_cpu_2026-12-16/cond/* RR/gpu56/pull/run/kcond_ring/cond/`,
   then `bash RR/flow_apply/scripts/finish_step5.sh` (remakes bands, summaries, `COMPARE_OLD_NEW.md`); read the line
   "conditional" of `RR/flow_apply/res/summary_chirp_mass_ring_sky.txt` (it must differ from the legacy kernel's).
3. **About 17 Dec 14:30, `F/FULL_lf_counts_iso_DONE`** (its home script writes `F/lf_counts_iso/summary.json`):
   `bash R/after_run_lands.sh <folder>`; if the erased-catalog script stops with a message, read it: it stops when the
   readings fixed before the run (section "lf_counts_iso" of `C/README.md`) do not decide, and then the sentence is
   written by hand. Read the subsection on the erased positions and open its figure (first time on real data), update
   the header line in `R/build_page.py` and the bullet in `R/make_summary_section.py`, publish (companion file, section 3).
   Then the paper: in `D`, `values.py`, `figures/make_figures.py`, tectonic (commands in `D/CHANGES.md`), the three gates,
   a `CHANGES.md` entry, a new draft to the owner. The paper's text for this result is decision 2.
4. **About 18 Dec 07:00, `RR/REAL_DONE`**: `after_real_done.sh` makes `RR/macros/out` and `MACRO_DIFF.md`; read the diff
   (check that no macro reads the ring kernel's conditional line), patch the lensing paper 2 draft
   (`B/lensing_scope_2026-11-07/paper_drafts/paper2_v2`; expected changes in `RR/macros/CHANGES_EXPECTED.md`), update the
   lensing page, send the draft. `cz_counts_run3` then starts by itself.
5. **About 18 Dec 20:45, `F/FULL_cz_counts_wide_DONE`**: wait for `F/cz_counts_wide/summary.json`, then
   `bash R/after_run_lands.sh <folder>`; read the wide-prior subsection and open its two-panel figure (first time on
   real data); `R/build_page.py` header line; publish; paper Sec. IV A.
6. **About 19 Dec 18:00, `F/FULL_cz_counts_run3_DONE`**: NOT prepared. `C/scripts/read_full.py` knows second runs only
   (`SECOND_RUNS`): extend the reader, the page sections that pool the main result, `R/make_wideprior_section.py`'s twin
   of the main result, and the paper's `values.py` to three runs (pooled posterior of three; ln Z mean with
   sd / sqrt(3)). Then decision 3.
7. **About 20-21 Dec**: `lf_counts_iso_run2` (first `$PY F/lf_counts_iso/summarise_lf_iso.py --json F/lf_counts_iso/summary.json > F/lf_counts_iso/summary.txt`,
   then the page pass); `prod_iso` (first `$PY F/prod_iso/summarise_prod_iso.py --json F/prod_iso/summary.json > F/prod_iso/summary.txt`,
   then the page pass; its evidence check may stop the script: that is a result to write up, not a failure);
   `cz_counts_wide_run2` and `lf_counts_wide` (page pass after their summaries). Ask decision 1 before these end.
8. **22 Dec 22:16**: holder change. Check that 1854687 starts; the owner starts the sessions; restart script; watchers.
9. Owed, no date: the selection readings of the chains with a counts term, on the CPU (about 4 h with 8 threads each;
   no reported number uses them; route in section "lf_counts_wide" of `C/README.md`).

## 5. Rules that a new session must not break (the full list is in the memory)

- No Slurm job of ours on MIKO; never a second holder; GPU steps only through `gpu_run.sh`. Leave HENON and the owner's
  rita jobs alone. DESI work takes the H100 before lensing work; the cards must not idle.
- A script that a running process may be reading is replaced by rename (copy, then `mv`), never edited in place.
- A new result is never reported from one landed file alone: pool sampler runs as the summaries do, state the run-to-run
  scatter, never merge different simulated realizations, never call something "ruled out".
- Check a worker's output before it reaches the owner or a landing. Never give workers the confidential draft named in
  the memory.
- Every ask to the owner is a multiple-choice question. Merges, the next runs and the papers' claims are the owner's.
- No pip or conda change in a shared environment. Keep host memory small on miko (it hosts live sessions).
- This repository is public: no unpublished number, address or page id goes into a commit, a pull request or an issue.

## 6. Work on the data disk that is not in git (all of it; nothing was lost by not committing)

The chains, drivers, page scripts and paper sources live under `B` and have never been in a repository. Changed or
created on 15-16 Dec, each with a dated copy of what it replaced:
`C/jobs/run_full.sh`, `C/jobs/fixed_2026-12-15/`; `F/restart_after_holder_2026-12-15.sh`, `F/restart_home_scripts.sh`;
`F/cz_counts_wide_run2/`, `F/lf_counts_iso_run2/`, `F/prod_iso/`, `F/cz_counts_wide/a100/gaia_handover_2026-12-16/`,
`F/lf_counts_iso/summarise_lf_iso.py`, `F/cz_counts_iso/summary.json` (+ `summary.one_run_2026-12-14.json`);
`R/build_page.py`, `R/make_poserased_section.py`, `R/make_wideprior_section.py`; `D/main.tex`, `D/values.py`,
`D/macros.tex`, `D/CHANGES.md`, drafts 2.5 and 2.6; `RR/flow_apply/scripts/cached_run.py`, `RR/flow_apply/ext/cond_eval.py`,
`RR/flow_apply/res/` (summaries, `COMPARE_OLD_NEW.md`, the note on the ring kernel), `RR/gpu56/ring_cond_cpu_2026-12-16/`;
`C/README.md` (sections `cz_counts_wide_run2`, `prod_iso`, `lf_counts_iso_run2`).

In this checkout only this file is new. `astra/` and `shared/` are untracked on purpose (another model's figures and the
file mailbox with it); do not stage them.
