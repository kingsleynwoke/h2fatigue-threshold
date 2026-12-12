# Air checkpoint audit

## Question

Can the archived air state at cycle 20,387 be reconstructed by prescribing the recorded cycle numbers to the supplied solver? If the resulting fields differ, does this affect the comparison of the history rules when loading resumes in hydrogen?

## What the archive establishes

The history in h2fatigue/data/x65/precrack_air_dK10.npz matches the first 428 rows of data/air10_ref.csv. Its 240 resolved cycles and 188 jumps account for every row. The count of gaps greater than one equals the recorded jump count. The first example runs from 3 to 1,868, resolves 1,869 and then jumps to 1,873.

The supplied solver sets a flag after each jump. The following resolved cycle clears that flag and is ineligible for a jump. A further cycle must be resolved before another jump. The archive contains 138 overlapping pairs separated by one resolved cycle, all in the preparation of the precrack. The last of those pairs ends at cycle 13,124. There are no such pairs after cycle 20,387 or in the twelve fresh matched histories.

This observation excludes a single uninterrupted run of the supplied implementation with these recording conventions. It cannot identify an older implementation, changed settings or a restart that might have reset the flag. The archived state remains a supplied input. Its origin cannot be reconstructed fully from the records available here.

## Two diagnostic calculations

Starting with zero damage and history, we prescribe the cycle indices from the archived record. We use no stored field values, pass counts, burst times or target positions to steer the solver. The counts and fields are read for comparison. Both replays use the same extrapolation of fatigue history over each skipped interval. The immediate variant updates damage once at the end of the jump, as in the supplied solver. The deferred variant leaves damage unchanged until the next resolved peak. Both bypass the adaptive choice of jump size. These artificial schedules test sensitivity to the archived sequence. They do not establish which algorithm created the original fields.

Both replays first advance more than five micrometres at cycle 15,331. The archived event occurs at 15,197. The differences in the number of peak passes occur on 132 of 240 resolved cycles with immediate updating and 107 with deferred updating. Both final positions are within 0.62 micrometres of the archived position. The relative Euclidean differences of the nodal damage fields are about 4.1%. Agreement in a single position does not guarantee agreement in the fields.

As a further exploratory check, we restarted adaptive jumping after the first 139 prescribed jumps using the deferred update. At cycle 13,126 the standard controller chose 634 skipped cycles, compared with the recorded 224. That branch was stopped at the first discrepancy and supplies no results to the article. Its purpose was to test whether matching the early schedule sufficed to recover the later decisions.

After compiling the kernel, run `python -m analysis.air_probe` with the supplied intermediate state. Add `--regenerate` to reconstruct that state from zero.

## Reproduction

Use the environment in README.md. For the quick check run the following from the repository root.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.air_audit
python -m pytest -q tests/test_air_audit.py
~~~

For a full replay use a fresh working copy on Linux with a C++17 compiler. This replaces the replay outputs in that copy. The compiled mechanical kernel and dependency choices are described in REFINEMENT.md.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'from analysis.grid_full import build; build()'
python -m analysis.air_replay both immediate
python -m analysis.air_replay both deferred
python -m analysis.air_audit
~~~

Use the stage switch in place of both to rerun only the three switches from a saved replay state. The original, unmodified solver remains in h2fatigue. The new implementation supplies the cycle numbers in an analysis subclass.

## Output guide

All files below are in results/air_replay.

- schedule_conflicts.csv gives the start and end indices of the overlapping pairs. They are dependent events.
- summary.csv compares counts, positions and the first hydrogen cycle. All lengths in that table are in micrometres. The field errors are dimensionless.
- The immediate and deferred folders each contain replay.csv with positions in millimetres, state.npz with the full terminal air state and fields.csv with errors in the native units. The final column of fields.csv divides by the archived Euclidean norm with a denominator floor of 1e-14.
- Each folder also contains three CSV summaries and three NPZ field files for the first resumed cycle. The files follow the conventions in REFINEMENT.md.

The calculations are numerical diagnostics. Independent experimental validation still requires measurements under controlled, comparable exposure and loading conditions.

## First cycle after switching to hydrogen

All distances in this table are in micrometres. F retains the air threshold, I weights new increments at the threshold in force at each increment, and R applies the current threshold to the entire history.

| Timing during air jumps | Initial position | Movement under F | Movement under I | Movement under R | R minus I |
| --- | ---: | ---: | ---: | ---: | ---: |
| Immediate | 33.89 | 90.09 | 90.85 | 205.36 | 114.51 |
| Deferred | 33.88 | 89.92 | 90.48 | 205.38 | 114.91 |

The last column uses unrounded values. The difference between F and I is larger here than in the five adaptive comparisons. The small separation is sensitive to preparation and does not support a reliable ranking. The R minus I difference remains large. These prescribed schedules are additional diagnostic cases, outside the five-setting range in the abstract.
