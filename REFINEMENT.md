# Matched refinement study

The manuscript separates the archived comparison from new runs using the same mesh and stepping settings for each medium. This document covers the latter. All measurements here describe a phase field. A travel distance in these files cannot be interpreted as measured crack extension.

## Repeat the analysis from the saved fields

Use the environment in README.md. From the repository root, run

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.grid_summary
python -m analysis.grid_plot
python -m pytest -q tests/test_grid_study.py tests/test_grid_native.py
~~~

The summary reads cycle records and field arrays. It recomputes crossings, the damage integral over the first 300 micrometres, passage times, differences and simulation diagnostics. A second calculation integrates the passage-time staircase over intervals defined by its breakpoints. The native tests compile a small example in a temporary directory if a compiler is available. The analysis and plotting commands require no compiler.

## Rerun a switch from saved air fields

Work on a copy because these commands replace the corresponding outputs. On Linux use a C++17 compiler, SciPy with LAPACK and the Python dependencies in the README. Set CXX to a compiler executable if g++ is unavailable. The compiled library is local to the machine.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -c 'from analysis.grid_full import build; build()'
python -m analysis.regrow from-fields 10_48_4_50
python -m analysis.grid_summary
~~~

The switch command runs fixed, increment and current in turn. Append a single rule name to select just that rule. Each switch starts at N = 20,387 and resolves cycle 20,388 with no jump. The hydrogen cases begin with unit normalised concentration. They represent prescribed uptake throughout the domain. They omit the initial gas charging transient.

## Recompute all new fields

In a fresh copy without a runs/grid directory, run the following calculation. This is a long, sequential CPU job. Use a separate comparison copy of the archived outputs.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.grid_full
~~~

The driver builds the mechanical kernel, checks fields against the sparse solver, grows twelve histories from zero, resolves one first burst without jumps and constructs five air states followed by fifteen switches. The driver uses an 800-pass ceiling throughout. Some original calculations stopped earlier under a 200-pass ceiling, with the same tolerance. An iteration count below 200 is unaffected by increasing the ceiling. For one failed attempt, the last accepted rows and the exception appear under audit. The successful retry at N = 15,238 needed 219 passes. The driver reproduces the accepted calculation only.

To restart after interruption with unchanged inputs, rerun the command in the same working copy. Each history has a local checkpoint after every ten resolved cycles and at bursts. The driver reuses completed air states. Never reuse that cache across changes to inputs, code or numerical libraries. A preparation may also use an optional local branch checkpoint from an identical air trajectory before the final jump is limited. The clean replay grows each air state from zero. The final air cycle is always resolved.

## Reading results/grid

A tag such as A_10_48_4_50 gives the medium and rule, radial spacing in micrometres, number of angular divisions, steps per cycle and local damage jump limit in thousandths. A denotes air, F the fixed threshold and R retrospective weighting. I weights each increment at its own threshold and is implemented here only for the first cycle after the switch. The 72-division variant covers the switch only. R_10_48_4_0 stops after the first burst. All twelve other zero-history series stop at the first stored position of at least 250 micrometres.

| Location | Contents |
| --- | --- |
| A_*, F_*, R_* | Cycle histories with crack_length in mm. Zero staggered passes indicate a skipped block. The cycle column is the cycle index. Solves, Newton iterations, maximum scaled residual and iteration maxima are cumulative. The NPZ files at bursts contain nodal damage, ligament and face indices, and p in mm. |
| histories.csv, bursts.csv, matched.csv | Individual cycle counts, burst positions, mean passage times and matched air-to-hydrogen ratios over 100 to 250 micrometres. Traversal times use the difference between endpoint passage times. |
| no_skip.csv | First-event timing relative to the run without skipped cycles, with positive values indicating a later event. |
| regrown/*_air.csv, regrown/initial/ | Air preparation traces and five full states with internal variables, including plastic and fatigue histories. Position a is in mm. |
| regrown/*_fixed, *_increment, *_current | CSV diagnostics and NPZ fields. Here p and the reported lengths are in micrometres. The field prepeak contains the unweighted increment before the peak divided by the air threshold. The field qpeak is the local hydrogen factor at the start of the peak step. |
| restart.csv | Movement at 0.95, integral, face and path diagnostics and the smallest and largest R minus I differences over 91 cutoffs. The readings of a field are dependent. |
| solver_check.csv, replication.csv | Field comparisons against sparse LU and overlap of cycle records with earlier runs. Relative field differences divide by the reference Euclidean norm with a floor of 1e-14. |

The archive jumps from cycle 3 to 1,868 in air. Both implementations using the documented inputs jump to 3,461. Keep the two air series separate. The original cause remains unknown. Tight agreement between two implementations of the same model cannot establish physical accuracy or an asymptotic convergence rate.
