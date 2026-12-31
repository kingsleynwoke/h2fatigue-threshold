> **Paper under revision.** The paper is being revised. Its results come from simulations only and still need an experiment that switches from air to hydrogen. The text below describes the earlier version. The earlier paper is kept in the [archive-old-version](https://github.com/kingsleynwoke/h2fatigue-threshold/tree/archive-old-version) branch.

# h2fatigue-threshold

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/kingsleynwoke/h2fatigue-threshold/blob/main/notebooks/colab_runner.ipynb)

Computational companion to **Fatigue history after a switch from air to hydrogen in phase-field models of fracture**. This standalone repository belongs to Paper 2 in the numbered research archive. It contains no inspection-interval estimator, pipeline operating recommendation or fitted Paris law. The numerical results are research calculations. They have no qualification for service-life decisions.

## Run in Google Colab

Click the **Open in Colab** badge above to launch [notebooks/colab_runner.ipynb](notebooks/colab_runner.ipynb) directly in Google Colab (pure NumPy/SciPy — no FEniCSx/DOLFINx installation required). It visualizes the 2D polar B-bar Q4 mesh ($h=10\text{ }\mu\text{m}$ and $h=\ell/5=4\text{ }\mu\text{m}$), runs the test suite, and reproduces every study and figure.

## Air checkpoint audit

See [AIR_REPLAY.md](AIR_REPLAY.md) for two replays of the archived cycle sequence. AUDIT_TESTS.txt records the default test suite on this version.

## Transient-ingress switch, generalized-$p$ verification, and Reviewer-2 robustness studies

The current revision adds:
- `analysis/transient_switch.py`: verifies the generalized-exponent Carrara matching algebra ($F_p(v)=[2/(1+v)]^p$, $p=2$ and $p=1.25$) in `results/generalized_p.csv` and simulates a five-cycle air-to-hydrogen switch starting from zero interior hydrogen ($C_0=0$) at $1.0\text{ Hz}$ and $46.99\text{ Hz}$ (`results/transient_switch.csv`, `results/transient_profiles.npz`, `manuscript/figures/transient.pdf`), together with a pre-saturated one-cycle cross-check reproducing the reference row of Table 6 identically.
- `analysis/r2_studies.py`: runs (i) the strict face-connected moving-boundary hydrogen BC check at $1.0\text{ Hz}$ and $46.99\text{ Hz}$ (`results/r2_connected_bc.csv`), (ii) partial-coverage one-cycle switches at $E_b=35, 40, 45\text{ kJ/mol}$ (`results/r2_partial_coverage.csv`), and (iii) long-term multi-burst post-switch trajectories of F, I, and R from the retained reference air precrack without proportional rescaling (`results/r2_long_fir.csv`, `results/r2_long_summary.csv`, `manuscript/figures/r2_lifecycle.pdf`).
- `analysis/r2_mesh4.py`: grows an independent air precrack to cycle 20,387 at the standard phase-field resolution $h=\ell/5=4\text{ }\mu\text{m}$ (8,640 quadrilaterals) and performs the one-cycle coupled switch for F, I, and R (`results/r2_mesh4.csv`).

Run:

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.transient_switch
python -m analysis.r2_studies
python -m analysis.r2_mesh4
~~~

## Matched numerical study

The current revision adds twelve matched long histories, one run without skipped cycles through its first burst and fifteen switches from five independently prepared air states. The [refinement guide](REFINEMENT.md) explains the records, exact rerun commands and the difference between the fresh and archived air trajectories. REFINEMENT_TESTS.txt records the previous refinement release.

## Reproduce the article

Run these commands from the repository root with CPython 3.12. The console commands assume a POSIX shell. On Windows, use the Python executable in the virtual environment in place of the activation command.

~~~sh
python -m venv .venv
. .venv/bin/activate
python -m pip install -r requirements-replay.txt
python -m pip install --no-deps -e .
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.reproduce
python -m analysis.switch_summary
python -m analysis.switch_figure
python -m analysis.grid_summary
python -m analysis.air_audit
python -m analysis.grid_plot
python -m pytest -q -rs
~~~

The fast analysis reads the archived cyclic records and saved air state. It performs new linear finite-element solves, recomputes passage times and regenerates the five original vector figures. The switch commands check the new fields and draw the sixth figure from the exposure sweep. The grid commands recalculate the matched comparisons and produce the seventh vector figure. These commands use the saved cycle trajectories. If the exact dependency versions are unavailable for your platform, install the compatible ranges using `python -m pip install -e ".[plot,test]"`. Small numerical differences are possible across sparse solvers. The checked-in inputs and outputs allow comparison.

## Testing how a threshold change affects past cycles

F is fixed, I weights each increment at the threshold in force when it occurred and R applies the current threshold to the entire history. These correspond to **fixed**, **increment** and **current** in the scripts. The new implementation is in the analysis folder. It deliberately leaves the packaged solver unchanged. The one-cycle driver uses the same mechanics, state variables, peak staggering, transport and fatigue degradation. Both the old and new implementations are checked against the baseline movement and number of passes for F and R. Only F and R have older trajectories. The I calculation ends after one cycle.

The quick check above reads the supplied fields. To rerun all seven cycles and the sweep, start from a clean working copy. These commands overwrite their own outputs. The retrospective coupled case can take considerably longer than the other six.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.exposure
python -m analysis.switch fixed 4
for n in 4 8 16 32 64
do
  python -m analysis.switch increment "$n"
done
python -m analysis.switch current 4
python -m analysis.switch_summary
python -m analysis.switch_figure
python -m pytest -q tests/test_switch.py
~~~

Each run starts from the same saved state at cycle 20,387. The peak update precedes commitment of the peak increment. The step uses the concentration present at its start. The step after peak does not update damage. The first cycle has no jump. The input state already has unit normalised concentration. This procedure idealises the change of environment. It does not simulate gas filling or a charging transient from zero.

Files in results/switch use lengths in micrometres. For each run, the mechanics CSV records all equilibrium calls, including the final one after the peak iteration converges. The other per-run CSV records the two measures and the integrated unweighted history increment in newtons. NPZ files hold the position array, ligament indices, nodal damage before and after the cycle, peak hydrostatic stress, normalised pre-peak concentration, quadrature-point energy fractions, dimensionless peak coefficients and pre-peak unweighted increments in units of the air threshold. These fields support auditing. They omit the full plastic state required for another restart.

The summary routine independently recomputes 91 pairs of crossings per field and the ligament integral from the same first 31 nodes. For four steps it also reconstructs the three resistance fields from the first increment. The edge level is the highest minimum damage along any mesh-edge path from the crack face to the last ligament node above 0.95. A level above 0.95 certifies a path. A face maximum below 0.95 excludes all such connections in the continuous finite-element field. The auxiliary cell level allows diagonal shortcuts and cannot be used alone as evidence of connection. No claim follows about an actual fracture surface.

The uniform exposure sweep contains 90 fractions, two distinct coefficient fields per fraction and two solution methods. At zero new loading I is identical to F. The constrained residual column gives the active-set check for the paired constrained solution on both rows. The contour map uses ten subdivisions per element direction with bilinear interpolation of both geometry and damage. All measurements use the original fields.

## Where each result comes from

| Article | Inputs and routines | Outputs under results/ |
| --- | --- | --- |
| Transient ingress & generalized $p$ | analysis/transient_switch.py | transient_switch.csv, generalized_p.csv, figures/transient.pdf |
| Face-connected BC, partial coverage & post-switch lifecycle | analysis/r2_studies.py | r2_connected_bc.csv, r2_partial_coverage.csv, r2_long_fir.csv, r2_long_summary.csv, figures/r2_lifecycle.pdf |
| Standard $h=\ell/5=4\text{ }\mu\text{m}$ mesh check | analysis/r2_mesh4.py | r2_mesh4.csv |
| Matched settings | analysis/grid_summary.py, analysis/grid_plot.py | grid/matched.csv, grid/restart.csv, grid/no_skip.csv, figures/regrown.pdf |
| Exposure and continuity | analysis/exposure.py, analysis/connectivity.py, analysis/switch_figure.py | switch/exposure.csv, figures/switch.pdf |
| Resumed loading | analysis/switch.py and analysis/switch_summary.py | switch/summary.csv, switch/cutoffs.csv, individual fields and traces |
| Local matching | analysis/core.py and h2fatigue/fatigue.py | figures/matching.pdf |
| Material inputs | cases/x65/*.json, h2fatigue/models/boundary_layer/model.py | coverage.csv |
| Energy distribution and projected damage | analysis/core.py, air checkpoint | weights.csv, frozen.csv, figures/checkpoint.pdf |
| Error bound before projection | analysis/bound.py | bound.csv |
| Damage irreversibility | analysis/obstacle.py | obstacle.csv |
| Front sensitivity and integrated ligament damage | analysis/contours.py | contours.csv, figures/contours.pdf |
| Time resolution | analysis/resolution.py and analysis/summary_resolution.py | resolution/, resolution_summary.csv |
| Coupled restart | analysis/one_cycle.py and analysis/record_first.py | one_cycle/ |
| Burst positions and waiting times | data/air10_ref.csv, data/x65_rerun/*.csv | events.csv, figures/histories.pdf |
| First passages and sensitivity | analysis/reproduce.py | passages.csv, ratios.csv, windows.csv, figures/targets.pdf |
| Additional zero-history checks | cases/controls/*.json | first_event/ |

In the output CSV files, lengths are in mm except columns marked um. Cycles count from the indicated starting state. A blank comparison or NaN means the trace did not reach that position. The window statistic integrates the first-passage staircase exactly. The plotted targets spaced one micrometre apart are separate from that quadrature.

For interactive use, open notebooks/Paper_2.ipynb in a Jupyter environment with the listed dependencies. The previous Colab notebooks pulled from a different repository. This notebook reads only the local copy.

## New calculations

To replay a single complete cycle from the stored state, use any subset of the following names. Each run writes a CSV in results/one_cycle. Omit the names to run them all. The default CLI run schedules can be long, especially if history is retained.

~~~sh
python -m analysis.one_cycle air10 satT satC match0 match1 retain0 retain1
~~~

- air10, satT and satC repeat the archived initialisation with air, the fixed threshold and the scaled threshold.
- match0 and match1 use the continuous local coefficient match at q = 0.11. The transport calculation then uses its computed local coverage.
- retain0 and retain1 carry the complete air history into hydrogen. The first resolved record of the equivalent CLI control can be exported using `python -m analysis.record_first retain0` or the corresponding name. This reads the first row before any extrapolated cycles. A result at the peak iteration cap must be checked before interpreting it.

## Verification revision

This version continues the history of the standalone Paper 2 repository from c5a9f83. No remote is required. The material model and the cyclic solver are unchanged. The new active set calculations operate only on the saved state. Their common admissible set is the same for all transfer conventions. Use the root-level replay command to recompute the obstacle solutions, their projected residuals, the contour sensitivity and the time-step summary.

To rerun the slower load-step trials, read the 16-step retry note below before using these commands. The first command defaults to all five cases, or accepts case names after the module. Each run starts from the original cycle-20,387 checkpoint. A baseline stored in results/one_cycle supplies the four-step retained-history values. New runs for those cases use eight and sixteen increments. The two retained cases may take appreciably longer than the air and proportional cases.

~~~sh
python -m analysis.resolution
python -m analysis.retry
python -m analysis.reproduce
~~~

The contour scan varies only the measurement cutoff on the stored and recomputed frozen fields. It does not change the transport boundary condition or rerun cyclic crack growth. The field integral uses only the first 0.30 mm of the ligament on the original mesh.

## Full cyclic calculations

~~~sh
python -m h2fatigue.cli run cases/x65/scrC_h2.json --out runs
python -m h2fatigue.cli run cases/controls/virgin0.json --out runs
python -m analysis.first_event virgin0
~~~

Repeat with the desired JSON file. The extractor reads through the first advance exceeding 0.005 mm and rejects a missing event or an unresolved peak at the iteration limit. It does not fill the rest of the trajectory. The new controls use virgin0 (fixed), virgin1 (scaled), virginAir and halfJump1 (scaled with jump increment 0.025). Run them in a clean output folder. Do not mix partial histories from different cases. The virginAir control uses the same base mesh as the air reference. Its stop position is 0.30 mm, beyond the end of the historic 0.25 mm target run.

The primary restart cases are air10, satT and satC. The higher loading uses air15 and satC15. The e40 and e45 inputs change both binding energy and the restart multiplier. Use the zero-history records scrC_h2 and scrC_h4 for the two hydrogen mesh spacings. The retained pressure parameter is overridden by the hydrogen concentration in these cases. No conversion to a service pressure is implied.

## Provenance and boundaries

The existing Python package originated in `code/h2fatigue`. Original case names and labels are preserved for traceability.

The paper uses `data/x65_rerun` and `data/air10_ref.csv`, with checkpoint `h2fatigue/data/x65/precrack_air_dK10.npz`. The article uses raw records for the passage statistics. The original software also supports a gradient-flow formulation and alternative plasticity options; their tests remain for provenance and do not establish any result in the revised paper.

For longer equivalence checks run `H2F_SLOW=1 python -m pytest tests/test_boundary_layer.py -q`. Optional gradient-flow tests require a compatible DOLFINx environment; the article analysis needs no DOLFINx.

## Provenance check

The numerical solver and original case definitions are carried over from the author's supplied archive. The added controls are in cases/controls. Reproduce the input comparison locally if you have the original ZIP.

~~~sh
python -m analysis.compare_source /path/to/2_landmark2_hydrogen_fatigue.zip
~~~

Of 58 files in the original Python package and original case folders, 55 are byte-identical. The other three have comment or docstring changes. All 22 Python modules have the same executable syntax after removing docstrings. This audit covers the author's uploaded ZIP. It makes no claim that the upload is identical to a live GitHub branch. The analysis scripts, tests, control cases, notebook, CI workflow and article outputs are additional or revised material. The archive is a standalone local Git history, with no configured GitHub remote.

## The 16-step retained-history retry

The default simulation of retain1 at 16 increments failed at the peak under the 60-iteration Newton limit. The failure is kept in results/retry/standard_failure.txt. The command for running all resolution cases is expected to stop on this last case on the reference platform. The following command runs the isolated retry and writes separate files. Then rerun the analysis.

~~~sh
python -m analysis.retry
python -m analysis.reproduce
~~~

The class in analysis/retry.py uses the packaged mechanics update. It logs each call to the mechanical solver and permits up to 180 iterations when the existing residual test would reject a solve at 60. It uses the original material law, return map, line search and acceptance thresholds. No change was made to the package's default mechanics routine. The first 60-iteration rejection in the replay occurs at mechanics call 37. The archived results/retry/mechanics.csv stores the norm at that limit, the initial norm and the final norm. Residuals are scaled by the maximum of one and the initial norm. The acceptance limit is 1e-6 for this scaled residual. This criterion is separate from the staggered damage tolerance of 1e-4.

The regression test checks the archived failure and residuals. Differences between numerical libraries and platforms may shift iteration counts. Save new runs separately if you need to preserve the original diagnostic trace.

## Two-column manuscript, Appendix B

The first-cycle controls now include 32 and 64 equal load increments for both laws with full retention of the air history. The air checkpoint is held fixed and the two case files differ only in name and the threshold exponent. The nonlinear solves are expensive. For a quick audit of the archived evidence run the two commands below.

~~~sh
python -m analysis.fine_summary
python -m pytest -q tests/test_fine_summary.py
~~~

For a full replay of the four additional runs, first use a fresh working copy and run the commands below from the repository root. Each call updates only its own trace and result. The summary uses the archived 8-step and 16-step results as well. A blank diagnostic field indicates that the older run did not record that quantity. Differences use the finer result as denominator.

~~~sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python -m analysis.refine_history 32 retain0
python -m analysis.refine_history 64 retain0
python -m analysis.refine_history 32 retain1
python -m analysis.refine_history 64 retain1
python -m analysis.fine_summary
~~~

The companion retry class retains the original acceptance threshold. The trace counts include an extra mechanical solve after peak damage converges. There are n plus the number of staggered passes in a complete cycle with n increments. A residual that fails at iteration 60 permits an extension to at most 180. The summary checks the scaled final residual of each solve and the residual at 60 whenever an extension occurred. The force unit in history_N follows from integrating an energy per unit volume over the two-dimensional half-disc. The sum is over quadrature points and includes their integration weights. A small change in this integral need not imply small changes at every point.
