# Verification scope

## Matched histories and first-cycle switches

See REFINEMENT.md for the comparisons using newly prepared air and hydrogen histories, archived field checks and the no-jump calculation. The results are in results/grid. REFINEMENT_TESTS.txt records the previous default test run. See AUDIT_TESTS.txt for this version. The sections below document the original comparisons retained in this revision.

## Switch experiment with the archived air state

The history revision adds seven coupled cycles, 324 mechanical solves and 637 paired cutoff measurements in results/switch. The F and R controls reproduce the first resumed cycle from the earlier runs. The largest scaled residual among all mechanical solves is 2.826e-8, below the 1e-6 acceptance limit. The sweep of 90 uniform energy fractions includes two coefficient fields evaluated with two methods of enforcing irreversibility. Figure 4 uses the constrained solutions. The first resumed cycle uses the original clipping rule.

The common initial air state was grown on one mesh with a cycle-jump approximation. The study does not independently validate that state. It distinguishes prior exposure from the accumulation of new loading under controlled numerical conditions. The high-damage zone is disconnected from the initial face for F and I, so the displacement column in Table 5 is not a measured crack extension.

HISTORY_TESTS.txt records the previous history revision. JOURNAL_TESTS.txt and RESULTS_LOG.txt describe earlier versions. See README.md for fast checks and commands to repeat the coupled calculations.

## Earlier direct calculations
The scripts evaluated the local coefficient relation and its domain, assembled the original finite-element damage problem at the saved air state and checked the unprojected energy inequality with an independently assembled system. The first cycle after restart was recomputed in air, with both proportional transfers and both local matching transfers. Both retained-history results come from the first resolved row of their respective control CLI runs. The peak iterations converged in 20 passes for retain0 and 85 for retain1. CSV entries at cycle 20,388 count one elapsed cycle from the stored state. The original cyclic solver implements F and R. A separate one-cycle driver now implements I as well as both controls. It preserves the solver files used for the earlier comparisons.

New zero-history checks use the leading records through the first burst. virgin0 has the fixed threshold, virgin1 the scaled threshold and halfJump1 the scaled threshold with half the permitted damage increment for cycle jumps. These three controls gave first events at 4750, 518 and 523 cycles. Repeating the nominal scaled case reproduced the archived first event. A first-event check cannot verify a late-time crack-growth rate.

## Checks on archived calculations

The unprojected bound and new common-obstacle bound have distinct reference solutions. Use the constrained air solution for the second bound. Projected residuals are normalised by the stiffness diagonal. The initial ligament field can have a disconnected region above the cutoff. The reported fronts are last crossings along the ligament. They do not prove crack connectivity. The new diagnostic checks 91 levels and integrates the nodal damage increase over the first 300 micrometres.

The archived-state resolution analysis changes the number of increments only for the first resumed cycle. All trial states reuse the original air checkpoint. The four-increment retained results are the pre-existing single-cycle baselines. No assertion about late-time convergence is intended. Column integrated_history_increment in the optional raw resolution outputs integrates the change in accumulated fatigue energy density over the half-disc area, not over the one-dimensional ligament.

## Archived evidence
The archived multi-event comparisons are reconstructed from the supplied data. The matched histories have their own files in results/grid. The air trajectory in data/air10_ref.csv contains the 428-row checkpoint history. The script verifies this match before doing the passage calculations. The other X65 histories come from data/x65_rerun, including the zero-history hydrogen pair. No independent full-life replication is implied. The archived CSV files are numerical records and should never be presented as measured crack-growth data.

## Software checks
RESULTS_LOG.txt gives the earlier local pytest summary. Three slow equivalence checks are opt-in. All three passed when run separately. Their logs follow the default suite in RESULTS_LOG.txt. The two optional gradient-flow test modules need DOLFINx, which was unavailable in the test environment. The pytest warning comes from a third-party plugin. The tests of the finite-history map, coverage transformation, damage response, integral, bound and primary event records ran locally.

The notebook in this version replaces the original Colab-specific setup. Use the command-line route in README.md to regenerate data without installing a notebook application.
