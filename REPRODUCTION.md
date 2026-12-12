# Verification scope

## Direct calculations
The scripts evaluated the local coefficient relation and its domain, assembled the original finite-element damage problem at the saved air state and checked the unprojected energy inequality with an independently assembled system. The first cycle after restart was recomputed in air, with both proportional transfers and both local matching transfers. Both retained-history results come from the first resolved row of their respective control CLI runs. The peak iterations converged in 20 passes for retain0 and 85 for retain1. CSV entries at cycle 20,388 count one elapsed cycle from the stored state. The proposed alternative accumulation law in the discussion is not used by the solver.

New zero-history checks use the leading records through the first burst. virgin0 has the fixed threshold, virgin1 the scaled threshold and halfJump1 the scaled threshold with half the permitted damage increment for cycle jumps. These three controls gave first events at 4750, 518 and 523 cycles. Repeating the nominal scaled case reproduced the archived first event. A first-event check cannot verify a late-time crack-growth rate.

## Numerical checks added in this revision

The unprojected bound and new common-obstacle bound have distinct reference solutions. Use the constrained air solution for the second bound. Projected residuals are normalised by the stiffness diagonal. The initial ligament field can have a disconnected region above the cutoff. The reported fronts are last crossings along the ligament. They do not prove crack connectivity. The new diagnostic checks 91 levels and integrates the nodal damage increase over the first 300 micrometres.

The resolution analysis changes the number of increments only for the first resumed cycle. All trial states reuse the original air checkpoint. The four-increment retained results are the pre-existing single-cycle baselines. No assertion about late-time convergence is intended. Column integrated_history_increment in the optional raw resolution outputs integrates the change in accumulated fatigue energy density over the half-disc area, not over the one-dimensional ligament.

## Archived evidence
All reported multi-event numerical comparisons are reconstructed from the supplied data. The air trajectory in data/air10_ref.csv contains the 428-row checkpoint history. The script verifies this match before doing the passage calculations. The other X65 histories come from data/x65_rerun, including the zero-history hydrogen pair. No independent full-life replication is implied. The archived CSV files are numerical records and should never be presented as measured crack-growth data.

## Software checks
RESULTS_LOG.txt gives the local pytest summary. Three slow equivalence checks are opt-in. All three passed when run separately. Their logs follow the default suite in RESULTS_LOG.txt. The two optional gradient-flow test modules need DOLFINx, which was unavailable in the test environment. The pytest warning comes from a third-party plugin. The tests of the finite-history map, coverage transformation, damage response, integral, bound and primary event records ran locally.

The notebook in this version replaces the original Colab-specific setup. Use the command-line route in README.md to regenerate data without installing a notebook application.
