# h2fatigue

Phase field simulation of hydrogen-assisted fatigue crack growth in pipeline steels.

The package holds the two models of the paper *Phase field modelling of hydrogen-accelerated fatigue in pipeline steels: the role of the fatigue threshold*:

- `boundary_layer`: elastoplastic phase field fatigue model of an X65 crack tip under small-scale yielding (NumPy and SciPy only).
- `gradient_flow`: thermodynamically consistent gradient-flow model of a notched specimen with switchable hydrogen couplings (FEniCSx).

Both models share the hydrogen laws, the fatigue laws, the cyclic loading, the time-step control and the run output, which live in one place each.

## Status

| Milestone | Content | State |
| --- | --- | --- |
| 1 | Package skeleton, shared modules, tests, Colab setup notebook | Done |
| 2 | `boundary_layer` model, reproduction of the paper's X65 runs | Done |
| 3 | `gradient_flow` model, verification studies, Colab run notebooks | In progress |
| 4 | Simulation campaign | Planned |
| 5 | Paper update | Planned |

## Install

In Colab, open `notebooks/0_setup.ipynb`. Locally:

```bash
pip install -e ".[test]"
pytest
```

`pip install -e` installs the package from this folder in editable mode, so code changes take effect without reinstalling. `pytest` runs the tests in `tests/`.

## Quick use

```bash
h2fatigue hydrogen --pressure 10 --fraction 1.0 --temperature 293.15 --binding-energy 30
```

prints the lattice hydrogen concentration in equilibrium with the gas, the grain-boundary coverage, the toughness factor and the predicted acceleration of fatigue crack growth for both threshold choices.

```bash
h2fatigue new-case boundary_layer my_case.json
h2fatigue check my_case.json
```

writes a case file with documented defaults and checks it before a run.

## Running the X65 model

```bash
h2fatigue run cases/x65/satT.json --out runs
h2fatigue batch cases/x65/*.json --out runs --max-hours 11
h2fatigue batch cases/*/*.json --out-root runs --max-hours 11   # every set, each in runs/<set>
h2fatigue verify-x65 runs
```

`run` runs one case. `batch` runs every listed case side by side, one per processor core; run it again after an interruption and it skips finished runs and resumes the others from their last checkpoint. `verify-x65` compares the runs with the X65 records published with the paper (`h2fatigue/data/x65/reference`).

The case files in `cases/x65` are the runs of the paper. The case files in `cases/x65_help` test hydrogen-enhanced localised plasticity (HELP) in the same X65 model: the yield stress falls with the trap coverage, $\sigma_y = \sigma_{y0}\max(1 - \kappa_H\theta, 0.5)$, alone (`help_only_k03`, decohesion off) and together with decohesion (`helpT_k01`, `helpT_k03`, `helpC_k03`). Both couplings are model options (`help_kappa`, `decohesion`) and are off and on respectively by default, so the paper runs are unchanged. Most start from the air precrack at a stress intensity range of 10 MPa sqrt(m), shipped as `h2fatigue/data/x65/precrack_air_dK10.npz`.

`tests/legacy/full_model_v2.py` is the original script published with the paper. `H2F_SLOW=1 pytest tests/test_boundary_layer.py` checks that the package reproduces it exactly.

## Running the gradient-flow model

Needs FEniCSx 0.9 and Gmsh (in Colab: `notebooks/0_setup.ipynb`).

```bash
h2fatigue batch cases/gradient_flow/*.json --out runs_gf --max-hours 11
h2fatigue report-gf runs_gf --figure runs_gf/crack_curves.png
```

The specimen is the notched rectangle of the thesis. The mesh is chosen with `model_options.mesher`:

| Mesher | Use | Mesh |
| --- | --- | --- |
| `thesis` (default) | Campaign runs | The thesis code `create_mesh(dv)` in FEniCSx: element size 2H/dv, then `thesis_passes` refinements in \|y\| < 1, 0.5, 0.25, ... (defaults dv = 8, 5 passes, 31,017 cells) |
| `band` | Mesh convergence study | Same method, with the element size set to `mesh.h_over_ell` times epsilon over the whole damage zone |
| `structured` | Reproducing the paper runs | The graded grid of `he_gf_v4.py` |
| `gmsh` | Alternative | Gmsh size field |

Every run records the largest element size in the damage zone in `manifest.json` and warns in the log if it exceeds epsilon/2.

`notebooks/2_verify.ipynb` runs the verification studies (spatial and temporal convergence, energy balance, time rescaling).

`tests/legacy/he_gf_v4.py` is the FEniCSx script behind the paper's gradient-flow results. The package corrects one point of it: the script also put $\partial F/\partial \boldsymbol P$ into the equation for the plastic strain, which is not part of the model in the paper. The script's option `--pvariation uc` applies the same correction, and `H2F_SLOW=1 pytest tests/test_gradient_flow.py` checks that the package, run with the script's settings, reproduces the corrected script.

## Run output

Every run writes one folder:

| File | Content |
| --- | --- |
| `parameters.json` | All settings of the run |
| `manifest.json` | Package version, start and end time, status |
| `mesh.h5` | The mesh |
| `record.csv` | One row per time step |
| `state_<cycle>.h5` | Full state at chosen cycles, with time and cycle stored inside |
| `checkpoint.h5`, `checkpoint_prev.h5` | Latest two restart points |
| `fields.xdmf`, `fields.h5` | Fields for ParaView (gradient-flow model) |
