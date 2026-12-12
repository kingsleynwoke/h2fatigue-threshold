"""One-cycle time refinement from the saved air state, without changing the model."""

import csv
import sys

from .core import ROOT
from .resolution import refine
from .retry import ExtendedBudget


def run(n, case="retain1"):
    dest = ROOT / "results" / "fine"
    dest.mkdir(exist_ok=True, parents=True)
    tag = f"{case}_{n}"
    ExtendedBudget.logpath = dest / f"{tag}_mechanics.csv"
    ExtendedBudget.logpath.write_text(
        "call,K_MPa_sqrt_mm,iterations,initial_norm,norm_after_60,final_norm,scaled_final_norm\n"
    )
    row = refine(case, n, model_cls=ExtendedBudget)
    row["max_iterations_allowed"] = 180
    with (dest / f"{tag}.csv").open("w", newline="") as out:
        writer = csv.DictWriter(out, fieldnames=row)
        writer.writeheader()
        writer.writerow(row)
    print(row)


if __name__ == "__main__":
    run(int(sys.argv[1]), *sys.argv[2:])
