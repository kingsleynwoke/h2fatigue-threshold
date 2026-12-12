"""Export only the prefix through the first burst. No extrapolation of later events."""

import csv

from .core import ROOT


def export(name):
    records = []
    with (ROOT / "runs" / name / "record.csv").open() as f:
        last = 0.0
        for r in csv.DictReader(f):
            a = float(r["crack_length"])
            records.append(r)
            if a - last > 0.005:
                assert int(r["cycle"]) == int(records[-2]["cycle"]) + 1
                assert int(r["staggered_passes"]) < 200
                break
            last = a
        else:
            raise ValueError(f"{name} has no first event yet")
    dest = ROOT / "results" / "first_event"
    dest.mkdir(parents=True, exist_ok=True)
    with (dest / (name + ".csv")).open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    print(name, len(records), r)


if __name__ == "__main__":
    import sys

    for name in sys.argv[1:]:
        export(name)
