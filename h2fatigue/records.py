"""Run folder: parameters, manifest, step record, states and checkpoints.

Layout of one run folder:

    parameters.json      the case, as run
    manifest.json        package version, start and end times, computer, status
    mesh.h5              the mesh (written by the model)
    record.csv           one row per recorded step
    state_<cycle>.h5     full state at chosen cycles; time and cycle stored as attributes
    checkpoint.h5        latest restart point
    checkpoint_prev.h5   the one before, kept in case a write is cut off
    fields.xdmf, .h5     fields for ParaView (gradient_flow); rebuilt from the states on resume

HDF5 files are written to a temporary name first and then renamed, so a session that stops
during a write never leaves a damaged file behind.
"""
from __future__ import annotations

import csv
import datetime as _dt
import json
import os
import platform
import socket
import time
from pathlib import Path

import h5py
import numpy as np

from . import __version__


def _now():
    return _dt.datetime.now(_dt.timezone.utc).isoformat(timespec="seconds")


def _retry(write, waits=(5, 20, 60)):
    """Run write(); if it raises OSError, wait and try again. A network drive such as Google Drive
    can refuse to create a file for a moment; after the last wait the error is raised."""
    for wait in waits:
        try:
            return write()
        except OSError:
            time.sleep(wait)
    return write()


def write_h5(path, arrays, attrs=None):
    """Write named arrays (and scalar attributes) to an HDF5 file, atomically."""
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")

    def write():
        with h5py.File(tmp, "w") as f:
            for key, val in arrays.items():
                if val is None:
                    continue
                f.create_dataset(key, data=np.asarray(val), compression="gzip", compression_opts=4)
            for key, val in (attrs or {}).items():
                f.attrs[key] = val
        os.replace(tmp, path)

    _retry(write)


def read_h5(path):
    """Read every dataset and attribute of an HDF5 file into two dictionaries."""
    with h5py.File(path, "r") as f:
        arrays = {k: f[k][()] for k in f.keys()}
        attrs = {k: (v.item() if hasattr(v, "item") else v) for k, v in f.attrs.items()}
    return arrays, attrs


class RecordMismatch(RuntimeError):
    """record.csv does not match the checkpoint, so the run cannot continue from it."""


class RunFolder:
    """One run: creates the folder, writes the files, finds the latest checkpoint.

    Every checkpoint also holds the record up to that step, so a resumed run restores record.csv
    from the checkpoint. It does not rely on record.csv, which a session stopped while the drive
    was still uploading can leave incomplete.
    """

    def __init__(self, path, case=None, columns=None):
        self.path = Path(path)
        self.path.mkdir(parents=True, exist_ok=True)
        self.columns = list(columns) if columns else None
        self._record = None
        self._rows = []                      # the record so far, stored with every checkpoint
        if case is not None:
            case.save(self.path / "parameters.json")

    # ------------------------------------------------------------------ manifest
    def manifest(self):
        p = self.path / "manifest.json"
        return json.loads(p.read_text()) if p.exists() else {}

    def update_manifest(self, **entries):
        m = self.manifest()
        if not m:
            m = {"package": "h2fatigue", "version": __version__, "created": _now(),
                 "host": socket.gethostname(), "platform": platform.platform(),
                 "python": platform.python_version(), "status": "created"}
        m.update(entries)
        m["updated"] = _now()
        tmp = self.path / "manifest.json.tmp"

        def write():
            tmp.write_text(json.dumps(m, indent=2) + "\n")
            os.replace(tmp, self.path / "manifest.json")

        _retry(write)
        return m

    # ------------------------------------------------------------------ record
    def append(self, row):
        """Append one row (a dict with the record's columns) to record.csv."""
        if self.columns is None:
            self.columns = list(row)
        if self._record is None:
            path = self.path / "record.csv"
            new = not path.exists() or path.stat().st_size == 0
            self._record = open(path, "a", newline="")
            self._writer = csv.DictWriter(self._record, fieldnames=self.columns)
            if new:
                self._writer.writeheader()
        self._writer.writerow({k: row[k] for k in self.columns})
        self._record.flush()
        self._rows.append([float(row[k]) for k in self.columns])

    def start_fresh(self):
        """Remove the record and the checkpoints of an earlier attempt, on disk and in memory."""
        self.close()
        self._rows = []
        for stale in ("record.csv", "checkpoint.h5", "checkpoint_prev.h5"):
            (self.path / stale).unlink(missing_ok=True)

    def restore_record(self, arrays, attrs, check_steps=False):
        """Make record.csv end exactly at the checkpoint (arrays, attrs).

        A checkpoint that holds the record is used as it stands. An older checkpoint has none:
        then record.csv is cut at the checkpoint time and, with check_steps (one row per step),
        checked to hold one row for each of the checkpoint's steps and to end at its time.
        RecordMismatch is raised when it does not.
        """
        last_time = float(attrs["time"])
        if "record" in arrays:
            self.close()
            self.columns = str(attrs["record_columns"]).split(",")
            self._rows = np.atleast_2d(np.asarray(arrays["record"], dtype=float)).tolist()
            self._write_record([dict(zip(self.columns, r)) for r in self._rows])
            return
        if check_steps:
            rows = self._rows_up_to(last_time)
            steps = int(attrs["steps"])
            last = float(rows[-1]["time"]) if rows else float("nan")
            if len(rows) != steps or not abs(last - last_time) <= 1e-9 * max(1.0, abs(last_time)):
                raise RecordMismatch(f"record.csv has {len(rows)} rows up to t = {last:.4e}, the checkpoint "
                                     f"{steps} steps up to t = {last_time:.4e}")
        self.truncate_record(last_time)

    def _rows_up_to(self, last_time):
        """The rows of record.csv up to last_time, stopping at the first incomplete row."""
        path = self.path / "record.csv"
        if not path.exists():
            return []
        with open(path, newline="") as f:
            rows = list(csv.DictReader(f))
        cols = self.columns or (list(rows[0]) if rows else [])
        keep = []
        for r in rows:
            # A session stopped while writing can leave the last row incomplete; stop at the first bad row.
            if not _complete(r, cols) or float(r["time"]) > last_time * (1 + 1e-12):
                break
            keep.append(r)
        return keep

    def truncate_record(self, last_time):
        """Drop rows written after a checkpoint, so a resumed run continues without duplicates."""
        path = self.path / "record.csv"
        if not path.exists():
            return
        self.close()
        with open(path, newline="") as f:
            first = csv.DictReader(f).fieldnames
        cols = self.columns or list(first or [])
        self.columns = cols
        keep = self._rows_up_to(last_time)
        self._rows = [[float(r[c]) for c in cols] for r in keep]
        self._write_record(keep)

    def _write_record(self, rows):
        """Write record.csv in full under a temporary name, then rename it: never half a record."""
        path = self.path / "record.csv"
        tmp = path.with_suffix(".csv.tmp")

        def write():
            with open(tmp, "w", newline="") as f:
                w = csv.DictWriter(f, fieldnames=self.columns)
                w.writeheader()
                w.writerows(rows)
            os.replace(tmp, path)

        _retry(write)

    def close(self):
        if self._record is not None:
            self._record.close()
            self._record = None

    # ------------------------------------------------------------------ states and checkpoints
    def write_state(self, cycle, arrays, time):
        write_h5(self.path / f"state_{cycle:.12g}.h5", arrays, {"time": float(time), "cycle": float(cycle)})

    def states(self):
        """The state files as (time, path), earliest first; unreadable files are skipped."""
        found = []
        for p in self.path.glob("state_*.h5"):
            try:
                with h5py.File(p, "r") as f:
                    found.append((float(f.attrs["time"]), p))
            except (OSError, KeyError):
                continue
        return sorted(found)

    def write_checkpoint(self, arrays, time, cycle, extra=None):
        cur, prev = self.path / "checkpoint.h5", self.path / "checkpoint_prev.h5"
        if cur.exists():
            os.replace(cur, prev)
        attrs = {"time": float(time), "cycle": float(cycle)}
        attrs.update(extra or {})
        if self._rows:
            arrays = dict(arrays, record=np.asarray(self._rows, dtype=float))
            attrs["record_columns"] = ",".join(self.columns)
        write_h5(cur, arrays, attrs)
        self.update_manifest(last_checkpoint_time=float(time), last_checkpoint_cycle=float(cycle))

    def latest_checkpoint(self):
        """The newest readable checkpoint as (arrays, attrs), or None."""
        for name in ("checkpoint.h5", "checkpoint_prev.h5"):
            p = self.path / name
            if p.exists():
                try:
                    return read_h5(p)
                except OSError:
                    continue
        return None


def _complete(row, columns):
    """True if a record row has a number in every column."""
    for col in columns:
        val = row.get(col)
        if val is None or val == "":
            return False
        try:
            float(val)
        except ValueError:
            return False
    return True


def read_record(path):
    """record.csv as a dictionary of NumPy arrays, one per column."""
    data = np.genfromtxt(path, delimiter=",", names=True)
    data = np.atleast_1d(data)
    return {name: np.asarray(data[name], dtype=float) for name in data.dtype.names}


def repair_record(run_dir):
    """Repair a record in which an earlier attempt of the run comes before the final one.

    A gradient-flow run that was started again from the beginning (before version 0.2.1) kept the
    rows of the abandoned attempt in front of the new ones. The final attempt starts where the
    time falls back; its rows are kept if their number equals the steps of the last checkpoint.
    Returns a message saying what was done.
    """
    folder = RunFolder(run_dir)
    path = folder.path / "record.csv"
    if not path.exists():
        return "no record"
    with open(path, newline="") as f:
        reader = csv.DictReader(f)
        cols, rows = list(reader.fieldnames or []), list(reader)
    times = np.array([float(r["time"]) for r in rows])
    back = np.flatnonzero(np.diff(times) < 0)
    if back.size == 0:
        return "ok"
    final = rows[back[-1] + 1:]
    ck = folder.latest_checkpoint()
    steps = int(ck[1]["steps"]) if ck and "steps" in ck[1] else None
    if steps != len(final):
        return (f"not repaired: the last attempt has {len(final)} rows, the checkpoint {steps} steps; "
                f"delete the folder to run it again")
    folder.columns = cols
    folder._write_record(final)
    arrays, attrs = ck
    arrays["record"] = np.array([[float(r[c]) for c in cols] for r in final])
    attrs["record_columns"] = ",".join(cols)
    write_h5(folder.path / "checkpoint.h5", arrays, attrs)
    return f"repaired: kept the {len(final)} rows of the final attempt, dropped {len(rows) - len(final)} earlier rows"
