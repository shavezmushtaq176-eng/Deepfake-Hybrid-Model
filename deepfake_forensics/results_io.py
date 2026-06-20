"""Small I/O helpers for prediction files and result tables."""

import csv
import json
import os


def load_predictions(path):
    """Read a predictions CSV with columns: sample_id, y_true, pv, pa."""
    ids, y, pv, pa = [], [], [], []
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            ids.append(row["sample_id"])
            y.append(int(row["y_true"]))
            pv.append(float(row["pv"]))
            pa.append(float(row["pa"]))
    return ids, y, pv, pa


def save_table_csv(rows, header, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


def save_json(obj, out_path):
    os.makedirs(os.path.dirname(out_path) or ".", exist_ok=True)
    with open(out_path, "w") as f:
        json.dump(obj, f, indent=2)
