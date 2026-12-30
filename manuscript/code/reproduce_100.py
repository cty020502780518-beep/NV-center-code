"""Reproduce the 100-spectrum paired comparison from frozen predictions.

Run from any directory with NumPy. Run reproduce.py first to regenerate the
predictions from the original weights. Neither entry point trains a model.
"""
import argparse
import csv
import json
from pathlib import Path

import numpy as np


ROOT = Path(__file__).resolve().parents[1]
METHODS = ("global", "state_offset", "state_offset_and_slope", "Blind", "Cascade")


def select_records(data, raw):
    """Match all 200 rows and all three columns, ignoring filenames and labels."""
    with np.load(data / "original_pool.npz", allow_pickle=False) as original:
        pool = original["raw"]
        training = original["actual_training_source"].astype(bool)
    if pool.shape != (103, 200, 3) or raw.shape != (110, 200, 3):
        raise ValueError("Expected 103 original and 110 archived spectra of shape (200, 3)")
    if not np.isfinite(raw).all() or not np.isfinite(pool).all():
        raise ValueError("Nonfinite values in spectral arrays")

    # Compare against the entire original pool, before any repeatability exclusions.
    matches = np.array([np.all(pool == spectrum, axis=(1, 2)) for spectrum in raw])
    if np.any(matches.sum(axis=1) > 1):
        raise ValueError("Ambiguous match in the original pool")
    keep = ~matches.any(axis=1)
    training_match = matches[:, training].any(axis=1)
    if keep.sum() != 100 or training_match.sum() != 2:
        raise ValueError("Expected ten original-pool matches including two training sources")
    membership = [
        {"sample_id": i, "included": int(keep[i]),
         "matched_pool_index": "" if keep[i] else int(row.argmax()),
         "matches_training_source": int(training_match[i])}
        for i, row in enumerate(matches)
    ]
    return keep, membership


def build_report(data, predictions):
    with np.load(data / "archived_evaluation_pool.npz", allow_pickle=False) as archive:
        keep, membership = select_records(data, archive["raw"])
        truth = archive["temperature"]
        state = archive["power_class"]

    rows = sorted(predictions, key=lambda row: int(row["sample_id"]))
    if [int(row["sample_id"]) for row in rows] != list(range(len(truth))):
        raise ValueError("Missing, duplicate or invalid sample_id")

    def column(name):
        return np.array([float(row[name]) for row in rows])

    if not (np.array_equal(truth, column("truth_C"))
            and np.array_equal(state, column("recorded_state"))):
        raise ValueError("Prediction labels do not match the archived records")
    classified = column("predicted_state")
    estimates = np.stack([column(method) for method in METHODS])
    if not np.isfinite(estimates).all() or not np.isin(classified, np.arange(9)).all():
        raise ValueError("Invalid temperature or power-state prediction")

    # All five methods use the very same 100 rows. Group by the recorded
    # setting for reporting only; the estimates already use the predicted state.
    errors = np.abs(estimates[:, keep] - truth[keep])
    mae = errors.mean(axis=1)
    table1 = []
    for k in range(9):
        group = state[keep] == k
        if not group.any():
            raise ValueError(f"No retained spectra for state {k}")
        table1.append({
            "laser_percent": (20, 50, 100)[k // 3],
            "microwave_dBm": (-5, 0, 5)[k % 3],
            "n": int(group.sum()),
            **dict(zip(METHODS[:3], errors[:3, group].mean(axis=1).tolist())),
        })
    table1.append({"laser_percent": "total", "microwave_dBm": "", "n": int(keep.sum()),
                   **dict(zip(METHODS[:3], mae[:3].tolist()))})
    table2 = [
        {"method": method, "n": int(keep.sum()), "MAE": float(e.mean()),
         "RMSE": float(np.sqrt(np.mean(e**2))), "P95": float(np.percentile(e, 95))}
        for method, e in zip(METHODS, errors)
    ]

    correct = classified == state
    counts = {
        "n_archived": len(truth),
        "n_paired": int(keep.sum()),
        "excluded_sample_ids": np.flatnonzero(~keep).tolist(),
        "excluded_training_matches": sum(r["matches_training_source"] for r in membership),
        "setting_correct_archived": int(correct.sum()),
        "setting_correct_paired": int(correct[keep].sum()),
        "gain_joint_vs_global_pct": float(100 * (1 - mae[2] / mae[0])),
        "gain_cascade_vs_blind_pct": float(100 * (1 - mae[4] / mae[3])),
        "n_improved_joint_vs_global": int((errors[2] < errors[0]).sum()),
        "n_worse_joint_vs_global": int((errors[2] > errors[0]).sum()),
        "n_abs_error_le_0.6_C": dict(zip(METHODS, (errors <= 0.6).sum(axis=1).tolist())),
        "mean_abs_joint_cascade_difference_C": float(
            np.mean(np.abs(estimates[2, keep] - estimates[4, keep]))
        ),
    }
    return {"table1": table1, "table2": table2, "membership": membership, "counts": counts}


def write_report(report, out):
    out.mkdir(parents=True, exist_ok=True)
    for name in ("table1", "table2", "membership"):
        rows = report[name]
        with (out / f"{name}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    counts = report["counts"]
    (out / "counts.json").write_text(json.dumps(counts, indent=2, allow_nan=False) + "\n",
                                     encoding="utf-8")
    print(f"paired100: {counts['n_paired']} of {counts['n_archived']} spectra")
    for row in report["table2"]:
        print(f"{row['method']:24} MAE={row['MAE']:.3f}  RMSE={row['RMSE']:.3f}  P95={row['P95']:.3f}")
    print(f"Joint vs global: {counts['gain_joint_vs_global_pct']:.1f}% lower MAE")
    print(f"Cascade vs Blind: {counts['gain_cascade_vs_blind_pct']:.1f}% lower MAE")


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--out", type=Path, default=ROOT / "verification" / "paired100")
    args = cli.parse_args()
    with (ROOT / "verification" / "reproduced_predictions.csv").open(
        encoding="utf-8-sig", newline=""
    ) as stream:
        report = build_report(ROOT / "data", csv.DictReader(stream))
    write_report(report, args.out)
