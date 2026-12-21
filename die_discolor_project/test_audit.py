"""Self-check for die_inspector v4 manifest, threshold calibration, and notebook JSON."""

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(Path(__file__).resolve().parent))

import die_inspector  # noqa: E402


def main() -> None:
    good_dir = ROOT / "dataset_GOOD"
    ng_dir = ROOT / "dataset_NG"

    records, report = die_inspector.audit_and_build_manifest(good_dir, ng_dir)
    print("Audit report:", json.dumps(report, indent=2))

    assert report["raw_good_count"] == 68, f"Unexpected GOOD count: {report['raw_good_count']}"
    assert report["raw_ng_count"] == 36, f"Unexpected NG count: {report['raw_ng_count']}"
    assert report["conflict_count"] == 16, f"Expected 16 conflicts, got {report['conflict_count']}"
    assert "NG/IMG_20260915_152857.jpg" in report["excluded_files"], "Leadframe image must be excluded"

    good_hashes = {r["sha256"] for r in records if r["label"] == 0}
    ng_hashes = {r["sha256"] for r in records if r["label"] == 1}
    assert len(good_hashes & ng_hashes) == 0, "Found overlapping SHA-256 hashes in clean manifest!"
    assert report["clean_good_count"] == 52
    assert report["clean_ng_count"] == 19

    y_true = [0, 0, 0, 0, 0, 0, 1, 1, 1, 1, 1]
    y_prob = [0.05, 0.08, 0.12, 0.15, 0.18, 0.20, 0.009, 0.72, 0.80, 0.88, 0.95]
    thresh = die_inspector._calibrate_threshold(
        y_true, y_prob, min_threshold=0.25, max_threshold=0.90, beta=1.2
    )
    assert 0.25 <= thresh <= 0.72, f"Threshold out of expected range: {thresh}"
    print(f"Calibrated threshold unit check passed: {thresh}")

    nb_path = ROOT / "die_discolor_train.ipynb"
    nb_raw = nb_path.read_text(encoding="utf-8")
    nb = json.loads(nb_raw)
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 8, "Invalid notebook structure"
    assert "train_aoi_v4" in nb_raw and "DieAOIInspector" in nb_raw, "Notebook missing v4 calls"
    print("ALL SELF-CHECKS PASSED.")


if __name__ == "__main__":
    main()
