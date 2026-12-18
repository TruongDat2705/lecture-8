"""Self-check for die_inspector manifest deduplication and notebook JSON validity."""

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

    nb_path = ROOT / "die_discolor_train.ipynb"
    nb = json.loads(nb_path.read_text(encoding="utf-8"))
    assert nb.get("nbformat") == 4 and len(nb.get("cells", [])) >= 7, "Invalid notebook structure"
    print("ALL SELF-CHECKS PASSED.")


if __name__ == "__main__":
    main()
