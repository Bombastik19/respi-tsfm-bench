"""Release packaging verification tests for Phase 8 artifacts."""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_run_all_analysis_verify_only_passes() -> None:
    res = subprocess.run(
        [sys.executable, str(REPO_ROOT / "run_all_analysis.py"), "--verify-only"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        check=False,
    )
    assert res.returncode == 0, f"verify-only failed:\n{res.stdout}\n{res.stderr}"
    assert "OK" in res.stdout


def test_license_file_apache2() -> None:
    lic_path = REPO_ROOT / "LICENSE"
    assert lic_path.exists()
    txt = lic_path.read_text(encoding="utf-8")
    assert "Apache License" in txt
    assert "Version 2.0" in txt


def test_citation_cff_valid_metadata() -> None:
    cff_path = REPO_ROOT / "CITATION.cff"
    assert cff_path.exists()
    txt = cff_path.read_text(encoding="utf-8")
    for key in ("cff-version: 1.2.0", "title:", "version:", "license: Apache-2.0", "authors:", "keywords:"):
        assert key in txt, f"Missing key in CITATION.cff: {key}"
    for val in ("Khachatryan", "Taron", "0009-0005-3107-8518", "Bombastik19/respi-tsfm-bench"):
        assert val in txt, f"Missing author/repo metadata in CITATION.cff: {val}"
    assert "[REPLACE_BEFORE_RELEASE]" not in txt


def test_readme_contains_headlines_repro_and_licenses() -> None:
    readme = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
    for metric in ("70.23", "77.34", "22.93", "5.69", "0.0425"):
        assert metric in readme, f"Missing headline metric {metric} in README.md"
    assert "run_all_analysis.py --skip-backfill-fetch" in readme
    assert "Apache-2.0" in readme
    assert "Non-Commercial" in readme
    assert "Zero IRB" in readme or "zero-IRB" in readme.lower()


def test_submission_checklist_covers_all_verify_markers() -> None:
    checklist = (REPO_ROOT / "manuscript" / "SUBMISSION_CHECKLIST.md").read_text(encoding="utf-8")
    draft = (REPO_ROOT / "manuscript" / "manuscript_draft.md").read_text(encoding="utf-8")

    # All manuscript [VERIFY ...] markers should now be resolved
    verify_hits = re.findall(r"\[VERIFY[^\]]*\]", draft)
    assert len(verify_hits) == 0, f"Unresolved [VERIFY ...] markers remain in draft: {verify_hits}"
    for keyword in ("TimesFM 3.0", "Chronos-2", "Mathis", "Zenodo", "medRxiv", "Research4Life", "New Armenian Medical Journal"):
        assert keyword in checklist, f"Missing section/item '{keyword}' in SUBMISSION_CHECKLIST.md"
    for journal in ("PLOS Digital Health", "JMIR Public Health & Surveillance", "BMC Medical Informatics & Decision Making", "PLOS Computational Biology"):
        assert journal in checklist, f"Missing target journal '{journal}' in SUBMISSION_CHECKLIST.md"
