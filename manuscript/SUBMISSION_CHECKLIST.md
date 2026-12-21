# Submission, Archival Release & Journal Checklist (`respi-tsfm-bench`)

> **Zero-fabrication rule:** Complete every verification box using primary publisher pages, Hugging Face model cards, and DOIs before uploading to medRxiv or submitting to a peer-reviewed journal.

---

## 1. Manuscript & Citation Verification (`manuscript/manuscript_draft.md`)

### Every `[VERIFY ...]` Marker to Resolve Before Submission

- [ ] **Section 1, Line 38 (`[VERIFY CITATION DETAILS BEFORE SUBMISSION: TimesFM 3.0 / Chronos-2 model cards & technical reports]`):**
  - Confirm exact release date, parameter count, context window, and license identifier (**Google TimesFM 3.0 Non-Commercial License v1.0**) on `https://huggingface.co/google/timesfm-3.0-pytorch`.
  - Confirm exact release date, parameter count, covariate API details, and **Apache-2.0** license on `https://huggingface.co/amazon/chronos-2`.
- [ ] **Section 5, Ref 9 (`Das A, Kong W, Sen R, Zhou Y. ICML 2024` + `TimesFM 2.5 / 3.0 release notes & model cards`):**
  - Verify exact ICML 2024 PMLR volume/pages for *TimesFM* (`Das et al., 2024`), and add separate dated citations/URLs for `google/timesfm-2.5-200m-pytorch` (Apache-2.0) and `google/timesfm-3.0-pytorch` (Non-Commercial v1.0).
- [ ] **Section 5, Ref 10 (`Ansari AF, Stella L, Turkmen C, et al. Chronos TMLR 2024` + `Chronos-2 model card & technical report`):**
  - Verify TMLR issue/article details for *Chronos*, and add the exact arXiv/technical report citation and URL for *Chronos-2*.
- [ ] **Section 5, Ref 11 (`Mathis SM, Webber AE, León TM, et al. Nature Communications 2024`):**
  - Verify exact volume, article number, and DOI for *Evaluation of FluSight influenza forecasting in the 2021–22 and 2022–23 seasons...* on `nature.com`.

### Pre-Submission Manuscript Polish

- [ ] Replace the longer working abstract with the **248-word Submission-Ready Short Abstract** (if targeting journals with a strict 250–300 word limit).
- [ ] Replace placeholder author metadata with verified full names, affiliations (e.g., Yerevan State Medical University), ORCID iDs, corresponding author email, CRediT contributor roles, funding statement, and competing interests statement.
- [ ] Re-verify every figure and table cross-reference (`Table 1`, `Table 2A–B`, `Figures 1–5`, `Tables S1–S2`) after compiling `manuscript/tables_latex.tex`.
- [ ] *(Recommended if timeline allows)* Re-pull updated CDC FluSight, NSSP, Open-Meteo, and WHO FluID/FluNet data in **March/April 2027** to complete the full `Oct 2026 – Mar 2027` prospective influenza wave before journal submission (note the early-season `Oct–Dec 2026` caveat if submitting earlier).
- [ ] Run `python run_all_analysis.py --skip-backfill-fetch && pytest -v tests/` immediately before tagging the final submission commit.

---

## 2. Zenodo DOI Archival Release Steps

- [ ] Confirm `.env`, `data/raw/`, and local caches are **excluded** via `.gitignore` (`git status` clean, zero secrets committed).
- [ ] Fill in all `[REPLACE_BEFORE_RELEASE]` fields in `CITATION.cff` (authors, ORCID, GitHub URL; leave `doi:` blank until minted, or update right after first mint).
- [ ] Link the GitHub repository to **Zenodo** (`https://zenodo.org` → GitHub integration → toggle ON).
- [ ] Decide archival payload for `results/predictions/` (~105 MB across 62 Parquets + `results/aci/` + `results/backfill/`): either include via Git LFS or upload as a versioned zip archive directly to the Zenodo release record with SHA-256 checksums (`sha256sum phase3_4_predictions.zip`).
- [ ] Create GitHub Release tag **`v1.0.0`** with release notes summarizing Phases 0–8 and exact test count.
- [ ] Wait for Zenodo to mint the persistent concept + version DOI (`10.5281/zenodo.XXXXXXX`).
- [ ] Record the minted Zenodo DOI in `CITATION.cff`, `README.md`, and the manuscript's **Code & Data Availability** section.

---

## 3. medRxiv Preprint Upload Checklist

- [ ] Export `manuscript/manuscript_draft.md` + `manuscript/tables_latex.tex` into a single clean manuscript **PDF** with line numbers and page numbers.
- [ ] Prepare high-resolution standalone figure files from `results/figures/` (`fig1..fig5.{pdf,png}`, 300 DPI).
- [ ] **Category:** *Infectious Diseases (except HIV/AIDS)* or *Public and Global Health* (check current medRxiv subject list).
- [ ] **Ethics / Zero-IRB Statement (copy-ready template):**
  > *This study exclusively analyzed publicly available, de-identified, population-level respiratory surveillance aggregates (US CDC NHSN/NSSP/FluSight Hub and WHO FluID/FluNet) and gridded environmental reanalysis data (Open-Meteo ERA5/CAMS). No individual-level patient data, human subjects recruitment, or protected health information were accessed; therefore, institutional review board (IRB) approval and informed consent were not required.*
- [ ] **Data & Code Availability Statement:** Cite the public CDC/WHO/Open-Meteo endpoints, GitHub repo URL, and minted Zenodo DOI.
- [ ] **Model & License Disclosure:** Explicitly state that `google/timesfm-3.0-pytorch` was used strictly for non-commercial academic benchmarking under its Non-Commercial License v1.0, whereas `amazon/chronos-2`, `google/timesfm-2.5-200m-pytorch`, and `respi-tsfm-bench` code are Apache-2.0.
- [ ] **Reporting Guideline Check:** Attach a completed **EPIFORGE** (epidemic forecasting reporting checklist) and/or **STROBE** checklist as a supplementary PDF.
- [ ] Complete competing-interests, funding, and author-approval declarations for all co-authors.

---

## 4. Target Journal Comparison & Armenia APC Fee Waivers

| Journal | Tier / Role | Scope Fit & Why | Key Formatting Checks (verify current author guidelines before submitting) |
| :--- | :--- | :--- | :--- |
| ***PLOS Digital Health*** | **Primary Target** | Applied ML/AI benchmarks for public health, open science, calibration & equity, low/middle-income transfer | Structured abstract (≤300 words), strict open-data policy (Zenodo DOI), PLOS LaTeX template, PDF/TIFF/EPS figures, Global Equity / ethics statement |
| ***JMIR Public Health & Surveillance*** | **Primary Target** | Directly focused on epidemiological surveillance, influenza forecasting hubs, and operational public-health deployment | Structured abstract (Background/Objective/Methods/Results/Conclusions, ~450 words max), AMA/Vancouver citations, JMIR checklist, explicit Limitations & real-world utility |
| ***BMC Medical Informatics & Decision Making*** | **Strong Backup** | Clinical/public-health decision support, conformal calibration, pragmatic deployment matrices | Structured abstract (≤350 words), Springer Nature LaTeX/Word template, Declarations block (Ethics, Availability of data/materials, Competing interests, Funding) |
| ***PLOS Computational Biology*** *(or npj Digital Medicine)* | **Stretch Target** | Best pursued after adding the **full Oct 2026 – Mar 2027 prospective wave** and multi-season backfill analysis | Author Summary (non-technical, 150–200 words for *PLOS Comput Biol*), rigorous statistical tests, code/reproducibility package |

### Armenia APC Fee-Waiver & Assistance Notes

> Because APC pricing and country-tier eligibility lists change annually, **verify Armenia's current 2026/2027 status directly on each publisher's waiver portal before submitting** — do not assume waiver percentages in advance.

- **Research4Life eligibility check:** Verify Armenia's current Group A/B status at `https://www.research4life.org/access/eligibility/`.
- **PLOS (*PLOS Digital Health* / *PLOS Computational Biology*):** Check the **PLOS Publication Fee Assistance (PFA)** and **Global Equity** programs for corresponding authors based in eligible countries / without grant funding.
- **Springer Nature / BMC (*BMC Medical Informatics & Decision Making*):** Check Springer Nature's **APC Waivers & Discounts** page for Research4Life-linked automatic or discretionary waivers.
- **JMIR Publications (*JMIR Public Health & Surveillance*):** Review JMIR's **Fee Waiver Policy** prior to submission (unfunded student/LMIC requests are generally evaluated *at submission*, not after acceptance).
- **Zero-APC Alternative Option:** Submitting a companion policy/practice brief to ***The New Armenian Medical Journal*** (see below) provides local Armenia medical-school and NCDC visibility with no major international open-access APC barrier (verify current journal instructions).

---

## 5. Companion Armenia Commentary Brief (*The New Armenian Medical Journal*)

Separate from the primary dual-tier benchmark paper, consider a concise **1,200–1,500 word commentary / brief report** tailored specifically to Armenian clinicians, epidemiologists, and NCDC leadership:

- **Suggested Title:** *Zero-Shot Time-Series Foundation Models for Armenia's Respiratory Surveillance: An Open-License Roadmap for NCDC*
- **Focus (strictly Tier 2 `ARM` — never pooled with US):**
  1. **Armenia benchmark summary:** SARI (`LightGBM` 22.93 ≈ `Chronos-2` 23.15 ≈ `TimesFM 3.0` 23.33; ERA5/CAMS covariates helped all three), ILI (`Chronos-2 Univ` 5.69), FluNet positivity (`Chronos-2 Univ` 0.0425).
  2. **Practical clinical warning examples:** March 2025 cold-snap SARI surge (`323` vs. `108–123`, `−3.6°C`) and December 2025 **Yerevan PM2.5 winter inversion** (`17.35 µg/m³, z=+2.01`) + Influenza A(H3) jump (`0% → 26.2%`, `205 → 285` SARI cases).
  3. **Actionable open-license stack for NCDC:** `Chronos-2` (**Apache-2.0**, `499 MB` VRAM, `22.2s` on free T4 GPU) + `LightGBM` (**MIT**, CPU-only) + per-region **ACI** (`~80%` empirical coverage), explicitly explaining why **TimesFM 3.0** (Non-Commercial v1.0) is reserved for academic benchmarking rather than routine government operations.
