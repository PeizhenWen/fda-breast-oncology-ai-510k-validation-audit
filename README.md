# Clinical Evidence for Breast Cancer AI Before and After FDA Authorization

Reproducible Python (3.10) and R (4.5.3) code and frozen analytical ledgers for our 28-year multi-registry regulatory audit of US FDA-authorized breast oncology AI/ML software (1998–December 13, 2026).

## Key Audited Outputs (`results/`)

- `master_device_registry.csv` — Complete 72-device index registry across eight disjoint FDA product codes (`QDQ`, `POK`, `MYN`, `SEZ`, `SHW`, `SHH`, `NQN`, `NTH`), mapped to **30 distinct commercial brand lines** and **29 unique FDA applicants** (plus 58 parent-linked PMA supplements = 130 breast submissions).
- `predicate_edges_augmented60.csv` & `predicate_edges_baseline.csv` — Complete 60/60 direct-predicate graph (170 distinct nodes, 211 direct edges, 557 clearance–ancestor pairs) incorporating the K111543 → K080564 [NOT] OCR correction.
- `verified_14_fda_pdf_clinical_validation.csv` — Source-page verification ledger for all 14 official FDA CDRH review PDFs supplementing the lineage archive, including directly abstracted pivotal clinical validation fields (sample size N, multicenter, prospective/retrospective design, racial/ethnic and dense-breast reporting, and PCCP status).
- `pubmed_163_adjudication.csv` / `.json`, `pubmed_163_validation.csv`, `pubmed_auc_corpus.csv` — Complete 163/163 per-PMID adjudication separating 151 index-linked FDA device abstracts (27 primary discrimination studies; 0/21 FDA-authorized digital pathology index devices reporting standalone overall-cohort AUC/C-index) from 12 non-index comparators (4 Ataraxis Breast RISK/CTX non-FDA CLIA LDT, 4 non-FDA Lunit SCOPE pathology, 3 excluded-code QFM cmTriage, 1 non-breast Mia).
- `pmc_oa_68_fulltext_audit.csv` & `oa68_vs_nonoa95_bias.csv` — Paired 68-article Europe PMC open-access full-text audit (exact two-sided McNemar tests) and OA-68 vs non-OA-95 selection-bias comparison.
- `ctgov_259_trials.csv`, `brand_postauth_trial_km.csv` (30 brands), `applicant_postauth_trial_km.csv` (29 applicants), `brand_qualifying_trials_ledger.csv`, `r_km_stats.json` — ClinicalTrials.gov v2 census (exact query string documented in `code/01_download_full_data.py`), 30-brand primary/confirmed Kaplan–Meier launch survival (10-year 19.0% / 14.8%), and 29-applicant sensitivity (13.6% / 9.1%).
- `maude_13_audit.csv` & `recalls_7_audit.csv` — Verbatim narrative-adjudicated MAUDE adverse events (4 confirmed breast AI/CAD software malfunctions; 0 QDQ) and FDA recalls (4 breast-domain).
- `primary_and_sensitivity_16_specs.csv` & `master_results.json` — Consolidated primary estimates, sensitivity contrasts, MLE vs Firth penalized-likelihood logistic regression models, and domain-by-era lineage tables.

## Scripts (`code/`)

1. `code/01_download_full_data.py` — Multi-registry public API acquisition (openFDA, choiben314/510k-lineage, ClinicalTrials.gov API v2, NCBI PubMed E-utilities, UK MHRA, Health Canada).
2. `code/02_analyze_breast_ai.py` — End-to-end statistical and graph engine (30-brand decomposition, 60/60 lineage, exact McNemar, Firth penalized-likelihood regression with exact profile 95% CIs, 163/163 PubMed stratification, verbatim MAUDE audit).
3. `code/02b_km_survival.R` — R 4.5.3 `survival::survfit` time-zero Kaplan–Meier engine (30 commercial brands + 29 unique FDA applicants).
4. `code/04_make_figures.py` — Vector figure generation (Figures 1–3 and Supplementary Figures S1–S2).
5. `code/05_ascertainment_and_graph_sensitivity.py` — 76-authorization / 63-clearance ascertainment sensitivity and graph reconciliation.

## License

MIT License (see `LICENSE`).
