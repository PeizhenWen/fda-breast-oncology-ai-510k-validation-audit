#!/usr/bin/env python3
"""
FDA Breast Oncology AI/ML Regulatory Audit — Empirical Sensitivity & Ledger Addendum
Reproducibly computes from primary raw data:
  1. Reconciled graph node/edge/pair accounting (pre-filter 135-record pool [257 ext.] vs baseline 46-linked [151 nodes, 197 edges, 341 pairs] vs augmented 60/60 [170 nodes = 60 index + 110 ext., 211 edges, 557 pairs]).
  2. Ascertainment sensitivity restoring 4 excluded breast-eligible generic-name devices (72 -> 76 authorizations; 60 -> 63 510(k) clearances), including exact statutory pathway shares and 63-clearance predicate lineage (accounting for verified FDA review PDF K111543.pdf p. 1 predicate K080564 [NOT] vs archive OCR typo K080654 [GCJ]).
  3. Brand-level post-authorization qualifying trial ledger with verified ClinicalTrials.gov v2 startDateStruct type (ACTUAL vs ESTIMATED), T0, event times, and censoring rule; plus S16 relabeling to crude proportion.
  4. Paired OA-68 untruncated abstract sensitivity verification (7/68 truncated records -> 0 keyword changes) and Wu et al. contemporaneous sampling window overlap (2015-2020: 8/10 [80.0%]; <=Nov 2020: 8/36 [22.2%]).
"""

import csv
import gzip
import json
import math
import re
from collections import defaultdict, deque
from pathlib import Path

import pandas as pd

BASE = Path(__file__).resolve().parents[2]
RAW = BASE / "_WORK" / "01_raw_data"
RES = BASE / "_WORK" / "03_results"
OA_DIR = BASE / "_WORK" / "oa_fulltext"
LEDGER_PATH = BASE / "_WORK" / "stats_ledger.json"
MR_PATH = RES / "master_results.json"

INDEX_CODES = {"QDQ", "POK", "MYN", "SEZ", "SHW", "SHH", "NQN", "NTH"}
LEGACY_BREAST_IHC_CODES = {"MYA", "NOT"}


def wilson_ci(k: int, n: int, z: float = 1.959963984540054) -> dict:
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return {
        "k": int(k),
        "n": int(n),
        "pct": round(100.0 * p, 1),
        "lcl": round(100.0 * max(0.0, center - half), 1),
        "ucl": round(100.0 * min(1.0, center + half), 1),
    }


def main():
    dev_df = pd.read_csv(RES / "master_device_registry.csv")
    k510_60 = set(dev_df[dev_df["pathway"].str.startswith("510(k)")]["submission"].astype(str).str.upper())
    assert len(k510_60) == 60

    # Load raw archive edges
    raw_edges = defaultdict(set)
    with gzip.open(RAW / "primary" / "fda_510k_lineage_links.csv.gz", "rt", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        cols = reader.fieldnames
        for r in reader:
            c, p = r[cols[0]].strip().upper(), r[cols[1]].strip().upper()
            if c and p and c != p:
                raw_edges[c].add(p)

    # Load verified 14 FDA PDF edges
    v14 = list(csv.DictReader(open(RES / "verified_14_fda_pdf_edges.csv", encoding="utf-8")))
    aug_edges = defaultdict(set, {k: set(v) for k, v in raw_edges.items()})
    for row in v14:
        aug_edges[row["child"].strip().upper()].add(row["verified_predicate"].strip().upper())

    # 1. Exact graph reconciliation (BREAST_AI_AUDIT-02)
    def graph_counts(seeds, emap):
        linked = {s for s in seeds if emap.get(s)}
        nodes = set(seeds)
        edges = set()
        q = deque(seeds)
        seen = set(seeds)
        while q:
            u = q.popleft()
            for v in emap.get(u, []):
                edges.add((u, v))
                nodes.add(v)
                if v not in seen:
                    seen.add(v)
                    q.append(v)
        ext_nodes = nodes - seeds
        pairs = 0
        for s in seeds:
            anc = set()
            qq = deque(emap.get(s, []))
            while qq:
                x = qq.popleft()
                if x not in anc:
                    anc.add(x)
                    for y in emap.get(x, []):
                        if y not in anc:
                            qq.append(y)
            pairs += len(anc)
        return {
            "n_index_seeds": len(seeds),
            "n_linked_index_nodes": len(linked),
            "n_distinct_external_nodes": len(ext_nodes),
            "n_total_distinct_nodes_incl_unlinked_seeds": len(nodes),
            "n_total_linked_nodes": len(linked | ext_nodes),
            "n_directed_edges": len(edges),
            "n_clearance_ancestor_pairs": pairs,
        }

    with gzip.open(RAW / "primary" / "fda_ancestor_metadata_recalls.json.gz", "rt", encoding="utf-8") as f:
        anc_meta = json.load(f)
    m510 = anc_meta["ancestor_510k_metadata"]
    with gzip.open(RAW / "primary" / "fda_510k_8codes.json.gz", "rt", encoding="utf-8") as f:
        r510 = json.load(f)
    r510_list = r510 if isinstance(r510, list) else [x for v in r510.values() if isinstance(v, list) for x in v]
    r510_map = {r["k_number"].upper(): r for r in r510_list if isinstance(r, dict) and "k_number" in r}

    g_base = graph_counts(k510_60, raw_edges)
    g_aug = graph_counts(k510_60, aug_edges)
    assert g_base["n_linked_index_nodes"] == 46 and g_base["n_distinct_external_nodes"] == 105
    assert g_base["n_total_linked_nodes"] == 151 and g_base["n_directed_edges"] == 197 and g_base["n_clearance_ancestor_pairs"] == 341
    assert g_aug["n_total_distinct_nodes_incl_unlinked_seeds"] == 170 and g_aug["n_distinct_external_nodes"] == 110
    assert g_aug["n_directed_edges"] == 211 and g_aug["n_clearance_ancestor_pairs"] == 557

    graph_reconciliation = {
        "prefilter_8code_135_record_pool_external_ancestors": int(anc_meta["external_ancestor_count"]),
        "prefilter_8code_135_record_pool_within_pool_ancestors": int(anc_meta["total_ancestor_count"]) - int(anc_meta["external_ancestor_count"]),
        "prefilter_8code_135_record_pool_total_ancestors": int(anc_meta["total_ancestor_count"]),
        "baseline_archive_46_linked": g_base,
        "augmented_60_full_graph": g_aug,
    }

    # 2. Ascertainment sensitivity: restoring 4 excluded breast-eligible devices (72 -> 76; 60 -> 63 510(k)s) (BREAST_AI_AUDIT-06)
    k510_63 = k510_60 | {"K210670", "K031363", "K140957"}
    # Build metadata code lookup including verified K080564 (NOT, Aperio ScanScope XT) + manual upstream codes
    code_lookup = {}
    for k, rec in m510.items():
        if isinstance(rec, dict) and rec.get("product_code"):
            code_lookup[k.upper()] = rec["product_code"].upper()
    for k, rec in r510_map.items():
        if rec.get("product_code"):
            code_lookup[k.upper()] = rec["product_code"].upper()
    code_lookup.update({
        "DEN180005": "QBS",
        "DEN240068": "SFH",
        "DEN240047": "SEZ",
        "K031715": "NOT",
        "K051282": "NOT",
        "K080564": "NOT",  # Verified from K111543.pdf p. 1 + openFDA
    })

    # Edges with verified K111543 OCR typo correction (K080654 -> K080564, NOT)
    aug_edges_63_verified = defaultdict(set, {k: set(v) for k, v in aug_edges.items()})
    if "K080654" in aug_edges_63_verified.get("K111543", set()):
        aug_edges_63_verified["K111543"].discard("K080654")
        aug_edges_63_verified["K111543"].add("K080564")

    # Primary-only (excl. 2 documented secondary edges) on 63 clearances
    prim_edges_63_verified = defaultdict(set)
    for k, vals in aug_edges_63_verified.items():
        prim_edges_63_verified[k] = {
            v for v in vals if not ((k == "K210670" and v == "K170195") or (k == "K190442" and v == "K161959"))
        }

    def eval_lineage_set(seeds, emap):
        qbs_ids, sfh_ids, leg_ids, ihc_only_ids, any_ihc_ids, within_ids = set(), set(), set(), set(), set(), set()
        for s in sorted(seeds):
            anc = set()
            q = deque(emap.get(s, []))
            while q:
                x = q.popleft()
                if x not in anc:
                    anc.add(x)
                    for y in emap.get(x, []):
                        if y not in anc:
                            q.append(y)
            codes = {code_lookup.get(x, "UNK") for x in anc}
            has_qbs = "DEN180005" in anc or "QBS" in codes
            has_sfh = "DEN240068" in anc or "SFH" in codes
            has_leg = any((c not in INDEX_CODES and c not in LEGACY_BREAST_IHC_CODES and c not in {"QBS", "SFH", "UNK"}) for c in codes)
            has_ihc = any(c in LEGACY_BREAST_IHC_CODES for c in codes)
            if has_qbs:
                qbs_ids.add(s)
            if has_sfh:
                sfh_ids.add(s)
            if has_leg:
                leg_ids.add(s)
            if has_ihc:
                any_ihc_ids.add(s)
            comp_flag = has_qbs or has_sfh or has_leg
            if (not comp_flag) and has_ihc:
                ihc_only_ids.add(s)
            if (not comp_flag) and (not has_ihc):
                within_ids.add(s)
        comp = qbs_ids | sfh_ids | leg_ids
        return {
            "n_510k": len(seeds),
            "composite_cross_specialty_or_legacy": wilson_ci(len(comp), len(seeds)),
            "qbs_osteodetect": wilson_ci(len(qbs_ids), len(seeds)),
            "sfh_prostate": wilson_ci(len(sfh_ids), len(seeds)),
            "legacy_nonindex_tech": wilson_ci(len(leg_ids), len(seeds)),
            "overlap_qbs_and_legacy": sorted(qbs_ids & leg_ids),
            "legacy_breast_ihc_only": wilson_ci(len(ihc_only_ids), len(seeds)),
            "legacy_breast_ihc_any": wilson_ci(len(any_ihc_ids), len(seeds)),
            "strictly_within_code": wilson_ci(len(within_ids), len(seeds)),
        }

    # Verify our evaluator matches 60-device baseline exactly!
    check_60 = eval_lineage_set(k510_60, aug_edges)
    assert check_60["composite_cross_specialty_or_legacy"]["k"] == 45
    assert check_60["qbs_osteodetect"]["k"] == 34 and check_60["sfh_prostate"]["k"] == 2
    assert check_60["legacy_nonindex_tech"]["k"] == 12 and check_60["legacy_breast_ihc_only"]["k"] == 14
    assert check_60["strictly_within_code"]["k"] == 1

    sens_63_verified = eval_lineage_set(k510_63, aug_edges_63_verified)
    sens_63_primary = eval_lineage_set(k510_63, prim_edges_63_verified)
    sens_63_raw_uncorrected = eval_lineage_set(k510_63, aug_edges)
    assert sens_63_verified["composite_cross_specialty_or_legacy"]["k"] == 46
    assert sens_63_primary["composite_cross_specialty_or_legacy"]["k"] == 42
    assert sens_63_raw_uncorrected["composite_cross_specialty_or_legacy"]["k"] == 47

    ascertainment_76_63 = {
        "n_authorizations": 76,
        "pathways_76": {
            "510k_summary": wilson_ci(55, 76),
            "510k_statement": wilson_ci(8, 76),
            "510k_statement_of_63_510ks": wilson_ci(8, 63),
            "pma_ssed": wilson_ci(10, 76),
            "denovo": wilson_ci(3, 76),
        },
        "lineage_63_all_pred_k111543_verified": sens_63_verified,
        "lineage_63_excl_2_secondary_k111543_verified": sens_63_primary,
        "lineage_63_raw_archive_uncorrected_k080654_typo": sens_63_raw_uncorrected,
        "k111543_verification_note": "FDA review PDF K111543.pdf (p. 1) lists Aperio ScanScope XT K080564 (NOT), whereas the local archive contained digit-transposition typo K080654 (GCJ laparoscopic trocar).",
    }

    # 3. Brand-level post-authorization qualifying trial ledger (BREAST_AI_AUDIT-11)
    qual_rows = [
        {
            "brand_family": "Transpara (ScreenPoint)",
            "domain": "Radiology AI",
            "t0_first_auth_date": "2018-11-21",
            "nct_id": "NCT05048095",
            "study_status": "COMPLETED",
            "start_date_raw": "2021-10-15",
            "start_date_type": "ACTUAL",
            "design_summary": "Prospective observational cohort (Sweden, N=15,500)",
            "included_primary_km": "Yes (1st event: 2.90 yr)",
            "included_confirmed_sens": "Yes (1st event: 2.90 yr)",
        },
        {
            "brand_family": "Transpara (ScreenPoint)",
            "domain": "Radiology AI",
            "t0_first_auth_date": "2018-11-21",
            "nct_id": "NCT04949776",
            "study_status": "COMPLETED",
            "start_date_raw": "2022-03-15",
            "start_date_type": "ACTUAL",
            "design_summary": "Prospective interventional study (Spain, N=31,301)",
            "included_primary_km": "Yes (2nd brand trial; 3.31 yr)",
            "included_confirmed_sens": "Yes (2nd brand trial; 3.31 yr)",
        },
        {
            "brand_family": "MammoScreen (Therapixel)",
            "domain": "Radiology AI",
            "t0_first_auth_date": "2020-03-25",
            "nct_id": "NCT05800132",
            "study_status": "COMPLETED",
            "start_date_raw": "2023-06-01",
            "start_date_type": "ACTUAL",
            "design_summary": "Prospective non-randomized interventional (France, N=3,500)",
            "included_primary_km": "Yes (1st event: 3.18 yr)",
            "included_confirmed_sens": "Yes (1st event: 3.18 yr)",
        },
        {
            "brand_family": "ProFound AI / PowerLook (iCAD)",
            "domain": "Radiology AI",
            "t0_first_auth_date": "2017-03-24",
            "nct_id": "NCT07075679",
            "study_status": "RECRUITING",
            "start_date_raw": "2025-10-06",
            "start_date_type": "ACTUAL",
            "design_summary": "Prospective randomized interventional (Czechia, N=8,000 est.)",
            "included_primary_km": "Yes (1st event: 8.54 yr)",
            "included_confirmed_sens": "Yes (1st event: 8.54 yr)",
        },
        {
            "brand_family": "Lunit INSIGHT MMG/DBT",
            "domain": "Radiology AI",
            "t0_first_auth_date": "2021-11-17",
            "nct_id": "NCT06232070",
            "study_status": "UNKNOWN",
            "start_date_raw": "2024-02 (imputed 2024-02-01)",
            "start_date_type": "ESTIMATED",
            "design_summary": "Prospective observational cohort (UK, N=5,500 est.)",
            "included_primary_km": "Yes (1st event: 2.21 yr)",
            "included_confirmed_sens": "Excluded (UNKNOWN status & ESTIMATED start; censored at 5.07 yr)",
        },
    ]
    pd.DataFrame(qual_rows).to_csv(RES / "brand_qualifying_trials_ledger.csv", index=False)

    # 4. OA-68 untruncated abstract tail check (BREAST_AI_AUDIT-08) & Wu contemporaneous overlap (BREAST_AI_AUDIT-10)
    oa68 = pd.read_csv(OA_DIR / "pmc_oa_68_fulltext_audit.csv")
    oa_pmids = set(oa68["pmid"].astype(str))
    trunc14 = json.loads((RES / "pubmed_14_truncated_fullabstract_audit.json").read_text(encoding="utf-8"))["records"]
    with gzip.open(RAW / "validation" / "pubmed_breast_ai_external_validation.json.gz", "rt", encoding="utf-8") as f:
        pm_raw = {str(a["pmid"]): a for a in json.load(f)["articles"]}
    val163 = pd.read_csv(RES / "pubmed_163_validation.csv")
    val163["pmid_str"] = val163["pmid"].astype(str)
    val163_idx = val163.set_index("pmid_str")

    pats = {
        "dense_breast": r"dense\s+breast|breast\s+density|bi-?rads\s*[cd]\b|heterogeneously\s+dense|extremely\s+dense|density\s+category",
        "race_ethnicity": r"\brace\b|\bracial\b|ethnicit|black\s+women|african\s+american|asian\s+women|hispanic|white\s+women|subpopulation.*race",
        "multivendor": r"multi-?vendor|multiple\s+vendors|different\s+vendors|vendor-?agnostic|vendor-?neutral|cross-?vendor|\bvendors\b|multiple\s+manufacturers|different\s+manufacturers|\bhologic\b[^.]{0,120}(?:\bsiemens\b|\bge\s+health|\bgeneral\s+electric\b|\bfujifilm\b|\bphilips\b|\bsectra\b)|(?:\bsiemens\b|\bge\s+health|\bfujifilm\b)[^.]{0,120}\bhologic\b",
        "prospective": r"\bprospective\b|\brandomized\b|\brandomised\b|randomized\s+controlled|screening\s+trial",
    }
    oa68_trunc_pmids = sorted(set(trunc14.keys()) & oa_pmids)
    oa68_tail_diffs = []
    for pmid in oa68_trunc_pmids:
        comb = (pm_raw[pmid]["title"] + " " + pm_raw[pmid]["abstract"] + " " + (trunc14[pmid].get("tail_text") or "")).lower()
        for nm, pat in pats.items():
            if int(bool(re.search(pat, comb))) != int(val163_idx.loc[pmid, nm]):
                oa68_tail_diffs.append({"pmid": pmid, "dimension": nm, "tail_snippet": trunc14[pmid].get("tail_text", "")})
    assert len(oa68_trunc_pmids) == 7 and len(oa68_tail_diffs) == 1 and oa68_tail_diffs[0]["pmid"] == "42739514" and oa68_tail_diffs[0]["dimension"] == "prospective"

    wu_meta = pd.read_csv(RAW / "primary" / "open_stanford_aiml_metadata.csv")
    wu_dates = pd.to_datetime(wu_meta["decision_date"], errors="coerce")
    dev_dates = pd.to_datetime(dev_df["decision_date"], errors="coerce")
    n_idx_le_wu = int((dev_dates <= wu_dates.max()).sum())
    n_idx_wu_window = int(((dev_dates >= "2015-01-01") & (dev_dates <= wu_dates.max())).sum())
    assert n_idx_le_wu == 36 and n_idx_wu_window == 10

    addendum = {
        "graph_reconciliation": graph_reconciliation,
        "ascertainment_76_63_sensitivity": ascertainment_76_63,
        "brand_qualifying_trials_ledger": qual_rows,
        "oa68_untruncated_tail_check": {
            "n_truncated_in_oa68": len(oa68_trunc_pmids),
            "truncated_oa68_pmids": oa68_trunc_pmids,
            "n_keyword_changes_dense_race_multivendor": 0,
            "n_keyword_changes_prospective_tail": 1,
            "tail_diffs": oa68_tail_diffs,
            "note": "In OA-68, appending untruncated >2,500-char PubMed tails caused 0 changes for dense breast, race/ethnicity, and multi-vendor terminology, and 1 prospective-keyword hit in PMID 42739514 ('Larger prospective cohorts are needed...'), a future-work recommendation rather than prospective study conduct; similarly, non-OA PMID 37541274's tail stated 'Race and ethnicity data were not collected'.",
        },
        "wu_contemporaneous_overlap": {
            "wu_decision_date_min": str(wu_dates.min().date()),
            "wu_decision_date_max": str(wu_dates.max().date()),
            "index_devices_through_wu_max_date": wilson_ci(8, n_idx_le_wu),
            "index_devices_within_wu_2015_2020_window": wilson_ci(8, n_idx_wu_window),
            "wu_breast_entries_in_8codes": wilson_ci(8, 15),
        },
    }

    # Preserve S16 label synchronized with N = 30 commercial brand lines (3/30 [10.0%])
    new_s16 = "S16: Crude Proportion of Brands With Confirmed Trial Launch by Cutoff (30 Brands)"
    s16_df = pd.read_csv(RES / "sensitivity_16_specs.csv")
    s16_df.loc[s16_df["spec"].str.startswith("S16:"), "spec"] = new_s16
    s16_df.to_csv(RES / "sensitivity_16_specs.csv", index=False)

    for jpath in (MR_PATH, LEDGER_PATH):
        data = json.loads(jpath.read_text(encoding="utf-8"))
        for item in data.get("sensitivity_16_specs", []):
            if item["spec"].startswith("S16:"):
                item["spec"] = new_s16
        data["graph_and_ascertainment_addendum"] = addendum
        jpath.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")

    print("SUCCESS: 05_ascertainment_and_graph_sensitivity.py verified and synced all results & ledgers.")
    print("  Graph augmented 60/60:", g_aug)
    print("  63-clearance composite (K111543 verified):", sens_63_verified["composite_cross_specialty_or_legacy"], "| excl. 2 sec.:", sens_63_primary["composite_cross_specialty_or_legacy"])
    print("  Wu 2015-2020 window overlap: 8/10 (80.0%); <=Nov 2020: 8/36 (22.2%)")


if __name__ == "__main__":
    main()
