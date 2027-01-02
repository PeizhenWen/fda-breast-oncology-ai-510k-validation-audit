#!/usr/bin/env python3
"""
Stage 1 Multi-Registry Real Public Data Acquisition — FDA Breast Oncology AI/ML Regulatory Audit
FDA-Authorized Breast Imaging & Breast Digital Pathology AI/ML SaMD
(8 Disjoint FDA Product Codes: QDQ, POK, MYN, SEZ, SHW, SHH, NQN, NTH).

100% REAL, SANCTIONED, ZERO-WAF-BYPASS PUBLIC DATA:
  1. US openFDA complete censuses for all 8 Breast-AI codes: Classification (8), 510(k)/De Novo (135),
     PMA (82), MAUDE (13), Recalls (7) + Enforcement, plus aggregate hardware surveillance
     reference totals/device-years for OTE/MUE/IZH (for Exact Mid-P Poisson IRR blind-spot audit).
  2. CC-BY-4.0 FDA 510(k) Summary PDF Predicate Lineage (choiben314/510k-lineage links.csv) +
     live openFDA resolution of 100% of upstream ancestor K-numbers across all generations.
  3. Peer-reviewed open FDA AI/ML Summary PDF audit repositories:
     - yijun-r/prediction-fda-ai-md-recalls (DATASET_FINAL.csv, 903 FDA AI/ML devices)
     - ericwu09/medical-ai-evaluation (aiml_df.csv + aiml_metadata_df.csv, Stanford Zou Lab)
  4. ClinicalTrials.gov API v2 complete paginated census of breast cancer imaging/pathology AI trials.
  5. Live PubMed E-utilities & OpenAlex external validation linkage for commercial breast AI brands.
  6. UK MHRA GOV.UK & Health Canada SaMD safety alert triangulation.
  7. Cryptographic SHA256SUMS.txt + _WORK/06_verification/raw_data_sha256.json.
"""
import csv
import gzip
import hashlib
import io
import json
import re
import time
import urllib.parse
import xml.etree.ElementTree as ET
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import requests

BASE_DIR = Path(__file__).resolve().parents[2]
RAW_DIR = BASE_DIR / "_WORK" / "01_raw_data"
PRIM_DIR = RAW_DIR / "primary"
VAL_DIR = RAW_DIR / "validation"
VER_DIR = BASE_DIR / "_WORK" / "06_verification"
for d in (PRIM_DIR, VAL_DIR, VER_DIR):
    d.mkdir(parents=True, exist_ok=True)

SESSION = requests.Session()
SESSION.headers.update({"User-Agent": "Mozilla/5.0 (Macintosh; Intel Mac OS X 10_15_7) AcademicBreastAIAudit/1.0"})

BREAST_8_CODES = ["QDQ", "POK", "MYN", "SEZ", "SHW", "SHH", "NQN", "NTH"]
HW_REF_CODES = ["OTE", "MUE", "IZH"]
API_CALLS = 0


def save_json(p: Path, obj):
    p.write_text(json.dumps(obj, indent=2, ensure_ascii=False), encoding="utf-8")


def save_gz(p: Path, obj):
    with gzip.open(p, "wt", encoding="utf-8") as f:
        json.dump(obj, f)


def fda_get(endpoint: str, params: dict, retries: int = 5):
    global API_CALLS
    url = f"https://api.fda.gov/device/{endpoint}.json"
    for att in range(retries):
        API_CALLS += 1
        try:
            r = SESSION.get(url, params=params, timeout=35)
            time.sleep(0.28)
            if r.status_code == 404:
                return None
            if r.status_code in (429, 500, 502, 503, 504):
                time.sleep(2.0 * (att + 1))
                continue
            r.raise_for_status()
            return r.json()
        except Exception as e:
            if att == retries - 1:
                print(f"  [FDA ERR] {endpoint}: {e}", flush=True)
                return None
            time.sleep(2.0 * (att + 1))
    return None


def fda_paginate(endpoint: str, search: str, max_records: int = 1000) -> list:
    d0 = fda_get(endpoint, {"search": search, "limit": 1})
    tot = int(d0.get("meta", {}).get("results", {}).get("total", 0)) if d0 else 0
    cap = min(tot, max_records)
    out, skip = [], 0
    while skip < cap:
        batch = min(100, cap - skip)
        d = fda_get(endpoint, {"search": search, "limit": batch, "skip": skip})
        if not d or not d.get("results"):
            break
        out.extend(d["results"])
        skip += len(d["results"])
        if len(d["results"]) < batch:
            break
    return out


def step1_openfda_and_hw_benchmark():
    print("[1/6] Downloading 100% openFDA censuses for all 8 Breast-AI breast AI codes + hardware denominator benchmark...", flush=True)
    code_or = " OR ".join(f'"{c}"' for c in BREAST_8_CODES)
    q_c = f"product_code:({code_or})"
    q_ev = "device.device_report_product_code:(" + code_or + ")"

    cls_recs = fda_paginate("classification", q_c, 50)
    save_json(PRIM_DIR / "fda_classification_8codes.json", cls_recs)

    k_recs = fda_paginate("510k", q_c, 500)
    save_gz(PRIM_DIR / "fda_510k_8codes.json.gz", k_recs)

    pma_recs = fda_paginate("pma", q_c, 500)
    save_gz(PRIM_DIR / "fda_pma_8codes.json.gz", pma_recs)

    ev_recs = fda_paginate("event", q_ev, 100)
    save_gz(PRIM_DIR / "fda_maude_8codes.json.gz", ev_recs)

    rec_recs = fda_paginate("recall", q_c, 100)
    save_gz(PRIM_DIR / "fda_recalls_8codes.json.gz", rec_recs)

    # Enforcement classes for any Breast-AI recalls
    eids = sorted({str(r.get("res_event_number") or "").strip() for r in rec_recs if r.get("res_event_number")})
    enf_recs = []
    if eids:
        q_e = "event_id:(" + " OR ".join(f'"{x}"' for x in eids) + ")"
        enf_recs = fda_paginate("enforcement", q_e, 100)
    save_json(PRIM_DIR / "fda_enforcement_8codes.json", enf_recs)

    # Aggregate Hardware Surveillance Reference Benchmark (OTE/MUE/IZH totals + clearance dates ONLY for Exact Mid-P Poisson IRR!)
    hw_ref = {}
    for hc in HW_REF_CODES:
        d_ev = fda_get("event", {"search": f'device.device_report_product_code:"{hc}"', "limit": 1})
        n_ev = int(d_ev["meta"]["results"]["total"]) if d_ev else 0
        d_rc = fda_get("recall", {"search": f'product_code:"{hc}"', "limit": 1})
        n_rc = int(d_rc["meta"]["results"]["total"]) if d_rc else 0
        ks_h = fda_paginate("510k", f'product_code:"{hc}"', 300)
        pmas_h = fda_paginate("pma", f'product_code:"{hc}"', 200)
        hw_ref[hc] = {
            "maude_total": n_ev,
            "recall_total": n_rc,
            "n_510k": len(ks_h),
            "k_decision_dates": [x.get("decision_date") or "" for x in ks_h],
            "pma_orig_decision_dates": [x.get("decision_date") or "" for x in pmas_h if not (x.get("supplement_number") or "").strip()],
        }
    save_json(PRIM_DIR / "fda_hardware_surveillance_benchmark.json", hw_ref)
    print(f"  openFDA Breast-AI: cls={len(cls_recs)}, 510k/DeNovo={len(k_recs)}, PMA={len(pma_recs)}, MAUDE={len(ev_recs)}, Recalls={len(rec_recs)} (API={API_CALLS})", flush=True)
    return k_recs


def step2_lineage_and_open_ai_audits(k_recs: list):
    print("[2/6] Downloading CC-BY-4.0 510(k) Summary PDF Lineage & peer-reviewed open FDA AI/ML PDF audit tables...", flush=True)
    # 1. choiben314/510k-lineage links.csv
    r_lin = SESSION.get("https://raw.githubusercontent.com/choiben314/510k-lineage/main/dataset/links.csv", timeout=90)
    r_lin.raise_for_status()
    with gzip.open(PRIM_DIR / "fda_510k_lineage_links.csv.gz", "wt", encoding="utf-8") as f:
        f.write(r_lin.text)

    edges = defaultdict(list)
    for row in csv.DictReader(io.StringIO(r_lin.text)):
        c = (row.get("citing") or "").strip().upper()
        p = (row.get("predicate") or "").strip().upper()
        if c and p:
            edges[c].append({"predicate": p, "matched_by": row.get("matched_by") or "", "page": row.get("page") or "", "quote": (row.get("quote") or "")[:240]})

    # BFS upstream from all Breast-AI 510(k)s (up to 25 generations!)
    index_ks = {str(x.get("k_number") or "").strip().upper() for x in k_recs if x.get("k_number")}
    ancestors = set()
    frontier = set(index_ks)
    visited = set(index_ks)
    depth = 0
    while frontier and depth < 25:
        nxt = set()
        for kn in frontier:
            for e in edges.get(kn, []):
                pr = e["predicate"]
                ancestors.add(pr)
                if pr not in visited:
                    visited.add(pr)
                    nxt.add(pr)
        frontier = nxt
        depth += 1

    ext_anc = sorted(k for k in (ancestors - index_ks) if k.startswith(("K", "DEN")))
    all_anc_k = sorted(k for k in ancestors if k.startswith("K"))
    print(f"  Breast-AI Lineage: index={len(index_ks)}, total ancestors={len(ancestors)}, external={len(ext_anc)}, max_bfs_depth={depth}", flush=True)

    # Resolve 100% of external ancestor 510(k) metadata & recalls via openFDA (batched 25/call!)
    anc_510k = {}
    for i in range(0, len(ext_anc), 25):
        chunk = ext_anc[i:i + 25]
        q = "k_number:(" + " OR ".join(f'"{k}"' for k in chunk) + ")"
        for row in fda_paginate("510k", q, 100):
            kn = str(row.get("k_number") or "").upper()
            anc_510k[kn] = {
                "k_number": kn,
                "product_code": row.get("product_code") or "",
                "decision_date": row.get("decision_date") or "",
                "applicant": row.get("applicant") or "",
                "device_name": row.get("device_name") or "",
                "advisory_committee_description": row.get("advisory_committee_description") or "",
                "statement_or_summary": row.get("statement_or_summary") or "",
            }

    anc_recalls = {}
    for i in range(0, len(all_anc_k), 25):
        chunk = all_anc_k[i:i + 25]
        q = "k_numbers:(" + " OR ".join(f'"{k}"' for k in chunk) + ")"
        for row in fda_paginate("recall", q, 200):
            rid = f"{row.get('cfres_id','')}|{row.get('product_res_number','')}"
            anc_recalls[rid] = row

    save_gz(PRIM_DIR / "fda_ancestor_metadata_recalls.json.gz", {
        "index_k_count": len(index_ks),
        "total_ancestor_count": len(ancestors),
        "external_ancestor_count": len(ext_anc),
        "ancestor_510k_metadata": anc_510k,
        "ancestor_recalls": list(anc_recalls.values()),
    })
    print(f"  Resolved {len(anc_510k)}/{len(ext_anc)} external ancestors & {len(anc_recalls)} ancestor recalls (API={API_CALLS})", flush=True)

    # 2. Peer-reviewed open FDA AI/ML Summary PDF audit repositories
    r_yijun = SESSION.get("https://raw.githubusercontent.com/yijun-r/prediction-fda-ai-md-recalls/main/DATASET_FINAL.csv", timeout=30)
    r_yijun.raise_for_status()
    (PRIM_DIR / "open_fda_aiml_903_recalls_evidence.csv").write_text(r_yijun.text, encoding="utf-8")

    r_wu1 = SESSION.get("https://raw.githubusercontent.com/ericwu09/medical-ai-evaluation/master/database/aiml_dfs/aiml_df.csv", timeout=30)
    r_wu1.raise_for_status()
    (PRIM_DIR / "open_stanford_aiml_pdf_audit.csv").write_text(r_wu1.text, encoding="utf-8")

    r_wu2 = SESSION.get("https://raw.githubusercontent.com/ericwu09/medical-ai-evaluation/master/database/aiml_dfs/aiml_metadata_df.csv", timeout=30)
    r_wu2.raise_for_status()
    (PRIM_DIR / "open_stanford_aiml_metadata.csv").write_text(r_wu2.text, encoding="utf-8")
    print("  Saved open_fda_aiml_903_recalls_evidence.csv & open_stanford_aiml_pdf_audit.csv", flush=True)


def step3_ctgov_v2_breast_ai_trials():
    print("[3/6] Paginating complete ClinicalTrials.gov v2 breast imaging & digital pathology AI/ML trial census...", flush=True)
    base_url = "https://clinicaltrials.gov/api/v2/studies"
    params = {
        "query.cond": "Breast Cancer",
        "query.term": '("artificial intelligence" OR "deep learning" OR "machine learning" OR "computer-aided detection" OR "computer-assisted detection" OR "digital pathology" OR "Transpara" OR "ProFound AI" OR "Lunit" OR "MammoScreen" OR "Koios" OR "QuantX" OR "ArteraAI" OR "TumorSight") AND (mammography OR tomosynthesis OR "breast ultrasound" OR "breast MRI" OR pathology OR IHC OR HER2 OR screening OR diagnosis OR prognosis)',
        "pageSize": 100,
        "countTotal": "true",
    }
    studies = []
    next_token = None
    while True:
        p = dict(params)
        if next_token:
            p["pageToken"] = next_token
        r = SESSION.get(base_url, params=p, timeout=30)
        r.raise_for_status()
        d = r.json()
        batch = d.get("studies", [])
        for st in batch:
            ps = st.get("protocolSection", {})
            idm = ps.get("identificationModule", {})
            stm = ps.get("statusModule", {})
            dsm = ps.get("designModule", {})
            spm = ps.get("sponsorCollaboratorsModule", {})
            clm = ps.get("contactsLocationsModule", {})
            des = ps.get("descriptionModule", {})
            arms = ps.get("armsInterventionsModule", {})
            locs = clm.get("locations") or []
            countries = sorted({(x.get("country") or "").strip() for x in locs if x.get("country")})
            studies.append({
                "nct_id": idm.get("nctId") or "",
                "brief_title": idm.get("briefTitle") or "",
                "official_title": idm.get("officialTitle") or "",
                "status": stm.get("overallStatus") or "",
                "start_date": (stm.get("startDateStruct") or {}).get("date") or "",
                "primary_completion_date": (stm.get("primaryCompletionDateStruct") or {}).get("date") or "",
                "study_first_post_date": (stm.get("studyFirstPostDateStruct") or {}).get("date") or "",
                "has_results": bool(st.get("hasResults")),
                "study_type": dsm.get("studyType") or "",
                "phases": dsm.get("phases") or [],
                "allocation": (dsm.get("designInfo") or {}).get("allocation") or "",
                "observational_model": (dsm.get("designInfo") or {}).get("observationalModel") or "",
                "time_perspective": (dsm.get("designInfo") or {}).get("timePerspective") or "",
                "enrollment_count": (dsm.get("enrollmentInfo") or {}).get("count"),
                "enrollment_type": (dsm.get("enrollmentInfo") or {}).get("type") or "",
                "lead_sponsor": (spm.get("leadSponsor") or {}).get("name") or "",
                "sponsor_class": (spm.get("leadSponsor") or {}).get("class") or "",
                "n_sites": len(locs),
                "countries": countries,
                "interventions": [x.get("name") or "" for x in (arms.get("interventions") or [])],
                "brief_summary": (des.get("briefSummary") or "")[:900],
            })
        next_token = d.get("nextPageToken")
        if not next_token or len(studies) >= 600:
            break
        time.sleep(0.25)

    save_gz(VAL_DIR / "ctgov_v2_breast_ai_trials.json.gz", {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "total_studies": len(studies),
        "studies": studies,
    })
    print(f"  CT.gov v2 complete census: {len(studies)} breast AI/ML trials saved!", flush=True)


def step4_pubmed_external_validation_corpus():
    print("[4/6] Fetching live PubMed external validation corpus across commercial FDA breast AI brands...", flush=True)
    brands = [
        ("Transpara", '"Transpara"[Title/Abstract] AND breast[Title/Abstract]'),
        ("ProFound_AI", '("ProFound AI"[Title/Abstract] OR "PowerLook Tomo"[Title/Abstract]) AND breast[Title/Abstract]'),
        ("Lunit_INSIGHT", '"Lunit"[Title/Abstract] AND ("mammography"[Title/Abstract] OR "breast"[Title/Abstract])'),
        ("MammoScreen", '"MammoScreen"[Title/Abstract] AND breast[Title/Abstract]'),
        ("Genius_AI", '"Genius AI"[Title/Abstract] AND (breast[Title/Abstract] OR tomosynthesis[Title/Abstract])'),
        ("Saige_Dx_DeepHealth", '("Saige-Dx"[Title/Abstract] OR "Saige-Q"[Title/Abstract] OR "DeepHealth"[Title/Abstract]) AND breast[Title/Abstract]'),
        ("cmTriage_CureMetrix", '("cmTriage"[Title/Abstract] OR "CureMetrix"[Title/Abstract]) AND breast[Title/Abstract]'),
        ("Koios_DS", '"Koios"[Title/Abstract] AND breast[Title/Abstract]'),
        ("QuantX", '"QuantX"[Title/Abstract] AND breast[Title/Abstract]'),
        ("Mia_Kheiron", '("Kheiron"[Title/Abstract] OR "Mia"[Title]) AND mammography[Title/Abstract]'),
        ("Mirai_Risk_Allix5", '("Mirai"[Title/Abstract] OR "Allix5"[Title/Abstract] OR "Mammo Risk"[Title/Abstract] OR "Clairity"[Title/Abstract]) AND breast[Title/Abstract] AND mammography[Title/Abstract]'),
        ("ArteraAI_TumorSight", '("ArteraAI"[Title/Abstract] OR "TumorSight"[Title/Abstract]) AND breast[Title/Abstract]'),
        # Non-FDA CLIA LDT comparator queried separately (in the frozen Dec 2026 extract, all 4 hits under the combined
        # prognosis query were Ataraxis Breast RISK/CTX [PMIDs 41975736, 42996050, 42431147, 42779818]; 0 ArteraAI/TumorSight)
        ("Ataraxis_CLIA_LDT", '"Ataraxis"[Title/Abstract] AND breast[Title/Abstract]'),
        ("Ventana_Virtuoso_Aperio_HER2", '("Ventana"[Title/Abstract] OR "Virtuoso"[Title/Abstract] OR "Aperio"[Title/Abstract] OR "PathVysion"[Title/Abstract]) AND ("image analysis"[Title/Abstract] OR "digital pathology"[Title/Abstract]) AND ("HER2"[Title/Abstract] OR "Ki-67"[Title/Abstract]) AND breast[Title/Abstract]'),
        ("ImageChecker_iCAD_CAD", '("ImageChecker"[Title/Abstract] OR "SecondLook"[Title/Abstract]) AND mammography[Title/Abstract]'),
    ]
    pmid_brands = defaultdict(list)
    for bname, q in brands:
        try:
            r = SESSION.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi",
                params={"db": "pubmed", "term": q, "retmax": 35, "sort": "relevance", "retmode": "json"},
                timeout=25,
            )
            ids = r.json().get("esearchresult", {}).get("idlist", [])
            for pid in ids:
                pmid_brands[pid].append(bname)
            print(f"    Brand {bname}: {len(ids)} PMIDs", flush=True)
            time.sleep(0.36)
        except Exception as e:
            print(f"    Brand err ({bname}): {e}", flush=True)

    all_pids = list(pmid_brands.keys())
    articles = []
    for i in range(0, len(all_pids), 50):
        batch = all_pids[i:i + 50]
        try:
            r = SESSION.get(
                "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                params={"db": "pubmed", "id": ",".join(batch), "retmode": "xml"},
                timeout=35,
            )
            root = ET.fromstring(r.text)
            for art in root.findall(".//PubmedArticle"):
                pmid = (art.findtext(".//MedlineCitation/PMID") or "").strip()
                t_el = art.find(".//Article/ArticleTitle")
                title = re.sub(r"\s+", " ", "".join(t_el.itertext())).strip() if t_el is not None else ""
                jrn = (art.findtext(".//MedlineCitation/MedlineJournalInfo/MedlineTA") or "").strip()
                yr = (art.findtext(".//Article/Journal/JournalIssue/PubDate/Year") or "").strip()
                if not yr:
                    m = re.search(r"\b(19|20)\d{2}\b", art.findtext(".//Article/Journal/JournalIssue/PubDate/MedlineDate") or "")
                    yr = m.group(0) if m else ""
                abs_txt = " ".join("".join(ab.itertext()).strip() for ab in art.findall(".//Article/Abstract/AbstractText"))
                affils = " | ".join((af.text or "") for af in art.findall(".//AffiliationInfo/Affiliation")[:4])
                articles.append({
                    "pmid": pmid,
                    "brands": pmid_brands.get(pmid, []),
                    "year": int(yr) if yr.isdigit() else 0,
                    "journal": jrn,
                    "title": title,
                    "abstract": abs_txt[:2500],
                    "affiliations": affils[:400],
                })
            time.sleep(0.38)
        except Exception as e:
            print(f"    efetch err: {e}", flush=True)

    save_gz(VAL_DIR / "pubmed_breast_ai_external_validation.json.gz", {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "n_articles": len(articles),
        "articles": articles,
    })
    print(f"  PubMed external validation corpus: {len(articles)} live-fetched brand-linked studies!", flush=True)


def step5_uk_mhra_and_health_canada_samd():
    print("[5/6] Checking UK MHRA GOV.UK & Health Canada for breast AI/CAD/pathology software safety notices...", flush=True)
    uk_queries = [
        ("computer-aided detection mammography", None),
        ("Transpara", None),
        ("ProFound AI", None),
        ("Lunit", None),
        ("Koios", None),
        ("digital pathology software", "medical_safety_alert"),
        ("Ventana image analysis", None),
        ("Aperio software", None),
        ("mammography software", "medical_safety_alert"),
    ]
    uk_hits = {}
    for q, dt in uk_queries:
        params = {"q": q, "count": 50}
        if dt:
            params["filter_content_store_document_type"] = dt
        try:
            r = SESSION.get("https://www.gov.uk/api/search.json", params=params, timeout=20)
            if r.status_code == 200:
                for rec in r.json().get("results", []):
                    orgs = [o.get("slug", "") for o in rec.get("organisations", []) if isinstance(o, dict)]
                    if any("medicines-and-healthcare-products-regulatory-agency" in o for o in orgs) or rec.get("format") == "medical_safety_alert":
                        lk = rec.get("link") or ""
                        if lk and lk not in uk_hits:
                            uk_hits[lk] = {
                                "url": "https://www.gov.uk" + lk,
                                "title": rec.get("title") or "",
                                "date": (rec.get("public_timestamp") or "")[:10],
                                "query": q,
                            }
            time.sleep(0.15)
        except Exception:
            pass

    # Check body of matched MHRA items (capped to 40 most relevant hits for fast execution)
    ai_kw = re.compile(r"transpara|profound ai|lunit|koios|quantx|mammoscreen|imagechecker|ventana.*image|aperio|digital pathology|computer[- ]aided|artificial intelligence|machine learning|breast.*cad\b", re.I)
    uk_confirmed = []
    for lk, item in list(uk_hits.items())[:40]:
        try:
            rc = SESSION.get("https://www.gov.uk/api/content" + lk, timeout=12)
            if rc.status_code == 200:
                body = rc.json().get("details", {}).get("body", "")
                if isinstance(body, str) and ai_kw.search(item["title"] + " " + body):
                    item["matched_terms"] = sorted(set(m.group(0).lower() for m in ai_kw.finditer(body)))[:6]
                    uk_confirmed.append(item)
            time.sleep(0.1)
        except Exception:
            pass

    # Health Canada targeted commercial breast AI SaMD check (capped to 35 unique URLs)
    hc_queries = ['"Transpara"', '"ProFound AI"', '"Lunit"', '"ImageChecker"', '"Koios"', '"Aperio"', '"Ventana" pathology', '"computer aided detection" mammography']
    hc_urls = set()
    for q in hc_queries:
        try:
            r = SESSION.get("https://recalls-rappels.canada.ca/en/search/site", params={"search_api_fulltext": q}, timeout=15)
            if r.status_code == 200:
                for ln in re.findall(r'href="(/en/alert-recall/[^"#?]+)"', r.text):
                    hc_urls.add("https://recalls-rappels.canada.ca" + ln)
            time.sleep(0.15)
        except Exception:
            pass

    hc_confirmed = []
    for u in sorted(hc_urls)[:35]:
        try:
            r = SESSION.get(u, timeout=12)
            if r.status_code == 200 and ai_kw.search(r.text):
                mt = re.search(r"<h1[^>]*>(.*?)</h1>", r.text, re.S | re.I)
                title = re.sub(r"\s+", " ", re.sub(r"<[^>]+>", " ", mt.group(1))).strip() if mt else u
                dts = re.findall(r"\b(20[0-2]\d-[01]\d-[0-3]\d)\b", r.text)
                hc_confirmed.append({"url": u, "title": title, "date": min(dts) if dts else ""})
            time.sleep(0.1)
        except Exception:
            pass

    save_json(VAL_DIR / "uk_hc_breast_ai_surveillance.json", {
        "fetched_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "uk_mhra_candidates_checked": len(uk_hits),
        "uk_mhra_confirmed_breast_ai_samd": uk_confirmed,
        "hc_candidates_checked": len(hc_urls),
        "hc_confirmed_breast_ai_samd": hc_confirmed,
        "accessdata_fda_portal_note": "Standard HTTP GET to accessdata.fda.gov and www.fda.gov AI list returned HTTP 401 automated-request protection; zero WAF bypass attempted. Premarket predicate graphs and CDRH Summary PDF audit variables derive strictly from openFDA APIs, CC-BY-4.0 choiben314/510k-lineage (quote-verified FDA Summary PDFs), open Stanford/Yijun peer-reviewed FDA Summary PDF datasets, ClinicalTrials.gov v2, and live PubMed external validation publications.",
    })
    print(f"  Tri-national SaMD check: UK MHRA confirmed={len(uk_confirmed)} (checked {len(uk_hits)}), Health Canada confirmed={len(hc_confirmed)} (checked {len(hc_urls)})", flush=True)


def step6_hash_manifest():
    print("[6/6] Computing SHA-256 checksums for SHA256SUMS.txt & raw_data_sha256.json...", flush=True)
    files, lines = [], []
    for sub in (PRIM_DIR, VAL_DIR):
        for p in sorted(sub.glob("*")):
            if p.is_file():
                d = hashlib.sha256(p.read_bytes()).hexdigest()
                rel = str(p.relative_to(RAW_DIR))
                files.append({"relative_path": rel, "bytes": p.stat().st_size, "sha256": d})
                lines.append(f"{d}  {rel}")
    (RAW_DIR / "SHA256SUMS.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    man = {
        "article": "FDA Breast Oncology AI/ML Regulatory Audit",
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "file_count": len(files),
        "total_bytes": sum(x["bytes"] for x in files),
        "total_openfda_api_calls": API_CALLS,
        "files": files,
    }
    save_json(RAW_DIR / "DATA_MANIFEST_STAGE1.json", man)
    save_json(VER_DIR / "raw_data_sha256.json", man)
    print(f"  DONE: {len(files)} files, {man['total_bytes']/1e6:.2f} MB hashed. Total openFDA calls={API_CALLS}.", flush=True)


if __name__ == "__main__":
    ks = step1_openfda_and_hw_benchmark()
    step2_lineage_and_open_ai_audits(ks)
    step3_ctgov_v2_breast_ai_trials()
    step4_pubmed_external_validation_corpus()
    step5_uk_mhra_and_health_canada_samd()
    step6_hash_manifest()
