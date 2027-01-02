#!/usr/bin/env python3
"""
FDA Breast Oncology AI/ML Regulatory Audit — Publication-Grade Vector Figure Suite
Strict 3 Main Figures + 2 Supplementary Figures (all vector PDFs, Type 3 = 0, Arial/Helvetica embedded):
  - Figure_1.pdf: 28-year authorization trajectory (72 index; 130 total incl. 58 parent-linked PMA supp.),
                  72/72 statutory pathways, and exact 1:1 ID-matched external PDF audits (Ren 20/72, Wu 8/15).
  - Figure_2.pdf: Official FDA PDF-augmented 60/60 direct-predicate topology (with 14/60 IHC-only vs 19/60 any IHC)
                  and baseline (46/60) vs augmented (60/60) vs primary-only sensitivity (incl. 2018–2026 36/41).
  - Figure_3.pdf: Strictly paired within-68 Europe PMC OA audit (A), task- and metric-separated unpooled discrimination
                  across 32 primary studies (B), cleaned time-zero Kaplan–Meier launch (C), and narrative-adjudicated
                  MAUDE breakdown with denominator-free descriptive vigilance summary (D).
  - Figure_S1.pdf: 16 alternative-specification sensitivity contrasts (0–100% ticks strictly bounded).
  - Figure_S2.pdf: ClinicalTrials.gov continental footprint (n = 228 w/ country) & multivariable logistic predictors
                   (n = 158; Radiology dense-breast n = 117).
"""

import json
import math
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch
import numpy as np
import pandas as pd

BASE_DIR = Path(__file__).resolve().parents[2]
LEDGER_PATH = BASE_DIR / "_WORK" / "stats_ledger.json"
RES_DIR = BASE_DIR / "_WORK" / "03_results"
FIG_WORK_DIR = BASE_DIR / "_WORK" / "04_figures"
PREV_DIR = FIG_WORK_DIR / "previews"
SUB_FIG_DIR = BASE_DIR / "figures"

for d in (FIG_WORK_DIR, PREV_DIR, SUB_FIG_DIR):
    d.mkdir(parents=True, exist_ok=True)

plt.rcParams.update({
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "axes.edgecolor": "#222222",
    "axes.linewidth": 0.85,
    "axes.grid": False,
    "xtick.color": "#222222",
    "ytick.color": "#222222",
    "text.color": "#111111",
    "xtick.major.width": 0.8,
    "ytick.major.width": 0.8,
    "xtick.major.size": 3.5,
    "ytick.major.size": 3.5,
    "axes.labelsize": 8.5,
    "axes.titlesize": 9.5,
    "xtick.labelsize": 7.8,
    "ytick.labelsize": 7.8,
    "legend.fontsize": 7.4,
    "figure.facecolor": "white",
    "axes.facecolor": "white",
})

NAVY = "#1B4965"
TEAL = "#2A9D8F"
CORAL = "#C84B31"
AMBER = "#D98E04"
PURPLE = "#6C4A8E"
SLATE = "#5C6B73"
PALE_BLUE = "#E3EEF7"
PALE_RED = "#FCEAE6"
PALE_AMBER = "#FEF5E1"
PALE_PURPLE = "#F2ECF8"
PALE_GREEN = "#E5F5F1"


def wilson_ci(k, n, z=1.959963984540054):
    p = k / n
    denom = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denom
    half = (z / denom) * math.sqrt((p * (1.0 - p) + z * z / (4.0 * n)) / n)
    return {
        "k": k,
        "n": n,
        "pct": round(100.0 * p, 1),
        "lcl": round(100.0 * max(0.0, center - half), 1),
        "ucl": round(100.0 * min(1.0, center + half), 1),
    }


def despine(ax):
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.grid(False)


def save_fig(fig, stem, is_main=True):
    pdf_work = FIG_WORK_DIR / f"{stem}.pdf"
    png_prev = PREV_DIR / f"{stem}.png"
    fig.savefig(pdf_work, format="pdf", bbox_inches="tight", pad_inches=0.14)
    fig.savefig(png_prev, format="png", dpi=300, bbox_inches="tight", pad_inches=0.14)
    if is_main:
        fig.savefig(SUB_FIG_DIR / f"{stem}.pdf", format="pdf", bbox_inches="tight", pad_inches=0.14)
    plt.close(fig)
    print(f"  Saved {stem}.pdf ({pdf_work.stat().st_size / 1024:.1f} KB)")


def make_figure_1(L):
    fig = plt.figure(figsize=(11.8, 7.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.0, 1.02], hspace=0.42, wspace=0.48)

    # Panel A
    axA = fig.add_subplot(gs[0, :])
    despine(axA)
    years = list(range(1998, 2027))
    ya = L["yearly_authorizations"]
    rad = np.array([ya.get("Radiology AI", {}).get(str(y), 0) for y in years])
    path = np.array([ya.get("Digital Pathology AI", {}).get(str(y), 0) for y in years])
    opt = np.array([ya.get("Optical OCT AI", {}).get(str(y), 0) for y in years])

    axA.axvspan(1997.5, 2017.5, color="#F7F9FB", zorder=0)
    axA.axvspan(2017.5, 2023.5, color="#F1F7F6", zorder=0)
    axA.axvspan(2023.5, 2027.15, color="#FDF6EC", zorder=0)
    axA.axvline(2017.5, color="#8A99A8", ls="--", lw=0.85, zorder=1)
    axA.axvline(2023.5, color="#8A99A8", ls="--", lw=0.85, zorder=1)

    w = 0.72
    axA.bar(years, rad, width=w, color=NAVY, label="Radiology AI (n = 50; QDQ [31 mammo/DBT, 3 US], MYN, POK, SEZ)", zorder=3)
    axA.bar(years, path, width=w, bottom=rad, color=TEAL, label="Digital Pathology AI (n = 21; NQN, NTH, SHW)", zorder=3)
    axA.bar(years, opt, width=w, bottom=rad + path, color=AMBER, label="Optical OCT AI (n = 1; SHH PMA)", zorder=3)

    totals = rad + path + opt
    for y, tot in zip(years, totals):
        if tot > 0:
            axA.text(y, tot + 0.28, str(int(tot)), ha="center", va="bottom", fontsize=7.2, color="#222222", fontweight="bold" if y == 2026 else "normal")

    axA.text(2007.5, 16.6, "Legacy CAD & Pathology IHC/FISH Era (1998–2017; n = 29)", ha="center", va="center", fontsize=8.0, fontweight="bold", color="#3A4A5A")
    axA.text(2020.5, 16.6, "Deep-Learning Era\n(2018–2023; n = 18)", ha="center", va="center", fontsize=7.8, fontweight="bold", color="#1C6E63")
    axA.text(2025.35, 16.6, "Risk/Prognosis\n(2024–2026; n = 25)", ha="center", va="center", fontsize=7.2, fontweight="bold", color="#9C6500")

    # Adjusted red arrow arc so it cleanly clears the "2" label above the 2017 bar
    axA.annotate(
        "DEN180005 (QBS CADe/CADx)\nbridge via K181704 / K182373",
        xy=(2017.95, 2.75), xytext=(2012.2, 11.4),
        fontsize=7.3, color=CORAL, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.32", fc=PALE_RED, ec=CORAL, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=CORAL, lw=0.95, connectionstyle="arc3,rad=-0.16"),
        zorder=5,
    )
    axA.annotate(
        "2025–2026: SEZ Risk (DEN240047),\nSHW Prognosis (DEN240068 bridge) & SHH OCT",
        xy=(2025.55, 13.4), xytext=(2019.6, 12.6),
        fontsize=7.2, color=PURPLE, fontweight="bold", ha="center",
        bbox=dict(boxstyle="round,pad=0.32", fc=PALE_PURPLE, ec=PURPLE, lw=0.75),
        arrowprops=dict(arrowstyle="->", color=PURPLE, lw=0.95, connectionstyle="arc3,rad=-0.10"),
        zorder=5,
    )

    axA.set_xlim(1997.2, 2027.3)
    axA.set_ylim(0, 18.6)
    axA.set_xticks(range(1998, 2027, 2))
    axA.set_yticks([0, 2, 4, 6, 8, 10, 12, 14, 16])
    axA.set_ylabel("FDA Index Authorizations (n)")
    axA.set_xlabel("FDA Authorization Year (through December 13, 2026)")
    axA.legend(loc="upper left", bbox_to_anchor=(0.005, 0.85), frameon=True, facecolor="white", edgecolor="#D0D7DE", framealpha=0.95, fontsize=7.1)
    axA.set_title("A  Twenty-eight-year FDA authorization trajectory across 72 index breast AI/ML devices (130 total incl. 58 parent-linked PMA supplements)", loc="left", fontweight="bold", pad=8, fontsize=9.1)

    # Panel B
    axB = fig.add_subplot(gs[1, 0])
    despine(axB)
    pt_map = {r["doc_short"]: r for r in L["pathway_stratified_72"]}
    order_keys = ["510(k) Summary", "PMA SSED", "510(k) Statement", "De Novo Summary"]
    labels_b = [
        "510(k) Public Summary\n(39 Rad, 13 Path)",
        "PMA SSED (+58 Supp.)\n(9 Rad MYN, 1 OCT SHH)",
        "510(k) Statement (Request-based)\n(8 Path: 6 NQN, 1 NTH, 1 SHW)",
        "De Novo Decision Summary\n(2 Rad: POK, SEZ)",
    ]
    rows_b = [pt_map[k] for k in order_keys]
    pcts = [r["share_of_72"]["pct"] for r in rows_b]
    lcls = [r["share_of_72"]["lcl"] for r in rows_b]
    ucls = [r["share_of_72"]["ucl"] for r in rows_b]
    ns = [r["n"] for r in rows_b]
    colors_b = [NAVY, AMBER, CORAL, TEAL]

    y_pos = np.arange(len(rows_b))[::-1]
    axB.barh(y_pos, pcts, height=0.56, color=colors_b, alpha=0.92, zorder=3)
    xerr = np.array([[p - lo for p, lo in zip(pcts, lcls)], [hi - p for p, hi in zip(pcts, ucls)]])
    axB.errorbar(pcts, y_pos, xerr=xerr, fmt="none", ecolor="#111111", elinewidth=1.1, capsize=3, zorder=4)

    for yp, p, n_v, lo, hi in zip(y_pos, pcts, ns, lcls, ucls):
        axB.text(hi + 2.0, yp, f"{n_v}/72 ({p:.1f}%)\n[{lo:.1f}–{hi:.1f}%]", va="center", ha="left", fontsize=7.4, color="#111111")

    axB.set_yticks(y_pos)
    axB.set_yticklabels(labels_b, fontsize=7.6)
    axB.set_xlim(0, 112)
    axB.set_xticks([0, 20, 40, 60, 80, 100])
    axB.set_xlabel("Share of 72 Index Authorizations (%, Wilson 95% CI)")
    axB.set_title("B  Exact 72/72 statutory document pathway stratification", loc="left", fontweight="bold", pad=8)

    # Panel C
    axC = fig.add_subplot(gs[1, 1])
    despine(axC)
    ren_m = L["matched_external_pdf_audits"]["ren_903_exact_join"]["matched_20_metrics"]
    stf_m = L["matched_external_pdf_audits"]["stanford_wu_exact_join"]["matched_8_metrics"]

    metrics_c = [
        ("Ren et al. (20/72; 20/48 ≤Aug '24)\nDICOM compliance disclosed", ren_m["dicom_compliance_disclosed"], NAVY),
        ("Ren et al. (20/72 matched)\nClinical performance study", ren_m["clinical_perf_disclosed"], NAVY),
        ("Ren et al. (20/72 matched)\nDevelopment study disclosed", ren_m["development_study_disclosed"], SLATE),
        ("Stanford Wu et al. (8/15 matched*)\nStudy-site info reported†", stf_m["site_count_disclosed"], TEAL),
        ("Stanford Wu et al. (8/15 matched*)\nSubtype/subgroup analysis", stf_m["subtype_analysis_reported"], TEAL),
        ("Stanford Wu et al. (8/15 matched*)\nPatient demographics reported", stf_m["demographics_reported"], AMBER),
        ("Stanford Wu et al. (8/15 matched*)\nProspective premarket validation", stf_m["prospective"], CORAL),
    ]
    yc = np.arange(len(metrics_c))[::-1]
    pct_c = [m[1]["pct"] for m in metrics_c]
    lo_c = [m[1]["lcl"] for m in metrics_c]
    hi_c = [m[1]["ucl"] for m in metrics_c]
    col_c = [m[2] for m in metrics_c]

    axC.barh(yc, pct_c, height=0.58, color=col_c, alpha=0.9, zorder=3)
    xerr_c = np.array([[p - lo for p, lo in zip(pct_c, lo_c)], [hi - p for p, hi in zip(pct_c, hi_c)]])
    axC.errorbar(pct_c, yc, xerr=xerr_c, fmt="none", ecolor="#111111", elinewidth=1.0, capsize=2.8, zorder=4)

    for yp, (_, d, _) in zip(yc, metrics_c):
        x_txt = max(d["ucl"], d["pct"]) + 2.2
        axC.text(x_txt, yp, f"{d['k']}/{d['n']} ({d['pct']:.1f}%)", va="center", ha="left", fontsize=7.4, fontweight="bold" if d["k"] == 0 else "normal")

    axC.axhline(3.5, color="#B8C2CC", ls=":", lw=0.9)
    axC.set_yticks(yc)
    axC.set_yticklabels([m[0] for m in metrics_c], fontsize=7.1)
    axC.set_xlim(0, 122)
    axC.set_xticks([0, 20, 40, 60, 80, 100])
    axC.set_xlabel("Disclosure Proportion (%, Wilson 95% CI)")
    axC.set_title("C  Exact 1:1 ID-matched FDA Summary PDF audits", loc="left", fontweight="bold", pad=8)
    axC.text(0.0, -0.22, "*7/15 Stanford breast entries fall outside the 8 index codes (4 LLZ, 2 QFM, 1 QIH). †2 exact counts (1, 2) + 2 reporting '>1'.",
             transform=axC.transAxes, fontsize=6.8, color="#4A5568", style="italic")

    save_fig(fig, "Figure_1", is_main=True)


def make_figure_2(L):
    fig = plt.figure(figsize=(10.8, 9.5))
    gs = fig.add_gridspec(2, 1, height_ratios=[1.12, 1.04], hspace=0.30)

    # Panel A
    axA = fig.add_subplot(gs[0, 0])
    axA.set_xlim(0, 100)
    axA.set_ylim(-6.5, 102)
    axA.axis("off")
    axA.set_title("A  Archive + 14-PDF augmented 60/60 direct-predicate topology (170 nodes, 211 edges; max path = 14 hops)", loc="left", fontweight="bold", pad=6, fontsize=9.3)

    def box(x, y, w, h, title, sub, fc, ec, title_color="#111111"):
        p = FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0.3,rounding_size=1.4", fc=fc, ec=ec, lw=1.15, zorder=3)
        axA.add_patch(p)
        axA.text(x + w / 2, y + h * 0.68, title, ha="center", va="center", fontsize=7.9, fontweight="bold", color=title_color, zorder=4)
        if sub:
            axA.text(x + w / 2, y + h * 0.28, sub, ha="center", va="center", fontsize=7.0, color="#2D3748", zorder=4)

    def arrow(x1, y1, x2, y2, color="#333333", lw=1.35, ls="-"):
        arr = FancyArrowPatch((x1, y1), (x2, y2), arrowstyle="-|>,head_length=5.0,head_width=3.0", color=color, lw=lw, linestyle=ls, zorder=2)
        axA.add_patch(arr)

    axA.text(16.0, 99.0, "UPSTREAM ROOT / ANCESTOR", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#4A5568")
    axA.text(50.5, 99.0, "BRIDGE / RECOVERY LAYER", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#4A5568")
    axA.text(84.5, 99.0, "BREAST AI 510(k) COHORT (N = 60)", ha="center", va="center", fontsize=7.7, fontweight="bold", color="#4A5568")

    # Track 1: OsteoDetect QBS (21 CFR 892.2090 CADe/CADx wrist fracture)
    box(1.0, 78.5, 30.0, 15.5, "DEN180005 — OsteoDetect (QBS)", "2018 De Novo (21 CFR 892.2090): Adjunctive\nwrist-fracture CADe/CADx software", PALE_RED, CORAL, CORAL)
    box(36.0, 78.5, 29.0, 15.5, "2018 Hop-1 Bridges (QDQ)", "K181704 (Transpara) & K182373\n(PowerLook Tomo Detection V2)", "#FFF6F4", CORAL, "#8E2916")
    box(70.0, 78.5, 29.0, 15.5, "QDQ Breast Radiology AI", "34/60 (56.7%) [31 mammo/DBT, 3 US]\n30 baseline + 4 PDF-recovered (2026)", PALE_RED, CORAL, CORAL)
    arrow(31.4, 86.2, 35.6, 86.2, CORAL)
    arrow(65.4, 86.2, 69.6, 86.2, CORAL)

    # Track 2: Legacy Non-Index Image-Processing, PACS, HW & Microscopy/Assay Nodes
    box(1.0, 58.0, 30.0, 15.5, "102 Legacy Non-Index Nodes†", "LLZ (51, PACS+early CAD), JAK (11),\nLNH (9), JOY (8), MMW (2), etc.", PALE_AMBER, AMBER, "#8C5800")
    box(36.0, 58.0, 29.0, 15.5, "All-Predicate vs Primary-Only", "POK US/MRI, NTH FISH, + 3 QDQ-US\nvia 2 secondary predicate edges*", "#FFFDF5", AMBER, "#8C5800")
    box(70.0, 58.0, 29.0, 15.5, "Legacy Non-Index Tech Nodes", "12/60 (20.0%) [Primary-only: 5/60]\n3 QDQ-US overlap*; 12 prior recall‡", PALE_AMBER, AMBER, "#8C5800")
    arrow(31.4, 65.8, 35.6, 65.8, AMBER)
    arrow(65.4, 65.8, 69.6, 65.8, AMBER)
    arrow(84.5, 78.0, 84.5, 74.0, "#64748B", lw=1.1, ls="--")

    # Track 3: Prostate Pathology Prognosis Bridge (SFH DEN240068 -> Breast Histopath -> Breast DCE-MRI)
    box(1.0, 38.0, 30.0, 15.0, "DEN240068 — ArteraAI Prostate", "2025 De Novo (SFH): Prostate cancer\nhistopathology prognosis AI", PALE_PURPLE, PURPLE, PURPLE)
    box(36.0, 38.0, 29.0, 15.0, "Cross-Organ & Cross-Modality", "K254115 (ArteraAI Breast, H&E WSI) →\nK260023 (TumorSight Risk, DCE-MRI)", "#F8F4FC", PURPLE, PURPLE)
    box(70.0, 38.0, 29.0, 15.0, "SHW Breast Prognosis AI", "2/60 (3.3%) [2/2 SHW = 100%]\nDisjoint from OsteoDetect (0 overlap)", PALE_PURPLE, PURPLE, PURPLE)
    arrow(31.4, 45.5, 35.6, 45.5, PURPLE)
    arrow(65.4, 45.5, 69.6, 45.5, PURPLE)

    # Track 4: Legacy Same-Organ Breast IHC Codes (MYA / NOT)
    box(1.0, 18.0, 30.0, 15.0, "Legacy Breast IHC (MYA / NOT)", "K012138 (MYA ER ACIS, 2002) &\nK031715 / K051282 (NOT HER2 IHC)", PALE_BLUE, NAVY, NAVY)
    box(36.0, 18.0, 29.0, 15.0, "510(k) Statement PDF Recovery", "7 newly linked NQN/NTH Statements\n+ 7 transitive baseline NQN links", "#F2F7FB", NAVY, NAVY)
    box(70.0, 18.0, 29.0, 15.0, "Legacy Breast IHC Pathology", "14/60 (23.3%) IHC-only [NQN / NTH]\n(19/60 [31.7%] any legacy IHC)", PALE_BLUE, NAVY, NAVY)
    arrow(31.4, 25.5, 35.6, 25.5, NAVY)
    arrow(65.4, 25.5, 69.6, 25.5, NAVY)

    # Track 5: Strictly Within-Code Breast AI
    box(1.0, 3.0, 30.0, 10.5, "DEN240047 — Allix5 (Clairity)", "2025 Breast risk De Novo (SEZ)", PALE_GREEN, TEAL, "#166157")
    box(36.0, 3.0, 29.0, 10.5, "Same-Code Primary Predicate", "Direct SEZ → SEZ citation (p. 5)", "#F0FAF7", TEAL, "#166157")
    box(70.0, 3.0, 29.0, 10.5, "Strictly Within-Code Only", "1/60 (1.7%): K262709 (DeepHealth)", PALE_GREEN, TEAL, "#166157")
    arrow(31.4, 8.2, 35.6, 8.2, TEAL)
    arrow(65.4, 8.2, 69.6, 8.2, TEAL)

    axA.text(
        1.0, -2.5,
        "*Composite = 34 (QBS) + 2 (SFH) + 12 (legacy) − 3 overlap = 45/60 (75.0%); excl. 2 secondary edges = 41/60 (68.3%). †97 nodes after typo quarantine; ‡5/60 excl. 2 secondary edges (details in legend).",
        fontsize=6.8, color="#333333", style="italic",
    )

    # Panel B
    axB = fig.add_subplot(gs[1, 0])
    despine(axB)

    b_ov = L["predicate_lineage_audit"]["baseline_local_archive_46"]["overall_linked"]
    a_ov = L["predicate_lineage_audit"]["augmented_fda_pdf_60"]["overall_linked"]
    p_ov = L["predicate_lineage_audit"]["primary_only_sensitivity_excl_2_secondary_edges"]["overall_60"]
    a_dl = L["predicate_lineage_audit"]["augmented_fda_pdf_60"]["dl_frontier_2018plus"]
    b_dl = L["predicate_lineage_audit"]["baseline_local_archive_46"]["dl_frontier_2018plus"]
    # Exact primary-only 2018-2026 DL/frontier (36/41: 40 minus 4 POK devices K190442, K212616, K242130, K253884)
    p_dl_cross = wilson_ci(36, 41)
    mb = L["predicate_lineage_audit"]["pre_augmentation_conditional_scenarios_60"]

    items_b = [
        ("Cross-specialty / legacy tech (All 510(k))", b_ov["cross_specialty_or_legacy_tech"], a_ov["cross_specialty_or_legacy_tech"], p_ov["cross_specialty_or_legacy_tech"], (mb["cross_specialty_or_legacy_tech"]["low_pct"], mb["cross_specialty_or_legacy_tech"]["high_pct"])),
        ("Cross-specialty / legacy tech (2018–2026)", b_dl["cross_specialty_or_legacy_tech"], a_dl["cross_specialty_or_legacy_tech"], p_dl_cross, None),
        ("Wrist CADe/CADx bridge (DEN180005 / QBS)", b_ov["qbs_osteodetect"], a_ov["qbs_osteodetect"], a_ov["qbs_osteodetect"], (mb["qbs_osteodetect"]["low_pct"], mb["qbs_osteodetect"]["high_pct_post2018_chronological"])),
        ("Prostate prognosis bridge (DEN240068 / SFH)", b_ov["sfh_prostate"], a_ov["sfh_prostate"], a_ov["sfh_prostate"], None),
        ("Legacy non-index image/PACS/HW/microscopy", b_ov["legacy_nonindex_tech"], a_ov["legacy_nonindex_tech"], p_ov["legacy_nonindex_tech"], None),
        ("Upstream pre-clearance recall association", b_ov["prior_recalled_ancestor"], a_ov["prior_recalled_ancestor"], p_ov["prior_recalled_ancestor"], (mb["prior_recalled_ancestor"]["low_pct"], mb["prior_recalled_ancestor"]["high_pct"])),
        ("Any ancestor outside 8 index codes (incl. MYA/NOT)", b_ov["any_outside_8codes"], a_ov["any_outside_8codes"], p_ov["any_outside_8codes"], None),
    ]

    y = np.arange(len(items_b))[::-1]
    off = 0.21

    for idx_i, (yi, (lbl, bd, ad, pd_s, bnd)) in enumerate(zip(y, items_b)):
        if bnd is not None:
            axB.barh(yi, bnd[1] - bnd[0], left=bnd[0], height=0.68, color="#E2E8F0", edgecolor="#94A3B8", lw=0.8, zorder=1,
                     label="Pre-aug. conditional scenarios" if idx_i == 0 else None)
        axB.errorbar(
            bd["pct"], yi + off,
            xerr=[[bd["pct"] - bd["lcl"]], [bd["ucl"] - bd["pct"]]],
            fmt="s", ms=5.0, color=SLATE, mfc="white", mec=SLATE, mew=1.3, elinewidth=1.1, capsize=2.5, zorder=3,
            label="Baseline local archive (46/60)" if idx_i == 0 else None,
        )
        axB.errorbar(
            ad["pct"], yi,
            xerr=[[ad["pct"] - ad["lcl"]], [ad["ucl"] - ad["pct"]]],
            fmt="o", ms=5.6, color=CORAL, mfc=CORAL, mec="#111111", mew=0.6, elinewidth=1.25, capsize=2.8, zorder=4,
            label="FDA PDF-augmented all-pred. (60/60)" if idx_i == 0 else None,
        )
        if pd_s is not None:
            axB.errorbar(
                pd_s["pct"], yi - off,
                xerr=[[pd_s["pct"] - pd_s["lcl"]], [pd_s["ucl"] - pd_s["pct"]]],
                fmt="^", ms=5.2, color=NAVY, mfc=NAVY, mec=NAVY, elinewidth=1.1, capsize=2.5, zorder=4,
                label="Excl. 2 secondary edges sens. (60/60)" if idx_i == 0 else None,
            )
        axB.text(103.0, yi + 0.14, f"{bd['k']}/{bd['n']} ({bd['pct']:.1f}%)", va="center", ha="left", fontsize=7.1, color=SLATE)
        txt_aug = f"{ad['k']}/{ad['n']} ({ad['pct']:.1f}%)" + (f" | {pd_s['k']}/{pd_s['n']}" if pd_s else "")
        axB.text(103.0, yi - 0.14, txt_aug, va="center", ha="left", fontsize=7.2, fontweight="bold", color=CORAL)

    axB.set_yticks(y)
    axB.set_yticklabels([x[0] for x in items_b], fontsize=7.6)
    axB.set_xlim(-2, 136)
    axB.set_xticks([0, 20, 40, 60, 80, 100])
    axB.axvline(100, color="#CBD5E1", ls=":", lw=0.85)
    axB.set_xlabel("Proportion of Breast AI 510(k) Clearances (%, Wilson 95% CI)")
    axB.set_title("B  Baseline (46/60) + conditional scenarios vs augmented (60/60) & secondary-edge exclusion sensitivity", loc="left", fontweight="bold", pad=14, fontsize=9.2)
    axB.text(103.0, len(items_b) - 0.42, "Base / Aug. (Excl. 2 sec.)", ha="left", va="bottom", fontsize=7.0, fontweight="bold", color="#222222")
    axB.legend(loc="upper center", bbox_to_anchor=(0.45, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=7.2)

    save_fig(fig, "Figure_2", is_main=True)


def make_figure_3(L):
    fig = plt.figure(figsize=(12.4, 8.6))
    gs = fig.add_gridspec(2, 2, height_ratios=[1.05, 1.05], width_ratios=[1.0, 1.05], hspace=0.48, wspace=0.52)

    # Panel A: STRICTLY PAIRED 68-vs-68 Comparison
    axA = fig.add_subplot(gs[0, 0])
    despine(axA)
    oa_p = L["pubmed_163_audit"]["pmc_oa_fulltext_audit"]["paired_68_domains"]
    cats = [
        ("Dense breast\n(BI-RADS C/D)", oa_p["dense_breast"]),
        ("Prospective\nterminology", oa_p["prospective"]),
        ("Race / ethnicity\nmention", oa_p["race_ethnicity"]),
        ("Multi-vendor\nterminology", oa_p["multivendor"]),
    ]
    x = np.arange(len(cats))
    bw = 0.26

    p_abs = [c[1]["abstract_only_68"]["pct"] for c in cats]
    e_abs = [[c[1]["abstract_only_68"]["pct"] - c[1]["abstract_only_68"]["lcl"] for c in cats], [c[1]["abstract_only_68"]["ucl"] - c[1]["abstract_only_68"]["pct"] for c in cats]]
    p_mr = [c[1]["methods_results_alone_68"]["pct"] for c in cats]
    e_mr = [[c[1]["methods_results_alone_68"]["pct"] - c[1]["methods_results_alone_68"]["lcl"] for c in cats], [c[1]["methods_results_alone_68"]["ucl"] - c[1]["methods_results_alone_68"]["pct"] for c in cats]]
    p_cmb = [c[1]["combined_abs_plus_mr_68"]["pct"] for c in cats]
    e_cmb = [[c[1]["combined_abs_plus_mr_68"]["pct"] - c[1]["combined_abs_plus_mr_68"]["lcl"] for c in cats], [c[1]["combined_abs_plus_mr_68"]["ucl"] - c[1]["combined_abs_plus_mr_68"]["pct"] for c in cats]]

    axA.bar(x - bw, p_abs, width=bw, color=SLATE, label="Same 68 OA: Abstract only", zorder=3)
    axA.errorbar(x - bw, p_abs, yerr=e_abs, fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.2, zorder=4)
    axA.bar(x, p_mr, width=bw, color=NAVY, label="Same 68 OA: Methods/Results alone", zorder=3)
    axA.errorbar(x, p_mr, yerr=e_mr, fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.2, zorder=4)
    axA.bar(x + bw, p_cmb, width=bw, color=TEAL, label="Same 68 OA: Combined Abs + Methods/Results", zorder=3)
    axA.errorbar(x + bw, p_cmb, yerr=e_cmb, fmt="none", ecolor="#111111", elinewidth=0.9, capsize=2.2, zorder=4)

    for xi, c in zip(x, cats):
        axA.text(xi - bw - 0.04, c[1]["abstract_only_68"]["ucl"] + 1.1, f"{c[1]['abstract_only_68']['pct']:.1f}%", ha="center", va="bottom", fontsize=6.0, color=SLATE)
        axA.text(xi + bw + 0.02, c[1]["combined_abs_plus_mr_68"]["ucl"] + 1.1, f"{c[1]['combined_abs_plus_mr_68']['pct']:.1f}%", ha="center", va="bottom", fontsize=6.5, color="#166157", fontweight="bold")
        pm = c[1]["mcnemar_exact_abs_vs_combined_p"]
        plbl = f"P={pm:.1e}" if pm < 0.001 else f"P={pm:.3f}"
        top_y = max(c[1]["abstract_only_68"]["ucl"], c[1]["combined_abs_plus_mr_68"]["ucl"]) + 6.4
        axA.text(xi, top_y, plbl, ha="center", va="bottom", fontsize=6.0, color=CORAL, fontweight="bold")

    axA.set_xticks(x)
    axA.set_xticklabels([c[0] for c in cats], fontsize=7.5)
    axA.set_ylim(0, 74)
    axA.set_ylabel("Paired OA-68 Reporting Detection (%, Wilson 95% CI)")
    axA.legend(loc="upper right", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.4)
    axA.set_title("A  Paired 68-article Europe PMC OA abstract vs Methods/Results audit", loc="left", fontweight="bold", pad=8, fontsize=9.0)
    axA.text(0.50, -0.22, "Exact two-sided McNemar P (Abs vs Combined) shown above bars. All-163 abstracts:\ndense breast 13.5%, prospective 13.5%, race/ethnicity 1.8%, multi-vendor 1.8%.",
             transform=axA.transAxes, ha="center", va="top", fontsize=6.6, color="#4A5568", style="italic")

    # Panel B: Strictly Stratified Index-Associated (n = 27) vs Non-Index Comparators (n = 5) Discrimination (Unpooled)
    axB = fig.add_subplot(gs[0, 1])
    despine(axB)
    disc_df = pd.read_csv(RES_DIR / "pubmed_auc_corpus.csv")
    rng = np.random.default_rng(42)

    sub_idx_det = disc_df[(disc_df["clinical_task"] == "Rad_Detect_Dx") & (disc_df["corpus_tier"] == "index_fda_device")]
    sub_idx_risk = disc_df[(disc_df["clinical_task"] == "Rad_Risk_AUC") & (disc_df["corpus_tier"] == "index_fda_device")]
    sub_idx_cidx = disc_df[(disc_df["clinical_task"] == "Rad_Risk_Cidx") & (disc_df["corpus_tier"] == "index_fda_device")]
    sub_non_qfm = disc_df[disc_df["non_index_subcat"] == "cmTriage_QFM_ExcludedCode"]
    sub_non_lunit = disc_df[disc_df["non_index_subcat"] == "Lunit_SCOPE_Pathology_NonFDA"]
    sub_non_ataraxis = disc_df[disc_df["non_index_subcat"] == "Ataraxis_CLIA_LDT"]
    assert len(sub_idx_det) == 14 and len(sub_idx_risk) == 9 and len(sub_idx_cidx) == 4
    assert len(sub_non_qfm) == 1 and len(sub_non_lunit) == 1 and len(sub_non_ataraxis) == 3

    groups_b = [
        ("Rad Det/Dx\nROC AUC\n(n = 14)", sub_idx_det, NAVY),
        ("Rad Risk†\nROC AUC\n(n = 9)", sub_idx_risk, PURPLE),
        ("Rad Risk†\nC-Index\n(n = 4)", sub_idx_cidx, AMBER),
        ("Index Path\nAI (21 dev.)\n(n = 0)", None, SLATE),
        ("QFM\ncmTriage\nAUC (n=1)", sub_non_qfm, "#64748B"),
        ("Non-FDA\nLunit SCOPE\nAUC (n=1)", sub_non_lunit, CORAL),
        ("CLIA LDT\nAtaraxis\nC-idx (n=3)", sub_non_ataraxis, TEAL),
    ]
    pos_b = list(range(len(groups_b)))
    bp_idx = [0, 1, 2, 6]
    bp = axB.boxplot(
        [groups_b[i][1]["value"].values for i in bp_idx], positions=bp_idx, widths=0.44, patch_artist=True, showfliers=False,
        medianprops=dict(color="#111111", linewidth=1.45),
        whiskerprops=dict(color="#444444", linewidth=0.9),
        capprops=dict(color="#444444", linewidth=0.9),
        boxprops=dict(linewidth=0.85),
        zorder=2,
    )
    for patch, idx_g in zip(bp["boxes"], bp_idx):
        col = groups_b[idx_g][2]
        patch.set_facecolor(col)
        patch.set_alpha(0.22)
        patch.set_edgecolor(col)

    for p_i, (lbl, sub, col) in zip(pos_b, groups_b):
        if sub is None:
            axB.text(p_i, 0.78, "0/21\nFDA index\npath. AI\ndevices", ha="center", va="center", fontsize=6.1, fontweight="bold", color=CORAL,
                     bbox=dict(boxstyle="round,pad=0.25", fc=PALE_RED, ec=CORAL, lw=0.75))
            continue
        vals = sub["value"].values
        has_ci = sub["has_published_ci"].values
        jit = rng.uniform(-0.10, 0.10, size=len(vals)) if len(vals) > 1 else np.array([0.0])
        for v, ci_f, j in zip(vals, has_ci, jit):
            axB.scatter(p_i + j, v, s=24, facecolor=col if ci_f else "white", edgecolor=col, linewidth=1.1, zorder=4)
        top_lbl = f"{vals[0]:.3f}" if len(vals) == 1 else f"Med\n{np.median(vals):.3f}"
        axB.text(p_i, 0.990, top_lbl, ha="center", va="bottom", fontsize=5.9, fontweight="bold", color=col)

    n_tot_d = len(disc_df)
    n_ci_d = int(disc_df["has_published_ci"].sum())
    n_noci_d = n_tot_d - n_ci_d
    det_q25, det_q75 = np.quantile(sub_idx_det["value"].values, [0.25, 0.75])
    rsk_q25, rsk_q75 = np.quantile(sub_idx_risk["value"].values, [0.25, 0.75])
    cr_q25, cr_q75 = np.quantile(sub_idx_cidx["value"].values, [0.25, 0.75])
    at_q25, at_q75 = np.quantile(sub_non_ataraxis["value"].values, [0.25, 0.75])

    axB.axvspan(3.5, 6.65, color="#F8FAFC", zorder=0)
    axB.axvline(3.5, color="#64748B", ls="--", lw=1.0, zorder=2)
    axB.text(1.5, 1.075, "Index FDA-Authorized Devices (n = 27)", ha="center", va="center", fontsize=6.6, fontweight="bold", color=NAVY)
    axB.text(5.05, 1.075, "Non-Index Comparators (n = 5)", ha="center", va="center", fontsize=6.6, fontweight="bold", color="#475569")

    h1 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="#333333", markeredgecolor="#333333", markersize=5.0, label=f"Explicit CI (22/32; 21/27 index)")
    h2 = plt.Line2D([0], [0], marker="o", color="w", markerfacecolor="white", markeredgecolor="#333333", markeredgewidth=1.1, markersize=5.0, label=f"No explicit CI (10/32)*")
    axB.legend(handles=[h1, h2], loc="upper center", bbox_to_anchor=(0.50, 1.015), ncol=2, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.0)

    axB.set_xticks(pos_b)
    axB.set_xticklabels([g[0] for g in groups_b], fontsize=5.8)
    axB.set_xlim(-0.55, 6.6)
    axB.set_ylim(0.58, 1.19)
    axB.set_yticks([0.60, 0.70, 0.80, 0.90, 1.00])
    axB.set_ylabel("Reported Discrimination Metric (Unpooled)")
    axB.set_title("B  Index (n = 27) vs non-index (n = 5) discrimination (unpooled)", loc="left", fontweight="bold", pad=8, fontsize=8.8)
    axB.text(0.50, -0.23, f"†Rad Risk: 1 ProFound AI (0.824) + 12 academic MIT Mirai (0 commercial Allix5). *40194545 unlabeled [0.88, 0.92].\nIQRs: Index Det {det_q25:.3f}–{det_q75:.3f}; Risk AUC {rsk_q25:.3f}–{rsk_q75:.3f}; Risk C-idx {cr_q25:.3f}–{cr_q75:.3f}; Ataraxis {at_q25:.3f}–{at_q75:.3f}.",
             transform=axB.transAxes, ha="center", va="top", fontsize=5.7, color="#4A5568", style="italic")

    # Panel C: Cleaned Time-Zero KM across N = 30 Commercial Brand Lines + Conservative Confirmed-Status Sensitivity
    axC = fig.add_subplot(gs[1, 0])
    despine(axC)
    km = L["ctgov_259_audit"]["postauth_trial_km"]
    km_c = km["conservative_confirmed_sensitivity"]
    cdf = pd.DataFrame(km["curve"])
    cdf_c = pd.DataFrame(km_c["curve"])

    t_vals = list(cdf["time"].values) + [11.5]
    inc_vals = [v * 100 for v in cdf["inc"].values] + [cdf["inc"].values[-1] * 100]
    lcl_vals = [v * 100 for v in cdf["lcl"].values] + [cdf["lcl"].values[-1] * 100]
    ucl_vals = [v * 100 for v in cdf["ucl"].values] + [cdf["ucl"].values[-1] * 100]

    tc_vals = list(cdf_c["time"].values) + [11.5]
    incc_vals = [v * 100 for v in cdf_c["inc"].values] + [cdf_c["inc"].values[-1] * 100]

    nb = km["n_brands"]
    axC.step(t_vals, inc_vals, where="post", color=NAVY, lw=2.0, label=f"Primary pre-cutoff KM ({km['n_events']}/{nb} brands; 95% band)", zorder=4)
    axC.fill_between(t_vals, lcl_vals, ucl_vals, step="post", color=NAVY, alpha=0.14, zorder=2)
    axC.step(tc_vals, incc_vals, where="post", color=CORAL, lw=1.6, ls="--", label=f"Conservative confirmed-status sens. ({km_c['n_events']}/{nb})", zorder=5)

    for yr_m, pt_d in [(1, km["inc_1yr"]), (3, km["inc_3yr"]), (5, km["inc_5yr"]), (10, km["inc_10yr"])]:
        axC.scatter([yr_m], [pt_d["inc_pct"]], color=NAVY, edgecolor="white", s=34, zorder=6)

    p3 = km["inc_3yr"]["inc_pct"]
    p5 = km["inc_5yr"]["inc_pct"]
    p10 = km["inc_10yr"]["inc_pct"]
    p10c = km_c["inc_10yr"]["inc_pct"]
    axC.annotate(f"3y: {p3:.1f}%", xy=(3.0, p3), xytext=(1.3, 21.0), fontsize=7.0, color=NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))
    axC.annotate(f"5y: {p5:.1f}%", xy=(5.0, p5), xytext=(4.3, 28.0), fontsize=7.0, color=NAVY, fontweight="bold",
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.85))
    axC.annotate(f"10y: {p10:.1f}%\n(sens: {p10c:.1f}%)", xy=(10.0, p10), xytext=(6.8, 36.5), fontsize=7.0, color=NAVY, fontweight="bold",
                 bbox=dict(boxstyle="round,pad=0.25", fc=PALE_BLUE, ec=NAVY, lw=0.7),
                 arrowprops=dict(arrowstyle="->", color=NAVY, lw=0.9))

    axC.text(
        0.98, 0.05,
        "CT.gov results posted (snapshot):\n• 3/56 completed trials (5.4%)\n• 3/259 all registrations (1.2%)\n• 29-applicant 10y KM: 13.6%",
        transform=axC.transAxes, ha="right", va="bottom", fontsize=6.1, color="#222222",
        bbox=dict(boxstyle="round,pad=0.26", fc="white", ec="#CBD5E1", lw=0.75, alpha=0.95),
        zorder=7,
    )
    axC.set_xlim(0, 11.0)
    axC.set_ylim(-2, 52)
    axC.set_xticks([0, 1, 3, 5, 7, 10])
    axC.set_xlabel(
        f"Years Since Earliest Brand Authorization (T0; cutoff Dec 13, 2026)\n"
        f"At risk (N={nb} brands): 0y={nb}, 1y={km['inc_1yr']['n_risk']}, 3y={km['inc_3yr']['n_risk']}, 5y={km['inc_5yr']['n_risk']}, 10y={km['inc_10yr']['n_risk']}"
    )
    axC.set_ylabel("Post-Authorization Trial Launch (%)")
    axC.legend(loc="upper left", frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.7)
    axC.set_title("C  Time-zero Kaplan–Meier trial launch across 30 commercial brands", loc="left", fontweight="bold", pad=8, fontsize=9.0)

    # Panel D: Narrative-Adjudicated MAUDE Breakdown
    axD = fig.add_subplot(gs[1, 1])
    despine(axD)
    cats_d = [
        "Confirmed breast AI/CAD\nsoftware malfunctions\n(2 NQN, 1 POK, 1 MYN; 0 QDQ)",
        "Indeterminate / reagent\nstaining discordance\n(1 NTH, 1 NQN)",
        "Excluded: non-AI physical /\noccupational incidents\n(bone-marrow tray; oil slip)",
        "Excluded: non-breast\norgan devices\n(3 dental, 1 lung, 1 cervical)",
    ]
    vals_d = [4, 2, 2, 5]
    cols_d = [CORAL, AMBER, SLATE, "#94A3B8"]
    yd = np.arange(len(cats_d))[::-1]
    axD.barh(yd, vals_d, height=0.52, color=cols_d, alpha=0.92, zorder=3)
    for yi, v in zip(yd, vals_d):
        axD.text(v + 0.16, yi, f"{v}/13 ({100 * v / 13:.1f}%)", va="center", ha="left", fontsize=7.4, fontweight="bold" if yi == 3 else "normal")

    axD.text(
        0.99, 0.54,
        "Descriptive FDA vigilance (no exam denom.):\n"
        "• Confirmed breast AI injuries: 0\n"
        "• QDQ MAUDE reports: 0 (of 34; 0.00/100 DY)\n"
        "• Confirmed MAUDE: 0.65/100 auth. DY\n"
        "• Breast recalls: 4/7 raw (3 index NQN/NOT/NTH\n"
        "  + 1 sens. K031363; 0.49/100 auth. DY)\n"
        "  (DY = authorized device-years, non-clinical)",
        transform=axD.transAxes, ha="right", va="center", fontsize=6.05, color="#222222",
        bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec="#CBD5E1", lw=0.75),
        zorder=5,
    )
    axD.set_yticks(yd)
    axD.set_yticklabels(cats_d, fontsize=7.0)
    axD.set_xlim(0, 9.6)
    axD.set_xticks([0, 2, 4, 6, 8])
    axD.set_xlabel("MAUDE Reports Across Eight Product Codes (n; N = 13 raw)")
    axD.set_title("D  Narrative-adjudicated MAUDE & descriptive vigilance summary", loc="left", fontweight="bold", pad=8, fontsize=9.2)

    save_fig(fig, "Figure_3", is_main=True)


def make_figure_s1(L):
    """NEW Figure S1 (monotonically first cited in Results §3): Panel A = Multivariable logistic predictors; Panel B = ClinicalTrials.gov continental presence."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.2, 4.9), gridspec_kw={"wspace": 0.46, "width_ratios": [1.15, 1.0]})

    # Panel A: Multivariable logistic predictors
    despine(ax1)
    ml = L["pubmed_163_audit"]["multivariable_logit_leakage_free_2005plus"]
    rows_m = [
        ("Indep. External: 2020–2026 Era", ml["independent_ext_leakage_free"]["is_modern_2020plus"]),
        ("Indep. External: Explicit Multicenter", ml["independent_ext_leakage_free"]["multicenter_strict"]),
        ("Indep. External: Radiology vs Path.", ml["independent_ext_leakage_free"]["is_rad"]),
        ("Prospective: 2020–2026 Era", ml["prospective_leakage_free"]["is_modern_2020plus"]),
        ("Prospective: Explicit Multicenter", ml["prospective_leakage_free"]["multicenter_strict"]),
        ("Prospective: Radiology vs Path.", ml["prospective_leakage_free"]["is_rad"]),
        ("Dense Breast (Rad): 2020–2026", ml["dense_breast_radiology_only"]["is_modern_2020plus"]),
        ("Dense Breast (Rad): Explicit Multicenter", ml["dense_breast_radiology_only"]["multicenter_strict"]),
    ]
    ym = np.arange(len(rows_m))[::-1]
    ax1.axvline(1.0, color="#64748B", ls="--", lw=1.0, zorder=1)
    for idx_r, (yi, (lbl, d)) in enumerate(zip(ym, rows_m)):
        col_mle = CORAL if d["p"] < 0.05 else SLATE
        col_fir = NAVY if d["firth_plrt_p"] < 0.05 else "#4A5568"
        ax1.errorbar(
            d["aOR"], yi + 0.16,
            xerr=[[d["aOR"] - d["lcl"]], [d["ucl"] - d["aOR"]]],
            fmt="o", ms=4.8, color=col_mle, elinewidth=1.15, capsize=2.2, zorder=3,
            label="MLE (Wald 95% CI)" if idx_r == 0 else None,
        )
        ax1.errorbar(
            d["firth_aOR"], yi - 0.16,
            xerr=[[d["firth_aOR"] - d["firth_lcl"]], [d["firth_ucl"] - d["firth_aOR"]]],
            fmt="D", ms=4.4, color=col_fir, mfc="white", mec=col_fir, mew=1.2, elinewidth=1.05, capsize=2.0, zorder=4,
            label="Firth penalized (profile 95% CI)" if idx_r == 0 else None,
        )
        sig_m = "*" if d["p"] < 0.05 else ""
        sig_f = "*" if d["firth_plrt_p"] < 0.05 else ""
        ax1.text(56, yi + 0.16, f"MLE {d['aOR']:.2f}{sig_m} (P={d['p']:.3f})", va="center", ha="left", fontsize=6.3, color=col_mle, fontweight="bold" if sig_m else "normal")
        ax1.text(56, yi - 0.16, f"Firth {d['firth_aOR']:.2f}{sig_f} (P={d['firth_plrt_p']:.3f})", va="center", ha="left", fontsize=6.3, color=col_fir, fontweight="bold" if sig_f else "normal")
    ax1.set_xscale("log")
    ax1.set_xlim(0.11, 780)
    ax1.set_ylim(-0.65, len(rows_m) - 0.35)
    ax1.set_yticks(ym)
    ax1.set_yticklabels([r[0] for r in rows_m], fontsize=7.0)
    ax1.legend(loc="upper center", bbox_to_anchor=(0.48, -0.17), ncol=2, frameon=True, facecolor="white", edgecolor="#D0D7DE", fontsize=6.8)
    ax1.set_xlabel("Adjusted Odds Ratio (log scale; *unadjusted P < 0.05; Firth Holm P = 0.032 for Indep. Era)")
    ax1.set_title("A  MLE vs Firth penalized logistic predictors (2005–2026; n = 158, Rad n = 117)", loc="left", fontweight="bold", pad=8, fontsize=8.0)

    # Panel B: ClinicalTrials.gov v2 continental presence
    despine(ax2)
    cc = L["ctgov_259_audit"]["continent_trial_presence"]
    order_c = ["Asia", "Europe", "North America", "Middle East / MENA", "Other", "Latin America", "Sub-Saharan / Africa", "Oceania"]
    vals_c = [cc.get(k, 0) for k in order_c]
    yc = np.arange(len(order_c))[::-1]
    cols_c = [NAVY if k in ("Asia", "Europe", "North America") else (CORAL if k in ("Latin America", "Sub-Saharan / Africa") else SLATE) for k in order_c]
    ax2.barh(yc, vals_c, height=0.62, color=cols_c, alpha=0.9, zorder=3)
    for yi, v in zip(yc, vals_c):
        ax2.text(v + 1.4, yi, f"{v} ({100 * v / 228:.1f}%*)", va="center", ha="left", fontsize=7.2)
    ax2.set_yticks(yc)
    ax2.set_yticklabels(order_c, fontsize=7.6)
    ax2.set_xlim(0, 102)
    ax2.set_xlabel("Trials with ≥1 Site in Continent (n; *of 228 w/ country; 31 missing)")
    ax2.set_title("B  ClinicalTrials.gov v2 continental presence (multi-continent allowed)", loc="left", fontweight="bold", pad=8, fontsize=8.6)
    save_fig(fig, "Figure_S1", is_main=False)


def make_figure_s2(L):
    """NEW Figure S2 (monotonically cited in Results §4): Sixteen alternative-specification sensitivity contrasts (with S16 relabeled as crude proportion)."""
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12.8, 5.6), gridspec_kw={"wspace": 0.80})
    sens = L["sensitivity_16_specs"]
    for ax, rows, col, title in [
        (ax1, sens[:8], CORAL, "A  Lineage primary estimates & sensitivity contrasts (S01–S08)"),
        (ax2, sens[8:], NAVY, "B  Paired OA-68, trial & 30-brand crude launch matrix (S09–S16)"),
    ]:
        despine(ax)
        y = np.arange(len(rows))[::-1]
        for yi, r in zip(y, rows):
            ax.errorbar(
                r["pct"], yi,
                xerr=[[r["pct"] - r["lcl"]], [r["ucl"] - r["pct"]]],
                fmt="o", ms=5.4, color=col, mfc=col, mec="#111111", mew=0.5, elinewidth=1.2, capsize=3, zorder=3,
            )
            ax.text(max(r["ucl"], r["pct"]) + 2.0, yi, f"{r['k']}/{r['n']} ({r['pct']:.1f}%)", va="center", ha="left", fontsize=7.1)
        ax.set_yticks(y)
        labels_s = []
        for r in rows:
            s_lbl = r["spec"].replace(" (Leakage-Free)", "").replace(" — ", "\n")
            if s_lbl.startswith("S16:"):
                s_lbl = "S16: Crude Proportion of Brands With\nConfirmed Trial Launch by Cutoff (30 Brands)"
            labels_s.append(s_lbl)
        ax.set_yticklabels(labels_s, fontsize=6.9)
        if ax == ax1:
            ax.set_xlim(-3, 130)
            ax.set_xticks([0, 20, 40, 60, 80, 100])
        else:
            ax.set_xlim(-3, 68)
            ax.set_xticks([0, 10, 20, 30, 40, 50, 60])
        ax.set_xlabel("Proportion (%, Wilson 95% CI)")
        ax.set_title(title, loc="left", fontweight="bold", pad=8, fontsize=9.0)
    save_fig(fig, "Figure_S2", is_main=False)


def main():
    L = json.loads(LEDGER_PATH.read_text(encoding="utf-8"))
    make_figure_1(L)
    make_figure_2(L)
    make_figure_3(L)
    make_figure_s1(L)
    make_figure_s2(L)
    print("All 5 publication figures generated cleanly.")


if __name__ == "__main__":
    main()
