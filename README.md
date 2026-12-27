# CaV_Toxins — Structural Modeling & Selectivity Atlas of CaV–Peptide Toxin Complexes

<img align="right" src="colab/assets/cav12-cas-logo.png" alt="CaV_Toxins logo" width="165" />

End-to-end, reproducible computational pipeline for curating mammalian & insect voltage-gated calcium channel (`CaV1.1–1.4`, `CaV2.1–2.3`, `CaV3.1–3.3`, `DmCa1A`, `DmCa1G`) peptide toxins, modeling channel–toxin complexes with **Boltz-2**, refining converged representatives with **OpenMM + Rosetta FlexPepDock**, and analyzing binding-site selectivity and toxin-family genealogy.

- **10 Human CaV isoforms** (`CaV1.1–1.4`, `CaV2.1–2.3`, `CaV3.1–3.3`) + **2 Insect CaV channels** (`DmCa1A`, `DmCa1G`) + **Custom Channel** mode
- Pre-built `tmCore + fullA2D` scaffolds, extracellular disulfides, `NAG` glycans, and curated venom peptide PTMs
- Interactive **Google Colab** notebooks for complex modeling, toxin-only template prep, and CPU-only ensemble analysis

<br clear="right" />

## Run in Google Colab (Interactive Boltz-2 & v5 Analysis)

| Colab Notebook | Purpose | Launch |
| :--- | :--- | :---: |
| **[CaV–Toxin Complex Boltz-2](colab/CaV_Toxin_Complex_Boltz2.ipynb)** | Multi-seed Boltz-2 complex modeling (`CaV1.1–3.3`, `DmCa1A`, `DmCa1G`, or `Custom`), explicit disulfides, curated PTMs, glycans, `1×` MSA server cache + full v5 QC, Top/Side views, convergence & medoid selection | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adrishg/CaV_toxins/blob/main/colab/CaV_Toxin_Complex_Boltz2.ipynb) |
| **[Toxin-Only & Template Prep](colab/CaV_Toxin_Monomer_Template_Boltz2.ipynb)** | 25-sample Boltz-2 monomer folding, disulfide/pLDDT QC & `gemmi`-verified `.cif` template export for complex modeling | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adrishg/CaV_toxins/blob/main/colab/CaV_Toxin_Monomer_Template_Boltz2.ipynb) |
| **[Standalone Ensemble Analysis](colab/CaV_Toxin_Ensemble_Analysis.ipynb)** | CPU-only v5 QC filtering, OPM Top/Side views, convergence heatmaps, medoid selection & 3D viewer from any folder of `.pdb`/`.cif` models | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/adrishg/CaV_toxins/blob/main/colab/CaV_Toxin_Ensemble_Analysis.ipynb) |

---

## Current Atlas Snapshot (Pre-Maintenance Freeze · Dec 7, 2026)

| Stage | Complexes | Poses | Unique Toxins (`T`) | Filter / Criteria |
| :--- | :---: | :---: | :---: | :--- |
| **Curated Catalog** | — | — | **205** active *(from 256)* | `145` mammalian · `39` insect-only · `21` held (`99.5%` disulfide-rich, `31.7%` with PTMs) |
| **Boltz-2 Modeled** | **534** | `6,424` models | **159** (`154` active) | Blind multi-seed ensembles (`tmCore__fullA2D` + glycans + MSAs + toxin templates) |
| **Stage 1 · Converged** | **151** (`140` dom. + `11` bimod.) | **158** medoids | **77** (`74` active) | Extracellular topology, no $\alpha_2\delta$ clash, intact disulfides, cluster RMSD $\le 3.5\text{ Å}$ |
| **FlexPepDock Docked** | **144** | **153** | **76** (`73` active) | OpenMM relaxation + `500` Rosetta FlexPepDock decoys per medoid |
| **Stage 2 · Good Funnel** | **106** | **112** (`ASBS` rank-1) | **66** (`64` active) | `med10 rmsBB_if ≤ 2.0 Å` **and** `med10 I_sc ≤ -15.0 REU` (`strong`: `I_sc ≤ -40 REU`) |

---

## Method & Troubleshooting Decision Tree

![CaV Peptide Toxins: Modeling Pipeline & Convergence Troubleshooting](outputs/v5/05_figures/CaV_Peptide_Toxins_Method_and_Troubleshooting_Flowchart.png)

<details>
<summary>View editable Mermaid source diagram</summary>

```mermaid
flowchart TD
    A["1. Curated Toxin Catalog<br/>256 raw -> 205 active toxins<br/>Disulfides, PTMs, Subfamily/Fold"] --> B["2. Monomer Chain-A Folding<br/>Boltz-2 25 samples -> Clean SS & pLDDT<br/>Promote best monomer as toxin template"]
    B --> C["3. Blind Complex Modeling (Boltz-2)<br/>10 seeds, tmCore + fullA2D + glycans<br/>Cached MSAs + toxin & channel templates"]
    C --> D{"Stage 1 Filter:<br/>QC + Blind Convergence?<br/>(Extracellular, no a2d clash,<br/>intact SS, RMSD <= 3.5 A)"}

    D -- "YES (151 complexes / 77 T)" --> E["Pick Stage 1 Representative<br/>(Best chemistry medoid per cluster)<br/>Build Stage 1 ChimeraX Sessions"]
    E --> F["4. OpenMM Relaxation +<br/>Rosetta FlexPepDock (500 decoys)<br/>Rank by ASBS"]
    F --> G{"Stage 2 Filter:<br/>Good Energetic Funnel?<br/>(rmsBB_if <= 2.0 A &<br/>I_sc <= -15 REU)"}

    G -- "YES (112 poses / 106 cplx / 66 T)" --> H["Final Stage 2 Atlas<br/>ASBS Rank-1 PDBs & ChimeraX Sessions<br/>Selectivity, Cryo-EM & Family Genealogy"]
    G -- "NO (Weak / Flat Funnel)" --> I["Flag as Low-Confidence /<br/>Potential Selectivity Negative"]

    D -- "NO (Unconverged)" --> T{"Root-Cause Triage<br/>(Automated Diagnostic)"}
    T -- "a2d clash / sticky chain D" --> T1["Rebuild tmCore__fullA2D__fixedD<br/>+ recycling_steps 12"]
    T -- "Intracellular / membrane trap" --> T2["extHemisphere pocket (16 anchors,<br/>20 A, force=true) + rec12"]
    T -- "Same toxin converged on<br/>sister CaV (seeds <= 10 A)" --> T3["Cross-channel homologous pocket<br/>(16-18 A, force=true) + rec12"]
    T -- "No sister-channel pose, but<br/>family homolog converged" --> T4["Family-level homologous pocket<br/>(18 A, force=true) + rec12"]
    T -- "Site-converged, rotational flex" --> T5["Upgrade rec5 -> rec12;<br/>if still flex, multi-medoid FlexPepDock"]
    T -- "Toxin fold / SS instability" --> T6["Re-fold monomer Chain-A (25x)<br/>& promote clean template"]

    T1 --> C
    T2 --> C
    T3 --> C
    T4 --> C
    T5 --> F
    T6 --> B
```

</details>

### Troubleshooting Rules Summary
When a complex fails Stage 1 convergence, it is routed deterministically rather than blindly re-sampled:
1. **$\alpha_2\delta$ clash / sticky chain D** → Rebuild on the `tmCore__fullA2D__fixedD` scaffold (preserving chain-A MSAs, PTMs, templates, and disulfides) + `--recycling_steps 12`.
2. **Intracellular or membrane trap** → Add a `16`-anchor extracellular-hemisphere pocket (`2` anchors per domain across `Pore-I..IV` and `VSD-I..IV`, `max_distance: 20 Å`) + `rec12` so all extracellular sites remain free to compete without intracellular drift.
3. **Cross-channel site transfer (same toxin)** → If the toxin already converged on a sister CaV channel *and* blind seeds already sample within `≤ 10 Å` of the homologous site on the target channel, apply a soft homologous pocket (`16 Å` VSD / `18 Å` Pore) + `rec12`. *(Partner channels with zero blind seeds within `10 Å` are held as putative selectivity negatives unless experimentally active.)*
4. **Family-level pocket transfer** → If the toxin is diffuse extracellular with no sister-channel pose, transfer the homologous pocket (`18 Å`) from a converged member of the same toxin subfamily + `rec12`.
5. **Site-converged rotational flexibility** → First upgrade `rec5 → rec12`; if the binding site is already locked after `rec12`, pass the top 2–3 sub-cluster medoids directly into Rosetta FlexPepDock to resolve the rotational minimum.
6. **Toxin fold / disulfide instability** → Run standalone 25-sample monomer chain-A folding, validate disulfide geometry and pLDDT, and promote the cleanest monomer as a template before re-modeling the complex.

---

## Notebook Walkthrough (`notebooks/`)

Every analysis notebook (`00`–`10`) computes and renders its figures live from `outputs/v5/`.

### Part I · Catalog & Modeling Pipeline (`00`–`03`)
| Notebook | Purpose |
| :--- | :--- |
| [00_catalog_overview_and_modeling_flow.ipynb](notebooks/00_catalog_overview_and_modeling_flow.ipynb) | CaV channel overview, curated toxin catalog (`256 → 205`), disulfide/PTM profile, and modeling workload flowcharts. |
| [01_pipeline_toxin_first_and_convergence.ipynb](notebooks/01_pipeline_toxin_first_and_convergence.ipynb) | Step-by-step modeling walkthrough: toxin-only folding → Boltz-2 complex modeling → blind convergence heatmaps and clustering archetypes. |
| [02_all_models_qc_dashboard.ipynb](notebooks/02_all_models_qc_dashboard.ipynb) | Global QC across all `6,424` models (`534` complexes): membrane topology, $\alpha_2\delta$ clashes, disulfide geometry, pLDDT, and triage breakdown. |
| [03_stage1_converged_poses_dashboard.ipynb](notebooks/03_stage1_converged_poses_dashboard.ipynb) | **Stage 1 Dashboard (Boltz-2 Converged):** All `158` converged representatives overlaid together (Top + Side) and per-channel OPM membrane-frame maps. |

### Part II · FlexPepDock Refinement & Stage 2 Double-Filtered Dashboard (`04`–`06`)
| Notebook | Purpose |
| :--- | :--- |
| [04_openmm_qc_and_flexpepdock_thresholds.ipynb](notebooks/04_openmm_qc_and_flexpepdock_thresholds.ipynb) | OpenMM relaxation QC, FlexPepDock pilot benchmarks, `ASBS` ranking metric, and funnel threshold calibration. |
| [05_flexpepdock_all_docked_funnels.ipynb](notebooks/05_flexpepdock_all_docked_funnels.ipynb) | Complete `magma` Rosetta FlexPepDock funnel grids for all `153` docked poses (`144` complexes / `76` unique toxins). |
| [06_stage2_good_funnel_poses_dashboard.ipynb](notebooks/06_stage2_good_funnel_poses_dashboard.ipynb) | **Stage 2 Dashboard (Converged + Good Funnel):** Stage 1 → Stage 2 retention summary and OPM Top/Side overlays showing **only** the `112` double-filtered poses (`106` complexes / `66` toxins). |

### Part III · Validation, Selectivity & Family Genealogy (`07`–`10`)
| Notebook | Purpose |
| :--- | :--- |
| [07_experimental_cav_toxin_overlay.ipynb](notebooks/07_experimental_cav_toxin_overlay.ipynb) | Structural comparison and RMSD validation against experimental cryo-EM CaV–toxin structures. |
| [08_cross_channel_selectivity_dashboard.ipynb](notebooks/08_cross_channel_selectivity_dashboard.ipynb) | Cross-channel contact alignment (`selectivity_contact_alignment.csv`), conserved vs. non-conservative interface positions, and selectivity heatmaps. |
| [09_same_toxin_across_channels.ipynb](notebooks/09_same_toxin_across_channels.ipynb) | Tracking the same toxin across multiple CaV isoforms (conserved binding site vs. site-switching poses). |
| [10_toxin_family_and_fold_agreement.ipynb](notebooks/10_toxin_family_and_fold_agreement.ipynb) | Toxin subfamily / structural fold genealogy, within-family sequence identity vs. site agreement, and spatial OPM maps colored by toxin family. |

### Utility Runner
- [99_refresh_all_v5_analyses_and_chimerax.ipynb](notebooks/99_refresh_all_v5_analyses_and_chimerax.ipynb) — End-to-end refresh runner for v5 analysis tables, plots, and ChimeraX session builders.

---

## Repository Layout & Heavy-Artifact Policy

```text
CaV_Toxins/
├── config/                     # Single source of truth (analysis_config.json)
├── data/
│   ├── master/                 # Curated toxin catalog CSVs & magma palette
│   └── opm/                    # OPM-oriented CaV reference structures for 2D overlays
├── scripts/
│   ├── chainA_pipeline/        # Hive monomer folding QC & template promotion
│   ├── v5_analysis/            # Hive/local QC, pose convergence, contacts, selectivity & family analysis
│   └── v5_plotting/            # Reusable live-plotting modules imported by notebooks 00-10
├── notebooks/                  # Executed story-ordered notebooks (00-10 + 99)
└── outputs/v5/                 # Compact analysis CSVs, manifests & lightweight preview figures
```

> **Note on Heavy Binary Artifacts:** To keep this Git repository compact (`~100 MB`), large binary deliverables—Stage 1 & Stage 2 ChimeraX sessions (`*.cxs`), representative `*.pdb` archives (`304` Stage 1 + `112` Stage 2 `ASBS` PDBs), movies (`*.mp4`), and full-resolution figure originals—are excluded via `.gitignore` and archived separately (for external/Hugging Face Dataset distribution). All manifests (`representatives_manifest.csv`, `flexpepdock_summary.csv`) remain tracked in `outputs/v5/`.

---

## Quickstart (Hive Compute ↔ Local Analysis)

```bash
# 1. Sync pipeline scripts & master catalog to Hive
bash scripts/sync_to_hive.sh

# 2. Run full v5 complex QC, convergence clustering, and contact atlas on Hive
ssh hive "sbatch /quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling/CaV_toxins/scripts/v5_analysis/run_v5_hive.sh"

# 3. Sync compact analysis CSVs & representative PDBs back locally
bash scripts/sync_from_hive.sh

# 4. Re-execute any notebook live (or regenerate all static figures)
python3 scripts/v5_plotting/make_v5_figures.py
```
