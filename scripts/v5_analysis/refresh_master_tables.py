#!/usr/bin/env python3
"""Refresh Toxin_channel_pairs.csv and unique_toxin_palette.csv from the
2026-11-24 curated master (122 CaV peptide toxins + 2 CRISP/CAP venom proteins
T105 & T121; excluding T078/T079 and older excluded IDs).

Preserves every existing toxin's exact curated hex color from the legacy
magma palette (unique_toxin_palette_legacy_2026-11-12.csv) with zero color drift.
"""

from __future__ import annotations

from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
MASTER = ROOT / "data" / "master"
OUT_REG = ROOT / "outputs" / "v5" / "00_registry"
OUT_REG.mkdir(parents=True, exist_ok=True)


def clean(val: object) -> str:
    if pd.isna(val):
        return ""
    return str(val).strip()


def main() -> None:
    peptides = pd.read_csv(MASTER / "Toxin_unique.csv")
    crisps = pd.read_csv(MASTER / "CaV_active_venom_proteins_CRISP_CAP.csv")
    legacy_pal = pd.read_csv(MASTER / "unique_toxin_palette_legacy_2026-11-12.csv")
    raw_pairs = pd.read_csv(MASTER / "Toxin_channel_pairs.csv")

    pep_ids = set(peptides["Unique toxin ID"].astype(str).str.strip())
    crisp_ids = set(crisps["Unique toxin ID"].astype(str).str.strip())
    active_ids = pep_ids | crisp_ids
    assert len(pep_ids) == 122 and len(crisp_ids) == 2 and not (pep_ids & crisp_ids)

    # Build unified metadata lookup from 2026-11-24 master
    meta: dict[str, dict[str, str]] = {}
    for _, r in peptides.iterrows():
        tid = clean(r["Unique toxin ID"])
        meta[tid] = {
            "entity_group": "peptide",
            "toxin_name": clean(r.get("Toxin (primary name)", "")),
            "uniprot": clean(r.get("UniProt accession(s)", "")),
            "family": clean(r.get("Family / fold", "")),
            "modeling_status": clean(r.get("Modeling status", "")),
            "identity_confidence": clean(r.get("Identity confidence", "")),
            "cav_subtypes": clean(r.get("Cav subtypes with confirmed activity", "")),
        }
    for _, r in crisps.iterrows():
        tid = clean(r["Unique toxin ID"])
        meta[tid] = {
            "entity_group": "CRISP_CAP",
            "toxin_name": clean(r.get("Toxin (curated record)", "")),
            "uniprot": clean(r.get("UniProt", "")),
            "family": clean(r.get("Group / fold", "") or r.get("Family (UniProt)", "")),
            "modeling_status": clean(r.get("Modeling status", "")),
            "identity_confidence": clean(r.get("Identity confidence", "")),
            "cav_subtypes": clean(r.get("Cav subtypes cited (auto from text)", "")),
        }

    # 1. Refresh unique_toxin_palette.csv preserving exact hex colors
    pal = legacy_pal[legacy_pal["toxin_id"].astype(str).str.strip().isin(active_ids)].copy()
    pal["toxin_id"] = pal["toxin_id"].astype(str).str.strip()
    assert set(pal["toxin_id"]) == active_ids, f"Palette mismatch: {active_ids ^ set(pal['toxin_id'])}"
    assert pal["hex_code"].nunique() == len(pal), "Duplicate hex codes found!"

    pal["entity_group"] = pal["toxin_id"].map(lambda t: meta[t]["entity_group"])
    pal["toxin_name"] = pal["toxin_id"].map(lambda t: meta[t]["toxin_name"] or pal.loc[pal["toxin_id"].eq(t), "toxin_name"].iloc[0])
    pal["Modeling status"] = pal["toxin_id"].map(lambda t: meta[t]["modeling_status"])
    pal["Identity confidence"] = pal["toxin_id"].map(lambda t: meta[t]["identity_confidence"])
    pal["Cav subtypes with confirmed activity"] = pal["toxin_id"].map(
        lambda t: meta[t]["cav_subtypes"] or clean(pal.loc[pal["toxin_id"].eq(t), "Cav subtypes with confirmed activity"].iloc[0])
    )
    pal = pal.sort_values("catalog_order").reset_index(drop=True)
    pal["catalog_order"] = np.arange(1, len(pal) + 1)

    # Place entity_group cleanly right after toxin_id
    cols = list(pal.columns)
    cols.remove("entity_group")
    idx_tid = cols.index("toxin_id")
    cols.insert(idx_tid + 1, "entity_group")
    pal = pal[cols]
    out_pal = MASTER / "unique_toxin_palette.csv"
    pal.to_csv(out_pal, index=False)
    pal.to_csv(OUT_REG / "unique_toxin_palette.csv", index=False)

    # Render updated swatch display matching original figure style
    PALETTE_CLASS_ORDER = [
        "Pore blocker / pore site",
        "Unresolved / other",
        "Allosteric / pore-shoulder",
        "VSD / voltage-sensor",
    ]
    fig, axes = plt.subplots(4, 1, figsize=(19, 14), constrained_layout=True)
    for ax, key in zip(axes, PALETTE_CLASS_ORDER):
        frame = pal[pal["palette_class"] == key].sort_values("catalog_order")
        x = np.arange(len(frame))
        ax.bar(x, np.ones(len(frame)), color=frame["hex_code"].tolist(), edgecolor="black", linewidth=0.25)
        ax.set_ylim(0, 1)
        ax.set_xlim(-0.7, max(len(frame) - 0.3, 0.3))
        ax.set_yticks([])
        ax.set_xticks(x)
        labels = [
            f"{tid}{'*' if grp == 'CRISP_CAP' else ''}\n{order}"
            for tid, grp, order in zip(frame["toxin_id"], frame["entity_group"], frame["catalog_order"])
        ]
        ax.set_xticklabels(labels, fontsize=6)
        ax.set_title(f"{key} — {len(frame)} active entries", loc="left", fontweight="bold")
        for spine in ax.spines.values():
            spine.set_visible(False)
    fig.suptitle(
        "2026-11-24 Active CaV Atlas Palette (122 peptides + 2 CRISP/CAP*; T078/T079 excluded) — preserved magma hexes",
        fontsize=14, fontweight="bold",
    )
    fig.savefig(OUT_REG / "unique_toxin_palette_display.png", dpi=220, bbox_inches="tight")
    plt.close(fig)

    # 2. Refresh Toxin_channel_pairs.csv
    pairs = raw_pairs.copy()
    pairs["Unique toxin ID"] = pairs["Unique toxin ID"].fillna("").astype(str).str.strip()
    dropped = pairs[~pairs["Unique toxin ID"].isin(active_ids)]
    pairs = pairs[pairs["Unique toxin ID"].isin(active_ids)].copy()

    # Sync updated names & de-pooled notes for T103, T104, T105, T121
    pairs.insert(2, "entity_group", pairs["Unique toxin ID"].map(lambda t: meta[t]["entity_group"]))
    for tid in ["T103", "T104", "T105", "T121"]:
        mask = pairs["Unique toxin ID"].eq(tid)
        if mask.any():
            pairs.loc[mask, "Toxin"] = meta[tid]["toxin_name"]
            pairs.loc[mask, "UniProt"] = meta[tid]["uniprot"]
            pairs.loc[mask, "Family / fold"] = meta[tid]["family"]
    # De-pool Ssd3c potency note strictly onto T103
    pot_col = "Potency / method / evidence for THIS channel (verbatim curated clauses)"
    if pot_col in pairs.columns:
        pairs.loc[pairs["Unique toxin ID"].eq("T103"), pot_col] = (
            "Ssd3c (P0DPT6): 8.6% CaV current block at 10 nM in DRG neurons (de-pooled from T105 on 2026-11-24)."
        )
        pairs.loc[pairs["Unique toxin ID"].eq("T104"), pot_col] = (
            "Ssd1b (P0DPV0): CaV-active scoloptoxin peptide (separate molecule from Ssd3c and SSD976; de-pooled 2026-11-24)."
        )
        pairs.loc[pairs["Unique toxin ID"].eq("T105"), pot_col] = (
            "SSD976 (P0DPU1, 187 aa CRISP/CAP venom protein): CaV-active venom protein (8.6% block at 10 nM belongs to Ssd3c/T103; de-pooled 2026-11-24)."
        )

    out_pairs = MASTER / "Toxin_channel_pairs.csv"
    pairs.to_csv(out_pairs, index=False)
    pairs.to_csv(OUT_REG / "Toxin_channel_pairs.csv", index=False)

    print(f"Refreshed palette: {len(pal)} rows ({(pal['entity_group']=='peptide').sum()} peptides + {(pal['entity_group']=='CRISP_CAP').sum()} CRISP_CAP), {pal['hex_code'].nunique()} unique hexes")
    print(f"Refreshed pairs  : {len(pairs)} rows (dropped {len(dropped)} excluded/blank rows; unique T-IDs={pairs['Unique toxin ID'].nunique()})")


if __name__ == "__main__":
    main()
