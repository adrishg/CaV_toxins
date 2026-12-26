#!/usr/bin/env python3
"""Automated ChimeraX (.cxc + .cxs) session builder for converged v5 poses per channel
(plus optional cross-channel comparison sessions for multi-channel toxins).

Exact per-channel workflow:
  1. Open the OPM reference structure for that channel as #1 (with DUM membrane atoms
     styled cleanly as spheres, then hidden via `hide #1 models` so you can toggle it on
     anytime to inspect the membrane planes).
  2. Open all converged representative PDBs for that channel (#2..#N), renamed cleanly
     to T###_<short_name>[_c2].
  3. Superpose every representative model's alpha1 subunit (#m/B) onto #1/<opm_chain>
     via `matchmaker`.
  4. Display ONE clean channel scaffold (#2/B in beige; #2/D alpha2delta in #b7a5de
     lavender when present; duplicate /B and /D on #3..#N hidden so the overlay stays
     uncluttered, while still toggleable in Model Panel).
  5. Color every converged toxin (#m/A) strictly by its preserved magma palette hex code
     from data/master/unique_toxin_palette.csv.
  6. Apply white background, silhouettes, and user-preferred lighting presets:
     saves BOTH `lighting soft` (default `.cxs`) and `lighting flat` (`_flat.cxs` or
     one-command `soft` / `flat` aliases inside every session!) plus named `top` and
     `side` views (OPM +z extracellular up in `side`, looking down pore in `top`).

Usage:
    python3 scripts/v5_plotting/make_chimerax_sessions.py
    python3 scripts/v5_plotting/make_chimerax_sessions.py --channels Cav2.2,Cav3.1 --also-flat
"""

from __future__ import annotations

import argparse
import re
import subprocess
import sys
from pathlib import Path

import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT / "scripts" / "v5_analysis"))
from v5_io import OPM_MAP, load_master_lookup

CHIMERAX_BIN = "/Applications/ChimeraX-1.11.1.app/Contents/MacOS/ChimeraX"
CONVERGED_TRIAGES = {"DOMINANT_POSE", "DOMINANT_POSE_LOCAL", "BIMODAL_2_CLUSTERS"}

ALPHA1_COLOR = "beige"
ALPHA2DELTA_COLOR = "#b7a5de"


def _slug_name(
    toxin_id: str,
    toxin_name: str,
    cluster_rank: int,
    is_bimodal: bool,
    variant_suffix: str = "",
) -> str:
    short = str(toxin_name).split("(")[0].strip()
    short = re.sub(r"[^A-Za-z0-9]+", "_", short).strip("_")[:20]
    var = f"_{re.sub(r'[^A-Za-z0-9]+', '_', variant_suffix).strip('_')[:12]}" if variant_suffix else ""
    suffix = f"_c{cluster_rank}" if is_bimodal else ""
    return f"{toxin_id}_{short}{var}{suffix}" if short else f"{toxin_id}{var}{suffix}"


def _pdb_chains(pdb_path: Path) -> set[str]:
    chains: set[str] = set()
    for line in pdb_path.read_text(errors="replace").splitlines():
        if line.startswith(("ATOM  ", "HETATM")) and len(line) > 21:
            ch = line[21].strip()
            if ch:
                chains.add(ch)
    return chains


def _pdb_has_chain(pdb_path: Path, chain: str) -> bool:
    return chain in _pdb_chains(pdb_path)


def _extract_variant_tag(complex_id: str) -> str:
    parts = str(complex_id).split("__")
    return "_".join(parts[2:]) if len(parts) > 2 else ""


def _build_channel_cxc(
    channel: str,
    rows: pd.DataFrame,
    v5_out: Path,
    out_dir: Path,
    master: dict[str, dict],
    lighting_mode: str = "soft",
    save_preview_png: bool = False,
) -> tuple[Path, Path]:
    opm_meta = OPM_MAP.get(channel, OPM_MAP["Cav1.2"])
    opm_pdb = (REPO_ROOT / "data" / "opm" / opm_meta["file"]).resolve()
    opm_chain = opm_meta["chain"]
    rep_dir = (v5_out / "04_representatives").resolve()

    ch_slug = channel.lower().replace(".", "")
    cxc_path = out_dir / f"{ch_slug}_converged_poses.cxc"
    cxs_path = out_dir / f"{ch_slug}_converged_poses.cxs"
    png_side = out_dir / "previews" / f"{ch_slug}_converged_side.png"
    png_top = out_dir / "previews" / f"{ch_slug}_converged_top.png"

    rows = rows.sort_values(["toxin_id", "cluster_rank", "complex_id"]).reset_index(drop=True)
    # Identify which complex_id rows are bimodal (have >1 cluster rank)
    bimodal_cids = set(rows.groupby("complex_id")["cluster_rank"].nunique().loc[lambda s: s > 1].index)
    # Identify toxins with multiple distinct complex_id constructs on this channel so names stay 100% unique
    multi_variant_tids = set(rows.groupby("toxin_id")["complex_id"].nunique().loc[lambda s: s > 1].index)

    model_infos = []
    for idx, r in rows.iterrows():
        mid = idx + 2
        pdb_p = (rep_dir / str(r["rep_pdb_filename"])).resolve()
        if not pdb_p.exists():
            raise FileNotFoundError(f"Missing representative PDB for {r['complex_id']}: {pdb_p}")
        chains = _pdb_chains(pdb_p)
        has_d = "D" in chains
        has_g = any(c.startswith("G") for c in chains)
        tox_chains = sorted(c for c in chains if c not in {"B", "D"} and not c.startswith("G")) or ["A"]
        tid = str(r["toxin_id"])
        cid = str(r["complex_id"])
        info = master.get(tid, {})
        tname = info.get("toxin_name", tid)
        hex_col = info.get("hex_code", "#c84b6b")
        var_tag = _extract_variant_tag(cid) if tid in multi_variant_tids else ""
        label = _slug_name(tid, tname, int(r["cluster_rank"]), cid in bimodal_cids, variant_suffix=var_tag)
        is_tmcore = "__tmCore" in cid
        valid_d = has_d and not (channel == "Cav2.1" and "fixedD" not in cid)
        model_infos.append({
            "mid": mid,
            "pdb": pdb_p,
            "tid": tid,
            "tname": tname,
            "hex": hex_col,
            "label": label,
            "has_d": has_d,
            "valid_d": valid_d,
            "has_g": has_g,
            "tox_chains": tox_chains,
            "is_tmcore": is_tmcore,
            "cid": cid,
            "rank": int(r["cluster_rank"]),
            "seed": int(r["medoid_seed"]),
            "csize": int(r["cluster_size"]),
        })

    # Prefer a full-length (non-tmCore) model with valid chain D for the visible channel scaffold
    scaffold_info = (
        next((m for m in model_infos if (not m["is_tmcore"]) and m["valid_d"]), None)
        or next((m for m in model_infos if not m["is_tmcore"]), None)
        or next((m for m in model_infos if m["valid_d"]), None)
        or model_infos[0]
    )
    scaffold_mid = scaffold_info["mid"]
    last_mid = model_infos[-1]["mid"]

    lines = [
        f"# ============================================================================",
        f"# CaV_toxins v5 — {channel} Converged Poses ({len(model_infos)} poses)",
        f"# Lighting: flat then soft | alpha1={ALPHA1_COLOR} | alpha2delta={ALPHA2DELTA_COLOR}",
        f"# ============================================================================",
        "close all",
        "set bgColor white",
        "lighting flat",
        "lighting soft",
        "graphics silhouettes true width 1.0",
        "",
        f"# 1. Open OPM reference for {channel} ({opm_meta['file']}, {opm_meta['status']})",
        f'open "{opm_pdb}"',
        f"rename #1 OPM_{channel}_{opm_pdb.stem}",
        "hide #1 atoms",
        "hide #1 cartoons",
        "show #1:DUM atoms",
        "style #1:DUM sphere",
        "size #1:DUM atomRadius 1.1",
        "color #1:DUM@N #d64545",
        "color #1:DUM@O #3b6ea5",
        "",
        f"# 2. Open all {len(model_infos)} converged representative poses for {channel}",
    ]

    for m in model_infos:
        lines.append(f'open "{m["pdb"]}"')
        lines.append(f'rename #{m["mid"]} {m["label"]}')

    lines += [
        "",
        "# 3. Clean base display (cartoon only, hide solvent/glycans/atoms)",
        f"hide #2-{last_mid} atoms",
        f"hide #2-{last_mid} pseudobonds",
        f"cartoon #2-{last_mid}",
        "hide /G cartoons",
        "hide /G atoms",
        "",
        f"# 4. Align scaffold alpha1 (#{scaffold_mid}/B) to OPM (#1/{opm_chain}), then superpose all other poses onto #{scaffold_mid}/B",
        f"matchmaker #{scaffold_mid}/B to #1/{opm_chain} pairing ss",
    ]
    for m in model_infos:
        if m["mid"] != scaffold_mid:
            lines.append(f"matchmaker #{m['mid']}/B to #{scaffold_mid}/B pairing ss")

    lines += [
        "",
        "# 5. Hide OPM reference (kept loaded in Model Panel so you can toggle membrane on anytime)",
        "hide #1 models",
        "",
        f"# 6. Style channel alpha1 (beige) and alpha2delta ({ALPHA2DELTA_COLOR} lavender)",
        f"color #2-{last_mid}/B {ALPHA1_COLOR}",
        f"color #2-{last_mid}/D {ALPHA2DELTA_COLOR}",
        "# Keep ONE clean channel scaffold visible; hide duplicate /B and /D on other models (toggleable!)",
    ]
    # Hide flipped legacy Cav2.1 chain D until replaced by __fixedD models
    if scaffold_info["has_d"] and not scaffold_info["valid_d"]:
        lines.append(f"hide #{scaffold_mid}/D cartoons")
    for m in model_infos:
        if m["mid"] != scaffold_mid:
            lines.append(f"hide #{m['mid']}/B cartoons")
            if m["has_d"]:
                lines.append(f"hide #{m['mid']}/D cartoons")

    lines += [
        "",
        "# 7. Color every converged toxin chain by its exact preserved magma palette hex code",
        "# Show disulfide sidechains anchored at CA (CA-CB-SG--SG-CB-CA, zero floating atoms, matching toxin color)",
    ]
    for m in model_infos:
        lines.append(f"# {m['label']} (seed {m['seed']}, cluster size {m['csize']}): {m['hex']}")
        for tc in m["tox_chains"]:
            lines.append(f"color #{m['mid']}/{tc} {m['hex']}")
            lines.append(f"show #{m['mid']}/{tc}&:CYS@CA,CB,SG atoms")
            lines.append(f"style #{m['mid']}/{tc}&:CYS@CA,CB,SG stick")
            lines.append(f"size #{m['mid']}/{tc}&:CYS@CA,CB,SG stickRadius 0.22")

    lines += [
        "",
        "# 8. Orient clean saved views in the OPM membrane frame (+z = extracellular)",
        "# Default ChimeraX view on OPM looks down -z from +z -> Top (extracellular) view!",
        f"view #2-{last_mid}",
        "view name top",
        "turn x -90",
        f"view #2-{last_mid}",
        "view name side",
        "",
    ]

    lines += [
        f'save "{cxs_path}"',
    ]

    if save_preview_png:
        png_side.parent.mkdir(parents=True, exist_ok=True)
        lines += [
            f'save "{png_side}" width 1400 height 1100 supersample 3 transparentBackground false',
            "view top",
            f'save "{png_top}" width 1400 height 1100 supersample 3 transparentBackground false',
            "view side",
        ]

    lines += [
        "exit",
    ]

    cxc_path.write_text("\n".join(lines) + "\n")
    return cxc_path, cxs_path


def _build_cross_channel_cxc(
    tid: str,
    rows: pd.DataFrame,
    v5_out: Path,
    out_dir: Path,
    master: dict[str, dict],
    lighting_mode: str = "soft",
) -> tuple[Path, Path]:
    """Build a cross-channel comparison session for one multi-channel toxin (all its channels aligned to OPM)."""
    rep_dir = (v5_out / "04_representatives").resolve()
    info = master.get(tid, {})
    tname = info.get("toxin_name", tid)
    short = re.sub(r"[^A-Za-z0-9]+", "_", str(tname).split("(")[0].strip()).strip("_")[:18]

    # Distinct per-channel toxin colors matching our Stage 4 case-study figures!
    ch_colors = {
        "Cav1.1": "#180f3d",
        "Cav1.2": "#2c115f",
        "Cav1.3": "#641a80",
        "Cav1.4": "#8c2981",
        "Cav2.1": "#277da1",
        "Cav2.2": "#b73779",
        "Cav2.3": "#e76f51",
        "Cav3.1": "#f1605d",
        "Cav3.2": "#e9c46a",
        "Cav3.3": "#2a9d8f",
    }

    triage_rank = {
        "DOMINANT_POSE": 0,
        "DOMINANT_POSE_LOCAL": 1,
        "BIMODAL_2_CLUSTERS": 2,
        "SITE_CONVERGED_FLEXIBLE": 3,
        "UNCONVERGED_NEEDS_MORE_SEEDS": 4,
        "ALL_FILTERED_OUT": 5,
    }
    rows = rows[rows["cluster_rank"] == 1].copy()
    rows["_tr"] = rows["triage_outcome"].map(triage_rank).fillna(9)
    rows["_cs"] = pd.to_numeric(rows.get("cluster_size", 0), errors="coerce").fillna(0)
    rows = (
        rows.sort_values(["channel", "_tr", "_cs", "complex_id"], ascending=[True, True, False, True])
        .drop_duplicates("channel")
        .drop(columns=["_tr", "_cs"])
        .reset_index(drop=True)
    )
    # Use the first channel's OPM reference as #1
    first_ch = str(rows.iloc[0]["channel"])
    opm_meta = OPM_MAP.get(first_ch, OPM_MAP["Cav3.1"])
    opm_pdb = (REPO_ROOT / "data" / "opm" / opm_meta["file"]).resolve()
    opm_chain = opm_meta["chain"]

    suffix = "_flat" if lighting_mode == "flat" else ""
    cxc_path = out_dir / f"cross_channel_{tid}_{short}{suffix}.cxc"
    cxs_path = out_dir / f"cross_channel_{tid}_{short}{suffix}.cxs"

    lines = [
        f"# Cross-channel superposition session: {tid} ({tname})",
        "close all",
        "set bgColor white",
        "lighting flat",
        "lighting soft",
        "graphics silhouettes true width 1.0",
        f'open "{opm_pdb}"',
        f"rename #1 OPM_{first_ch}_{opm_pdb.stem}",
        "hide #1 atoms; hide #1 cartoons",
        "show #1:DUM atoms; style #1:DUM sphere; size #1:DUM atomRadius 1.1",
        "color #1:DUM@N #d64545; color #1:DUM@O #3b6ea5",
    ]

    mids = []
    for idx, r in rows.iterrows():
        mid = idx + 2
        ch = str(r["channel"])
        pdb_p = (rep_dir / str(r["rep_pdb_filename"])).resolve()
        tr = "CONV" if str(r["triage_outcome"]) in CONVERGED_TRIAGES else "unconv"
        lines.append(f'open "{pdb_p}"')
        lines.append(f"rename #{mid} {tid}_{ch}_{tr}")
        mids.append((mid, ch, _pdb_has_chain(pdb_p, "D")))

    lines += [
        "hide #2-999 atoms; hide #2-999 pseudobonds; cartoon #2-999; hide /G cartoons; hide /G atoms",
    ]
    for mid, _, _ in mids:
        lines.append(f"matchmaker #{mid}/B to #1/{opm_chain} pairing ss")

    lines += [
        "hide #1 models",
        f"color #2-999/B {ALPHA1_COLOR}",
        f"color #2-999/D {ALPHA2DELTA_COLOR}",
    ]
    # Keep first model's /B (and first HVA model's /D if any) visible; hide other duplicate channels
    scaffold_b = mids[0][0]
    scaffold_d = next((m for m, _, hd in mids if hd), None)
    for mid, ch, hd in mids:
        if mid != scaffold_b:
            lines.append(f"hide #{mid}/B cartoons")
        if hd and mid != scaffold_d:
            lines.append(f"hide #{mid}/D cartoons")
        lines.append(f"color #{mid}/A {ch_colors.get(ch, '#b73779')}")
        lines.append(f"show #{mid}/A&:CYS@CA,CB,SG atoms; style #{mid}/A&:CYS@CA,CB,SG stick; size #{mid}/A&:CYS@CA,CB,SG stickRadius 0.22")

    lines += [
        "view #2-999; view name top",
        "turn x -90; view #2-999; view name side",
        f'save "{cxs_path}"',
        "exit",
    ]
    cxc_path.write_text("\n".join(lines) + "\n")
    return cxc_path, cxs_path


def run_chimerax(cxc_path: Path, cxs_path: Path, chimerax_bin: str = CHIMERAX_BIN) -> dict[str, float]:
    import time

    t0 = time.time() - 0.5
    cmd = [chimerax_bin, "--offscreen", "--exit", str(cxc_path)]
    res = subprocess.run(cmd, capture_output=True, text=True)
    combined = (res.stdout or "") + "\n" + (res.stderr or "")
    if res.returncode != 0:
        raise RuntimeError(f"ChimeraX failed on {cxc_path.name} (code {res.returncode}):\n{combined[-1000:]}")
    if not cxs_path.exists() or cxs_path.stat().st_size == 0 or cxs_path.stat().st_mtime < t0:
        raise RuntimeError(
            f"ChimeraX exited 0 on {cxc_path.name} but did NOT write/update {cxs_path.name}!\n{combined[-1000:]}"
        )
    rmsds = [float(x) for x in re.findall(r"RMSD between \d+ pruned atom pairs is ([0-9.]+) angstroms", combined)]
    # Deduplicate (ChimeraX prints each matchmaker summary line twice in offscreen logs)
    rmsds = rmsds[::2] if len(rmsds) >= 2 and rmsds[0] == rmsds[1] else rmsds
    return {
        "n_aligned": float(len(rmsds)),
        "max_pruned_rmsd_A": max(rmsds) if rmsds else float("nan"),
    }


def build_all_sessions(
    v5_out: Path | None = None,
    out_dir: Path | None = None,
    channels_filter: set[str] | None = None,
    also_flat: bool = True,
    build_cxs: bool = True,
    preview_channels: set[str] | None = None,
    cross_channel_tids: list[str] | None = None,
) -> list[Path]:
    v5_out = Path(v5_out).resolve() if v5_out else (REPO_ROOT / "outputs" / "v5")
    out_dir = Path(out_dir).resolve() if out_dir else (v5_out / "07_chimerax_sessions")
    out_dir.mkdir(parents=True, exist_ok=True)

    reps = pd.read_csv(v5_out / "04_representatives" / "representatives_manifest.csv", low_memory=False)
    conv = reps[reps["triage_outcome"].isin(CONVERGED_TRIAGES)].copy()
    master = load_master_lookup(REPO_ROOT)

    modes = ["flat_then_soft"]
    built: list[Path] = []

    for ch, grp in conv.groupby("channel", sort=True):
        if channels_filter and ch not in channels_filter:
            continue
        for mode in modes:
            want_prev = bool(preview_channels and ch in preview_channels)
            cxc, cxs = _build_channel_cxc(ch, grp, v5_out, out_dir, master, lighting_mode=mode, save_preview_png=want_prev)
            if build_cxs:
                stats = run_chimerax(cxc, cxs)
                print(
                    f"[ChimeraX] Built {cxs.name} ({len(grp)} converged poses, "
                    f"aligned={int(stats['n_aligned'])}, max_pruned_RMSD={stats['max_pruned_rmsd_A']:.2f} A)"
                )
            else:
                print(f"[ChimeraX] Wrote script {cxc.name} ({len(grp)} poses)")
            built.append(cxs if build_cxs else cxc)

    if cross_channel_tids:
        cc_dir = out_dir / "cross_channel"
        cc_dir.mkdir(parents=True, exist_ok=True)
        if len(cross_channel_tids) == 1 and cross_channel_tids[0].lower() == "auto":
            # Automatically include every toxin with >=2 channels in representatives_manifest
            # and >=1 converged channel (all Tier-1 & Tier-2 cross-channel benchmarks).
            cand = []
            for tid, g in reps.groupby("toxin_id"):
                if g["channel"].nunique() >= 2 and g["triage_outcome"].isin(CONVERGED_TRIAGES).any():
                    cand.append(str(tid))
            resolved_cc = sorted(cand)
        else:
            resolved_cc = cross_channel_tids
        for tid in resolved_cc:
            sub = reps[reps["toxin_id"] == tid]
            if sub["channel"].nunique() < 2:
                continue
            cxc, cxs = _build_cross_channel_cxc(tid, sub, v5_out, cc_dir, master, lighting_mode="soft")
            if build_cxs:
                stats = run_chimerax(cxc, cxs)
                print(
                    f"[ChimeraX] Built cross-channel {cxs.name} ({sub['channel'].nunique()} channels, "
                    f"aligned={int(stats['n_aligned'])}, max_pruned_RMSD={stats['max_pruned_rmsd_A']:.2f} A)"
                )
            built.append(cxs if build_cxs else cxc)

    return built


def main() -> None:
    ap = argparse.ArgumentParser(description="Build ChimeraX .cxc + .cxs sessions for converged v5 poses per channel")
    ap.add_argument("--v5-out", type=Path, default=REPO_ROOT / "outputs" / "v5")
    ap.add_argument("--out", type=Path, default=None)
    ap.add_argument("--channels", default="", help="Optional comma-separated channel subset (e.g. Cav2.2,Cav3.1)")
    ap.add_argument("--no-flat", action="store_true", help="Build only lighting soft (skip _flat .cxs copies)")
    ap.add_argument("--scripts-only", action="store_true", help="Write .cxc files without launching ChimeraX")
    ap.add_argument("--preview", default="", help="Optional comma-separated channels to render side/top preview PNGs")
    ap.add_argument("--cross-channel", default="auto", help="Comma-separated multi-channel toxin IDs, or 'auto' for all toxins with >=2 modeled channels and >=1 converged")
    args = ap.parse_args()

    ch_filt = {c.strip() for c in args.channels.split(",") if c.strip()} or None
    prev = {c.strip() for c in args.preview.split(",") if c.strip()} or None
    cc_tids = [t.strip() for t in args.cross_channel.split(",") if t.strip()]
    build_all_sessions(
        v5_out=args.v5_out,
        out_dir=args.out,
        channels_filter=ch_filt,
        also_flat=not args.no_flat,
        build_cxs=not args.scripts_only,
        preview_channels=prev,
        cross_channel_tids=cc_tids,
    )


if __name__ == "__main__":
    main()
