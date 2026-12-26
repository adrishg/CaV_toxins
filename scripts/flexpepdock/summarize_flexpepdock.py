#!/usr/bin/env python3
"""Summarize all completed FlexPepDock scorefiles against manifest_153_official.tsv
and the v5 atlas master table. Computes Mateos-2023 ASBS (top 10% total_score ->
lowest I_sc) metrics, trap-filtering stats, and structural/OPM QC flags.
"""
import glob
import os
import shutil
import numpy as np
import pandas as pd


def load_scores(uid_dir):
    rows, cols = [], None
    sc_files = sorted(glob.glob(f"{uid_dir}/chunk_*/score_*.sc"))
    if not sc_files:
        sc_files = sorted(glob.glob(f"{uid_dir}/*.sc"))
    for sc in sc_files:
        with open(sc) as f:
            for l in f:
                if not l.startswith("SCORE:"):
                    continue
                p = l.split()
                if p[1] == "total_score":
                    cols = p[1:]
                elif cols is not None and len(p) - 1 == len(cols):
                    rows.append(p[1:])
    if not rows:
        return pd.DataFrame()
    df = pd.DataFrame(rows, columns=cols)
    for c in df.columns:
        if c != "description":
            df[c] = pd.to_numeric(df[c], errors="coerce")
    return df.drop_duplicates("description").reset_index(drop=True)


def main():
    repo = os.path.abspath(os.path.join(os.path.dirname(__file__), "..", ".."))
    scores_root = os.environ.get(
        "FPD_SCORES_DIR",
        os.path.expanduser("~/LabNotebook/26-11/Cav_Tox/FlexPepDock/data/wave1_all/scores"),
    )
    out_dir = os.path.join(repo, "outputs", "v5", "08_flexpepdock")
    os.makedirs(out_dir, exist_ok=True)

    manifest = os.path.join(out_dir, "manifest_153_official.tsv")
    atlas = pd.read_csv(os.path.join(repo, "outputs", "v5", "03_contacts_and_atlas", "v5_atlas_master_table.csv")).set_index("complex_id")
    rep = pd.read_csv(os.path.join(repo, "outputs", "v5", "04_representatives", "representatives_manifest.csv"))
    rep["uid"] = rep["rep_pdb_filename"].str.replace(".pdb$", "", regex=True)
    rep = rep.set_index("uid")

    # Map batch number using manifest_81_clean.tsv for traceability
    lab_m81 = os.path.expanduser("~/LabNotebook/26-11/Cav_Tox/FlexPepDock/data/manifests/manifest_81_clean.tsv")
    batch_map = {}
    if os.path.exists(lab_m81):
        with open(lab_m81) as f:
            for i, l in enumerate([x.strip() for x in f if x.strip()], 1):
                u = l.split("\t")[0]
                batch_map[u] = 1 if i <= 15 else (2 if i <= 35 else (3 if i <= 58 else 4))

    with open(manifest) as f:
        lines = [l.strip().split("\t") for l in f if l.strip()]

    rows = []
    for idx, (uid, ch, st, src, pref) in enumerate(lines, 1):
        udir = os.path.join(scores_root, uid)
        if not os.path.isdir(udir):
            continue
        df = load_scores(udir)
        if len(df) == 0:
            continue
        cid = uid.split("__cluster")[0]
        a = atlas.loc[cid] if cid in atlas.index else None
        r = rep.loc[uid] if uid in rep.index else None

        n_poses = len(df)
        k10 = max(1, int(round(0.10 * n_poses)))
        asbs = df.nsmallest(k10, "total_score").sort_values("I_sc").reset_index(drop=True)
        b = asbs.iloc[0]
        t10 = asbs.head(min(10, len(asbs)))
        raw_min = df.loc[df["I_sc"].idxmin()]
        trap_filtered = (raw_min["description"] != b["description"]) and (raw_min["I_sc"] < b["I_sc"] - 2.0)

        tid = str(a["toxin_id"]) if (a is not None and pd.notna(a["toxin_id"])) else uid.split("__")[0]
        tname = str(a["toxin_name"]) if (a is not None and pd.notna(a["toxin_name"])) else tid
        region = str(a["predicted_structural_region"]) if a is not None else "?"
        opm_z = float(a["median_opm_z_A"]) if a is not None else np.nan
        iptm = float(r["medoid_iptm"]) if r is not None else np.nan
        cl_tag = "c2" if "__cluster2_" in uid else "c1"

        rows.append({
            "official_idx": idx,
            "batch": batch_map.get(uid, 5),
            "uid": uid,
            "complex_id": cid,
            "toxin_id": tid,
            "cluster": cl_tag,
            "channel": ch,
            "triage": st,
            "toxin_name": tname,
            "region": region,
            "opm_z": round(opm_z, 1),
            "boltz_iptm": round(iptm, 3),
            "n_poses": n_poses,
            "complete": n_poses >= 1000,
            "best_I_sc": round(float(b["I_sc"]), 2),
            "med10_I_sc": round(float(t10["I_sc"].median()), 2),
            "iqr10_I_sc": round(float(t10["I_sc"].quantile(0.75) - t10["I_sc"].quantile(0.25)), 2),
            "best_total": round(float(b["total_score"]), 2),
            "best_rmsCA": round(float(b["rmsCA"]), 2),
            "med10_rmsCA": round(float(t10["rmsCA"].median()), 2),
            "med10_rmsBB_if": round(float(t10["rmsBB_if"].median()), 2),
            "med10_I_bsa": round(float(t10["I_bsa"].median()), 1),
            "med10_I_hb": round(float(t10["I_hb"].median()), 1),
            "med10_dslf": round(float(t10["dslf_fa13"].median()), 2),
            "asbs_frac_lt2A": round(float((asbs["rmsCA"] < 2.0).mean()), 2),
            "raw_min_I_sc": round(float(raw_min["I_sc"]), 2),
            "raw_min_rmsCA": round(float(raw_min["rmsCA"]), 2),
            "trap_filtered": bool(trap_filtered),
        })

    out_df = pd.DataFrame(rows)
    out_csv = os.path.join(out_dir, "flexpepdock_summary.csv")
    out_df.to_csv(out_csv, index=False)
    lab_csv = os.path.expanduser("~/LabNotebook/26-11/Cav_Tox/FlexPepDock/data/wave1_all/flexpepdock_summary.csv")
    shutil.copy2(out_csv, lab_csv)

    print(f"Total docked official poses: {len(out_df)}/{len(lines)} | complete (>=1000): {int(out_df['complete'].sum())} | batches: {out_df['batch'].value_counts().sort_index().to_dict()}")
    print(f"Total poses scored: {int(out_df['n_poses'].sum()):,} | traps filtered by ASBS: {int(out_df['trap_filtered'].sum())}/{len(out_df)} ({100*out_df['trap_filtered'].mean():.1f}%)")
    print("\n=== NEW BATCH 4 & 5 COMPLEXES ===")
    b_new = out_df[out_df["batch"] >= 4].sort_values(["batch", "med10_I_sc"])
    cols = ["batch", "toxin_id", "cluster", "channel", "region", "opm_z", "n_poses", "best_I_sc", "med10_I_sc", "med10_rmsCA", "med10_rmsBB_if", "med10_I_bsa", "med10_I_hb", "trap_filtered", "toxin_name"]
    b_disp = b_new[cols].copy()
    b_disp["toxin_name"] = b_disp["toxin_name"].str.slice(0, 26)
    print(b_disp.to_string(index=False))

    print(f"\n=== ALL MULTI-CHANNEL TOXINS AMONG THE {len(out_df)} DOCKED POSES ===")
    mc = out_df.groupby("toxin_id")["channel"].nunique()
    for tid in sorted(mc[mc > 1].index):
        sub = out_df[out_df["toxin_id"] == tid].sort_values(["channel", "cluster"])
        tn = sub.iloc[0]["toxin_name"].split("(")[0].strip()[:24]
        parts = [f"{r['channel']}{' '+r['cluster'] if r['triage']=='BIMODAL_2_CLUSTERS' else ''}({r['region']}): {r['med10_I_sc']:.1f}" for _, r in sub.iterrows()]
        print(f"  {tid} {tn:24s} | " + "  |  ".join(parts))

    print("\n=== ALL BIMODAL PAIRS ===")
    bim = out_df[out_df["triage"] == "BIMODAL_2_CLUSTERS"].sort_values(["complex_id", "cluster"])
    for cid, grp in bim.groupby("complex_id"):
        tn = grp.iloc[0]["toxin_name"].split("(")[0].strip()[:24]
        parts = [f"{r['cluster']}({r['region']}): {r['med10_I_sc']:.1f} [best {r['best_I_sc']:.1f}, rms {r['med10_rmsCA']:.2f}A, bsa {r['med10_I_bsa']:.0f}]" for _, r in grp.iterrows()]
        print(f"  {cid:22s} ({tn:20s}) | " + "  vs  ".join(parts))


if __name__ == "__main__":
    main()
