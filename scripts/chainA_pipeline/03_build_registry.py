#!/usr/bin/env python3
"""Build a unified chain-A template & QC registry CSV across all approved
template directories on Hive so local Mac can sync one canonical table.
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path


def main() -> None:
    ap = argparse.ArgumentParser(description="Build unified chainA_qc_master.csv across approved template dirs")
    ap.add_argument("--modeling-root", type=Path, default=Path("/quobyte/yarovoygrp/ahgz/cav_txs/1-Modeling"))
    ap.add_argument("--out", type=Path, required=True, help="Output CSV path")
    args = ap.parse_args()

    root = args.modeling_root
    candidates = [
        ("template_ready_2026-11-22", root / "template_ready_2026-11-22" / "chosen_templates_2026-11-23" / "cif"),
        ("template_ready_2026-11-24_rescued", root / "template_ready_2026-11-24_rescued" / "cif"),
        ("template_ready_2026-11-24_w14_w15", root / "template_ready_2026-11-24_w14_w15" / "cif"),
        ("templates_v5_approved", root / "chainAs" / "templates_v5_approved" / "cif"),
        ("wave10_templates_ready", root / "version_5" / "wave10_templates_ready" / "templates"),
        ("quickwin_2026-11-24_ready", root / "version_5" / "quickwin_2026-11-24_ready" / "templates"),
    ]

    rows = []
    for source_label, d in candidates:
        if not d.exists():
            continue
        for cif in sorted(d.glob("*.cif")):
            m = re.match(r"^(T\d{3})", cif.name)
            tid = m.group(1) if m else ""
            rows.append({
                "toxin_id": tid,
                "source_batch": source_label,
                "cif_filename": cif.name,
                "cif_path_hive": str(cif),
                "size_bytes": cif.stat().st_size,
            })

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with open(args.out, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=["toxin_id", "source_batch", "cif_filename", "cif_path_hive", "size_bytes"])
        w.writeheader()
        w.writerows(rows)
    print(f"Wrote {len(rows)} approved CIF records ({len({r['toxin_id'] for r in rows if r['toxin_id']})} unique T-IDs) -> {args.out}")


if __name__ == "__main__":
    main()
