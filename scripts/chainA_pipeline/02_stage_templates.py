#!/usr/bin/env python3
"""Convert a converged Boltz2 chain-A medoid PDB (single-chain A or heterodimer A+B)
into a clean Boltz2-compatible mmCIF template and validate via boltz parse_yaml.

Applies the critical gemmi _struct_asym.id == chain_id fix so Boltz2 never rejects
the template chain ID, keeps all heavy/PTM coordinates untouched, drops non-amino-acid
hetero caps (NH2, waters), and verifies exact _entity_poly_seq length.

Usage:
    python3 02_stage_templates.py \
        --tid T118 \
        --pdb /path/to/medoid.pdb \
        --out-dir /quobyte/.../templates_v5_approved \
        [--chain-map A:A] [--chain-map B:C] \
        [--ss A1-A32,A6-A27,A9-A26,A15-A31] \
        [--mod A:7:HYP] [--amide]
"""

from __future__ import annotations

import argparse
import os
import shutil
import tempfile
from pathlib import Path
import gemmi
import yaml
from boltz.data.parse.yaml import parse_yaml
from boltz.data.mol import load_canonicals, load_molecules


def parse_ss(ss_str: str) -> list[tuple[str, int, str, int]]:
    out = []
    if not ss_str:
        return out
    for tok in ss_str.split(","):
        tok = tok.strip()
        if not tok:
            continue
        left, right = tok.split("-")
        out.append((left[0], int(left[1:]), right[0], int(right[1:])))
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description="Convert medoid PDB -> verified Boltz2 mmCIF template")
    ap.add_argument("--tid", required=True, help="Toxin ID (e.g. T118)")
    ap.add_argument("--pdb", required=True, type=Path, help="Input medoid PDB path")
    ap.add_argument("--out-dir", required=True, type=Path, help="Output directory (creates cif/ and pdb/)")
    ap.add_argument("--tag", default="2026-11-24", help="Date/version tag for filename")
    ap.add_argument("--chain-map", action="append", default=[], help="src:dst chain map (default A:A)")
    ap.add_argument("--ss", default="", help="Comma-separated explicit disulfides e.g. A1-A16,A8-A20,A15-A27")
    ap.add_argument("--mod", action="append", default=[], help="PTM mod CH:POS:CCD e.g. A:7:HYP")
    ap.add_argument("--amide", action="store_true", help="Include C-terminal AM/NH2 ligand in parse_yaml check")
    args = ap.parse_args()

    chain_maps = [tuple(m.split(":")) for m in (args.chain_map or ["A:A"])]
    is_het = len(chain_maps) > 1
    ch_tag = "het_chain" + "".join(d for _, d in chain_maps) if is_het else "chainA"

    out_cif_dir = args.out_dir / "cif"
    out_pdb_dir = args.out_dir / "pdb"
    out_cif_dir.mkdir(parents=True, exist_ok=True)
    out_pdb_dir.mkdir(parents=True, exist_ok=True)

    dst_pdb = out_pdb_dir / f"{args.tid}__{ch_tag}_{args.tag}_medoid_{args.pdb.name}"
    dst_cif = out_cif_dir / f"{args.tid}__{ch_tag}_{args.tag}.cif"
    shutil.copy2(args.pdb, dst_pdb)

    st_in = gemmi.read_structure(str(args.pdb))
    st = gemmi.Structure()
    st.name = f"{args.tid}__{ch_tag}_{args.tag}"
    st.cell = st_in.cell
    st.spacegroup_hm = st_in.spacegroup_hm
    st.add_model(gemmi.Model("1"))

    chain_mons: dict[str, list[str]] = {}
    chain_seqs: dict[str, str] = {}
    for src_ch, dst_ch in chain_maps:
        ch_in = st_in[0][src_ch]
        ch_out = gemmi.Chain(dst_ch)
        mons = []
        for r in ch_in:
            info = gemmi.find_tabulated_residue(r.name)
            if info is not None and info.is_amino_acid():
                rc = r.clone()
                rc.subchain = dst_ch
                ch_out.add_residue(rc)
                mons.append(rc.name)
        st[0].add_chain(ch_out)
        chain_mons[dst_ch] = mons
        chain_seqs[dst_ch] = gemmi.one_letter_code(mons).upper()

    st.entities.clear()
    for _, dst_ch in chain_maps:
        ent = gemmi.Entity(dst_ch)
        ent.entity_type = gemmi.EntityType.Polymer
        ent.polymer_type = gemmi.PolymerType.PeptideL
        ent.subchains = [dst_ch]
        ent.full_sequence = chain_mons[dst_ch]
        st.entities.append(ent)
    st.assign_label_seq_id()
    st.make_mmcif_document().write_file(str(dst_cif))

    # Verify _entity_poly_seq
    doc_cif = gemmi.cif.read(str(dst_cif)).sole_block()
    eps = list(doc_cif.find("_entity_poly_seq.", ["entity_id", "num", "mon_id"]))
    tot_aa = sum(len(v) for v in chain_mons.values())
    assert len(eps) == tot_aa, f"entity_poly_seq mismatch: {len(eps)} != {tot_aa}"

    # Verify Boltz2 parse_yaml
    mol_dir = Path(os.path.expanduser("~/.boltz/mols"))
    ccd = load_canonicals(mol_dir)
    mods = [tuple(m.split(":")) for m in args.mod]
    extra_ccds = sorted({c for _, _, c in mods} | ({"NH2"} if args.amide else set()) | {"UNK"})
    ccd.update(load_molecules(mol_dir, extra_ccds))

    seqs = []
    for _, dst_ch in chain_maps:
        p = {"id": dst_ch, "sequence": chain_seqs[dst_ch], "msa": "empty"}
        c_mods = [{"position": int(pos), "ccd": ccd_c} for mc, pos, ccd_c in mods if mc == dst_ch]
        if c_mods:
            p["modifications"] = c_mods
        seqs.append({"protein": p})
    cons = [{"bond": {"atom1": [c1, p1, "SG"], "atom2": [c2, p2, "SG"]}} for c1, p1, c2, p2 in parse_ss(args.ss)]
    if args.amide:
        seqs.append({"ligand": {"id": "AM", "ccd": "NH2"}})
        cons.append({"bond": {"atom1": ["A", len(chain_seqs["A"]), "C"], "atom2": ["AM", 1, "N"]}})

    dst_ids = [d for _, d in chain_maps]
    tpl = [{"cif": str(dst_cif), "chain_id": dst_ids if is_het else dst_ids[0], "template_id": dst_ids if is_het else dst_ids[0]}]
    test_doc = {"version": 1, "sequences": seqs, "templates": tpl}
    if cons:
        test_doc["constraints"] = cons

    with tempfile.NamedTemporaryFile("w", suffix=".yaml", delete=False) as tf:
        yaml.safe_dump(test_doc, tf)
        tp = Path(tf.name)
    try:
        res = parse_yaml(tp, ccd, mol_dir, boltz2=True)
        tpl_res = sum(len(t.residues) for t in res.templates.values())
        assert tpl_res == tot_aa, f"Boltz2 template residues {tpl_res} != {tot_aa}"
    finally:
        os.unlink(tp)

    print(f"VERIFIED OK: {dst_cif} | chains={dst_ids} | tot_aa={tot_aa} | seqA={chain_seqs['A']}")


if __name__ == "__main__":
    main()
