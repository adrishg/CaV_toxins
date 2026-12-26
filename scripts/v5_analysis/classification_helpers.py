"""Shared mechanism, location, and pose-label helpers for analysis notebooks."""

from __future__ import annotations

import re


MECHANISM_ORDER = ["Allosteric", "Pore blocker", "Gating modifier", "Other / unresolved"]
LOCATION_ORDER = [
    "Pore",
    "Pore shoulder DI-DII",
    "Pore shoulder DII-DIII",
    "Pore shoulder DIII-DIV",
    "Pore shoulder DIV-DI",
    "VSD-I",
    "VSD-II",
    "VSD-III",
    "VSD-IV",
    "Other",
]


def normalize_mechanism_class(value: object) -> str:
    """Collapse the detailed curation labels into the three requested classes."""
    text = "" if value is None else str(value).strip().lower()
    if "allosteric" in text:
        return "Allosteric"
    if "pore blocker" in text or "direct block" in text or "inhibition" in text:
        return "Pore blocker"
    if "gating modifier" in text:
        return "Gating modifier"
    return "Other / unresolved"


def _clean(value: object) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() in {"nan", "none"}:
        return ""
    return text.replace("–", "-").replace("—", "-")


def _shoulder_pair(text: str) -> str | None:
    direct = [
        ("Pore shoulder DI-DII", r"\bd?i\s*[-/]\s*d?ii\b"),
        ("Pore shoulder DII-DIII", r"\bd?ii\s*[-/]\s*d?iii\b"),
        ("Pore shoulder DIII-DIV", r"\bd?iii\s*[-/]\s*d?iv\b"),
        ("Pore shoulder DIV-DI", r"\bd?iv\s*[-/]\s*d?i\b"),
    ]
    for label, pattern in direct:
        if re.search(pattern, text):
            return label
    # Prefer the III-IV interface when a structural description also mentions
    # a minor contact from another repeat (as in calciseptine).
    for left, right, label in [
        ("iii", "iv", "Pore shoulder DIII-DIV"),
        ("ii", "iii", "Pore shoulder DII-DIII"),
        ("i", "ii", "Pore shoulder DI-DII"),
        ("iv", "i", "Pore shoulder DIV-DI"),
    ]:
        ordered = rf"(?:repeat|domain)\s+{left}\b.*(?:repeat|domain)\s+{right}\b"
        reversed_order = rf"(?:repeat|domain)\s+{right}\b.*(?:repeat|domain)\s+{left}\b"
        if re.search(ordered, text) or re.search(reversed_order, text):
            return label
    return None


def classify_location_class(
    binding_region: object = "",
    vsd_address: object = "",
    channel_residues: object = "",
    toxin_id: object = "",
) -> str:
    """Assign the requested location bucket without using mechanism as a proxy."""
    binding = _clean(binding_region).lower()
    vsd = _clean(vsd_address).lower()
    residues = _clean(channel_residues).lower()
    text = " ".join(part for part in (binding, vsd, residues) if part)
    if not text or text in {"unknown", "not known", "not verified", "none found"}:
        return "Other"

    # FS2 is the calciseptine homolog; this is explicitly an inferred carry-over.
    if str(toxin_id).strip() == "T002" and "shoulder" in text:
        return "Pore shoulder DIII-DIV"

    if any(marker in text for marker in ("shoulder", "s5-p", "p-s6", "pore domain")):
        return _shoulder_pair(text) or "Other"

    candidates: list[str] = []
    primary_candidates: list[str] = []
    domain_pattern = r"\b(?:vsd[- ]?|d(?:omain)?\s*)(iv|iii|ii|i)\b"
    for segment in re.split(r"[;|]", text):
        if not re.search(r"vsd|voltage|\bs3\b|s3\s*-\s*s4|paddle", segment):
            continue
        if re.search(r"\b(?:nav|kv)(?:\d|[a-z])?", segment) and not re.search(r"\bcav\b", segment):
            continue
        matches = list(re.finditer(domain_pattern, segment))
        found = [match.group(1).upper() for match in matches]
        candidates.extend(found)
        for match in matches:
            nearby = segment[match.end() : match.end() + 32]
            if re.search(r"primary|supported", nearby):
                primary_candidates.append(match.group(1).upper())
    candidates = list(dict.fromkeys(candidates))
    primary_candidates = list(dict.fromkeys(primary_candidates))
    if len(primary_candidates) == 1:
        return f"VSD-{primary_candidates[0]}"
    if len(candidates) == 1:
        return f"VSD-{candidates[0]}"

    if re.search(
        r"outer[- ]pore|outer[- ]vestibule|pore[- ]vestibule|near[- ]pore|"
        r"selectivity filter|p1\s*/\s*p2|permeation path",
        text,
    ):
        return "Pore"
    return "Other"
