"""Property-blind, overlapping structural groups for local SAOD."""
from collections import defaultdict

import pandas as pd
from rdkit import Chem

from .saod2_core import saod2_general_series_passport
from .saod_analogs import QUERIES, _hydrocarbon, cuts, labels


def _parent(core):
    """Cap the single marked attachment with H, preserving remaining stereo."""
    mol = Chem.MolFromSmiles(core)
    if mol is None:
        return None
    marks = [a for a in mol.GetAtoms() if a.GetAtomicNum() == 0]
    if len(marks) != 1 or marks[0].GetDegree() != 1:
        return None
    marks[0].SetAtomicNum(1)
    marks[0].SetNoImplicit(True)
    try:
        parent = Chem.RemoveHs(mol)
        Chem.AssignStereochemistry(parent, cleanIt=True, force=True)
        return Chem.MolToSmiles(parent)
    except ValueError:
        return None


def _family(side):
    if side in {"*F", "*Cl", "*Br", "*I"}:
        return "Замена галогена"
    if side.startswith("*C") and set(side[1:]) == {"C"}:
        return "Длина н-алкила"
    return None


def structural_groups(processed):
    """Return one row per membership and one per valid context/structure."""
    nodes = {}
    signatures = {}
    buckets = defaultdict(lambda: defaultdict(set))
    valid = processed.loc[processed.valid_structure.eq(True)].copy()
    valid["experimental_context_id"] = valid["experimental_context_id"].fillna("CTX_DEFAULT")
    for (ctx, smi), records in valid.groupby(["experimental_context_id", "canonical_smiles"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not mol.GetNumAtoms():
            continue
        node = nodes[ctx, smi] = dict(
            context=ctx, smiles=smi, classes=labels(mol), count=0, focused=0,
            reason="Нет допустимого разреза и других совпадений",
            ids=", ".join(sorted(records.record_id.astype(str))),
            names=", ".join(sorted(set(records.name.dropna().astype(str)))),
        )
        signatures[ctx, smi] = tuple(len(mol.GetSubstructMatches(q)) for q in QUERIES.values())
        profile = saod2_general_series_passport(mol)
        if profile["series_supported"]:
            buckets[ctx, "Профиль ряда", profile["series_pattern"]][smi].add(
                f'C={profile["series_coordinate"]}'
            )
        for _, core, side in cuts(mol):
            node["reason"] = "Есть разрез, совпадений в контексте нет"
            buckets[ctx, "Общее ядро", core][smi].add(side)
        hydro = _hydrocarbon(mol)
        if hydro:
            skeleton, info = hydro
            detail = f'C=C {info["position"]}, {info["geometry"]}' if info else "C–C"
            buckets[ctx, "Скелет углеводорода", skeleton][smi].add(detail)
        graph = Chem.Mol(mol)
        Chem.RemoveStereochemistry(graph)
        buckets[ctx, "Без стереометок", Chem.MolToSmiles(graph)][smi].add(smi)

    for (ctx, rule, core), members in list(buckets.items()):
        if rule != "Общее ядро":
            continue
        parent = _parent(core)
        if (ctx, parent) in nodes and parent not in members:
            members[parent].add("H")
        for smi, sides in members.items():
            for side in sides:
                family = _family(side)
                if family:
                    buckets[ctx, family, core][smi].add(side)

    rows = []
    for (ctx, rule, common), members in sorted(buckets.items()):
        if len(members) < 2:
            continue
        focused = rule in {"Замена галогена", "Длина н-алкила"}
        mixed = len({(nodes[ctx, s]["classes"], signatures[ctx, s]) for s in members}) > 1
        if focused and mixed:
            continue
        scope = ("Один тип замены" if focused else
                 "Различаются метки или их число" if mixed else "Совпадают метки и их число")
        for smi, variants in members.items():
            node = nodes[ctx, smi]
            node["count"] += 1
            node["focused"] += int(focused)
            node["reason"] = "Есть узкая группа" if node["focused"] else "Только обзорные группы"
            rows.append(dict(context=ctx, rule=rule, common=common, size=len(members),
                             scope=scope,
                             smiles=smi, variation=" | ".join(sorted(variants)),
                             classes=node["classes"], ids=node["ids"], names=node["names"]))
    return (pd.DataFrame(rows, columns=["context", "rule", "common", "size", "smiles",
                                        "variation", "classes", "ids", "names", "scope"]),
            pd.DataFrame(nodes.values(), columns=["context", "smiles", "classes", "count",
                                                   "ids", "names", "focused", "reason"]))
