"""Property-blind, overlapping structural groups for local SAOD."""
from collections import defaultdict

import pandas as pd
from rdkit import Chem

from .saod2_core import saod2_general_series_passport
from .saod_analogs import _hydrocarbon, cuts, labels


def structural_groups(processed):
    """Return one row per membership and one per valid context/structure."""
    nodes = {}
    buckets = defaultdict(lambda: defaultdict(set))
    valid = processed.loc[processed.valid_structure.eq(True)].copy()
    valid["experimental_context_id"] = valid["experimental_context_id"].fillna("CTX_DEFAULT")
    for (ctx, smi), records in valid.groupby(["experimental_context_id", "canonical_smiles"]):
        mol = Chem.MolFromSmiles(smi)
        if mol is None or not mol.GetNumAtoms():
            continue
        node = nodes[ctx, smi] = dict(
            context=ctx, smiles=smi, classes=labels(mol), count=0,
            ids=", ".join(sorted(records.record_id.astype(str))),
            names=", ".join(sorted(set(records.name.dropna().astype(str)))),
        )
        profile = saod2_general_series_passport(mol)
        if profile["series_supported"]:
            buckets[ctx, "Профиль ряда", profile["series_pattern"]][smi].add(
                f'C={profile["series_coordinate"]}'
            )
        for _, core, side in cuts(mol):
            buckets[ctx, "Общее ядро", core][smi].add(side)
        hydro = _hydrocarbon(mol)
        if hydro:
            skeleton, info = hydro
            detail = f'C=C {info["position"]}, {info["geometry"]}' if info else "C–C"
            buckets[ctx, "Скелет углеводорода", skeleton][smi].add(detail)
        graph = Chem.Mol(mol)
        Chem.RemoveStereochemistry(graph)
        buckets[ctx, "Без стереометок", Chem.MolToSmiles(graph)][smi].add(smi)

    rows = []
    for (ctx, rule, common), members in sorted(buckets.items()):
        if len(members) < 2:
            continue
        for smi, variants in members.items():
            node = nodes[ctx, smi]
            node["count"] += 1
            rows.append(dict(context=ctx, rule=rule, common=common, size=len(members),
                             smiles=smi, variation=" | ".join(sorted(variants)),
                             classes=node["classes"], ids=node["ids"], names=node["names"]))
    return (pd.DataFrame(rows, columns=["context", "rule", "common", "size", "smiles",
                                        "variation", "classes", "ids", "names"]),
            pd.DataFrame(nodes.values(), columns=["context", "smiles", "classes", "count",
                                                   "ids", "names"]))
