"""Exploratory graph comparisons. Property values never determine neighbourhoods."""
from collections import defaultdict
from itertools import combinations

import numpy as np
import pandas as pd
from rdkit import Chem, DataStructs
from rdkit.Chem import rdFingerprintGenerator

GROUPS = {
    "карбоксил": "C(=O)[OH1,O-]",
    "сложный эфир": "C(=O)O[#6]",
    "амид": "[NX3]C(=O)",
    "амин": "[N;X3,X4+;!$(N-C=O);!$(N-S=O);!$([N+](=O)[O-])]",
    "спирт": "[OH1][CX4]",
    "фенол": "[OH1]c",
    "нитрил": "C#N",
    "галоген": "[#6][F,Cl,Br,I]",
    "ароматическое кольцо": "a",
    "простой эфир": "[#6;!$(C=O)]O[#6;!$(C=O)]",
    "альдегид": "[CH1]=O",
    "кетон": "[#6]C(=O)[#6]",
    "нитрогруппа": "[N+](=O)[O-]",
    "алкен": "C=C",
    "алкин": "C#C",
    "тиол": "[#6][SX2H1]",
    "сульфид": "[#6][SX2][#6]",
    "дисульфид": "[#6][SX2][SX2][#6]",
    "сульфонамид": "[SX4](=[OX1])(=[OX1])[NX3]",
    "фосфорсодержащая группа": "[#15]",
    "гетероароматический цикл": "[n,o,s]",
}
QUERIES = {k: Chem.MolFromSmarts(v) for k, v in GROUPS.items()}


def labels(mol):
    found = [name for name, query in QUERIES.items() if mol.HasSubstructMatch(query)]
    if not found and all(a.GetAtomicNum() == 6 for a in mol.GetAtoms()):
        found.append("циклоалкан" if mol.GetRingInfo().NumRings() else "алкан")
    return ", ".join(found) or "нет меток"


def cuts(mol):
    """Keep attachment position and stereo. Limit exchanged group to eight heavy atoms."""
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        split = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0, 0)])
        parts = Chem.GetMolFrags(split, asMols=True, sanitizeFrags=False)
        if len(parts) != 2:
            continue
        for core, side in (parts, parts[::-1]):
            size = core.GetNumHeavyAtoms()
            if size >= 2 and 1 <= side.GetNumHeavyAtoms() <= min(8, size):
                yield size, Chem.MolToSmiles(core), Chem.MolToSmiles(side)


def hydrogen_capped_parent(core):
    """Cap one attachment point with H, preserving specified stereochemistry."""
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


ORDER_CHANGE = "C–C → C=C"


def _hydrocarbon(mol):
    """Return the saturated connectivity key and monoene descriptors, if applicable."""
    if mol.GetRingInfo().NumRings() or len(Chem.GetMolFrags(mol)) != 1:
        return None
    if any(a.GetAtomicNum() != 6 or a.GetFormalCharge() or a.GetIsotope()
           or a.GetNumRadicalElectrons() for a in mol.GetAtoms()):
        return None
    non_single = [b for b in mol.GetBonds() if b.GetBondType() != Chem.BondType.SINGLE]
    if not non_single:
        return Chem.MolToSmiles(mol, isomericSmiles=False), None
    if len(non_single) != 1 or non_single[0].GetBondType() != Chem.BondType.DOUBLE:
        return None
    bond = non_single[0]
    ends = (bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
    graph = Chem.Mol(mol)
    Chem.RemoveStereochemistry(graph)
    constitution = Chem.MolToSmiles(graph)
    graph.GetBondWithIdx(bond.GetIdx()).SetBondType(Chem.BondType.SINGLE)
    for idx in ends:
        atom = graph.GetAtomWithIdx(idx)
        atom.SetNumExplicitHs(0)
        atom.SetNoImplicit(False)
    Chem.SanitizeMol(graph)
    # In a tree the longest chain through the bond extends to the deepest leaf on each side.
    def depth(start, blocked):
        stack = [(start, blocked, 1)]
        longest = 1
        while stack:
            idx, parent, length = stack.pop()
            longest = max(longest, length)
            for atom in mol.GetAtomWithIdx(idx).GetNeighbors():
                if atom.GetIdx() != parent:
                    stack.append((atom.GetIdx(), idx, length + 1))
        return longest

    position = min(depth(*ends), depth(*reversed(ends)))
    geometry = {Chem.BondStereo.STEREOE: "E", Chem.BondStereo.STEREOZ: "Z"}.get(bond.GetStereo(), "-")
    if geometry == "-" and any(s.type == Chem.StereoType.Bond_Double for s in Chem.FindPotentialStereo(mol)):
        geometry = "?"
    branches = sum(a.GetDegree() > 2 for a in mol.GetAtoms())
    return Chem.MolToSmiles(graph), dict(
        position=position, geometry=geometry, constitution=constitution, branches=branches,
        chain="разветвлённая" if branches else "линейная",
        location="концевая" if position == 1 else "внутренняя")


def compare(processed):
    """Compare unique structures within each recorded context, retaining replicate IDs."""
    pairs, inventory = [], []
    generator = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048, includeChirality=True)
    # Topological neighbourhoods exist independently of a measured property.
    valid = processed[processed.valid_structure & processed.canonical_smiles.ne("")]
    for ctx, block in valid.groupby("experimental_context_id"):
        nodes, fps, index = [], [], defaultdict(set)
        saturated, monoenes = defaultdict(list), []
        for smi, rows in block.groupby("canonical_smiles", sort=True):
            mol = Chem.MolFromSmiles(smi)
            if not mol or not mol.GetNumAtoms():
                continue
            i = len(nodes)
            profile = _hydrocarbon(mol)
            if profile:
                skeleton, info = profile
                if info is None:
                    saturated[skeleton].append(i)
                else:
                    monoenes.append((i, skeleton, info))
            for size, core, side in cuts(mol):
                index[size, core].add((i, side))
            fps.append(generator.GetCountFingerprint(mol))
            values = pd.to_numeric(rows.property_value, errors="coerce")
            values = values[np.isfinite(values)]
            node = dict(smiles=smi, groups=labels(mol), value=float(values.median()) if len(values) else np.nan,
                        ids=", ".join(sorted(rows.record_id.astype(str))),
                        name=", ".join(sorted(set(rows.name.dropna().astype(str)))),
                        conflict=bool(rows.duplicate_conflict.any()), n=len(rows))
            nodes.append(node)
        matches = {}
        for size, core in sorted(index, key=lambda k: (-k[0], k[1])):
            for (i, a), (j, b) in combinations(sorted(index[size, core]), 2):
                if i != j and a != b:
                    matches.setdefault((i, j), (core, a, b))
        # Reuse the map's observed H-parent rule; no hypothetical molecule is
        # introduced and contexts remain isolated by the enclosing loop.
        node_by_smiles = {node["smiles"]: i for i, node in enumerate(nodes)}
        for size, core in sorted(index, key=lambda k: (-k[0], k[1])):
            parent = hydrogen_capped_parent(core)
            parent_idx = node_by_smiles.get(parent)
            if parent_idx is None:
                continue
            for child_idx, side in sorted(index[size, core]):
                if child_idx == parent_idx:
                    continue
                if child_idx < parent_idx:
                    key, sides = (child_idx, parent_idx), (side, "H")
                else:
                    key, sides = (parent_idx, child_idx), ("H", side)
                matches.setdefault(key, (core, *sides))
        # Union of each structure's five nearest neighbours and exact single replacements.
        for i, fp in enumerate(fps):
            sims = DataStructs.BulkTanimotoSimilarity(fp, fps)
            candidates = [j for j, s in enumerate(sims) if j != i and s >= .5]
            for j in sorted(candidates, key=lambda j: (-sims[j], j))[:5]:
                matches.setdefault(tuple(sorted((i, j))), ("", "", ""))
        direct = {}
        for alkene, skeleton, info in monoenes:
            for alkane in saturated[skeleton]:
                key = tuple(sorted((alkane, alkene)))
                direct[key] = (alkane, alkene, info)
                matches[key] = ("", "", "")
        counts = [0] * len(nodes)
        for (i, j), (core, a, b) in sorted(matches.items()):
            info = {}
            if (i, j) in direct:
                i, j, info = direct[i, j]
            elif a > b:
                i, j, a, b = j, i, b, a
            left, right = nodes[i], nodes[j]
            counts[i] += 1
            counts[j] += 1
            relation = ("не определено" if "нет меток" in (left["groups"], right["groups"])
                        else "разные" if left["groups"] != right["groups"] else "одинаковые")
            pairs.append(dict(context=ctx, relation=relation, core=core,
                              change=ORDER_CHANGE if info else (f"{a} → {b}" if core else ""),
                              delta_definition="B − A",
                              **info,
                              similarity=DataStructs.TanimotoSimilarity(fps[i], fps[j]),
                              delta=right["value"] - left["value"],
                              **{k + suffix: v for suffix, node in [("_a", left), ("_b", right)]
                                 for k, v in node.items()}))
        inventory.extend(dict(context=ctx, neighbors=n, **node) for node, n in zip(nodes, counts))
    return pd.DataFrame(pairs), pd.DataFrame(inventory)


def trends(pairs):
    if pairs.empty:
        return pd.DataFrame()
    numeric_delta = pd.to_numeric(pairs.delta, errors="coerce")
    exact = pairs[pairs.core.ne("") & ~pairs.conflict_a & ~pairs.conflict_b & np.isfinite(numeric_delta)].copy()
    exact["delta"] = numeric_delta.loc[exact.index]
    per_core = exact.groupby(["context", "change", "core"]).delta.median()
    result = per_core.groupby(level=[0, 1]).agg(
        cores="size", median="median", minimum="min", maximum="max",
        up=lambda x: int((x > 0).sum()), down=lambda x: int((x < 0).sum()),
        equal=lambda x: int((x == 0).sum())).reset_index()
    result["delta_definition"] = "B − A"
    return result[result.cores >= 2].sort_values("cores", ascending=False)
