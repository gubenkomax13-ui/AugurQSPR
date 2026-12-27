from rdkit import Chem
import pandas as pd
import re
from modules.saod_groups import structural_groups


def parents(smi, core):
    mol = Chem.MolFromSmiles(smi)
    for bond in mol.GetBonds():
        if bond.IsInRing() or bond.GetBondType() != Chem.BondType.SINGLE:
            continue
        cut = Chem.FragmentOnBonds(mol, [bond.GetIdx()], dummyLabels=[(0,0)])
        marked = Chem.GetMolFrags(cut, asMols=True, sanitizeFrags=False)
        if not any(Chem.MolToSmiles(part)==core for part in marked):
            continue
        direct = Chem.FragmentOnBonds(mol, [bond.GetIdx()], addDummies=False)
        for part in Chem.GetMolFrags(direct, asMols=True):
            Chem.AssignStereochemistry(part, cleanIt=True, force=True)
            yield Chem.MolToSmiles(part)


def check(data, groups, nodes, base, missing):
    pd.testing.assert_frame_equal(base[["context","rule","common","smiles","variation"]].merge(
        groups, how="left", indicator=True)["_merge"].eq("both").to_frame(),
        pd.DataFrame({"_merge":[True]*len(base)}))
    recovered = nodes[nodes.smiles.isin(missing.smiles) & nodes["count"].gt(0)]
    print("newly covered",len(recovered),"remaining",nodes["count"].eq(0).sum())
    print(nodes.reason.value_counts())
    print("new by cut", missing[missing.smiles.isin(recovered.smiles)].cut.value_counts().to_dict())
    focused = groups[groups.scope=="Один тип замены"]
    print("focused unique",focused.smiles.nunique(),"3+ groups",len(focused[focused["size"]>=3].drop_duplicates(["rule","common"])))
    for row in focused.itertuples():
        pattern = r"\*C+" if row.rule=="Длина н-алкила" else r"\*(F|Cl|Br|I)"
        assert re.fullmatch(pattern,row.variation)
    h = groups[groups.variation=="H"]
    print("H groups",len(h))
    checked = 0
    for row in h.itertuples():
        for smi in groups[(groups.rule==row.rule)&(groups.common==row.common)&(groups.smiles!=row.smiles)].smiles:
            assert row.smiles in set(parents(smi,row.common)), (row.smiles,smi,row.common)
            checked += 1
    print("verified H pairs",checked)
    for a,b in zip((groups,nodes),structural_groups(data.sample(frac=1,random_state=42).assign(property_value=None))):
        pd.testing.assert_frame_equal(a,b)
