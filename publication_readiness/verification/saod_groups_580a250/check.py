from pathlib import Path
import hashlib, platform
import pandas as pd
import rdkit
from rdkit import Chem
from modules.saod2_core import saod2_prepare_structures
from modules.saod_groups import structural_groups

here = Path(__file__).resolve().parent
print("580a250 + map", platform.python_version(), rdkit.__version__, pd.__version__)
for file in [here / "PROTOCOL.md", here / "check.py", here.parents[2] / "modules/saod_groups.py"]:
    print(file.name, hashlib.sha256(file.read_bytes()).hexdigest())
for dataset, prop in [("FreeSolv", "expt"), ("ESOL", "measured log solubility in mols per litre")]:
    path = here.parents[1] / "benchmark_rc1/inputs" / (dataset + ".csv")
    print(dataset, hashlib.sha256(path.read_bytes()).hexdigest())
    data = saod2_prepare_structures(pd.read_csv(path), "smiles", prop)
    groups, nodes = structural_groups(data)
    repeat = structural_groups(data.sample(frac=1, random_state=42).assign(property_value=float("nan")))
    for a, b in zip((groups, nodes), repeat):
        pd.testing.assert_frame_equal(a, b)
    print("rows valid unique uncovered multiple", len(data), data.valid_structure.sum(),
          len(nodes), nodes["count"].eq(0).sum(), nodes["count"].gt(1).sum())
    print(groups.drop_duplicates(["context", "rule", "common"]).rule.value_counts())
    linear = {"C"*i for i in range(1, 101)}
    halo = {Chem.MolToSmiles(Chem.MolFromSmiles(x+"c1ccccc1")) for x in ["F","Cl","Br","I"]}
    for title, expected in [("linear", linear), ("halo", halo)]:
        expected &= set(nodes.smiles)
        part = groups[groups.smiles.isin(expected)]
        if title == "linear":
            part = part[part.rule == "Профиль ряда"]
        else:
            part = part[part.common == "*c1ccccc1"]
        print(title, len(expected), part.smiles.nunique(), part.common.nunique())
        if len(expected) >= 2:
            assert set(part.smiles) == expected and part.common.nunique() == 1
            if title == "linear":
                assert set(groups[groups.common.isin(part.common)].smiles) == expected
print("PASS")
