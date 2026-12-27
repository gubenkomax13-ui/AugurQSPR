from pathlib import Path
import hashlib, subprocess, platform, sys
import pandas as pd
import rdkit
from rdkit import Chem
from modules.saod2_core import saod2_prepare_structures
from modules.saod_analogs import cuts, QUERIES
from modules.saod_groups import structural_groups

here = Path(__file__).resolve().parent
root = here.parents[2]
old = dict(__package__="modules")
exec(subprocess.check_output(["git","show","9eee7df:modules/saod_groups.py"]), old)
print("9eee7df", platform.python_version(), rdkit.__version__, pd.__version__)
for path in [here/"PROTOCOL.md", Path(__file__), here/"verify.py", root/"modules/saod_groups.py"]:
    print(path.name, hashlib.sha256(path.read_bytes()).hexdigest())
keys = ["context", "rule", "common"]
for dataset, prop, expected in [("FreeSolv","expt",162),("ESOL","measured log solubility in mols per litre",414)]:
    path = root / "publication_readiness/benchmark_rc1/inputs" / (dataset+".csv")
    print(dataset,hashlib.sha256(path.read_bytes()).hexdigest())
    data = saod2_prepare_structures(pd.read_csv(path),"smiles",prop)
    base, nodes = old["structural_groups"](data)
    missing = nodes[nodes["count"]==0].copy()
    assert len(missing)==expected
    missing["cut"] = missing.smiles.map(lambda s: bool(list(cuts(Chem.MolFromSmiles(s)))))
    freq = nodes.classes.value_counts()
    missing["peer"] = missing.classes.map(lambda c:"unknown" if c=="нет меток" else "same" if freq[c]>1 else "unique")
    print(pd.crosstab(missing.cut,missing.peer))
    print(missing.classes.value_counts().head(5))
    def signature(s):
        m = Chem.MolFromSmiles(s)
        return tuple(len(m.GetSubstructMatches(q)) for q in QUERIES.values())
    def report(g):
        g = g.assign(sig=g.smiles.map(signature))
        sizes = g.groupby(keys).agg(labels=("classes","nunique"),counts=("sig","nunique"),size=("smiles","size"))
        print(sizes.gt(1).groupby(level=1).sum())
    report(base)
    if "baseline" in sys.argv:
        continue
    from verify import check
    groups, after = structural_groups(data)
    report(groups)
    check(data, groups, after, base, missing)
print("PASS")

