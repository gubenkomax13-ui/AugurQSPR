import subprocess, tempfile, sys, zipfile, io, os, json, re
from pathlib import Path
out=Path(__file__).resolve().parent
for rev in ("1f4a949","dc6f101"):
    with tempfile.TemporaryDirectory() as tmp:
        for version,paths in [(rev,["modules","qspr_app.py"]),("dc6f101",["tests"])]:
            archive=subprocess.check_output(["git","archive","--format=zip",version,*paths])
            zipfile.ZipFile(io.BytesIO(archive)).extractall(tmp)
        log=out/(rev+".log")
        with log.open("w",encoding="utf8") as stream:
            subprocess.run([sys.executable,"-B","-m","unittest","discover","-s","tests","-p","test_rc2*.py","-v"],cwd=tmp,env=dict(os.environ,PYTHONPATH=tmp,PYTHONIOENCODING="utf8",MKL_THREADING_LAYER="SEQUENTIAL"),stdout=stream,stderr=stream)
        lines=log.read_text(encoding="utf8").splitlines()
        print(rev,lines[-3:],flush=True)
