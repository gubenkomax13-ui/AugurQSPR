"""Launch the PaDEL jar bundled with padelpy."""

import shutil
from pathlib import Path


def prepare_padel_runtime() -> dict:
    """Locate the bundled jar without relocating its dependency directory."""
    try:
        import padelpy
    except ImportError as exc:
        return {"ready": False, "prepared": False, "message": str(exc)}

    jar = Path(padelpy.__file__).resolve().parent / "PaDEL-Descriptor" / "PaDEL-Descriptor.jar"
    if not jar.is_file():
        return {"ready": False, "prepared": False, "message": f"PaDEL JAR not found: {jar}"}
    return {"ready": True, "prepared": False, "message": "Bundled PaDEL JAR located.",
            "runtime_path": str(jar)}


def qspr_padel_rows(smiles, *, descriptors, fingerprints, threads=1):
    """Run the bundled PaDEL jar with per-call files and literal arguments."""
    from csv import DictReader
    from subprocess import run
    from tempfile import TemporaryDirectory

    java = shutil.which("java")
    if not java:
        raise ReferenceError("Java executable not found on PATH (required by PaDEL-Descriptor).")
    runtime = prepare_padel_runtime()
    if not runtime["ready"]:
        raise RuntimeError(runtime["message"])
    jar = runtime["runtime_path"]
    with TemporaryDirectory(prefix="augur padel ") as directory:
        source = Path(directory) / "input.smi"
        output = Path(directory) / "output.csv"
        source.write_text(smiles + "\n", encoding="utf-8")
        command = [java, "-Djava.awt.headless=true", "-jar", str(jar),
                   "-dir", str(source), "-file", str(output),
                   "-threads", str(threads), "-retainorder"]
        if descriptors:
            command += ["-2d", "-3d", "-convert3d", "-retain3d"]
        if fingerprints:
            command.append("-fingerprints")
        completed = run(command, cwd=directory, capture_output=True, timeout=60)
        if completed.returncode != 0 or not output.is_file():
            detail = completed.stderr.decode("utf-8", errors="replace").strip()
            raise RuntimeError(f"PaDEL-Descriptor did not produce results: {detail}")
        with output.open(encoding="utf-8-sig", newline="") as stream:
            rows = list(DictReader(stream))
        if len(rows) != 1 or len(rows[0]) < 2:
            raise RuntimeError("PaDEL-Descriptor did not return one feature row.")
        rows[0].pop("Name", None)
        return rows
