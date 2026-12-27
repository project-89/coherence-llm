"""Use a clean interpreter so test collection cannot mask an eager dependency."""
import subprocess
import sys
from pathlib import Path


def test_zone1_cold_import_and_public_api():
    program = """
import sys

banned = {"torch", "transformers", "scipy", "sklearn", "pickle"}
class Block:
    def find_spec(self, fullname, path, target=None):
        if fullname.split(".")[0] in banned:
            raise RuntimeError("forbidden import: " + fullname)

sys.meta_path.insert(0, Block())
import coherence_llm
import coherence_llm.foldcore_archive as archive
if banned.intersection(sys.modules) or "numpy" in sys.modules:
    raise RuntimeError("cold import crossed the Zone-1 boundary")
if coherence_llm.foldcore_archive is not archive or "FoldKVCache" not in dir(coherence_llm):
    raise RuntimeError("missing lazy exports")

# NumPy imports pickle itself. Establish this third-party baseline explicitly.
banned.remove("pickle")
import numpy
banned.add("pickle")
before = set(sys.modules)
for name in archive.__all__:
    getattr(archive, name)
archive.FoldCoreArchive()
extra = {name.split(".")[0] for name in set(sys.modules) - before}
if banned.intersection(extra):
    raise RuntimeError("forbidden API dependency")
"""
    flags = ["-O"] if sys.flags.optimize else []
    subprocess.run([sys.executable, *flags, "-B", "-c", program],
                   cwd=Path(__file__).resolve().parents[1], check=True)
