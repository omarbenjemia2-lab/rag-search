import io
import sys
import urllib.request
import zipfile
from pathlib import Path

URL = "https://public.ukp.informatik.tu-darmstadt.de/thakur/BEIR/datasets/scifact.zip"

out = Path(sys.argv[1] if len(sys.argv) > 1 else "data")
out.mkdir(parents=True, exist_ok=True)

if (out / "scifact" / "corpus.jsonl").exists():
    print("already downloaded")
    sys.exit(0)

print(f"downloading {URL}")
with urllib.request.urlopen(URL) as r:
    zipfile.ZipFile(io.BytesIO(r.read())).extractall(out)
print(f"done -> {out / 'scifact'}")
