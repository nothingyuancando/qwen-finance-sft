"""Download and verify a pinned upstream FinCUGE data snapshot (stdlib only)."""

import hashlib
import json
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "supersymmetry-technologies/BBT-FinCUGE-Applications"
REVISION = "3b686ca79e2184b36498ba15fd1e9609d9eda3cb"
DEST = Path(__file__).resolve().parents[2] / "datasets/raw/bbt-fincuge"


def fetch(url):
    for attempt in range(4):
        try:
            request = urllib.request.Request(url, headers={"User-Agent": "local-agent-lab"})
            with urllib.request.urlopen(request, timeout=60) as response:
                return response.read()
        except (OSError, TimeoutError):
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def download(entry):
    path = entry["path"]
    url = f"https://raw.githubusercontent.com/{REPO}/{REVISION}/{path}"
    target = DEST / path
    content = target.read_bytes() if target.exists() else fetch(url)
    blob = b"blob " + str(len(content)).encode() + b"\0" + content
    if hashlib.sha1(blob).hexdigest() != entry["sha"]:
        raise ValueError(f"Upstream blob checksum mismatch: {path}")
    # Parse JSON before saving so HTML errors and Git LFS pointers cannot pass.
    data = json.loads(content) if path.endswith(".json") else None
    target.parent.mkdir(parents=True, exist_ok=True)
    if not target.exists():
        temp = target.with_suffix(target.suffix + ".part")
        temp.write_bytes(content)
        temp.replace(target)
    record = {
        "path": path, "url": url, "bytes": len(content),
        "sha256": hashlib.sha256(content).hexdigest(), "git_blob_sha": entry["sha"],
    }
    if data is not None:
        if not isinstance(data, list):
            raise ValueError(f"Expected a JSON list: {path}")
        record["records"] = len(data)
    print(f"Verified {path}: {record.get('records', '-')} records", flush=True)
    return record


def main():
    tree = json.loads(fetch(f"https://api.github.com/repos/{REPO}/git/trees/{REVISION}?recursive=1"))
    if tree.get("truncated"):
        raise ValueError("Incomplete upstream file tree")
    entries = [e for e in tree["tree"] if e["type"] == "blob" and (
        e["path"].startswith("FinCUGE_Publish/") or e["path"] == "README.md"
    )]
    with ThreadPoolExecutor(max_workers=4) as pool:
        records = list(pool.map(download, entries))
    manifest = {
        "repository": f"https://github.com/{REPO}", "revision": REVISION,
        "license_note": "No LICENSE file in this upstream snapshot; no commercial permission inferred.",
        "split_note": "Original train_list/eval_list/problem_list retained verbatim. Inspect labels before evaluation.",
        "files": records,
    }
    (DEST / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    print(f"Downloaded {len(records)} files, {sum(r['bytes'] for r in records):,} bytes to {DEST}")


if __name__ == "__main__":
    main()
