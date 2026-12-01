"""Download pinned tool-use/finance corpora; keep BFCL evaluation separate."""

import hashlib
import io
import json
import time
import urllib.error
import urllib.request
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2] / "datasets/raw"
HF_SOURCES = [
    ("tool-use/toolace", "Team-ACE/ToolACE", "6bda777c88d21e5a204703c1ee45597a8fa4f734"),
    (
        "tool-use/xlam",
        "Salesforce/xlam-function-calling-60k",
        "26d14ebfe18b1f7b524bd39b404b50af5dc97866",
    ),
    (
        "evaluation/bfcl-v3",
        "gorilla-llm/Berkeley-Function-Calling-Leaderboard",
        "61fc0608cfd831fcfbbaa676ebdfef0ed963eeda",
    ),
]
CONV_REV = "cf3eed2d5984960bf06bb8145bcea5e80b0222a6"


def fetch(url):
    for attempt in range(3):
        try:
            headers = {"User-Agent": "qwen-finance-sft"}
            if url.startswith("https://huggingface.co/"):
                from huggingface_hub import get_token

                token = get_token()
                if token:
                    headers["Authorization"] = f"Bearer {token}"
            with urllib.request.urlopen(
                urllib.request.Request(url, headers=headers), timeout=60
            ) as r:
                return r.read()
        except urllib.error.HTTPError as exc:
            if exc.code in (401, 403, 404) or attempt == 2:
                raise
        except OSError:
            if attempt == 2:
                raise
        time.sleep(2**attempt)


def count_json(content):
    try:
        obj = json.loads(content)
        return len(obj) if isinstance(obj, list) else None
    except json.JSONDecodeError:
        lines = [json.loads(line) for line in content.decode().splitlines() if line.strip()]
        return len(lines)


def save_file(dest, name, url, expected=None):
    path = dest / name
    content = path.read_bytes() if path.exists() else fetch(url)
    digest = hashlib.sha256(content).hexdigest()
    if expected and expected != digest:
        raise ValueError(f"Checksum mismatch: {path}")
    record = {"path": name, "url": url, "bytes": len(content), "sha256": digest}
    if name.endswith(".json"):
        record["records"] = count_json(content)
    if content.startswith(b"version https://git-lfs"):
        raise ValueError(f"Unresolved LFS pointer: {path}")
    path.parent.mkdir(parents=True, exist_ok=True)
    if not path.exists():
        temp = path.with_suffix(path.suffix + ".part")
        temp.write_bytes(content)
        temp.replace(path)
    print(f"Verified {dest.name}/{name}: {len(content):,} bytes", flush=True)
    return record


def download_hf(source):
    directory, repo, revision = source
    dest = ROOT / directory
    meta = json.loads(fetch(f"https://huggingface.co/api/datasets/{repo}/revision/{revision}"))
    names = [
        x["rfilename"]
        for x in meta["siblings"]
        if x["rfilename"].endswith((".json", ".md", ".yaml"))
    ]
    old = (
        json.loads((dest / "manifest.json").read_text())
        if (dest / "manifest.json").exists()
        else {}
    )
    hashes = {r["path"]: r["sha256"] for r in old.get("files", [])}
    files, errors = [], []
    for name in names:
        url = f"https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}"
        try:
            files.append(save_file(dest, name, url, hashes.get(name)))
        except urllib.error.HTTPError as exc:
            errors.append({"path": name, "http_status": exc.code})
            print(f"Unavailable {repo}/{name}: HTTP {exc.code}", flush=True)
    manifest = {
        "source": f"https://huggingface.co/datasets/{repo}",
        "revision": revision,
        "role": "evaluation_only" if directory.startswith("evaluation") else "training_candidate",
        "files": files,
        "errors": errors,
        "complete": not errors,
    }
    dest.mkdir(parents=True, exist_ok=True)
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return directory, manifest


def download_conv():
    dest = ROOT / "finance/convfinqa"
    base = f"https://raw.githubusercontent.com/czyssrs/ConvFinQA/{CONV_REV}"
    files = [
        save_file(dest, name, f"{base}/{name}") for name in ["README.md", "LICENSE", "data.zip"]
    ]
    extracted = []
    with zipfile.ZipFile(io.BytesIO((dest / "data.zip").read_bytes())) as archive:
        if archive.testzip() is not None:
            raise ValueError("Corrupt ConvFinQA archive")
        for item in archive.infolist():
            relative = Path(item.filename)
            if item.is_dir() or "__MACOSX" in relative.parts or relative.name.startswith("._"):
                continue
            if relative.is_absolute() or ".." in relative.parts:
                raise ValueError("Unsafe archive member")
            content = archive.read(item)
            path = dest / "extracted" / relative
            path.parent.mkdir(parents=True, exist_ok=True)
            if path.exists() and path.read_bytes() != content:
                raise ValueError(f"Existing extracted file differs: {relative}")
            path.write_bytes(content)
            record = {
                "path": str(relative),
                "bytes": len(content),
                "sha256": hashlib.sha256(content).hexdigest(),
            }
            if relative.suffix == ".json":
                record["records"] = count_json(content)
            extracted.append(record)
    manifest = {
        "source": "https://github.com/czyssrs/ConvFinQA",
        "revision": CONV_REV,
        "files": files,
        "extracted": extracted,
        "complete": True,
        "split_note": "Keep official train/dev/test; test references are not publicly released.",
    }
    (dest / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    return "finance/convfinqa", manifest


def main():
    with ThreadPoolExecutor(max_workers=4) as pool:
        futures = [pool.submit(download_hf, src) for src in HF_SOURCES]
        futures.append(pool.submit(download_conv))
        for future in futures:
            directory, manifest = future.result()
            print(f"{directory}: complete={manifest['complete']}", flush=True)


if __name__ == "__main__":
    main()
