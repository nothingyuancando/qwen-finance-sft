"""Audit staged files for model/raw-data blobs and high-confidence credential patterns."""
import json
import re
import subprocess

from release_doctor import ROOT

BLOCKED_PREFIXES = ("models/", "datasets/raw/", "datasets/processed/", "datasets/review/", "finetune/outputs/")
BLOCKED_SUFFIXES = (".safetensors", ".gguf", ".pt", ".pth", ".ckpt", ".pem", ".key", ".db", ".sqlite")
PATTERNS = {
    "private_key": re.compile(rb"-----BEGIN (?:RSA |EC |OPENSSH )?PRIVATE KEY-----"),
    "openai_style_secret": re.compile(rb"\bsk-(?:proj-)?[A-Za-z0-9_-]{24,}"),
    "github_token": re.compile(rb"\bgh[pousr]_[A-Za-z0-9]{24,}"),
    "bearer_value": re.compile(rb"Bearer [A-Za-z0-9_-]{32,}"),
}


def findings(name, data):
    issues = []
    if name.startswith(BLOCKED_PREFIXES) or name.endswith(BLOCKED_SUFFIXES):
        issues.append("blocked_artifact")
    if name.rsplit("/", 1)[-1].startswith(".env") and not name.endswith(".example"):
        issues.append("environment_file")
    if len(data) > 2 * 1024 * 1024:
        issues.append("over_2MiB_review_limit")
    for label, pattern in PATTERNS.items():
        if pattern.search(data):
            issues.append(label)
    return issues


if __name__ == "__main__":
    raw = subprocess.check_output(["git", "diff", "--cached", "--name-only", "--diff-filter=ACMR", "-z"], cwd=ROOT)
    names = [name.decode() for name in raw.split(b"\0") if name]
    problems = []
    for name in names:
        data = subprocess.check_output(["git", "show", f":{name}"], cwd=ROOT)
        issues = findings(name, data)
        if issues:
            problems.append({"file": name, "issues": issues})
    print(json.dumps({"staged_files_checked": len(names), "problems": problems,
                      "scope": "High-confidence staged-file checks, not a complete secret-detection guarantee"}, indent=2))
    raise SystemExit(bool(problems))
