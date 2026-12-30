#!/usr/bin/env python3
"""Safety check before a commit or push.   python check_before_push.py

Looks at every file that Git tracks or has staged, including files committed earlier and later
deleted, for credentials, dataset images and very large files.
"""
import re
import subprocess
import sys

MAX_MB = 25
NAMES = re.compile(r"(^|/)(kaggle\.json|access_token|\.env(\..+)?|id_rsa|id_ed25519|.+\.(pem|key|p12))$", re.I)
DATA = re.compile(r"(^|/)(organized_dataset|data/raw|data/processed|\.venv|venv)/", re.I)
ALLOWED = re.compile(r"^(week01_output|week02_output|review_output)/[^/]+\.png$")          # sample charts only
SECRET = re.compile(rb"(gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|KGAT_[A-Za-z0-9]{20,}|"
                    rb"\"key\"\s*:\s*\"[0-9a-f]{32}\"|KAGGLE_(KEY|API_TOKEN)\s*=\s*[\"']?[A-Za-z0-9_]{20,}|"
                    rb"-----BEGIN [A-Z ]*PRIVATE KEY-----|AKIA[0-9A-Z]{16})")


def git(*args):
    r = subprocess.run(["git", *args], capture_output=True)
    if r.returncode:
        sys.exit("Git could not run here: " + r.stderr.decode(errors="replace").strip() + "\nRun this in the project folder after 'git init'.")
    return r.stdout


def main():
    current = [p for p in git("ls-files", "-z").decode("utf-8", "replace").split("\0") if p]
    if not current:
        sys.exit("Nothing is staged yet. Run 'git add .' first.")
    blobs = set()                                                          # every (file version, name)
    for line in git("ls-files", "-s", "-z").decode("utf-8", "replace").split("\0"):
        if line:
            info, name = line.split("\t", 1); blobs.add((info.split()[1], name))
    if subprocess.run(["git", "rev-parse", "--verify", "-q", "HEAD"], capture_output=True).returncode == 0:
        for line in git("rev-list", "--objects", "--all").decode("utf-8", "replace").splitlines():
            sha, _, name = line.partition(" ")
            if name: blobs.add((sha, name))
    problems, total = [], 0
    for sha, name in sorted(blobs, key=lambda b: b[1]):
        if git("cat-file", "-t", sha).strip() != b"blob":
            continue
        old = "" if name in current else " (in an earlier commit)"
        size = int(git("cat-file", "-s", sha)); total += size
        if NAMES.search(name): problems.append(f"possible credential file: {name}{old}")
        if DATA.search(name): problems.append(f"dataset or environment file: {name}{old}")
        elif re.search(r"\.(png|jpe?g|bmp|tiff?)$", name, re.I) and not ALLOWED.search(name):
            problems.append(f"image outside the sample folders: {name}{old}")
        if size > MAX_MB * 1e6: problems.append(f"larger than {MAX_MB} MB: {name} ({size / 1e6:.0f} MB){old}")
        elif SECRET.search(git("cat-file", "blob", sha)): problems.append(f"text that looks like a token or key: {name}{old}")
    print(f"Checked {len(current)} files, {total / 1e6:.1f} MB in total")
    if problems:
        print("\n".join("[STOP] " + p for p in problems[:20]))
        if len(problems) > 20: print(f"... and {len(problems) - 20} more")
        print("\nDO NOT PUSH. Remove a staged file with:  git rm --cached <file>")
        sys.exit(1)
    print("SAFE TO PUSH: no credentials, dataset folders or oversized files found")


if __name__ == "__main__":
    main()
