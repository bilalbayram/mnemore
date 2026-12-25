"""Fetch exact source revisions into a fresh local checkout and stage the tokenizer."""

import subprocess

from transformers import AutoTokenizer

from experiments.corpus import MODEL, PROJECTS, REV, UPSTREAM
from experiments.paths import CACHE


def checkout(folder, repo, sha):
    if not folder.exists():
        folder.mkdir(exist_ok=False, parents=True)
        subprocess.run(["git", "init", "--quiet"], cwd=folder, check=True)
        subprocess.run(
            ["git", "fetch", "--depth=1", "https://github.com/" + repo + ".git", sha],
            cwd=folder,
            check=True,
        )
        subprocess.run(["git", "checkout", "--quiet", "--detach", sha], cwd=folder, check=True)
    actual = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=folder, text=True).strip()
    if actual != sha:
        raise RuntimeError(f"{folder} has a different revision. Use an empty working folder.")
    if subprocess.check_output(
        ["git", "status", "--porcelain", "--untracked-files=no"], cwd=folder, text=True
    ):
        raise RuntimeError(f"{folder} contains tracked changes. Use a fresh working folder.")
    print(repo, actual)


if __name__ == "__main__":
    for name, (repo, sha, _) in PROJECTS.items():
        checkout(CACHE / "repos" / name, repo, sha)
    checkout(CACHE / "upstream", "Symbolia-Assurance/hybrid-cls-v2", UPSTREAM)
    path = CACHE / MODEL.split("/")[1]
    if not (path / "tokenizer.json").exists():
        tok = AutoTokenizer.from_pretrained(MODEL, revision=REV, token=False)
        tok.save_pretrained(path)
