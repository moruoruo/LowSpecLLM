"""Assign a reproducible patch number without a bot push or mutable tag lookup."""
from pathlib import Path
import re
import subprocess
import sys

BASE = "435e01e3470e472557b0d749bd13d6e69e8b8754"
PRODUCT = ("desktop", "lowspecllm", "tools", "recipes", "pyproject.toml", "docs/licenses",
           "Start-LowSpecLLM.bat", "LowSpecLLM-Desktop.exe", "LICENSE")


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def version():
    if git("rev-parse", "--is-shallow-repository") != "false":
        raise ValueError("Full history required")
    if BASE not in git("rev-list", "--first-parent", "HEAD").splitlines():
        raise ValueError("Release baseline missing from first-parent history")
    count = int(git("rev-list", "--first-parent", "--count", BASE + "..HEAD", "--", *PRODUCT))
    return "0.6." + str(count)


def stamp(expected_sha):
    if git("rev-parse", "HEAD") != expected_sha:
        raise ValueError("Unexpected checkout")
    value = version()
    for file, pattern in [
        ("lowspecllm/__init__.py", r'(?m)^(__version__ = ")0\.6\.0"'),
        ("pyproject.toml", r'(?m)^(version = ")0\.6\.0"'),
        ("desktop/LowSpecDesktop.cs", r'(\(string\)obj\["version"\] == ")0\.6\.0"'),
    ]:
        path = Path(file)
        src = path.read_bytes().decode("utf-8")
        result, n = re.subn(pattern, lambda m: m[1] + value + '"', src)
        if n != 1:
            raise ValueError("Review version series in " + file)
        path.write_bytes(result.encode("utf-8"))
    print("Building", value, expected_sha, flush=True)


if __name__ == "__main__":
    stamp(sys.argv[1])
