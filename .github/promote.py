"""One-shot gated release of the tested 0.6.0 artifacts, invoked only after native CI succeeds."""
from pathlib import Path
import hashlib
import json
import os
import subprocess
import time
import zipfile

TAG = "v0.6.0"
STAGED = {
    "LowSpecLLM-Lite-x64.zip": "216f164cb48f6a16337fe90d0fc0c4e120e7eeaa90b50ea3a0f9220b7b39e2d4",
    "LowSpecLLM-Offline-x64.zip": "c68884e68e282e20db004c93e4fa4d96d82b2743d8b72017e18cbffa899c7b16",
    "LowSpecLLM-Setup-x64.exe": "9ab7d84763c2169342754b4a2743c3e0a2b60d3d0902eabaa85f35e55dbd0ae5",
    "hardware-matrix.csv": "90b584503d1f2bb7721d8b8c605911f1745f3a0f073faae5297d3c0a18703f40",
}
NATIVE = {
    "LowSpecLLM-win-arm64.zip": "windows-11-arm",
    "LowSpecLLM-macos-x64.zip": "macos-15-intel",
    "LowSpecLLM-macos-arm64.zip": "macos-15",
}


def gh(*args):
    return subprocess.check_output(["gh", *args], text=True).strip()


def require(condition, message):
    if not condition:
        raise RuntimeError(message)


def draft(sha):
    release = json.loads(gh("release", "view", TAG, "--json", "isDraft,tagName,targetCommitish,assets"))
    require(release["isDraft"] and release["tagName"] == TAG and release["targetCommitish"] == sha,
            "Expected a private draft for this exact commit")
    return {item["name"]: item["digest"].removeprefix("sha256:") for item in release["assets"]
            if item["state"] == "uploaded"}


def verify_bundle(path):
    base = "LowSpecLLM.app/Contents/Resources/" if "macos" in path.name else "LowSpecLLM/"
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, f"Archive failed CRC: {path}")
        for source in [*Path("lowspecllm").glob("*.py"), Path("lowspecllm/static/index.html")]:
            data = archive.read(base + source.as_posix()).decode("utf-8")
            require(data.splitlines() == source.read_text(encoding="utf-8").splitlines(),
                    f"Unexpected code in {path}: {source}")
    return hashlib.sha256(path.read_bytes()).hexdigest()


def promote():
    sha = os.environ["GITHUB_SHA"]
    repo = "moruoruo/LowSpecLLM"
    require(os.environ["GITHUB_REPOSITORY"] == repo and os.environ["GITHUB_REF"] == "refs/heads/release-0.6.0",
            "Unexpected release repository or branch")
    require(subprocess.check_output(["git", "rev-parse", "HEAD"], text=True).strip() == sha,
            "Unexpected checkout")
    api = f"repos/{repo}/git/refs/heads"
    require(gh("api", f"{api}/release-0.6.0", "--jq", ".object.sha") == sha, "Candidate was superseded")
    original = gh("api", f"{api}/main", "--jq", ".object.sha")
    subprocess.run(["git", "merge-base", "--is-ancestor", original, sha], check=True)
    checksums = dict(STAGED)
    uploads = {}
    for name, label in NATIVE.items():
        path = Path("tested") / ("LowSpecLLM-" + label) / name
        checksums[name] = verify_bundle(path)
        uploads[name] = path
    sums = Path("SHA256SUMS.txt")
    sums.write_text("".join(f"{checksums[k]}  {k}\n" for k in sorted(checksums)), encoding="ascii")
    checksums[sums.name] = hashlib.sha256(sums.read_bytes()).hexdigest()
    uploads[sums.name] = sums
    for _ in range(30):
        current = draft(sha)
        require(all(checksums.get(name) == digest for name, digest in current.items()), "Draft mismatch")
        if STAGED.keys() <= current.keys():
            break
        time.sleep(10)
    require(STAGED.keys() <= current.keys(), "Missing verified Windows packages")
    for name, path in uploads.items():
        if name not in current:
            gh("release", "upload", TAG, str(path))
    require(draft(sha) == checksums, "Published file set would not match the checksums")
    require(gh("api", f"{api}/release-0.6.0", "--jq", ".object.sha") == sha, "Stale build")
    if original != sha:
        gh("api", "--method", "PATCH", f"{api}/main", "-f", "sha=" + sha, "-F", "force=false")
    require(gh("api", f"{api}/main", "--jq", ".object.sha") == sha, "Default branch update failed")
    print(gh("release", "edit", TAG, "--draft=false", "--prerelease=false", "--latest"))
    require(gh("api", f"repos/{repo}/releases/latest", "--jq", ".tag_name") == TAG, "Check latest release")


if __name__ == "__main__":
    promote()
