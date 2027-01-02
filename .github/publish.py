"""Only main may write. Never repoint a tag, replace a public release or adopt a foreign draft."""
import json
import os
from pathlib import Path
import re
import subprocess

from assemble import NAMES, SUMS, digest, require
from version import version

REPO = "moruoruo/LowSpecLLM"


def gh(*args):
    return subprocess.check_output(["gh", *map(str, args)], text=True, timeout=900).strip()


def api(path):
    return json.loads(gh("api", "repos/" + REPO + "/" + path))


def semver(tag):
    require(re.fullmatch(r"v[0-9]+\.[0-9]+\.[0-9]+", tag), "Not a stable tag")
    return tuple(map(int, tag[1:].split(".")))


def eligible(tag, latest, sha, head):
    return sha == head and semver(tag) > semver(latest)


def local_files(folder, checksum):
    sums = folder / SUMS
    require(digest(sums) == checksum, "Checksum list changed")
    expected = {n: "sha256:" + digest(folder / n) for n in NAMES}
    require(sums.read_bytes() == "".join(f"{expected[n][7:]}  {n}\n" for n in sorted(NAMES)).encode(),
            "Distribution changed")
    expected[SUMS] = "sha256:" + checksum
    require({p.name for p in folder.iterdir()} == expected.keys(), "Unexpected file set")
    return expected


def check_assets(release, expected, complete):
    assets = release["assets"]
    seen = {a["name"]: a["digest"] for a in assets}
    require(len(assets) == len(seen) and all(a["state"] == "uploaded" for a in assets), "Partial assets")
    require(seen.items() <= expected.items() and (not complete or seen == expected), "Asset mismatch")
    return expected.keys() - seen.keys()


def main():
    env = os.environ
    sha, tag = env["GITHUB_SHA"], env["TAG"]
    require(env["GITHUB_REPOSITORY"] == REPO and env["GITHUB_REF"] == "refs/heads/main"
            and env["GITHUB_EVENT_NAME"] == "push" and tag == "v" + version(), "Invalid release context")
    folder = Path("delivery/release")
    expected = local_files(folder, env["CHECKSUM"])
    def current():
        return eligible(tag, api("releases/latest")["tag_name"], sha, api("git/ref/heads/main")["object"]["sha"])
    if not current():
        print("No new version or newer main push. Validated all assets without publishing.")
        return
    marker = f"<!-- LowSpecLLM automatic release {sha} -->"
    notes = Path("delivery/notes.md")
    notes.write_text(notes.read_text(encoding="utf8") + "\n" + marker, encoding="utf8")
    require(not any(ref["ref"] == "refs/tags/" + tag for ref in api("git/matching-refs/tags/" + tag)),
            "This tag already exists")
    existing = [r for r in api("releases?per_page=100") if r["tag_name"] == tag]
    if not existing:
        gh("release", "create", tag, "--target", sha, "--draft", "--title",
           "LowSpecLLM " + tag[1:] + " · Windows 与 macOS 本地模型启动器", "--notes-file", notes)
    def draft():
        r = api("releases/" + gh("release", "view", tag, "--json", "databaseId", "-q", ".databaseId"))
        require(r["draft"] and r["tag_name"] == tag and r["target_commitish"] == sha
                and marker in (r["body"] or ""), "Draft does not belong to this build")
        return r
    missing = check_assets(draft(), expected, False)
    if missing:
        gh("release", "upload", tag, *(folder / name for name in sorted(missing)))
    check_assets(draft(), expected, True)
    require(current(), "Newer main push or release, leaving draft unpublished")
    print(gh("release", "edit", tag, "--target", sha, "--draft=false", "--prerelease=false", "--latest"))
    latest = api("releases/latest")
    require(latest["tag_name"] == tag and not latest["draft"] and not latest["prerelease"]
            and api("git/ref/tags/" + tag)["object"]["sha"] == sha, "Unexpected public tag")
    check_assets(latest, expected, True)


if __name__ == "__main__":
    main()
