"""One-release controller. No model code, untrusted branch or PR is run with write access."""
from datetime import datetime, timedelta, timezone
from pathlib import Path
import hashlib
import json
import os
import subprocess
import sys
import zipfile

REPO = "moruoruo/LowSpecLLM"
WORKFLOW = "apple-release.yml"
SHA = "b0cbfda8c35cc9d7307556bc006f5ccc85d09a4a"
BASE = "78198ea52e9dddb45c10442251f58bbe25e9eb6d"
TAG = "v0.6.0"
RID = 506624927
RUN = 53160880545
ARCHIVE = "LowSpecLLM-macos-arm64.zip"
TARGETS = ("macos-15", "macos-26")
OTHER = {"native (windows-2025, cpu)", "native (windows-11-arm, win-arm64)",
         "native (macos-15-intel, mac-x64)", "native (macos-26-intel, mac-x64)"}
PIN = {
    "hardware-matrix.csv": "90b584503d1f2bb7721d8b8c605911f1745f3a0f073faae5297d3c0a18703f40",
    "LowSpecLLM-Lite-x64.zip": "216f164cb48f6a16337fe90d0fc0c4e120e7eeaa90b50ea3a0f9220b7b39e2d4",
    "LowSpecLLM-Offline-x64.zip": "c68884e68e282e20db004c93e4fa4d96d82b2743d8b72017e18cbffa899c7b16",
    "LowSpecLLM-Setup-x64.exe": "9ab7d84763c2169342754b4a2743c3e0a2b60d3d0902eabaa85f35e55dbd0ae5",
    "LowSpecLLM-win-arm64.zip": "03f2392391760f0ec7ec8f429b1d3b266a3b5b0c4c21aff854f15fdb0f4da55f",
    "LowSpecLLM-macos-x64.zip": "aa2ff69f4ae712f3f6c5fb23e1e58fdb4faccbee99c250d065926aff27a926eb",
}


class Stop(Exception):
    pass


def require(ok, reason):
    if not ok:
        raise Stop(reason)


def gh(*args):
    return subprocess.check_output(["gh", *map(str, args)], text=True, timeout=120).strip()


def api(path):
    return json.loads(gh("api", f"repos/{REPO}/{path}"))


def git(*args):
    return subprocess.check_output(["git", *args], text=True).strip()


def output(key, value):
    with open(os.environ["GITHUB_OUTPUT"], "a", encoding="utf8") as stream:
        print(f"{key}={value}", file=stream)


def date(s):
    return datetime.fromisoformat(s.replace("Z", "+00:00"))


def ref(branch):
    return api(f"git/ref/heads/{branch}")["object"]["sha"]


def validate_source():
    head = os.environ["GITHUB_SHA"]
    require(os.environ["GITHUB_REPOSITORY"] == REPO and os.environ["GITHUB_REF"] == "refs/heads/main",
            "Not the release repository and branch")
    require(ref("main") == head and ref("release-0.6.0") == SHA, "Branch changed")
    require(set(git("diff", "--name-only", BASE, head).splitlines()) <= {
        ".github/apple_release.py", ".github/workflows/apple-release.yml",
        ".github/workflows/compatibility.yml", ".github/test_apple_release.py"},
        "Unexpected changes to main")
    ready = ref("ready-0.6.0")
    require(git("show", "-s", "--format=%P", ready).split() == [head, SHA], "Unexpected merge parents")
    changes = set(git("diff", "--name-only", SHA, ready).splitlines())
    require(changes == {".github/apple_release.py", ".github/workflows/apple-release.yml",
                        ".github/test_apple_release.py"}, "Candidate changed")
    require(not git("diff", "--name-only", head, ready, "--", ".github/workflows"),
            "Workflows differ between main and release")
    run = api(f"actions/runs/{RUN}")
    require(run["head_sha"] == SHA and run["head_branch"] == "release-0.6.0"
            and run["path"] == ".github/workflows/compatibility.yml", "Previous tests used a different commit")
    jobs = api(f"actions/runs/{RUN}/attempts/1/jobs")["jobs"]
    passed = {j["name"] for j in jobs if j["conclusion"] == "success" and j["runner_id"]
              and any("online and offline inference" in s["name"] and s["conclusion"] == "success"
                      for s in j["steps"])}
    require(OTHER <= passed, "Missing prior native results")
    print("Validated original four jobs and exact release tree", SHA)
    return ready


def capacity(job):
    if (job["conclusion"] not in ("cancelled", "failure") or job["runner_id"] or
            job.get("runner_name") or job.get("steps") != []):
        return False
    notes = api(f"check-runs/{job['id']}/annotations")
    text = " ".join(n["message"].lower() for n in notes)
    return "job was not acquired by runner of type hosted" in text and "capacity constraints" in text and "macos arm64" in text


def valid_run(run):
    return (run["head_sha"] == os.environ["GITHUB_SHA"] and run["head_branch"] == "main"
            and run["path"] == ".github/workflows/" + WORKFLOW
            and run["event"] in ("schedule", "workflow_dispatch"))


def evidence():
    # Only accept immutable artifacts uploaded by a successful ARM job from this workflow.
    found = {}
    for target in TARGETS:
        name = "v060-native-" + target
        for item in api("actions/artifacts?name=" + name)["artifacts"]:
            if item["expired"] or item["name"] != name:
                continue
            rid = item["workflow_run"]["id"]
            if not valid_run(api(f"actions/runs/{rid}")):
                continue
            jobs = api(f"actions/runs/{rid}/jobs")["jobs"]
            if any(j["name"] == "Test " + target and j["conclusion"] == "success" and j["runner_id"]
                   and any(s["name"] == "Native inference" and s["conclusion"] == "success"
                           for s in j["steps"]) for j in jobs):
                found[target] = rid
                break
    return found


def retry_due(missing, now):
    # Look past idle timer ticks. Never turn a real test error into a capacity retry.
    history = api(f"actions/workflows/{WORKFLOW}/runs?branch=main&per_page=50")["workflow_runs"]
    failures = []
    for previous in history:
        if not valid_run(previous) or previous["status"] != "completed" or previous["conclusion"] == "success":
            continue
        jobs = api("actions/runs/%s/jobs" % previous["id"])["jobs"]
        blocked = False
        for job in jobs:
            if job["conclusion"] in ("success", "skipped"):
                continue
            if job["name"] in ["Test " + target for target in missing]:
                require(capacity(job), f"Actual failure or cancellation: {job['html_url']}")
                blocked = True
            elif job["name"] == "Publish":
                raise Stop("Publishing failed, inspect " + job["html_url"])
        if blocked:
            failures.append(date(previous["updated_at"]))
        if len(failures) >= 4:
            break
    if not failures:
        return True
    delay = (1, 2, 4, 8)[len(failures)-1]
    due = max(failures) + timedelta(hours=delay)
    print("Capacity backoff until", due.isoformat())
    return now >= due


def plan():
    validate_source()
    seen = evidence()
    missing = [t for t in TARGETS if t not in seen]
    print("Verified Apple platforms", seen, "Missing", missing)
    if not missing:
        output("ready", "true")
    elif retry_due(missing, datetime.now(timezone.utc)):
        output("targets", json.dumps(missing, separators=(",", ":")))


def draft():
    release = api("releases/%s" % RID)
    require(release["draft"] and release["tag_name"] == TAG and release["target_commitish"] == SHA,
            "Unexpected draft or target")
    require(all(a["state"] == "uploaded" for a in release["assets"]), "Incomplete draft upload")
    return {a["name"]: a["digest"].removeprefix("sha256:") for a in release["assets"]}


def publish():
    ready = validate_source()
    proof = evidence()
    require(set(proof) == set(TARGETS), "Both Apple Silicon job successes required")
    gh("run", "download", proof["macos-15"], "--name", "v060-native-macos-15", "--dir", "verified")
    bundle = Path("verified") / ARCHIVE
    with zipfile.ZipFile(bundle) as z:
        require(z.testzip() is None, "Broken archive")
        base = "LowSpecLLM.app/Contents/Resources/"
        for source in git("ls-tree", "-r", "--name-only", SHA, "lowspecllm").splitlines():
            if source.endswith((".py", ".html")):
                require(z.read(base + source) == subprocess.check_output(["git", "show", SHA + ":" + source]),
                        "Unexpected source " + source)
    hashes = dict(PIN)
    hashes[ARCHIVE] = hashlib.sha256(bundle.read_bytes()).hexdigest()
    sums = Path("SHA256SUMS.txt")
    sums.write_text("".join(f"{hashes[n]}  {n}\n" for n in sorted(hashes)), encoding="ascii")
    hashes[sums.name] = hashlib.sha256(sums.read_bytes()).hexdigest()
    current = draft()
    require(PIN.keys() <= current.keys() and all(hashes.get(n) == d for n,d in current.items()), "Draft mismatch")
    for path in (bundle, sums):
        if path.name not in current:
            gh("release", "upload", TAG, path)
    require(draft() == hashes, "Incomplete verified asset set")
    notes = api("releases/%s" % RID)["body"]
    notes += "\n\nApple Silicon 原生验收通过。" + " · ".join(
        f"[{t}](https://github.com/{REPO}/actions/runs/{proof[t]})" for t in TARGETS)
    require(validate_source() == ready, "Staging changed")
    gh("api", "--method", "PATCH", f"repos/{REPO}/git/refs/heads/main", "-f", "sha="+ready, "-F", "force=false")
    require(ref("main") == ready and draft() == hashes, "Main or assets changed")
    print(gh("release", "edit", TAG, "--notes", notes, "--draft=false", "--prerelease=false", "--latest"))
    require(api("releases/latest")["id"] == RID and api("git/ref/tags/"+TAG)["object"]["sha"] == SHA,
            "Check public release and tag")


if __name__ == "__main__":
    if sys.argv[1] == "publish":
        publish()
    else:
        try:
            plan()
        except Stop as exc:
            output("halt", "true")
            raise SystemExit(str(exc))
