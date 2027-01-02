"""Verify both CircleCI jobs for this exact GitHub push. No CircleCI token needed."""
import hashlib
import json
import os
from pathlib import Path
import re
import time
from urllib.error import HTTPError, URLError
from urllib.parse import quote
from urllib.request import urlopen

PROJECT = "gh/moruoruo/LowSpecLLM"
SOURCE = "https://github.com/moruoruo/LowSpecLLM"
API = "https://circleci.com/api/v2/"
ARCHIVE = "LowSpecLLM-macos-arm64.zip"
TARGETS = {"apple-macos-15": "15", "apple-macos-26": "26"}


def require(condition, message):
    if not condition:
        raise ValueError(message)


def read(url, limit):
    for attempt in range(4):
        try:
            with urlopen(url, timeout=90) as response:
                data = response.read(limit + 1)
                require(len(data) <= limit, "Oversized response")
                return data
        except (URLError, TimeoutError, ConnectionError) as exc:
            if isinstance(exc, HTTPError) and exc.code not in (404, 429, 500, 502, 503, 504):
                raise
            if attempt == 3:
                raise
            time.sleep(5 * 2**attempt)


def api(path):
    return json.loads(read(API + path, 4 * 1024 * 1024))


def matching_pipeline(items, sha, branch):
    for item in items:
        vcs = item.get("vcs") or {}
        if (item["project_slug"] == PROJECT and vcs.get("revision") == sha
                and vcs.get("branch") == branch and vcs.get("origin_repository_url") == SOURCE
                and vcs.get("target_repository_url") == SOURCE):
            require(not item.get("errors"), "CircleCI configuration error")
            return item
    return None


def wait(sha, branch):
    deadline = time.monotonic() + 40 * 60
    pipeline = None
    while time.monotonic() < deadline:
        if not pipeline:
            rows = api(f"project/{PROJECT}/pipeline?branch={quote(branch, safe='')}")["items"]
            pipeline = matching_pipeline(rows, sha, branch)
        if pipeline:
            workflows = api("pipeline/" + pipeline["id"] + "/workflow")["items"]
            runs = [w for w in workflows if w["name"] == "apple-native"
                    and w["project_slug"] == PROJECT and w["pipeline_id"] == pipeline["id"]]
            if runs:
                run = max(runs, key=lambda w: w["created_at"])
                print("Apple Silicon", run["id"], run["status"], flush=True)
                if run["status"] == "success":
                    return run
                require(run["status"] in ("running", "on_hold", "not_run", "failing", "created"),
                        "CircleCI did not pass: " + run["status"])
        time.sleep(20)
    raise TimeoutError("No successful CircleCI workflow for this commit in 40 minutes")


def verify_jobs(jobs):
    require(len(jobs) == 2 and {j["name"] for j in jobs} == TARGETS.keys(), "Wrong Apple job set")
    for j in jobs:
        require(j["project_slug"] == PROJECT and j["type"] == "build" and j["status"] == "success"
                and j.get("started_at") and j.get("stopped_at"), "Apple job not successful")


def verify_result(result, sha, major, bundle):
    lines = result.strip().splitlines()
    require(len(lines) == 3 and lines[0] == "candidate=" + sha, "Wrong Apple commit")
    require(re.fullmatch(r"macOS=" + major + r"(?:\.\d+)+ arch=arm64 acceleration_test=(metal|cpu)",
                         lines[1]), "Unexpected Apple OS, architecture or backend")
    require(lines[2] == hashlib.sha256(bundle).hexdigest() + "  " + ARCHIVE, "Bad Apple digest")
    return lines[1]


def collect(sha, branch, out):
    run = wait(sha, branch)
    jobs = api("workflow/" + run["id"] + "/job")["items"]
    verify_jobs(jobs)
    out.mkdir()
    url = "https://app.circleci.com/pipelines/github/moruoruo/LowSpecLLM/{}/workflows/{}".format(
        run["pipeline_number"], run["id"])
    evidence = {"sha": sha, "url": url}
    for job in jobs:
        major = TARGETS[job["name"]]
        number = job["job_number"]
        detail = api(f"project/{PROJECT}/job/{number}")
        require(detail["pipeline"]["id"] == run["pipeline_id"] and detail["name"] == job["name"]
                and detail["executor"]["type"] == "macos" and detail["status"] == "success"
                and detail["latest_workflow"]["id"] == run["id"], "Unexpected job origin")
        items = api(f"project/{PROJECT}/{number}/artifacts")["items"]
        def fetch(name, limit):
            path = "macos-" + major + "/" + name
            [item] = [a for a in items if a["path"] == path]
            expected = "https://output.circle-artifacts.com/output/job/" + job["id"] + "/artifacts/0/" + path
            require(item["url"] == expected, "Artifact from different job")
            return read(expected, limit)
        bundle = fetch(ARCHIVE, 100 * 1024 * 1024)
        evidence[major] = verify_result(fetch("result.txt", 1024).decode(), sha, major, bundle)
        print(evidence[major], flush=True)
        (out / major).mkdir()
        (out / major / ARCHIVE).write_bytes(bundle)
    (out / "evidence.json").write_text(json.dumps(evidence), encoding="utf8")
    print(url, flush=True)


if __name__ == "__main__":
    collect(os.environ["GITHUB_SHA"], os.environ["GITHUB_REF_NAME"], Path("apple"))
