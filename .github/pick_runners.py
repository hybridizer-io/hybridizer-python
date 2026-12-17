# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""Where each job of ci.yml runs: a self-hosted runner when one is online,
a GitHub-hosted one otherwise.

    python .github/pick_runners.py      # in the runners job of ci.yml

Prints `runs-on=<json>` to $GITHUB_OUTPUT: an object from the name a job
gives its system (ubuntu-24.04, macos-latest, windows-latest) to what its
runs-on takes. The jobs keep those names in their matrices, so the names of
the checks the rulesets require do not change with where they run.

The self-hosted runners are in the organization's runner group
"hybridizer-python", which only the private hybridizer-python-dev may use:
a public repository is never offered them, and a fork's pull request runs
no workflow there. They carry the label hybridizer-python; the GPU runner
does not, so these jobs never queue behind a GPU job.

Inputs, from the environment:

    PRIVATE         "true" in a private repository. Anywhere else every job
                    runs GitHub-hosted.
    FORCE           "self-hosted" or "github-hosted" to choose by hand
                    (workflow_dispatch); empty or "auto" to look.
    GH_TOKEN        A token that can list the organization's self-hosted
                    runners: fine-grained, organization permission
                    "Self-hosted runners: read" (secret RUNNER_STATUS_TOKEN).
                    With it, a system whose runners are all offline -- the
                    Windows laptop asleep, the Mac closed -- falls back to
                    GitHub's. Without it, nothing can be looked up and the
                    self-hosted runners are taken: a job then waits for its
                    runner to come back.
"""

import json
import os
import sys
import urllib.request

ORG = "hybridizer-io"
LABEL = "hybridizer-python"
SYSTEMS = {
    # name in the jobs' matrices: (GitHub-hosted, the runner's OS label)
    "ubuntu-24.04": ("ubuntu-24.04", "Linux"),
    "macos-latest": ("macos-latest", "macOS"),
    "windows-latest": ("windows-latest", "Windows"),
}


def online_systems(token):
    """The OS labels of the online runners labelled LABEL."""
    found, page = set(), 1
    while True:
        request = urllib.request.Request(
            "https://api.github.com/orgs/%s/actions/runners?per_page=100&page=%d" % (ORG, page),
            headers={"Authorization": "Bearer " + token,
                     "Accept": "application/vnd.github+json",
                     "X-GitHub-Api-Version": "2022-11-28"})
        with urllib.request.urlopen(request, timeout=30) as response:
            runners = json.load(response)["runners"]
        for runner in runners:
            labels = {label["name"] for label in runner["labels"]}
            if runner["status"] == "online" and LABEL in labels:
                found |= labels
        if len(runners) < 100:
            return found
        page += 1


def pick(private, force, token):
    """{system: runs-on}, and one line per system saying why."""
    if not private:
        return {k: hosted for k, (hosted, _) in SYSTEMS.items()}, ["public repository: GitHub-hosted"]
    if force == "github-hosted":
        return {k: hosted for k, (hosted, _) in SYSTEMS.items()}, ["chosen by hand: GitHub-hosted"]
    if force == "self-hosted" or not token:
        why = ("chosen by hand: self-hosted" if force == "self-hosted" else
               "no RUNNER_STATUS_TOKEN, runners not looked up: self-hosted, a job waits for its runner")
        return {k: ["self-hosted", os_label, LABEL] for k, (_, os_label) in SYSTEMS.items()}, [why]
    try:
        online = online_systems(token)
    except Exception as e:   # noqa: BLE001 -- any failure to look means: do not wait on a guess
        print("::warning::could not list the self-hosted runners (%s): GitHub-hosted everywhere" % e)
        return {k: hosted for k, (hosted, _) in SYSTEMS.items()}, ["runners not listed: GitHub-hosted"]
    chosen, why = {}, []
    for name, (hosted, os_label) in SYSTEMS.items():
        if os_label in online:
            chosen[name] = ["self-hosted", os_label, LABEL]
            why.append("%s: self-hosted (%s runner online)" % (name, os_label))
        else:
            chosen[name] = hosted
            why.append("%s: GitHub-hosted (no %s runner online)" % (name, os_label))
    return chosen, why


def main():
    chosen, why = pick(os.environ.get("PRIVATE") == "true",
                       os.environ.get("FORCE", "") or "auto",
                       os.environ.get("GH_TOKEN", ""))
    for line in why:
        print(line)
    out = os.environ.get("GITHUB_OUTPUT")
    if out:
        with open(out, "a", encoding="utf-8") as f:
            f.write("runs-on=%s\n" % json.dumps(chosen))
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write("### Runners\n\n" + "".join("- %s\n" % line for line in why))
    else:
        print(json.dumps(chosen))
    return 0


if __name__ == "__main__":
    sys.exit(main())
