# (c) HYBRIDIZER -- SPDX-License-Identifier: MIT
"""The user documentation in docs/site, as the website will build it.

    PYTHONPATH=src HYBRIDIZER_BACKEND=python python tests/docs/docs_check.py

docs/site is published on docs.hybridizer.io/python/ from the release tag
(CONTRIBUTING.md, Documentation): a page that the site cannot build, or a
link it cannot resolve, breaks the site's deployment after the release, when
nothing can be fixed but by another tag. This checks here what can be
checked here:

- every page has the front matter the site's sidebar and URLs depend on, and
  its id is its file name, so that its URL does not move;
- a link to another page of docs/site names a page that exists and, after
  '#', a heading of that page;
- no '{' or '<tag' outside code, which MDX would read as code of its own;
- every python block that imports hybridizer and elides nothing (no '...')
  runs, as a program of its own, without raising. Under
  HYBRIDIZER_BACKEND=python that needs the built extension and no GPU.

Links outside docs/site -- '/platforms/metal', https:// -- are the site's
to check: it refuses to build with a broken one.

Exit code: the number of checks that failed.
"""

import os
import re
import subprocess
import sys
import tempfile

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(os.path.dirname(HERE))
SITE = os.path.join(ROOT, "docs", "site")

REQUIRED = ("id", "title", "sidebar_label", "sidebar_position", "description")
LINK = re.compile(r"\]\((\./[^)#\s]*)?(#[^)\s]*)?\)")
FENCE = re.compile(r"^```(\w*)\n(.*?)^```", re.M | re.S)
INLINE_CODE = re.compile(r"`[^`\n]*`")
MDX = re.compile(r"[{}]|<[A-Za-z/!]")


def front_matter(text):
    if not text.startswith("---\n"):
        return None
    end = text.find("\n---\n", 4)
    if end < 0:
        return None
    fields = {}
    for line in text[4:end].splitlines():
        key, _, value = line.partition(":")
        fields[key.strip()] = value.strip()
    return fields


def slug(heading):
    """The anchor Docusaurus gives a heading (github-slugger)."""
    heading = re.sub(r"`([^`]*)`", r"\1", heading).strip().lower()
    heading = re.sub(r"[^\w\- ]", "", heading)
    return heading.replace(" ", "-")


def anchors(text):
    text = FENCE.sub("", text)
    return {slug(m.group(1)) for m in re.finditer(r"^#{1,6} (.+)$", text, re.M)}


def main():
    failures = []
    pages = {}
    for name in sorted(os.listdir(SITE)):
        if name.endswith(".md"):
            with open(os.path.join(SITE, name), encoding="utf-8") as f:
                pages[name[:-3]] = f.read()
    if not pages:
        failures.append("no page in %s" % SITE)

    for name, text in pages.items():
        fields = front_matter(text)
        if fields is None:
            failures.append("%s.md: no front matter" % name)
            continue
        for key in REQUIRED:
            if not fields.get(key):
                failures.append("%s.md: front matter has no %s" % (name, key))
        if fields.get("id") not in (None, name):
            failures.append("%s.md: id is %r: the page's URL would not be its file name"
                            % (name, fields["id"]))

    for name, text in pages.items():
        for m in LINK.finditer(FENCE.sub("", text)):
            target, anchor = m.group(1), m.group(2)
            page = target[2:] if target else name
            if page.endswith(".md"):
                page = page[:-3]
            if page not in pages:
                failures.append("%s.md: link to %s, which is not a page of docs/site" % (name, target))
            elif anchor and anchor[1:] not in anchors(pages[page]):
                failures.append("%s.md: link to %s%s, which is not a heading of %s.md"
                                % (name, target or "", anchor, page))

    # The site reads the pages as MDX, where '{' starts an expression and
    # '<' before a letter a JSX tag, even in prose; in code they are text.
    for name, text in pages.items():
        prose = INLINE_CODE.sub("", FENCE.sub("", text))
        for m in MDX.finditer(prose):
            failures.append("%s.md: %r outside code is read as MDX by the site; put it in `code`"
                            % (name, m.group(0)))

    # The programs run in a directory of their own: PYTHONPATH=src has to
    # still name the checkout's src from there.
    env = dict(os.environ)
    if env.get("PYTHONPATH"):
        env["PYTHONPATH"] = os.pathsep.join(
            os.path.abspath(p) for p in env["PYTHONPATH"].split(os.pathsep) if p)
    programs = 0
    with tempfile.TemporaryDirectory() as tmp:
        for name, text in pages.items():
            for k, m in enumerate(FENCE.finditer(text)):
                language, code = m.groups()
                if language != "python" or "import hybridizer" not in code or "..." in code:
                    continue
                programs += 1
                path = os.path.join(tmp, "%s_%d.py" % (name.replace("-", "_"), k))
                with open(path, "w", encoding="utf-8") as f:
                    f.write(code)
                line = text[:m.start()].count("\n") + 1
                run = subprocess.run([sys.executable, path], cwd=tmp, env=env, capture_output=True,
                                     text=True, timeout=600)
                if run.returncode:
                    failures.append("%s.md:%d: the python block fails:\n%s"
                                    % (name, line, (run.stderr or run.stdout).strip()))
                else:
                    print("ran %s.md:%d" % (name, line))

    print("%d pages, %d programs run, %d failures" % (len(pages), programs, len(failures)))
    for failure in failures:
        print("FAIL", failure)
    return len(failures)


if __name__ == "__main__":
    sys.exit(main())
