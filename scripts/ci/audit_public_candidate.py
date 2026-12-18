"""Read-only candidate audit. JSON on stdout, summary on stderr. Python 3.10+."""
import argparse
from collections import Counter
import ipaddress
import json
import os
from pathlib import Path
import re
import subprocess
import sys
from urllib.parse import unquote

TAGS = {"v0.1.0", "v3.0", "v4.0", "v4.1", "v4.3"}
OWNER = "1471064163@qq.com"
# Match UTF-8 account names and escaped Windows separators, excluding <placeholders>.
HOME = rb"""(?i)(?:[a-z]:(?:/|\\+)users[/\\]+|(?<![a-z0-9._:/-])/(?:users|home)/)[^/\\<>"\x00-\x1f]+[/\\]+"""
LIMIT = 5 * 1024 * 1024
CORE = ("README.md", "README_CN.md", "CHANGELOG.md", "ROADMAP.md", "OPERATIONS.md")
PATTERNS = {
    "home": re.compile(HOME),
    "private_key": re.compile(rb"-----BEGIN (?:[A-Z0-9 ]+ )?PRIVATE KEY-----"),
    "token": re.compile(rb"(?<![\w])(?:sk-(?:proj-)?[\w-]{16,}|gh[pousr]_[\w]{20,}|github_pat_[\w]{20,}"
                        rb"|(?:AKIA|ASIA)[A-Z0-9]{16}|AIza[\w-]{35}|xox[baprs]-[\w-]{12,}"
                        rb"|glpat-[\w-]{16,}|eyJ[\w-]{10,}\.[\w-]{10,}\.[\w-]{10,})"),
    "credential": re.compile(rb"""(?i)(?:(?:api[_-]?key|access[_-]?key|secret|token|password)["']?\s*[:=]\s*["']?|bearer\s+)([a-z0-9_+/-][a-z0-9_+./=-]{15,})(?![\w.(])"""),
    "internal_ip": re.compile(rb"(?i)(?<![\d.])(?:(?:10\.\d{1,3}|192\.168|172\.(?:1[6-9]|2\d|3[01])|169\.254)"
                              rb"(?:\.\d{1,3}){2}(?!\d)|(?:f[cd][a-f0-9]{2}|fe[89ab][a-f0-9]):[a-f0-9:]+)"),
}
PRIVATE = re.compile(r"(?i)(?:^|/)(?:\.env(?:\..*)?|\.netrc|\.npmrc|\.pypirc|id_(?:rsa|ed25519)|"
                     r"\.aws/credentials|.*\.(?:pem|p12|pfx|key)|credentials\.json|\.DS_Store)$")


def environment():
    # Never inherit a caller's repository, alternate object store, hooks or URL rewrites.
    env = {k: v for k, v in os.environ.items() if not k.startswith("GIT_")}
    return dict(env, GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1",
                GIT_NO_REPLACE_OBJECTS="1", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1",
                GIT_CONFIG_COUNT="1", GIT_CONFIG_KEY_0="core.hooksPath",
                GIT_CONFIG_VALUE_0=os.devnull, PYTHONDONTWRITEBYTECODE="1")


def git(root, *args, data=None):
    return subprocess.check_output(["git", *args], cwd=root, env=environment(), input=data)


def lines(root, *args):
    return git(root, *args).decode(errors="replace").splitlines()


def stats(root, *revisions):
    rows = lines(root, "log", "--format=%an <%ae>%x00%cn <%ce>", *revisions)
    pairs = [row.split("\0") for row in rows]
    return dict(commits=len(rows), authors=Counter(a for a, c in pairs),
                committers=Counter(c for a, c in pairs), tags=lines(root, "tag", "--list"))


# Exact dummy values reviewed in historical tests. Never exempt a whole file.
FIXTURES = set(b"""
offline-v45-api-token v44-fixture-token v44-bookmark-test-token bookmark_secret_123456
DO_NOT_SERIALIZE universal-fixture service_test_token offline-deepseek unit-test-bearer
test-diff-token-12345 unprinted-secret fixture-never-store-this secret-must-not-export
fixture-idempotency-secret fixture-upstream-key never-print-test-secret offline-ops-secret
fixture-stage11-mock deepseek-fixture-key dashscope-fixture-key qdrant-fixture-key
example-sensitive-token-value v41-fixture-token untrusted_previous_draft_829100987
gateway-fixture-bearer-123 ops-audit-secret-token-999
""".split()) | {b"sk-" + b"abcdefghijk1234567", b"sk-" + b"1234567890abcdef"}


def inspect(data, location, findings):
    for kind, pattern in PATTERNS.items():
        for match in pattern.finditer(data):
            if kind == "internal_ip":
                try:
                    ipaddress.ip_address(match[0].decode())
                except ValueError:
                    continue
            if kind in ("credential", "token") and (match[1] if match.groups() else match[0]) in FIXTURES:
                continue
            findings.append(dict(kind=kind, location=location))
            break


def inspect_path(path, findings):
    if PRIVATE.search(path):
        findings.append(dict(kind="private_file", location=path))
    inspect(os.fsencode(path), path, findings)


def history(root, revisions, findings):
    # rev-list names shared blobs only once. Also check every changed filename,
    # including copies of otherwise harmless blobs under sensitive names.
    paths = git(root, "log", "--format=", "--name-only", "-z", "-m", "--no-renames", *revisions)
    for name in sorted(set(paths.split(b"\0")) - {b""}):
        inspect_path(os.fsdecode(name), findings)
    objects = git(root, "-c", "core.quotePath=false", "rev-list", "--objects", *revisions)
    names = {}
    for line in objects.splitlines():
        oid, _, path = line.partition(b" ")
        names[oid] = os.fsdecode(path)
    blobs = []
    with subprocess.Popen(["git", "cat-file", "--batch"], cwd=root, env=environment(),
                          stdin=subprocess.PIPE, stdout=subprocess.PIPE) as proc:
        for oid, path in names.items():
            proc.stdin.write(oid + b"\n")
            proc.stdin.flush()
            _, kind, size = proc.stdout.readline().split()
            data = proc.stdout.read(int(size))
            if proc.stdout.read(1) != b"\n":
                raise ValueError("Incomplete git object")
            if kind == b"tree":
                continue
            location = f"{kind.decode()} {oid.decode()} {path}".strip()
            inspect(data, location, findings)
            if kind == b"blob":
                blobs.append(dict(path=path, bytes=len(data), oid=oid.decode()))
                if len(data) > LIMIT:
                    findings.append(dict(kind="large_blob", location=location))
        proc.stdin.close()
        if proc.wait():
            raise ValueError("git cat-file failed")
    return sorted(blobs, key=lambda b: -b["bytes"])[:10]


def work_files(root):
    for folder, dirs, files in os.walk(root, onerror=raise_error):
        if Path(folder) == root:
            dirs[:] = [d for d in dirs if d != ".git"]
            files = [f for f in files if f != ".git"]
        for name in files + [d for d in dirs if (Path(folder) / d).is_symlink()]:
            yield Path(folder) / name


def raise_error(error):
    raise error


def markdown(path):
    content = path.read_text(encoding="utf-8")
    content = re.sub(r"(?ms)^ {0,3}(`{3,}|~{3,}).*?^ {0,3}\1[ \t]*$", "", content)
    return re.sub(r"`[^`\n]*`|<!--.*?-->", "", content, flags=re.S)


def anchors(path):
    body = path.read_text(encoding="utf-8").replace("`", "")
    ids = set(re.findall(r"""(?:id|name)=["']([^"']+)""", body))
    for heading in re.findall(r"(?m)^#{1,6}\s+(.+)$", body):
        slug = re.sub(r"[^\w -]", "", heading.lower().strip()).replace(" ", "-")
        ids.add(slug)
    return ids


def links(root, docs, findings, excluded=frozenset()):
    for doc in docs:
        if not doc.is_file() or not doc.resolve().is_relative_to(root):
            findings.append(dict(kind="missing_doc", location=str(doc.relative_to(root))))
            continue
        for url in re.findall(r"""(?:\]\(\s*|^\s*\[[^\]]+\]:\s*|(?:href|src)=["'])<?([^\s<>"')]+)""",
                              markdown(doc), re.M):
            if re.match(r"(?:[\w+.-]+:|//)", url):
                continue
            name, _, fragment = url.partition("#")
            name = unquote(name.split("?")[0])
            target = ((root if name.startswith("/") else doc.parent) / name.lstrip("/") if name else doc)
            target = target.resolve()
            if (target in excluded or not target.is_relative_to(root) or not target.exists() or
                    (fragment and target.suffix.lower() == ".md" and unquote(fragment) not in anchors(target))):
                findings.append(dict(kind="broken_link", location=f"{doc.relative_to(root)} -> {url}"))


def audit(root):
    root = root.resolve()
    if not (root / ".git").exists():
        raise ValueError("Expected a repository root")
    findings = []
    refs = lines(root, "for-each-ref", "--format=%(refname)")
    allowed = {"refs/heads/main"} | {"refs/tags/" + tag for tag in TAGS}
    for ref in refs:
        # A tag cannot start with '/', so retain the namespace's final slash.
        inspect(ref.removeprefix("refs/tags").encode(), ref, findings)
    for ref in sorted(set(refs) - allowed):
        findings.append(dict(kind="unexpected_ref", location=ref))
    if "refs/heads/main" not in refs or lines(root, "branch", "--show-current") != ["main"]:
        findings.append(dict(kind="branch", location="HEAD"))
    if lines(root, "remote"):
        findings.append(dict(kind="remote", location="git remote"))
    if lines(root, "rev-parse", "--is-shallow-repository") != ["false"]:
        findings.append(dict(kind="shallow", location="history"))
    result = stats(root, "--all", "HEAD")
    for key in ("authors", "committers"):
        if not any(name.endswith(f"<{OWNER}>") for name in result[key]):
            findings.append(dict(kind="missing_owner", location=key))
    result["top_blobs"] = history(root, ["--all", "HEAD"], findings)
    docs = [root / name for name in CORE]
    for file in work_files(root):
        path = file.relative_to(root).as_posix()
        inspect_path(path, findings)
        if file.is_symlink():
            inspect(os.fsencode(os.readlink(file)), path, findings)
        elif file.is_file():
            inspect(file.read_bytes(), path, findings)
            if file.stat().st_size > LIMIT:
                findings.append(dict(kind="large_file", location=path))
            if path.startswith("docs/") and file.suffix.lower() == ".md":
                docs.append(file)
    links(root, docs, findings)
    return dict(**result, refs=refs, findings=findings)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--target", type=Path, required=True)
    args = parser.parse_args()
    result = audit(args.target)
    print(json.dumps(result, ensure_ascii=True, indent=2))
    if result["findings"]:
        print(dict(Counter(item["kind"] for item in result["findings"])), file=sys.stderr)
    print(f"{result['commits']} commits, {len(result['authors'])} authors, "
          f"{len(result['tags'])} tags, {len(result['findings'])} blockers", file=sys.stderr)
    return int(bool(result["findings"]))


if __name__ == "__main__":
    sys.exit(main())
