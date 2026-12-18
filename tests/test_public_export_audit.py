import json
import os
from pathlib import Path
import shutil
import subprocess
import sys

import pytest

from scripts.ci import audit_public_candidate as audit
from scripts.ci import export_public_candidate as exporter

ROOT = Path(__file__).resolve().parents[1]
BRANCH = "feature/github-flagship"
PRUNE = [s for s in exporter.MANIFEST.read_text().splitlines() if s and not s.startswith("#")]
TOOL = os.getenv("GIT_FILTER_REPO") or shutil.which("git-filter-repo")
HOME = b"/Users/" + b"apple/"
git = audit.git


def record(message, files, identity, parent=b""):
    def data(value):
        return b"data %d\n" % len(value) + value + b"\n"

    result = b"commit refs/heads/main\ncommitter " + identity + b" 1700000000 +0800\n" + data(message)
    if parent:
        result += b"from " + parent + b"\n"
    for name, value in files.items():
        result += b"M 100644 inline " + name.encode() + b"\n" + data(value)
    return result + b"\n"


OWNER = b"aldrichYE <1471064163@qq.com>"


@pytest.fixture
def repo(tmp_path):
    root = tmp_path / "src"
    root.mkdir()
    git(root, "init", "-q", "--initial-branch=main", "--template=")
    git(root, "fast-import", "--quiet", data=record(b"initial", {f: b"# Hello" for f in audit.CORE}, OWNER))
    git(root, "read-tree", "-m", "-u", "HEAD")
    return root


def append(repo, msg, files, author=OWNER):
    git(repo, "fast-import", "--quiet", data=record(msg, files, author, git(repo, "rev-parse", "HEAD").strip()))


def run_audit(root, status):
    run = subprocess.run([sys.executable, audit.__file__, "--target", str(root)],
                         capture_output=True, env=audit.environment())
    assert run.returncode == status, run.stderr
    assert b"blockers" in run.stderr
    return json.loads(run.stdout)


def test_manifest():
    assert len(PRUNE) == len(set(PRUNE)) == 34
    # The same test suite must run in both the source and the cleaned export.
    present = {p for p in PRUNE if (ROOT / p).is_file()}
    assert not present or present == set(PRUNE)
    assert all(exporter.valid_path(p) and not set("*?[]:").intersection(p) for p in PRUNE)
    if present:
        assert sum((ROOT / p).stat().st_size for p in present) > 25 * 1024**2
    assert (ROOT / "docs/experiments/generation/details/routed_v17_deepseek_full_judge/details.json").is_file()


@pytest.mark.parametrize("name", [".", "nested", "../src/nested"])
def test_reject_source_target(repo, name):
    with pytest.raises(ValueError, match="outside"):
        exporter.export(repo, repo / name, Path(sys.executable), BRANCH)


def test_symlink_and_existing_target(repo, tmp_path):
    alias = tmp_path / "alias"
    alias.symlink_to(repo)
    for target in (alias / "new", tmp_path):
        with pytest.raises(ValueError):
            exporter.export(repo, target, Path(sys.executable), BRANCH)


@pytest.mark.skipif(not TOOL, reason="Set GIT_FILTER_REPO to a git-filter-repo executable")
def test_export(repo, tmp_path):
    sibling = PRUNE[0] + ".keep"
    append(repo, HOME + b"message", {PRUNE[0]: b"prune", sibling: HOME + b"keep"},
           b"linsh <2318815686@qq.com>")
    git(repo, "read-tree", "-m", "-u", "HEAD")
    git(repo, "branch", BRANCH)
    git(repo, "tag", "v0.1.0")
    append(repo, b"release", {"version": b"ok"})
    git(repo, "tag", "v4.3")
    append(repo, b"unrelated", {"unrelated": b"bad"})
    git(repo, "tag", "extra")
    for ref in ("refs/stash", "refs/original/experiment", "refs/heads/extra"):
        git(repo, "update-ref", ref, "HEAD")
    git(repo, "remote", "add", "origin", "https://example.invalid/linsh63")
    before = git(repo, "show-ref")
    target = tmp_path / "candidate"
    run = subprocess.check_output([sys.executable, exporter.__file__, "--source", str(repo),
                                   "--target", str(target), "--filter-repo", TOOL])
    report = json.loads(run)
    assert report["after"]["commits"] == 3
    assert report["before"]["main_commits"] == report["after"]["main_commits"] == 2
    assert git(repo, "show-ref") == before
    assert (repo / sibling).read_bytes() == HOME + b"keep"
    assert (target / sibling).read_bytes() == b"<LOCAL_HOME>/keep"
    assert not git(target, "log", "--all", "--", PRUNE[0])
    assert b"unrelated" not in git(target, "rev-list", "--objects", "--all")
    assert b"<LOCAL_HOME>/message" in git(target, "log", "--format=%B")
    fmt = "--format=%an %ae %aI %cn %ce %cI"
    assert git(repo, "log", fmt, BRANCH) == git(target, "log", fmt, "main")
    result = run_audit(target, 0)
    assert result["tags"] == ["v0.1.0", "v4.3"]
    assert result["authors"][OWNER.decode()] == 2


def test_history_and_worktree(repo):
    assert not run_audit(repo, 0)["findings"]
    append(repo, HOME + b"note", {"old/.env": b"# Hello", "large": b"x" * (audit.LIMIT + 1),
                                  "key": b"sk-" + b"9a" * 18})
    append(repo, b"clean", {"large": b"", "key": b""})
    git(repo, "tag", "extra")
    git(repo, "remote", "add", "origin", "https://example.invalid/linsh63")
    git(repo, "update-ref", "refs/stash", "HEAD")
    (repo / "ignored").write_bytes(b"-----BEGIN " + b"PRIVATE KEY-----\n" + b"192." + b"168.1.2")
    (repo / "docs").mkdir()
    (repo / "docs/example.md").write_text("[bad](missing.md) [ok](../README.md#hello)")
    result = run_audit(repo, 1)
    assert result["top_blobs"][0]["path"] == "large"
    findings = result["findings"]
    assert {i["kind"] for i in findings} == {
        "remote", "unexpected_ref", "private_file", "large_blob", "token", "home",
        "internal_ip", "private_key", "broken_link"}
    assert sum(i["kind"] == "unexpected_ref" for i in findings) == 2
    assert sum(i["kind"] == "broken_link" for i in findings) == 1
    assert "9a" * 18 not in json.dumps(result)


def test_missing_identity_and_unsafe_refs(repo):
    # Point a separate root at main, so the original owner is unreachable.
    git(repo, "fast-import", "--quiet", "--force",
        data=record(b"other", {f: b"# Hello" for f in audit.CORE}, b"Other <other@example.org>"))
    git(repo, "update-ref", "refs/original/old", "HEAD")
    git(repo, "branch", "experiment")
    result = run_audit(repo, 1)
    assert {i["location"] for i in result["findings"]} == {
        "authors", "committers", "refs/original/old", "refs/heads/experiment"}


def test_local_and_internal_addresses():
    findings = []
    audit.inspect(b"127.0.0.1 ::1 0.0.0.0 172.32.0.1", "local", findings)
    assert not findings
    for ip in (b"10." + b"0.0.1", b"172." + b"31.1.2", b"fd12" + b"::1"):
        audit.inspect(ip, "private", findings)
    assert [f["kind"] for f in findings] == ["internal_ip"] * 3


def test_links_after_pruning():
    docs = [ROOT / name for name in audit.CORE] + list((ROOT / "docs").rglob("*.md"))
    findings = []
    audit.links(ROOT, docs, findings)
    excluded = {ROOT / p for p in PRUNE}
    audit.links(ROOT, [p for p in docs if p not in excluded], findings, excluded=excluded)
    assert not findings


def test_exact_docs_paths():
    for path in ("docs/a.md", "docs/interview/example.md", "docs/experiments/s/report.json"):
        assert exporter.valid_path(path)
    for path in ("docs/../a.md", "docs/a..b.md", "docs/*.md", "docs/a?.md", "docs/[ab].md",
                 "src/a.md", "/docs/a.md", "docs//a.md", "docs/test.json"):
        assert not exporter.valid_path(path)


HOMES = [b"/Users/" + b"linsh/", b"/home/" + b"alice/",
         b"C:\\Users\\" + b"Test User\\", b"d:/Users/" + b"apple/",
         b"D:\\\\Users\\\\" + b"bob\\\\"]


def with_private_history(repo, home):
    append(repo, home + b"message", {"history": b"\x00" + home + b"old", PRUNE[-1]: b"private"})
    append(repo, b"clean", {"history": b"clean", "latest": home + b"now"})
    git(repo, "read-tree", "-m", "-u", "HEAD")
    git(repo, "-c", "user.name=Tester", "-c", "user.email=example@example.org",
        "tag", "-a", "v4.3", "-m", (home + b"tag").decode())


@pytest.mark.parametrize("home", HOMES)
def test_home_locations(repo, home):
    with_private_history(repo, home)
    locations = [f["location"] for f in audit.audit(repo)["findings"] if f["kind"] == "home"]
    assert "latest" in locations
    assert any(loc.startswith("blob ") and loc.endswith(" history") for loc in locations)
    assert any(loc.startswith("commit ") for loc in locations)
    assert any(loc.startswith("tag ") for loc in locations)


def test_home_refs_and_placeholders(repo):
    ref = "refs/tags/home/" + "alice/file"
    git(repo, "update-ref", ref, "HEAD")
    assert dict(kind="home", location=ref) in audit.audit(repo)["findings"]
    findings = []
    audit.inspect(b"<LOCAL_HOME>/ /Users/<user>/ /home/<name>/ C:\\Users\\<user>\\", "examples", findings)
    urls = b"https://github.com/users/foo/bar https://example.com/home/page/test /api/users/123/"
    audit.inspect(urls, "url_probe", findings)
    assert not findings
    assert audit.PATTERNS["home"].sub(b"<LOCAL_HOME>/", urls) == urls
    for home in HOMES:
        for prefix in (b"", b"\n", b" ", b"\t", b'"', b"'", b"=", b"\x00"):
            probe = prefix + home + b"file"
            assert audit.PATTERNS["home"].sub(b"<LOCAL_HOME>/", probe) == prefix + b"<LOCAL_HOME>/file"


@pytest.mark.skipif(not TOOL, reason="Set GIT_FILTER_REPO to a git-filter-repo executable")
def test_cross_platform_export(repo, tmp_path):
    with_private_history(repo, b" ".join(h + b"test" for h in HOMES) + b" ")
    target = tmp_path / "clean"
    exporter.export(repo, target, Path(TOOL), "main")
    expected = b"<LOCAL_HOME>/test " * len(HOMES)
    assert git(target, "show", "HEAD~1:history") == b"\x00" + expected + b"old"
    assert git(target, "show", "HEAD:latest") == expected + b"now"
    assert expected + b"message" in git(target, "log", "--format=%B")
    assert expected + b"tag" in git(target, "cat-file", "tag", "v4.3")
    assert not git(target, "log", "--all", "--", PRUNE[-1])
    assert not audit.audit(target)["findings"]
