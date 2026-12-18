"""Export committed history to a NEW directory. Run audit_public_candidate.py separately."""
import argparse
import json
import os
from pathlib import Path
import re
import subprocess

if __package__:
    from .audit_public_candidate import HOME, TAGS, environment, git, lines, stats, work_files
else:
    from audit_public_candidate import HOME, TAGS, environment, git, lines, stats, work_files

MANIFEST = Path(__file__).resolve().with_name("public_export_prune_paths.txt")


def valid_path(path):
    return ".." not in path and bool(re.fullmatch(
        r"docs/(?:experiments/(?:[\w-]+/)+[\w.-]+\.json|(?:[\w-]+/)*[\w.-]+\.md)", path))


def snapshot(root):
    result = stats(root, "--all")
    result["main_commits"] = int(git(root, "rev-list", "--count", "refs/heads/main"))
    result["git_bytes"] = sum(p.lstat().st_size for p in work_files(root / ".git"))
    result["worktree_bytes"] = sum(p.lstat().st_size for p in work_files(root))
    return result


def export(source, target, filter_repo, branch):
    source = source.resolve(strict=True)
    if target.is_symlink():
        raise ValueError("Target must be a new directory")
    target = target.resolve()
    if target.exists() or any(parent.exists() and parent.samefile(source) for parent in target.parents):
        raise ValueError("Target must be new and outside source")
    if Path(lines(source, "rev-parse", "--show-toplevel")[0]).resolve() != source:
        raise ValueError("Expected source repository root")
    common = Path(lines(source, "rev-parse", "--path-format=absolute", "--git-common-dir")[0])
    if any(parent.exists() and parent.samefile(common) for parent in target.parents):
        raise ValueError("Target inside source git directory")
    if lines(source, "rev-parse", "--is-shallow-repository") != ["false"]:
        raise ValueError("Shallow source")
    tool = filter_repo.resolve(strict=True)
    if not tool.is_file() or not os.access(tool, os.X_OK):
        raise ValueError("Expected executable git-filter-repo")
    paths = [s for s in MANIFEST.read_text().splitlines() if s and not s.startswith("#")]
    if not paths or not all(valid_path(p) for p in paths):
        raise ValueError("Invalid exact-path manifest")
    head = "refs/heads/" + branch
    git(source, "check-ref-format", head)
    git(source, "show-ref", "--verify", head)
    tags = sorted(TAGS.intersection(lines(source, "tag", "--list")))
    specs = [head + ":refs/heads/main"] + [f"refs/tags/{t}:refs/tags/{t}" for t in tags]
    target.mkdir(parents=True)
    git(target, "init", "-q", "--initial-branch=main", "--template=")
    git(target, "fetch", "--no-tags", "--no-write-fetch-head", "--update-head-ok",
        "--no-recurse-submodules", "--no-auto-maintenance", str(source), *specs)
    git(target, "read-tree", "-m", "-u", "HEAD")
    before = snapshot(target)
    metadata = sorted(lines(target, "log", "--all", "--format=%an <%ae> %aI %cn <%ce> %cI"))
    # Message callbacks apply to both commits and annotated tags. Blob callbacks
    # also see NUL-containing files skipped by filter-repo's --replace-text.
    redact = f"re.sub({HOME!r}, b'<LOCAL_HOME>/', {{}})"
    subprocess.run([str(tool), "--force", "--paths-from-file", str(MANIFEST), "--invert-paths",
                    "--blob-callback", "blob.data = " + redact.format("blob.data"),
                    "--message-callback", "return " + redact.format("message"),
                    "--prune-empty", "never", "--prune-degenerate", "never"],
                   cwd=target, env=environment(), check=True, stdout=subprocess.DEVNULL)
    git(target, "gc", "--prune=now", "--aggressive")
    after = snapshot(target)
    expected = {"refs/heads/main", *(f"refs/tags/{t}" for t in tags)}
    if set(lines(target, "for-each-ref", "--format=%(refname)")) != expected or lines(target, "remote"):
        raise ValueError("Unexpected exported refs or remote")
    if metadata != sorted(lines(target, "log", "--all", "--format=%an <%ae> %aI %cn <%ce> %cI")):
        raise ValueError("Author, committer or timestamps changed")
    if any(before[k] != after[k] for k in ("authors", "committers", "commits", "main_commits")):
        raise ValueError("History metadata changed")
    return dict(before=before, after=after)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for option in ("--source", "--target", "--filter-repo"):
        parser.add_argument(option, type=Path, required=True)
    parser.add_argument("--branch", default="feature/github-flagship")
    print(json.dumps(export(**vars(parser.parse_args())), indent=2))
