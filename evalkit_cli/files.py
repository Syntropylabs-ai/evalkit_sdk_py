from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

GIT_TIMEOUT_S = 10


class MalformedFile(Exception):
    pass


def read_json(path: Path) -> Dict[str, Any]:
    if not path.exists():
        return {}
    text = path.read_text()
    if not text.strip():
        return {}
    try:
        data = json.loads(text)
    except json.JSONDecodeError as exc:
        raise MalformedFile(f"{path} is not valid JSON ({exc.msg} at line {exc.lineno}); fix it before installing") from exc
    if not isinstance(data, dict):
        raise MalformedFile(f"{path} must contain a JSON object")
    return data


def write_atomic(path: Path, text: str, mode: Optional[int] = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", dir=str(path.parent))
    try:
        with os.fdopen(fd, "w") as handle:
            handle.write(text)
        if mode is not None:
            os.chmod(tmp, mode)
        elif path.exists():
            os.chmod(tmp, os.stat(path).st_mode & 0o777)
        os.replace(tmp, path)
    except Exception:
        if os.path.exists(tmp):
            os.unlink(tmp)
        raise


def write_json(path: Path, data: Dict[str, Any], mode: Optional[int] = None) -> None:
    write_atomic(path, json.dumps(data, indent=2, ensure_ascii=False) + "\n", mode=mode)


def file_mode(path: Path) -> Optional[int]:
    try:
        return os.stat(path).st_mode & 0o777
    except OSError:
        return None


def _git(cwd: Path, *args: str) -> Any:
    import subprocess

    return subprocess.run(
        ["git", "-C", str(cwd), *args],
        capture_output=True,
        text=True,
        timeout=GIT_TIMEOUT_S,
        env={**os.environ, "GIT_OPTIONAL_LOCKS": "0"},
    )


def _ignore_pattern(rel: str) -> str:
    escaped = "".join(f"\\{ch}" if ch in "*?[\\" else ch for ch in rel)
    return "/" + escaped


def keep_out_of_git(path: Path, dry_run: bool) -> Optional[str]:
    """Make sure git leaves `path`, a file about to receive the subscription key, out of commits.

    Returns a note for the install output, or None when the file is not inside a git work tree.
    A file git does not ignore yet gets an entry in the repository's own `info/exclude`, which is
    never committed or pushed, so the guarantee does not depend on the team's `.gitignore`.
    Raises RuntimeError when git already tracks the file: no ignore rule keeps a tracked file out
    of the next commit, so the key must not go there.
    """
    # Imported here: the coding hooks load this module on every agent event and never call git.
    import shutil
    import subprocess

    if shutil.which("git") is None:
        return None
    start = path.parent
    while not start.exists() and start != start.parent:
        start = start.parent
    try:
        top_run = _git(start, "rev-parse", "--show-toplevel")
        if top_run.returncode != 0 or not top_run.stdout.strip():
            return None
        top = Path(os.path.realpath(top_run.stdout.strip()))
        rel_path = Path(os.path.realpath(path))
        try:
            rel = rel_path.relative_to(top).as_posix()
        except ValueError:
            return None
        if _git(top, "ls-files", "--error-unmatch", "--", f":(literal){rel}").returncode == 0:
            raise RuntimeError(
                f"git tracks {path}, so the subscription key would go into a commit; "
                f"untrack it first (git rm --cached {rel}) or install with --scope user"
            )
        if _git(top, "check-ignore", "-q", "--", rel).returncode == 0:
            return "git already ignores it"
        exclude_run = _git(top, "rev-parse", "--git-path", "info/exclude")
        if exclude_run.returncode != 0 or not exclude_run.stdout.strip():
            return f"could not find the repository's info/exclude; add {rel} to .gitignore yourself"
        exclude = Path(exclude_run.stdout.strip())
        exclude = exclude if exclude.is_absolute() else top / exclude
    except (OSError, subprocess.SubprocessError):
        return f"could not ask git whether it ignores {path}; make sure it stays out of commits"
    try:
        shown = exclude.relative_to(top).as_posix()
    except ValueError:
        shown = str(exclude)
    pattern = _ignore_pattern(rel)
    if dry_run:
        return f"would add {pattern} to {shown}, so git keeps it out of commits"
    exclude.parent.mkdir(parents=True, exist_ok=True)
    existing = exclude.read_text() if exclude.exists() else ""
    lead = "" if not existing or existing.endswith("\n") else "\n"
    with exclude.open("a") as handle:
        handle.write(f"{lead}# evalkit coding install: this file holds an EvalKit subscription key\n{pattern}\n")
    return f"added {pattern} to {shown}, so git keeps it out of commits"


def set_nested(data: Dict[str, Any], keys: List[str], value: Any) -> None:
    cursor = data
    for key in keys[:-1]:
        nxt = cursor.get(key)
        if not isinstance(nxt, dict):
            nxt = {}
            cursor[key] = nxt
        cursor = nxt
    cursor[keys[-1]] = value


def get_nested(data: Dict[str, Any], keys: List[str]) -> Tuple[bool, Any]:
    cursor: Any = data
    for key in keys:
        if not isinstance(cursor, dict) or key not in cursor:
            return False, None
        cursor = cursor[key]
    return True, cursor


def delete_nested(data: Dict[str, Any], keys: List[str]) -> None:
    parents: List[Dict[str, Any]] = []
    cursor: Any = data
    for key in keys[:-1]:
        if not isinstance(cursor, dict) or key not in cursor:
            return
        parents.append(cursor)
        cursor = cursor[key]
    if isinstance(cursor, dict):
        cursor.pop(keys[-1], None)
    for parent, key in zip(reversed(parents), reversed(keys[:-1])):
        if isinstance(parent.get(key), dict) and not parent[key]:
            del parent[key]


def replace_marker_block(text: str, begin: str, end: str, block: Optional[str]) -> str:
    lines = text.splitlines()
    start = stop = -1
    for index, line in enumerate(lines):
        if line.strip() == begin and start < 0:
            start = index
        elif line.strip() == end and start >= 0:
            stop = index
            break
    if start >= 0 and stop >= 0:
        del lines[start : stop + 1]
        if start > 0 and lines[start - 1].strip() == "" and (start >= len(lines) or lines[start].strip() == ""):
            del lines[start - 1]
    while lines and lines[-1].strip() == "":
        lines.pop()
    if block is not None:
        if lines and lines[-1].strip() != "":
            lines.append("")
        lines.extend([begin, *block.splitlines(), end])
    out = "\n".join(lines)
    return out + "\n" if out else ""


def has_toml_table_outside(text: str, table: str, begin: str, end: str) -> bool:
    inside = False
    for line in text.splitlines():
        stripped = line.strip()
        if stripped == begin:
            inside = True
        elif stripped == end:
            inside = False
        elif not inside and stripped.startswith(f"[{table}]"):
            return True
    return False
