from __future__ import annotations

import hashlib
import json
import os
import re
import socket
import threading
import time
import uuid
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterable, Iterator

from .models import ResearchProject, dataclass_to_dict, project_paths

_LOCK_DEPTHS: dict[tuple[Path, int], int] = {}
_BUNDLE_LOCK = ".bundle-write.lock"
_LOCK_IO = threading.Lock()
_HOST_ID = hashlib.sha256(socket.gethostname().encode()).hexdigest()[:16]


def ensure_project_dirs(root: str | Path) -> dict[str, Path]:
    paths = project_paths(root)
    paths["root"].mkdir(parents=True, exist_ok=True)
    paths["videos"].mkdir(parents=True, exist_ok=True)
    paths["transcripts"].mkdir(parents=True, exist_ok=True)
    paths["notes"].mkdir(parents=True, exist_ok=True)
    return paths


def write_json(path: Path, data: object) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(data, ensure_ascii=False, indent=2)
    write_text_atomic(path, payload)


def _discard_abandoned_temps(path: Path) -> None:
    """Only reap this target's private staging files whose process has exited."""
    prefix = f".{path.name}."
    with os.scandir(path.parent) as entries:
        for entry in entries:
            if not entry.name.startswith(prefix):
                continue
            match = re.fullmatch(r"([1-9][0-9]{0,9})\.(?:[0-9]{19}|[a-f0-9]{32})\.tmp", entry.name[len(prefix):])
            if not match or not entry.is_file(follow_symlinks=False):
                continue
            pid = int(match[1])
            try:
                if pid <= 0x7FFFFFFF and not _process_is_alive(pid):
                    os.unlink(entry.path)
            except (OSError, ImportError):
                # An open encoder or an unverifiable owner must be left alone.
                continue


@contextmanager
def temporary_sibling(path: Path) -> Iterator[Path]:
    """Stage on the same volume. A retry also recovers after a skipped finally."""

    path.parent.mkdir(parents=True, exist_ok=True)
    _discard_abandoned_temps(path)
    tmp_path = path.with_name(f".{path.name}.{os.getpid()}.{uuid.uuid4().hex}.tmp")
    try:
        yield tmp_path
    finally:
        tmp_path.unlink(missing_ok=True)


def write_text_atomic(path: Path, payload: str, *, encoding: str = "utf-8") -> None:
    """Replace a text artifact atomically so inherited target ACLs cannot block truncation."""

    with temporary_sibling(path) as tmp_path:
        with tmp_path.open("x", encoding=encoding) as stream:
            stream.write(payload)
        replace_file_with_retry(tmp_path, path)


def replace_file_with_retry(source: Path, target: Path, *, attempts: int = 8) -> None:
    total_attempts = max(1, int(attempts))
    for attempt in range(total_attempts):
        try:
            os.replace(source, target)
            return
        except PermissionError:
            if attempt + 1 >= total_attempts:
                raise
            time.sleep(0.025 * (attempt + 1))


_replace_file_with_retry = replace_file_with_retry

def read_json(path: Path) -> object:
    return json.loads(path.read_text(encoding="utf-8"))


def read_json_object_or_empty(path: str | Path) -> dict[str, Any]:
    """Reuse VKP's established optional-object artifact read contract."""

    try:
        value = read_json(Path(path))
    except Exception:  # noqa: BLE001 - optional artifacts fail closed to an empty object.
        return {}
    return value if isinstance(value, dict) else {}


@contextmanager
def bundle_write_lock(
    bundle_dir: str | Path,
    *,
    operation: str = "bundle_write",
    timeout_seconds: float = 0.0,
    lock_name: str = _BUNDLE_LOCK,
    stale_after_seconds: float = 0.0,
) -> Iterator[None]:
    root = Path(bundle_dir).expanduser().resolve()
    root.mkdir(parents=True, exist_ok=True)
    clean_lock_name = str(lock_name or "").strip()
    if not clean_lock_name or Path(clean_lock_name).name != clean_lock_name:
        raise ValueError("lock_name must be a filename without path separators")
    lock_path = root / clean_lock_name
    lock_key = (lock_path.resolve(), threading.get_ident())
    if _LOCK_DEPTHS.get(lock_key, 0) > 0:
        _LOCK_DEPTHS[lock_key] += 1
        try:
            yield
        finally:
            _LOCK_DEPTHS[lock_key] -= 1
        return

    deadline = time.monotonic() + max(0.0, float(timeout_seconds or 0.0))
    lock_id = f"{os.getpid()}:{threading.get_ident()}:{time.time_ns()}"
    payload = {
        "schema": "video_knowledge_pipeline.bundle_write_lock.v1",
        "lock_id": lock_id,
        "operation": str(operation or "bundle_write"),
        "pid": os.getpid(),
        "thread_id": threading.get_ident(),
        "created_at_unix": time.time(),
    }
    while True:
        try:
            if clean_lock_name == _BUNDLE_LOCK:
                # Publish the complete owner record exclusively. No empty lock
                # is visible if the process dies during serialization.
                payload["host_id"] = _HOST_ID
                with _LOCK_IO, temporary_sibling(lock_path) as pending:
                    with pending.open("x", encoding="utf-8") as handle:
                        json.dump(payload, handle, ensure_ascii=False, indent=2)
                    if os.name == "nt":
                        pending.rename(lock_path)  # Unlike replace(), fails if occupied.
                    else:
                        os.link(pending, lock_path)
            else:
                # Named locks (including consent accounting) keep their own
                # exclusive-create and age-based recovery policy.
                fd = os.open(str(lock_path), os.O_CREAT | os.O_EXCL | os.O_WRONLY)
                with os.fdopen(fd, "w", encoding="utf-8") as handle:
                    handle.write(json.dumps(payload, ensure_ascii=False, indent=2))
            break
        except (FileExistsError, PermissionError) as exc:
            if isinstance(exc, PermissionError) and not lock_path.exists():
                if time.monotonic() >= deadline:
                    raise
                time.sleep(0.05)
                continue
            with _LOCK_IO:
                if _remove_stale_lock(lock_path, stale_after_seconds=float(stale_after_seconds or 0.0)):
                    continue
            if time.monotonic() >= deadline:
                raise RuntimeError(f"bundle_write_lock_busy: {lock_path}") from exc
            time.sleep(0.05)

    _LOCK_DEPTHS[lock_key] = 1
    try:
        yield
    finally:
        _LOCK_DEPTHS.pop(lock_key, None)
        with _LOCK_IO:
            _release_owned_lock(lock_path, lock_id=lock_id)


def _remove_stale_lock(lock_path: Path, *, stale_after_seconds: float) -> bool:
    if lock_path.name != _BUNDLE_LOCK:
        return _remove_inactive_owner(lock_path, stale_after_seconds=stale_after_seconds)
    # A stat/unlink pair is not atomic. Two recoveries must never both validate
    # a dead owner and then unlink each other's newly acquired lock. The OS
    # releases the guard even if the recovering process is itself killed.
    try:
        if os.name == "nt":
            flags = os.O_CREAT | os.O_EXCL | os.O_RDWR | os.O_TEMPORARY
            fd = os.open(str(lock_path) + ".reap", flags, 0o600)
        else:
            fd = os.open(lock_path.parent, os.O_RDONLY)
        try:
            if os.name != "nt":
                import fcntl
                fcntl.flock(fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            return _remove_inactive_owner(lock_path, stale_after_seconds=stale_after_seconds)
        finally:
            os.close(fd)
    except OSError:
        return False


def _remove_inactive_owner(lock_path: Path, *, stale_after_seconds: float) -> bool:
    try:
        if lock_path.is_symlink():
            return False
        stat = lock_path.stat()
    except FileNotFoundError:
        return True
    old_enough = stale_after_seconds > 0 and time.time() - stat.st_mtime >= stale_after_seconds
    if lock_path.name != _BUNDLE_LOCK and not old_enough:
        return False
    try:
        payload = json.loads(lock_path.read_text(encoding="utf-8"))
    except (OSError, ValueError, json.JSONDecodeError):
        payload = {}
    try:
        pid = int(payload.get("pid") or 0) if isinstance(payload, dict) else 0
    except (TypeError, ValueError):
        pid = 0
    # Only a complete, local owner record authorizes immediate recovery.
    # Preserve the caller's stale-age policy for legacy/unknown lock formats.
    if isinstance(payload, dict) and payload.get("host_id") and payload["host_id"] != _HOST_ID:
        return False
    local_owner = (
        isinstance(payload, dict)
        and payload.get("schema") == "video_knowledge_pipeline.bundle_write_lock.v1"
        and lock_path.name == _BUNDLE_LOCK
        and payload.get("host_id") == _HOST_ID
        and 0 < pid <= 0x7FFFFFFF
        and re.fullmatch(rf"{pid}:[0-9]+:[0-9]+", str(payload.get("lock_id", "")))
    )
    if not local_owner and not old_enough:
        return False
    if pid > 0x7FFFFFFF or (pid > 0 and _process_is_alive(pid)):
        return False
    try:
        current = lock_path.stat()
        if (not os.path.samestat(stat, current) or current.st_mtime_ns != stat.st_mtime_ns
                or current.st_size != stat.st_size):
            return False
        lock_path.unlink()
        return True
    except FileNotFoundError:
        return True
    except OSError:
        return False


def _process_is_alive(pid: int) -> bool:
    if pid == os.getpid():
        return True
    if os.name == "nt":
        import psutil
        return psutil.pid_exists(pid)
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return False
    return True


def _release_owned_lock(lock_path: Path, *, lock_id: str) -> None:
    for attempt in range(8):
        try:
            # Windows readers can briefly deny delete access. Revalidate
            # ownership on each retry in case another writer took over.
            payload = json.loads(lock_path.read_text(encoding="utf-8"))
            if not isinstance(payload, dict) or payload.get("lock_id") != lock_id:
                return
            lock_path.unlink()
            return
        except PermissionError:
            if attempt == 7:
                raise
            time.sleep(0.025 * (attempt + 1))
        except (FileNotFoundError, ValueError):
            return


def append_jsonl(path: Path, rows: Iterable[object]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def read_jsonl(path: Path) -> list[dict]:
    if not path.exists():
        return []
    rows = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rows.append(json.loads(line))
    return rows


def load_project(root: str | Path) -> ResearchProject:
    paths = project_paths(root)
    data = read_json(paths["project"])
    return ResearchProject(**data)


def save_project(root: str | Path, project: ResearchProject) -> None:
    paths = ensure_project_dirs(root)
    write_json(paths["project"], dataclass_to_dict(project))
