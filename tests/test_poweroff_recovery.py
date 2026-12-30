"""Process death must not publish unfinished files or steal a live writer."""
from __future__ import annotations

import json
import os
from pathlib import Path
import subprocess
import sys

import pytest

from video_knowledge_pipeline import audio_chunk_manifest as audio
from video_knowledge_pipeline import storage


def test_recover_killed_bundle_writer_without_stealing_a_live_lock(tmp_path):
    # Wait on a pipe so the parent, not an exception or an exit hook, causes the crash.
    source = """
from pathlib import Path
import sys
from video_knowledge_pipeline.storage import bundle_write_lock
with bundle_write_lock(Path(sys.argv[1])):
    print('locked', flush=True)
    sys.stdin.read()
"""
    child = subprocess.Popen([sys.executable, '-B', '-c', source, str(tmp_path)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b'locked'
        with pytest.raises(RuntimeError, match='bundle_write_lock_busy'):
            with storage.bundle_write_lock(tmp_path):
                pytest.fail('stole a live lock')
    finally:
        child.kill()
        child.wait(timeout=10)
        child.stdin.close()
        child.stdout.close()
    path = tmp_path / '.bundle-write.lock'
    assert json.loads(path.read_text(encoding='utf-8'))['pid'] == child.pid
    with storage.bundle_write_lock(tmp_path):
        assert json.loads(path.read_text(encoding='utf-8'))['pid'] == os.getpid()
    assert not path.exists()


def test_dead_writer_during_lock_creation_never_publishes_a_torn_owner(tmp_path):
    source = """
from pathlib import Path
import sys
from video_knowledge_pipeline import storage
def write_half(value, handle, **kwargs):
    handle.write('{')
    handle.flush()
    print('half', flush=True)
    sys.stdin.read()
storage.json.dump = write_half
with storage.bundle_write_lock(Path(sys.argv[1])):
    raise AssertionError('unexpected acquisition')
"""
    child = subprocess.Popen([sys.executable, '-B', '-c', source, str(tmp_path)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b'half'
    finally:
        child.kill()
        child.wait(timeout=10)
        child.stdin.close()
        child.stdout.close()
    assert not (tmp_path / '.bundle-write.lock').exists()
    assert len(list(tmp_path.glob('*.tmp'))) == 1
    with storage.bundle_write_lock(tmp_path):
        assert not list(tmp_path.glob('*.tmp'))
    assert not list(tmp_path.iterdir())


def test_other_host_and_unknown_lock_stay_busy(tmp_path, monkeypatch):
    lock = tmp_path / '.bundle-write.lock'
    monkeypatch.setattr(storage, '_process_is_alive', lambda pid: False)
    with storage.bundle_write_lock(tmp_path):
        owner = storage.read_json(lock)
    for value in ({**owner, 'host_id': 'other-host'}, {'pid': 777}):
        storage.write_json(lock, value)
        with pytest.raises(RuntimeError, match='bundle_write_lock_busy'):
            with storage.bundle_write_lock(tmp_path):
                pytest.fail('unverified lock owner')
        assert storage.read_json(lock) == value


def test_transient_reader_cannot_strand_the_owners_lock(tmp_path, monkeypatch):
    lock = tmp_path / '.bundle-write.lock'
    unlink = Path.unlink
    blocked = []

    def transient(path, *args, **kwargs):
        if path == lock and not blocked:
            blocked.append(path)
            raise PermissionError('sharing violation')
        return unlink(path, *args, **kwargs)

    monkeypatch.setattr(Path, 'unlink', transient)
    with storage.bundle_write_lock(tmp_path):
        assert lock.exists()
    assert blocked and not lock.exists()


def test_retry_prunes_only_owned_dead_writer_temps(tmp_path, monkeypatch):
    target = tmp_path / 'a[0].json'
    stale = tmp_path / '.a[0].json.321.1234567890123456789.tmp'
    keep = [tmp_path / name for name in ('.a0.json.321.1234567890123456789.tmp',
            '.a[0].json.333.1234567890123456789.tmp', '.a[0].json.other.tmp', 'else.tmp')]
    for path in [stale, *keep]:
        path.write_bytes(b'{')
    monkeypatch.setattr(storage, '_process_is_alive', lambda pid: pid != 321)
    storage.write_json(target, {'finished': True})
    assert not stale.exists()
    assert all(path.read_bytes() == b'{' for path in keep)
    assert storage.read_json(target) == {'finished': True}


def test_failed_extraction_never_exposes_partial_audio(tmp_path, monkeypatch):
    media = tmp_path / 'video.mkv'
    media.write_bytes(b'input')
    previous = tmp_path / 'chunk-0000.wav'
    previous.write_bytes(b'complete')

    def interrupt(command, **kwargs):
        Path(command[-1]).write_bytes(b'RIFF')
        return subprocess.CompletedProcess(command, 1, '', 'aborted')

    monkeypatch.setattr(audio.subprocess, 'run', interrupt)
    with pytest.raises(RuntimeError, match='audio_chunk_window_extraction_failed'):
        audio.extract_audio_chunk_window(media, tmp_path, index=0, start_seconds=0,
                                         end_seconds=300, ffmpeg_path='ffmpeg')
    assert previous.read_bytes() == b'complete'
    assert set(tmp_path.iterdir()) == {media, previous}


@pytest.mark.parametrize('kill_reaper', [False, True])
def test_simultaneous_recovery_cannot_remove_a_successor(tmp_path, kill_reaper):
    # Pause the first reaper between validating the dead owner and unlinking
    # it. A second process must not acquire a lock the first can still erase.
    lock = tmp_path / '.bundle-write.lock'
    with storage.bundle_write_lock(tmp_path):
        payload = storage.read_json(lock)
    source = """
from pathlib import Path
import sys
from video_knowledge_pipeline import storage
root = Path(sys.argv[1])
old = root / '.bundle-write.lock'
unlink = Path.unlink
def paused(path, *a, **kw):
    if path == old and not getattr(paused, 'seen', False):
        paused.seen = True
        print('validated', flush=True)
        sys.stdin.buffer.read(1)
    return unlink(path, *a, **kw)
Path.unlink = paused
with storage.bundle_write_lock(root):
    print('acquired', flush=True)
"""
    # Use the PID of an exited real process on the same host.
    owner = subprocess.Popen([sys.executable, '-B', '-c', 'pass'])
    assert owner.wait(timeout=10) == 0
    payload.update(pid=owner.pid, lock_id=f'{owner.pid}:1:2')
    storage.write_json(lock, payload)
    child = subprocess.Popen([sys.executable, '-B', '-c', source, str(tmp_path)],
                             stdin=subprocess.PIPE, stdout=subprocess.PIPE)
    try:
        assert child.stdout.readline().strip() == b'validated'
        with pytest.raises(RuntimeError, match='bundle_write_lock_busy'):
            with storage.bundle_write_lock(tmp_path):
                pytest.fail('a second reaper took the lock during stale removal')
        if kill_reaper:
            child.kill()
            assert child.wait(timeout=10) != 0
            with storage.bundle_write_lock(tmp_path):
                assert storage.read_json(lock)['pid'] == os.getpid()
        else:
            out, _ = child.communicate(input=b'x', timeout=10)
            assert child.returncode == 0 and out.strip() == b'acquired'
    finally:
        if child.poll() is None:
            child.kill()
            child.wait(timeout=10)
        child.stdin.close()
        child.stdout.close()
    assert not list(tmp_path.iterdir())
