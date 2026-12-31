"""Observer-only publication under the existing exclusive .observer.lock.

Fixed file names point through one relative symlink. A rename of that symlink
commits the whole issue. Only the active slot may finish its pending append to
the public history. Even an old reader never sees an unissued forecast there.
The two slots bound storage and require no directory enumeration.
"""
from hashlib import sha256
import json
import os
import stat


_FILES = ('STATUS.md', 'index.html', 'latest.json', 'accuracy.json', 'cache.json', 'health.json')
VIEWS = _FILES[:-1]
_CURRENT = '.eta-current'
_SLOTS = ('.eta-a', '.eta-b')
_PENDING = 'forecast.pending'
_ISSUED = 'forecast.issued'
_LIMIT = 2 << 20


def _json(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(',', ':'), allow_nan=False)


def _regular(path):
    try:
        info = path.lstat()
    except FileNotFoundError:
        return False
    if not stat.S_ISREG(info.st_mode) or info.st_nlink != 1:
        raise ValueError('Unexpected observer file')
    return True


def _read(path):
    if not _regular(path):
        return None
    with path.open('rb') as f:
        limit = _LIMIT + (path.name in (_PENDING, _ISSUED))
        data = f.read(limit + 1)
    if len(data) > limit:
        raise ValueError('Oversized observer file')
    return data


def _directory(path):
    if not stat.S_ISDIR(path.lstat().st_mode):
        raise ValueError('Unexpected observer directory')
    return path


def _sync(directory):
    fd = os.open(directory, os.O_RDONLY | os.O_DIRECTORY | os.O_NOFOLLOW)
    try:
        os.fsync(fd)
    finally:
        os.close(fd)


def _write(path, data):
    if len(data) > _LIMIT:
        raise ValueError('Oversized observer file')
    tmp = path.parent / '.eta-write'
    tmp.unlink(missing_ok=True)
    with tmp.open('xb') as f:
        f.write(data)
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


def replace(path, text):
    """Replace a standalone observer file, never opening its old target."""
    _directory(path.parent)
    _regular(path)
    _write(path, text.encode())
    _sync(path.parent)


def append(path, row):
    """Append a complete row once, delimiting any interrupted last line.

    The pending row is replayed only under the writer lock and before any
    subsequent issue. An exact tail match handles a crash after the write,
    including a lost fsync or a failure clearing the pending marker.
    """
    record = (_json(row) + '\n').encode()
    _directory(path.parent)
    _regular(path)
    fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_CREAT | os.O_NOFOLLOW, 0o600)
    with os.fdopen(fd, 'a+b') as f:
        end = f.seek(0, 2)
        f.seek(max(0, end - len(record) - 1))
        tail = f.read(len(record) + 1)
        if tail and not tail.endswith(b'\n'):
            f.write(b'\t#interrupted\n')
        if tail not in (record, b'\n' + record):
            f.write(record)
        f.flush()
        os.fsync(fd)
    _sync(path.parent)


def _active(out):
    _directory(out)
    try:
        target = os.readlink(out / _CURRENT)
    except FileNotFoundError:
        return None
    if target not in _SLOTS:
        raise ValueError('Unexpected publication target')
    return _directory(out / target)


def resolve(path):
    """Permit only our precise public aliases, never an input symlink."""
    out = path.parent
    if (path.is_relative_to('/input') or path.name not in _FILES or
            os.readlink(path) != f'{_CURRENT}/{path.name}'):
        raise ValueError('Unexpected observer link')
    current = _active(out)
    if current is None:
        raise ValueError('Missing active publication')
    _regular(current / path.name)
    return current / path.name


def require_active(out):
    """A real scheduled tick must find an already converted output tree."""
    if _active(out) is None or not all((out / name).is_symlink() for name in _FILES):
        raise ValueError('Use the approved observer handoff')
    for name in _FILES:
        resolve(out / name)


def inspect_layout(out, source):
    """Check sources without creating a lock, adopting files or replaying a log."""
    if source not in ('legacy', 'current', 'repair', 'adopt'):
        raise ValueError('Unexpected observer source')
    current = _active(out)
    if source == 'legacy' and current is not None:
        raise ValueError('Already converted')
    if source == 'current':
        require_active(out)
    if current is not None:
        _verify(current)
    for name in _FILES:
        path = out / name
        if path.is_symlink():
            path = resolve(path)
        data = _read(path)
        if not data or (current and data != _read(current / name)):
            raise ValueError('Missing or inconsistent observer file')
    for name in ('forecast.jsonl', 'capacity-samples.jsonl'):
        if not _regular(out / name):
            raise ValueError('Missing observer history')
    if source in ('legacy', 'adopt') and current is None:
        for slot in _SLOTS:
            path = out / slot
            if path.exists() or path.is_symlink():
                _directory(path)
    return current


def _link(path, target):
    tmp = path.parent / '.eta-link'
    tmp.unlink(missing_ok=True)
    tmp.symlink_to(target)
    tmp.replace(path)


def _switch(out, slot):
    _verify(slot, prepared=True)
    _sync(slot)
    _sync(out)
    _link(out / _CURRENT, slot.name)
    _sync(out)


def _hashes(files):
    return {name: sha256(data).hexdigest() if data is not None else None
            for name, data in files.items()}


def _verify(slot, prepared=False):
    manifest = json.loads(_read(slot / 'manifest.json'))
    files = {name: _read(slot / name) for name in _FILES}
    hashes = _hashes(files)
    if not prepared and hashes['health.json'] != manifest['sha256']['health.json']:
        # Only a stale notification may change after the switch.
        if json.loads(files['health.json'])['state'] != 'stale':
            raise ValueError('Unexpected observer health')
        hashes['health.json'] = manifest['sha256']['health.json']
    if manifest['sha256'] != hashes:
        raise ValueError('Damaged observer generation')
    if manifest['issue_id'] is None:  # byte-for-byte legacy baseline
        if _regular(slot / _PENDING) or _regular(slot / _ISSUED):
            raise ValueError('Unexpected legacy journal')
        return
    row = json.loads(files['latest.json'])
    health = json.loads(files['health.json'])
    if (row['issue_id'] != manifest['issue_id'] or
            any(health[k] != v for k, v in _last_success(row).items())):
        raise ValueError('Inconsistent issue health')
    pending = _read(slot / _PENDING)
    issued = _read(slot / _ISSUED)
    if (pending is None) == (issued is None) or (pending or issued) != files['latest.json'] + b'\n':
        raise ValueError('Inconsistent issue journal')


def _stage(slot, files, issue=None):
    slot.mkdir(mode=0o700, exist_ok=True)
    _directory(slot)
    # An interrupted, inactive preparation was never issued.
    for name in (_PENDING, _ISSUED):
        (slot / name).unlink(missing_ok=True)
    for name, data in files.items():
        if data is None:
            (slot / name).unlink(missing_ok=True)
        else:
            _write(slot / name, data)
    manifest = _json(dict(issue_id=issue, sha256=_hashes(files))).encode()
    _write(slot / 'manifest.json', manifest)
    if _read(slot / 'manifest.json') != manifest:
        raise ValueError('Damaged publication metadata')


def _finish(out, current):
    pending = current / _PENDING
    record = _read(pending)
    if record is not None:
        # Durability of the publication pointer must precede history exposure,
        # even after a crash between the rename and its directory fsync.
        _sync(out)
        append(out / 'forecast.jsonl', json.loads(record))
        pending.replace(current / _ISSUED)
        _sync(current)


def _aliases(out, current):
    changed = False
    for name in _FILES:
        public = out / name
        if public.is_symlink():
            resolve(public)
        else:
            # During migration and rollback ordinary copies are identical.
            if _read(public) != _read(current / name):
                raise ValueError('Inconsistent publication alias')
            _link(public, f'{_CURRENT}/{name}')
            changed = True
    if changed:
        _sync(out)


def recover(out):
    """Finish an interrupted conversion or committed history append."""
    current = _active(out)
    if current is None:
        return
    _verify(current)
    _aliases(out, current)
    _finish(out, current)


def migrate(out):
    """Adopt the old ordinary files byte-for-byte, even for a cache-only seed."""
    if _active(out) is None:
        slot = out / _SLOTS[0]
        _stage(slot, {name: _read(out / name) for name in _FILES})
        _switch(out, slot)
    recover(out)


def rollback(out):
    """Materialize ordinary files for 3.1.3. Safe to restart after interruption."""
    recover(out)
    current = _active(out)
    if current is None:
        return
    for name in _FILES:
        data = _read(current / name)
        if data is None:
            (out / name).unlink()
        else:
            _write(out / name, data)
    _sync(out)
    (out / _CURRENT).unlink()
    _sync(out)


def _last_success(row):
    return dict(issue_id=row.get('issue_id'), last_success_at=row.get('issued_at', row.get('at')))


def stale(out, now, reason):
    """Keep the last issue visible and date the failed attempt separately."""
    current = _active(out) or out
    if current != out:
        # A failure during alias installation can leave ordinary files.
        # Reconcile them before changing any target in the active slot.
        _aliases(out, current)
    latest = _read(current / 'latest.json')
    last = _last_success(json.loads(latest) if latest is not None else {})
    replace(current / 'health.json', _json(dict(at=now, state='stale', reason=reason, **last)))


def publish(out, row, md, html, scores, cache, health):
    issue = row['issue_id']
    if not issue or issue not in md or issue not in html:
        raise ValueError('Missing issue identifier')
    migrate(out)
    current = _active(out)
    latest = _read(current / 'latest.json')
    if latest and json.loads(latest).get('issue_id') == issue:
        return
    _regular(out / 'forecast.jsonl')
    slot = out / (_SLOTS[1] if current.name == _SLOTS[0] else _SLOTS[0])
    bodies = (md, html, _json(row), _json(dict(scores, issue_id=issue)),
              _json(dict(cache, issue_id=issue)), _json(dict(health, **_last_success(row))))
    _stage(slot, {name: body.encode() for name, body in zip(_FILES, bodies, strict=True)}, issue)
    append(slot / _PENDING, row)
    _switch(out, slot)
    _finish(out, slot)
