"""Kept prefixes on disk, so that a state read before a restart, or pushed out of memory by other states, is not
read again.

The store (`prefixes.py`) writes a prefix to a file of its own when it drops the prefix for room, and writes every
prefix it still keeps when its model closes: a server stopping or unloading it, a command finishing. A request whose
prefix a file gives more of than any kept prefix reads that file back into the store and resumes from it as from a
prefix kept in memory, with the same keys, values, recurrent states and rows, bit for bit.

Only a prefix of at least MIN_TOKENS tokens is written, and a file is read only to resume at least that many: a shorter
prefix costs little to read again (about 0.1 s on an M5 Pro), not worth a file for every short state. A prefix that
holds an image or a clip stays in memory only, since its placeholders are this process's own. The files are in
one folder per fingerprint (`fingerprint`): ippon's version and code, MLX, the build read, its precision, the chip and
kernels, and the load options that change a reading, so a model reads only a file it would have computed the same. All
the folders together hold at most `budget` bytes (DISK_BUDGET, and at most a quarter of the disk's free space when the
store starts), the least recently used files deleted first, so an older ippon's files go before the current one's.

A file holds its prefix's tokens, so the text they were read from can be decoded from it: it is readable by its
owner only, and `ippon remove all` deletes the folder.
"""

from __future__ import annotations

import contextlib
import functools
import hashlib
import json
import os
import shutil
import struct
import time
import uuid
from collections import Counter
from dataclasses import dataclass
from importlib.metadata import version
from pathlib import Path
from typing import Any, cast

import mlx.core as mx
import numpy as np

from . import __version__
from .arch.cache import Checkpoint, Keys, Recurrent
from .prefixes import _Entry
from .storage import PREFIXES, cache_dir, locked

MIN_TOKENS = 1024
DISK_BUDGET = 16 << 30
FORMAT = 2  # the files' layout: raised when it changes, which changes every fingerprint
SUFFIX = ".safetensors"
PART = ".part"  # a file being written, renamed to its name once whole
MAX_HEADER = 64 << 20  # bytes of a file's header at most: a larger one is not ippon's
STALE_S = 3600.0  # seconds after which a file still being written was left by a process that stopped


@functools.cache
def code() -> str:
    """A hash of ippon's own code, its .py and .metal files by name, size and time changed: a change to any of them
    can change what a model computes, so a file made by other code is never read. An edit or a new install changes
    the times (hashing the files' bytes took 28 ms a load, M5 Pro, against 4)."""
    root = Path(__file__).parent
    files = sorted(p for p in root.rglob("*") if p.suffix in (".py", ".metal"))
    stamps = [(p.relative_to(root).as_posix(), (s := p.stat()).st_size, s.st_mtime_ns) for p in files]
    return hashlib.sha256(json.dumps(stamps).encode()).hexdigest()


def fingerprint(**parts: Any) -> str:
    """The folder of the files a model made with `parts` (its build, precision, chip, kernels and options) writes
    and reads, with ippon's version and code and MLX's version: everything its numbers depend on."""
    named = {"format": FORMAT, "ippon": __version__, "code": code(), "mlx": version("mlx"), **parts}
    return hashlib.sha256(json.dumps(named, sort_keys=True, default=str).encode()).hexdigest()[:32]


def stamp(path: Path) -> list[tuple[str, int, int]]:
    """A model's files (a folder's, or one file) by name, size and time changed: a model loaded by its path, not a
    Hub commit, may be converted again in place, which its files' stamps show."""
    files = [path] if path.is_file() else [p for p in path.iterdir() if p.is_file()]
    return sorted((p.name, (s := p.stat()).st_size, s.st_mtime_ns) for p in files)


@dataclass(eq=False)
class Record:
    """A prefix on disk, as much as finding it takes: its file, length, marks and the hashes of the tokens before
    them, and whether it holds rows; its tokens read from the file once it is a candidate."""

    path: Path
    length: int
    marks: frozenset[int]
    hashes: dict[int, int]
    rows: bool
    tokens_read: np.ndarray | None = None

    def tokens(self) -> np.ndarray:
        if self.tokens_read is None:
            header, start = _header(self.path)
            begin, end = header["tokens"]["data_offsets"]
            with self.path.open("rb") as f:
                f.seek(start + begin)
                self.tokens_read = np.frombuffer(f.read(end - begin), dtype=np.int64)
        return self.tokens_read


def _header(path: Path) -> tuple[dict[str, Any], int]:
    """A safetensors file's header and where its data starts."""
    with path.open("rb") as f:
        (n,) = struct.unpack("<Q", f.read(8))
        if n > MAX_HEADER:
            raise ValueError(f"{path}: a header of {n:,} bytes")
        return json.loads(f.read(n)), 8 + n


def _record(path: Path) -> Record:
    info = json.loads(_header(path)[0]["__metadata__"]["ippon"])
    hashes = {int(m): int(h) for m, h in info["hashes"].items()}
    return Record(path, int(info["length"]), frozenset(int(m) for m in info["marks"]), hashes, bool(info["rows"]))


class Shelf:
    """The files of one fingerprint's kept prefixes, found as the store finds its own (by a mark and the hash of the
    tokens before it), within a budget all fingerprints' folders share."""

    def __init__(
        self, fingerprint: str, budget: int | None = None, min_tokens: int = MIN_TOKENS, root: Path | None = None
    ):
        self.root = (root or cache_dir()) / PREFIXES
        self.folder = self.root / fingerprint
        if budget is None:
            existing = next(p for p in (self.root, *self.root.parents) if p.exists())
            budget = min(DISK_BUDGET, shutil.disk_usage(existing).free // 4)
        self.budget, self.min_tokens = budget, min_tokens
        self._index: dict[tuple[int, int], list[Record]] = {}
        self._positions: Counter[int] = Counter()
        self._records: dict[Path, Record] = {}
        for path in sorted(self.folder.glob("*" + SUFFIX)) if self.folder.is_dir() else ():
            try:
                self._add(_record(path))
            except (OSError, ValueError, KeyError, TypeError):  # not a whole file of ippon's: never read
                path.unlink(missing_ok=True)

    def __len__(self) -> int:
        return len(self._records)

    def _add(self, record: Record) -> None:
        self._records[record.path] = record
        for m, h in record.hashes.items():
            self._index.setdefault((m, h), []).append(record)
            self._positions[m] += 1

    def _forget(self, record: Record) -> None:
        if self._records.pop(record.path, None) is None:
            return
        for m, h in record.hashes.items():
            self._index[(m, h)].remove(record)
            if not self._index[(m, h)]:
                del self._index[(m, h)]
            self._positions[m] -= 1
            if not self._positions[m]:
                del self._positions[m]

    def find(
        self, tokens: np.ndarray, hashes: np.ndarray, above: int, rows: bool = False, whole: bool = False
    ) -> tuple[Record | None, int]:
        """The file that the most of `tokens` (more than `above` and at least `min_tokens` of them) resumes from,
        at one of its marks (with `rows`, one that holds rows; with `whole`, one that is all of `tokens`), and how
        many tokens it gives."""
        lowest = max(above + 1, self.min_tokens)
        for m in sorted((p for p in self._positions if lowest <= p <= len(tokens)), reverse=True):
            for record in list(self._index.get((m, int(hashes[m])), ())):
                if (rows and not record.rows) or (whole and not m == len(tokens) == record.length):
                    continue
                try:
                    same = np.array_equal(record.tokens()[:m], tokens[:m])
                except (OSError, ValueError, KeyError):  # deleted (another process's budget) or not whole
                    self._forget(record)
                    continue
                if same:
                    return record, m
        return None, 0

    def load(self, record: Record) -> _Entry | None:
        """The kept prefix in `record`'s file, read now; None when the file is gone or can't be read."""
        try:
            arrays, metadata = cast(
                tuple[dict[str, mx.array], dict[str, str]], mx.load(str(record.path), return_metadata=True)
            )
            info = json.loads(metadata["ippon"])
            layers = int(info["layers"])
            kv = tuple((arrays[f"k{i}"], arrays[f"v{i}"]) if f"k{i}" in arrays else None for i in range(layers))
            marks: dict[int, Any] = {}
            for at, mark in info["marks"].items():
                recurrent = set(mark["recurrent"])
                states = tuple(
                    Recurrent(arrays.get(f"m{at}s{i}"), arrays.get(f"m{at}w{i}")) if i in recurrent else None
                    for i in range(layers)
                )
                marks[int(at)] = Checkpoint(int(at), states, int(mark["offset"]))
            mx.eval(list(arrays.values()))  # read now, and the file let go
            entry = _Entry(record.tokens(), Keys(int(info["length"]), kv), marks, arrays.get("rows"))
            os.utime(record.path)  # used now: the last the budget deletes
        except (OSError, ValueError, KeyError, TypeError, RuntimeError):  # MLX raises RuntimeError for a bad file
            self._forget(record)
            record.path.unlink(missing_ok=True)
            return None
        entry.hashes = dict(record.hashes)
        entry.minimum_tail = info["minimum_tail"]
        entry.saved = record.path
        return entry

    def save(self, entry: _Entry) -> None:
        """Write `entry` to a file of its own, unless it is shorter than `min_tokens`, larger than the budget, on disk
        already or holding an image's or a clip's placeholders, whose ids are this process's own (arch.common: no
        later process can match them); then delete the least recently used files of
        every fingerprint past the budget. A disk that refuses the file (full) just doesn't keep it."""
        if entry.saved is not None or len(entry.tokens) < self.min_tokens or entry.nbytes > self.budget:
            return
        if (entry.tokens < 0).any():
            return
        if not isinstance(entry.keys, Keys) or not all(isinstance(m, Checkpoint) for m in entry.marks.values()):
            return
        tokens = entry.tokens  # int64: an adapter's identity is in the high bits (runtime.keyed)
        name = hashlib.sha256(tokens.tobytes() + (b"rows" if entry.rows is not None else b"")).hexdigest()[:32]
        path = self.folder / (name + SUFFIX)
        if path.exists():  # an earlier run, or another process, kept the same prefix
            os.utime(path)
            entry.saved = path
            return
        arrays: dict[str, mx.array] = {"tokens": mx.array(tokens, dtype=mx.int64)}
        for i, kv in enumerate(entry.keys.layers):
            if kv is not None:
                arrays[f"k{i}"], arrays[f"v{i}"] = kv
        marks = {}
        for at, checkpoint in entry.marks.items():
            assert isinstance(checkpoint, Checkpoint)
            recurrent = [i for i, r in enumerate(checkpoint.layers) if r is not None]
            for i in recurrent:
                state = checkpoint.layers[i]
                assert state is not None
                if state.state is not None:
                    arrays[f"m{at}s{i}"] = state.state
                if state.window is not None:
                    arrays[f"m{at}w{i}"] = state.window
            marks[str(at)] = {"offset": checkpoint.offset, "recurrent": recurrent}
        if entry.rows is not None:
            arrays["rows"] = entry.rows
        info = {
            "length": entry.keys.length,
            "layers": len(entry.keys.layers),
            "marks": marks,
            "hashes": {str(m): h for m, h in entry.hashes.items()},
            "minimum_tail": entry.minimum_tail,
            "rows": entry.rows is not None,
        }
        part = self.folder / f".{uuid.uuid4().hex}{PART}"
        try:
            self.folder.mkdir(mode=0o700, parents=True, exist_ok=True)
            with os.fdopen(os.open(part, os.O_WRONLY | os.O_CREAT | os.O_EXCL, 0o600), "wb") as out:
                mx.save_safetensors(out, arrays, metadata={"ippon": json.dumps(info)})
                out.flush()
                os.fsync(out.fileno())  # whole on disk before it has its name: a torn file would give wrong answers
            part.replace(path)
        except OSError:
            return
        finally:
            part.unlink(missing_ok=True)
        entry.saved = path
        self._add(Record(path, len(tokens), frozenset(entry.marks), dict(entry.hashes), entry.rows is not None, tokens))
        self._trim()

    def _trim(self) -> None:
        """Delete the least recently used files of every fingerprint's folder past the budget, files a stopped
        process left half written, and the folders left empty (an older ippon's, once its files went)."""
        with locked(self.root / "trim"):
            for part in self.root.glob("*/.*" + PART):
                with contextlib.suppress(FileNotFoundError):
                    if part.stat().st_mtime < time.time() - STALE_S:
                        part.unlink()
            files = []
            for path in self.root.glob("*/*" + SUFFIX):
                try:
                    stat = path.stat()
                except FileNotFoundError:
                    continue
                files.append((stat.st_mtime_ns, stat.st_size, path))
            total = sum(size for _, size, _ in files)
            for _, size, path in sorted(files):
                if total <= self.budget:
                    break
                path.unlink(missing_ok=True)
                total -= size
                if (record := self._records.get(path)) is not None:
                    self._forget(record)
            for folder in self.root.iterdir():
                if folder.is_dir() and folder != self.folder and not any(folder.iterdir()):
                    folder.rmdir()
