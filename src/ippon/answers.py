"""Keep recent answers to identical requests.

The key includes the rendered prompts, questions, state, roles, media digests and settings that affect the result.
A PDF's layout can change the boxes in an answer even when the model sees the same text. The chunk and strategy
matter because they can round differently.

Requests answered in rounds bypass this cache, as do spoken questions whose answers would retain the recording.
The cache clears when the model changes compute precision or unloads. Use `answer_cache=0` or `--answer-cache 0`
to disable it, or `Decider.uncached()` to bypass it during a warm-up, benchmark or check.
"""

from __future__ import annotations

import copy
import hashlib
from collections import OrderedDict
from typing import TYPE_CHECKING

from .options import Strategy

if TYPE_CHECKING:  # MLX-free at run time: the command line reads DEFAULT_SIZE for its help
    from .adapter import Rendering
    from .schema import Result

DEFAULT_SIZE = 1024  # requests kept; an entry is a few kilobytes


class Answers:
    """The last `size` requests' results, by `key`, the oldest dropped first."""

    def __init__(self, size: int = DEFAULT_SIZE) -> None:
        if size <= 0:
            raise ValueError("keep at least one answer, or none at all (no Answers)")
        self.size = size
        self._kept: OrderedDict[bytes, Result] = OrderedDict()

    @staticmethod
    def key(rendering: Rendering, chunk: int, strategy: Strategy) -> bytes | None:
        """What identifies a rendered request's answer read in chunks of `chunk` tokens by `strategy`, or None for one
        that is not kept: answered in rounds, or asking a spoken question."""
        request = rendering.request
        if rendering.round is not None or any(q.spoken for q in request.questions):
            return None
        what = repr(
            (
                rendering.prompts,
                [(m.kind, m.sha256) for group in (request.images, request.audio, request.videos) for m in group],
                request.questions,
                request.roles,
                request.state,
                request.model,
                request.unsure_below,
                rendering.cuts,
                chunk,
                strategy,
            )
        )
        return hashlib.blake2b(what.encode(), digest_size=16).digest()

    def get(self, key: bytes | None) -> Result | None:
        """A copy of the kept result, so a caller changing its response leaves the kept one as it was."""
        if key is None or key not in self._kept:
            return None
        self._kept.move_to_end(key)
        return copy.deepcopy(self._kept[key])

    def put(self, key: bytes | None, result: Result) -> None:
        if key is None:
            return
        self._kept[key] = copy.deepcopy(result)
        self._kept.move_to_end(key)
        while len(self._kept) > self.size:
            self._kept.popitem(last=False)

    def clear(self) -> None:
        self._kept.clear()
