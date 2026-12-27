"""Paged KV cache blocks with optional prefix caching, as a pool of block ids.

The cache is cut into blocks of `block_size` tokens. A sequence owns a block table, a list
of block ids, and its n-th block holds tokens n * block_size to (n + 1) * block_size - 1.
Blocks need not be next to each other in memory, so a sequence grows one block at a time
and no space is lost to a reserved maximum length (the point of PagedAttention).

Prefix caching: a full block gets a key that stands for all the tokens up to and including
it (each key chains the one before). A new sequence whose first blocks have keys already in
the pool reuses those blocks and skips computing them. A block that nobody uses but that
still has a key stays in an LRU list and is evicted only when the pool runs out of other
blocks. nano-vllm does the same with an xxhash chain over token ids
(https://github.com/GeeeekExplorer/nano-vllm/blob/bb823b3e06983d71485a8e1f23715ebd87d98ef8/nanovllm/engine/block_manager.py).
The simulator has no token ids, only segments of identical content, so a key here is a
hash of the segment pieces a block covers.
"""

from __future__ import annotations

from collections import OrderedDict, deque

# A prompt is a list of (segment id, length) pairs. Two segments with the same id hold the
# same tokens. That is all prefix caching needs to know.
Segments = tuple[tuple[str, int], ...]


def block_keys(segments: Segments, block_size: int, n_tokens: int) -> list[int]:
    """Keys of the full blocks within the first `n_tokens` tokens of `segments`.

    Block i's key is a hash of block i - 1's key and of the (segment, from, to) pieces that
    block i covers, so equal keys mean equal content from token 0 up to the end of the block.
    """
    # BEGIN SOLUTION
    keys: list[int] = []
    prev = 0
    pieces: list[tuple[str, int, int]] = []
    filled = 0  # tokens in the block being built
    pos = 0  # tokens consumed so far
    for seg_id, length in segments:
        start = 0
        while start < length and pos < n_tokens:
            take = min(length - start, block_size - filled, n_tokens - pos)
            pieces.append((seg_id, start, start + take))
            start += take
            filled += take
            pos += take
            if filled == block_size:
                prev = hash((prev, tuple(pieces)))
                keys.append(prev)
                pieces, filled = [], 0
    return keys
    # END SOLUTION


class BlockManager:
    """A pool of `num_blocks` blocks of `block_size` tokens.

    Every block is in exactly one of three states: free (no content worth keeping), in use
    by one or more sequences (reference count above zero), or cached (reference count zero,
    but it holds content under a key, and a later sequence can revive it).
    """

    def __init__(self, num_blocks: int, block_size: int = 16, prefix_caching: bool = False):
        self.num_blocks = num_blocks
        self.block_size = block_size
        self.prefix_caching = prefix_caching
        self.refs = [0] * num_blocks
        self.key_of: list[int | None] = [None] * num_blocks
        self.free: deque[int] = deque(range(num_blocks))
        self.cached: OrderedDict[int, None] = OrderedDict()  # unused blocks with a key, LRU first
        self.by_key: dict[int, int] = {}

    @property
    def num_available(self) -> int:
        """Blocks that can be handed out now: free ones and evictable cached ones."""
        return len(self.free) + len(self.cached)

    def match(self, keys: list[int]) -> int:
        """How many of the leading `keys` are in the pool already."""
        if not self.prefix_caching:
            return 0
        n = 0
        for key in keys:
            if key not in self.by_key:
                break
            n += 1
        return n

    def _take(self) -> int:
        if self.free:
            block = self.free.popleft()
        else:
            block, _ = self.cached.popitem(last=False)  # evict the least recently used
            del self.by_key[self.key_of[block]]
            self.key_of[block] = None
        self.refs[block] = 1
        return block

    def allocate(self, n_tokens: int, keys: list[int]) -> tuple[list[int], int] | None:
        """A block table for a sequence of `n_tokens`, or None if the pool is too full.

        `keys` are the keys of the sequence's leading full blocks that may be reused. Returns
        the table and the number of leading blocks that came from the cache.
        """
        # BEGIN SOLUTION
        total = -(-n_tokens // self.block_size)
        hits = min(self.match(keys), total)
        revived = sum(1 for key in keys[:hits] if self.refs[self.by_key[key]] == 0)
        if total - hits + revived > self.num_available:
            return None
        table = []
        for key in keys[:hits]:
            block = self.by_key[key]
            if self.refs[block] == 0:
                del self.cached[block]
            self.refs[block] += 1
            table.append(block)
        table += [self._take() for _ in range(total - hits)]
        return table, hits
        # END SOLUTION

    def append_block(self) -> int | None:
        """One more block for a sequence that has grown past its last one, or None."""
        return self._take() if self.num_available else None

    def register(self, table: list[int], keys: list[int], upto: int) -> None:
        """Give the first `upto` blocks of `table` their keys, once their content is computed.

        A block whose key some other block already holds stays unkeyed: it is a duplicate
        and goes back to the free list when its sequence ends.
        """
        if not self.prefix_caching:
            return
        for block, key in zip(table[:upto], keys[:upto], strict=False):
            if self.key_of[block] is None and key not in self.by_key:
                self.key_of[block] = key
                self.by_key[key] = block

    def release(self, table: list[int]) -> None:
        """A sequence is done with `table` (finished or preempted)."""
        for block in reversed(table):
            self.refs[block] -= 1
            if self.refs[block] == 0:
                if self.key_of[block] is None:
                    self.free.append(block)
                else:
                    self.cached[block] = None
                    self.cached.move_to_end(block)

    def check(self) -> None:
        """Raise if the pool's books don't add up. For tests."""
        in_use = sum(1 for r in self.refs if r > 0)
        assert in_use + len(self.free) + len(self.cached) == self.num_blocks
        assert all(r >= 0 for r in self.refs)
        assert all(self.refs[b] == 0 for b in self.cached)
        assert len(self.by_key) == sum(1 for k in self.key_of if k is not None)
