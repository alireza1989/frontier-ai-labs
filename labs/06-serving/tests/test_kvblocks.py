"""Paged blocks: keys, allocation, sharing, eviction."""

import pytest

pytestmark = pytest.mark.cpu


def test_equal_content_gives_equal_keys_and_a_change_breaks_the_chain(kvblocks):
    a = kvblocks.block_keys((("sys", 40), ("a", 30)), 16, 70)
    b = kvblocks.block_keys((("sys", 40), ("b", 30)), 16, 70)
    assert len(a) == len(b) == 4  # 70 tokens: four full blocks of 16 and a partial one
    assert a[:2] == b[:2]  # the first 32 tokens are all "sys"
    assert a[2] != b[2]  # block 2 holds sys tokens 32 to 39 and then segment a or b
    assert a[3] != b[3]  # the chain: a block after a difference differs too


def test_a_partial_block_has_no_key_and_n_tokens_limits_the_keys(kvblocks):
    assert len(kvblocks.block_keys((("x", 100),), 16, 100)) == 6
    assert len(kvblocks.block_keys((("x", 100),), 16, 47)) == 2


def test_the_same_text_at_a_different_offset_is_not_the_same_block(kvblocks):
    a = kvblocks.block_keys((("x", 32),), 16, 32)
    b = kvblocks.block_keys((("pad", 8), ("x", 24)), 16, 32)
    assert a[0] != b[0]


def test_allocate_rounds_up_and_release_returns_blocks(kvblocks):
    mgr = kvblocks.BlockManager(10, 16)
    table, hits = mgr.allocate(33, [])
    assert len(table) == 3 and hits == 0
    assert mgr.num_available == 7
    mgr.release(table)
    assert mgr.num_available == 10
    mgr.check()


def test_a_full_pool_refuses(kvblocks):
    mgr = kvblocks.BlockManager(4, 16)
    assert mgr.allocate(65, []) is None
    assert mgr.allocate(64, []) is not None
    assert mgr.append_block() is None


def test_prefix_blocks_are_shared_and_counted_once(kvblocks):
    mgr = kvblocks.BlockManager(10, 16, prefix_caching=True)
    segs = (("sys", 64),)
    keys = kvblocks.block_keys(segs, 16, 64)
    t1, _ = mgr.allocate(80, keys)
    mgr.register(t1, keys, 4)
    t2, hits = mgr.allocate(80, keys)
    assert hits == 4 and t2[:4] == t1[:4]
    assert mgr.num_available == 10 - 4 - 1 - 1  # 4 shared + one private block each
    mgr.release(t1)
    mgr.release(t2)
    mgr.check()
    assert len(mgr.cached) == 4  # the shared blocks stay, ready for the next request


def test_a_cached_block_is_revived_and_then_evicted_least_recently_used_first(kvblocks):
    mgr = kvblocks.BlockManager(4, 16, prefix_caching=True)
    ka = kvblocks.block_keys((("a", 16),), 16, 16)
    kb = kvblocks.block_keys((("b", 16),), 16, 16)
    ta, _ = mgr.allocate(16, ka)
    mgr.register(ta, ka, 1)
    mgr.release(ta)
    tb, _ = mgr.allocate(16, kb)
    mgr.register(tb, kb, 1)
    mgr.release(tb)
    assert mgr.match(ka) == 1 and mgr.match(kb) == 1
    # Take all four blocks: the two free ones go first, then a's (released first), then b's.
    mgr.allocate(16 * 3, [])
    assert mgr.match(ka) == 0 and mgr.match(kb) == 1
    mgr.check()


def test_prefix_caching_off_never_matches(kvblocks):
    mgr = kvblocks.BlockManager(10, 16, prefix_caching=False)
    keys = kvblocks.block_keys((("sys", 64),), 16, 64)
    t, _ = mgr.allocate(64, keys)
    mgr.register(t, keys, 4)
    assert mgr.match(keys) == 0


def test_a_duplicate_block_stays_private(kvblocks):
    mgr = kvblocks.BlockManager(10, 16, prefix_caching=True)
    keys = kvblocks.block_keys((("sys", 16),), 16, 16)
    t1, _ = mgr.allocate(16, [])
    t2, _ = mgr.allocate(16, [])
    mgr.register(t1, keys, 1)
    mgr.register(t2, keys, 1)  # the same content computed twice at once
    mgr.release(t1)
    mgr.release(t2)
    mgr.check()
    assert len(mgr.cached) == 1 and len(mgr.free) == 9
