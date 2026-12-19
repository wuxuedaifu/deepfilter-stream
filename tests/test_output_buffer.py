"""Playback cushion: priming, underflow accounting, and the latency cap.

No audio device and no model needed -- OutputBuffer is pure bookkeeping.
"""
import numpy as np
import pytest

from deepfilter_stream.live import OutputBuffer

BLOCK = 512


def _blocks(n):
    """n distinct blocks, so lost or reordered samples are detectable."""
    return [np.full(BLOCK, i + 1, dtype=np.float32) for i in range(n)]


def test_zero_cushion_starts_immediately():
    b = OutputBuffer(cushion=0)
    b.push(_blocks(1)[0])
    assert np.all(b.pull(BLOCK) == 1.0)
    assert b.underflows == 0


def test_cushion_withholds_output_until_primed_and_that_is_not_a_dropout():
    b = OutputBuffer(cushion=2 * BLOCK)
    for blk in _blocks(2):                      # 2 blocks < cushion + one block
        b.push(blk)
        assert not b.pull(BLOCK).any(), "should still be filling the reserve"
    assert b.underflows == 0, "priming is not an underflow"
    b.push(_blocks(3)[2])                       # now cushion + 1 block is available
    assert np.all(b.pull(BLOCK) == 1.0), "must hand back the OLDEST block first"


def test_the_reserve_is_there_to_be_drained_during_a_stall():
    """Once primed the FIFO may drain to empty -- that is what the reserve buys.
    An underflow is only counted when there is genuinely nothing left."""
    b = OutputBuffer(cushion=BLOCK)
    for blk in _blocks(2):
        b.push(blk)
    assert np.all(b.pull(BLOCK) == 1.0)         # primed; block 1 out
    assert np.all(b.pull(BLOCK) == 2.0)         # worker stalled; spend the reserve
    assert b.underflows == 0, "spending the reserve is not a dropout"
    assert not b.pull(BLOCK).any(), "now actually empty"
    assert b.underflows == 1


def test_underflow_re_primes_so_one_stall_does_not_cause_a_second():
    b = OutputBuffer(cushion=2 * BLOCK)
    b.push(_blocks(1)[0])
    b.pull(BLOCK)                                # still priming
    b.push(_blocks(3)[1])
    b.push(_blocks(3)[2])
    assert np.all(b.pull(BLOCK) == 1.0)          # primed
    for _ in range(3):
        b.pull(BLOCK)                            # drain, then underflow
    assert b.underflows >= 1
    assert not b._primed, "must rebuild the reserve rather than resume on empty"


def test_latency_cap_drops_the_oldest_audio():
    b = OutputBuffer(cushion=0, max_samples=3 * BLOCK)
    for blk in _blocks(5):
        b.push(blk)
    assert b.dropped == 2 * BLOCK
    assert np.all(b.pull(BLOCK) == 3.0), "the two oldest blocks were discarded"
    assert b.available == 2 * BLOCK


def test_steady_state_loses_no_samples():
    b = OutputBuffer(cushion=2 * BLOCK)
    got = []
    for blk in _blocks(40):
        b.push(blk)
        got.append(b.pull(BLOCK))
    out = np.concatenate(got)
    played = out[out != 0.0]
    assert np.array_equal(played, np.repeat(np.arange(1, 1 + len(played) // BLOCK), BLOCK)), \
        "blocks must come back in order with nothing skipped"


@pytest.mark.parametrize("cushion_blocks,max_dropouts", [(0, 6), (4, 0)])
def test_cushion_absorbs_multi_period_worker_stalls(cushion_blocks, max_dropouts):
    """The payoff. A single missed callback costs nothing even with no cushion,
    because the backlog it leaves behind becomes a one-block margin. Stalls that
    span several periods -- GC, a loaded box, another stream -- are what actually
    drop audio, and only a real reserve absorbs those."""
    b = OutputBuffer(cushion=cushion_blocks * BLOCK, max_samples=60 * BLOCK)
    stalls = {20: 3, 60: 3, 100: 3, 140: 3, 180: 3, 220: 3}   # start -> periods late
    owed, frozen = 0, 0
    for k in range(300):
        owed += 1
        if k in stalls:
            frozen = stalls[k]
        if frozen > 0:
            frozen -= 1                          # worker delivers nothing this period
        else:
            for _ in range(owed):
                b.push(np.ones(BLOCK, dtype=np.float32))
            owed = 0
        b.pull(BLOCK)
    assert b.underflows <= max_dropouts, (
        f"{b.underflows} dropouts with a {cushion_blocks}-block cushion")
    if cushion_blocks:
        assert b.underflows == 0
