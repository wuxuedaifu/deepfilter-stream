"""Framing is derived from the graph's shapes, not assumed."""
import pytest

from deepfilter_stream._meta import CANONICAL_FFT_SIZE, CANONICAL_HOP_SIZE
from deepfilter_stream.framing import derive_framing, non_canonical_warning

SHIPPED = {                      # dfn3-512-v1, as released
    "input_frame": (512,),
    "analysis_mem": (512,),
    "synthesis_mem": (512,),
    "rolling_erb_buf": (1, 1, 3, 32),
    "rolling_spec_buf_x": (5, 513, 2),
    "rolling_spec_buf_y": (7, 513, 2),
}
CANONICAL = {                    # the same export at DeepFilterNet3's own grid
    "input_frame": (480,),
    "analysis_mem": (480,),
    "synthesis_mem": (480,),
    "rolling_erb_buf": (1, 1, 3, 32),
    "rolling_spec_buf_x": (5, 481, 2),
    "rolling_spec_buf_y": (7, 481, 2),
}


def test_shipped_graph_framing():
    f = derive_framing(SHIPPED)
    assert (f.hop_size, f.fft_size, f.n_freqs) == (512, 1024, 513)
    # matches the repo's own impulse benchmark: ~32 ms, 3 hops
    assert f.group_delay_frames == 3
    assert f.group_delay_samples == 1536
    assert f.latency_ms == pytest.approx(32.0)
    assert f.frame_rate_ms == pytest.approx(10.666, abs=1e-3)
    assert not f.is_canonical


def test_canonical_graph_framing():
    f = derive_framing(CANONICAL)
    assert (f.hop_size, f.fft_size, f.n_freqs) == (CANONICAL_HOP_SIZE, CANONICAL_FFT_SIZE, 481)
    assert f.group_delay_frames == 3
    assert f.group_delay_samples == 1440
    assert f.frame_rate_ms == pytest.approx(10.0)
    assert f.is_canonical


def test_n_freqs_agrees_with_the_graphs_own_spec_buffer():
    """A graph whose spec buffer disagrees with its analysis memory is malformed."""
    for shapes in (SHIPPED, CANONICAL):
        assert derive_framing(shapes).n_freqs == shapes["rolling_spec_buf_x"][1]


def test_warning_names_the_consequence_only_for_non_canonical_grids():
    assert non_canonical_warning(derive_framing(CANONICAL)) is None
    msg = non_canonical_warning(derive_framing(SHIPPED))
    assert msg is not None
    for fragment in ("1024-point", "512-sample hop", "513", "960", "480", "6.25%", "low"):
        assert fragment in msg, f"{fragment!r} missing from warning"


def test_group_delay_scales_with_conv_lookahead():
    shapes = dict(SHIPPED, rolling_erb_buf=(1, 1, 1, 32))   # conv_lookahead = 0
    assert derive_framing(shapes).group_delay_frames == 1


def test_rejects_dynamic_frame_length():
    with pytest.raises(ValueError):
        derive_framing(dict(SHIPPED, input_frame=(-1,)))
