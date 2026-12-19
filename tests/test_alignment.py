"""Alignment of the dry/wet mix and of the reported algorithmic latency.

These run on ``FakeModel`` (no ONNX download), so they cover the framing and
alignment logic even when the model asset is unavailable.
"""
import numpy as np
import pytest

from fake_model import FakeModel


def _impulse_lag(y, x):
    """Lag (in samples) at which y best matches x."""
    n = min(len(x), len(y))
    a, b = x[:n] - x[:n].mean(), y[:n] - y[:n].mean()
    size = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    return int(np.argmax(cc[: size // 2]))


@pytest.mark.parametrize("delay_frames", [1, 2, 3])
def test_latency_ms_reports_true_algorithmic_delay(delay_frames):
    m = FakeModel(delay_frames=delay_frames)
    s = m.new_stream()
    expected = 1000.0 * delay_frames * m.frame_size / m.sample_rate
    assert s.latency_ms == pytest.approx(expected), (
        f"latency_ms reported {s.latency_ms:.2f} ms but the graph delays audio by "
        f"{delay_frames} hops = {expected:.2f} ms"
    )


def test_atten_lim_dry_mix_is_time_aligned_with_the_wet_path():
    """With a perfect suppressor, atten_lim output must be lim * dry, delayed by
    the model's own group delay -- not by one hop."""
    delay = 3
    m = FakeModel(delay_frames=delay, gain=0.0)   # wet path outputs silence
    s = m.new_stream(atten_lim_db=20.0)           # lim = 0.1
    rng = np.random.default_rng(0)
    x = (rng.standard_normal(512 * 12) * 0.1).astype(np.float32)
    y = np.concatenate([s.process_frame(x[i * 512:(i + 1) * 512]) for i in range(12)])

    lag = _impulse_lag(y, x)
    assert lag == delay * 512, (
        f"dry mix lands {lag} samples after the input but the wet path is delayed "
        f"{delay * 512}; the dry copy leads the enhanced copy by "
        f"{delay * 512 - lag} samples ({1000 * (delay * 512 - lag) / 48000:.1f} ms pre-echo)"
    )
    expected = 0.1 * np.pad(x, (delay * 512, 0))[: len(y)]
    assert np.max(np.abs(y - expected)) < 1e-6


def test_atten_lim_does_not_change_output_length():
    m = FakeModel(delay_frames=3, gain=0.5)
    a = m.new_stream(atten_lim_db=None)
    b = m.new_stream(atten_lim_db=20.0)
    x = np.zeros(512 * 5, dtype=np.float32)
    la = sum(len(a.process_frame(x[i * 512:(i + 1) * 512])) for i in range(5))
    lb = sum(len(b.process_frame(x[i * 512:(i + 1) * 512])) for i in range(5))
    assert la == lb == 512 * 5


def test_model_without_declared_delay_warns_instead_of_guessing_quietly():
    """A one-hop guess is the bug this attribute exists to prevent."""
    import warnings

    from deepfilter_stream.denoiser import Denoiser

    m = FakeModel(delay_frames=3)
    del m.group_delay_frames
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        Denoiser(model=m, atten_lim_db=20.0)
    assert any("group_delay_frames" in str(w.message) for w in caught), (
        "expected a warning naming the missing contract"
    )
