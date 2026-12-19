import numpy as np
import soundfile as sf
from deepfilter_stream import Denoiser
from deepfilter_stream._meta import SAMPLE_RATE

# The reference clip shipped with dfn3-512-v1 was trimmed by the STFT overlap
# only (fft_size - hop_size = 512 samples) instead of by the graph's full
# algorithmic delay (1536). It is therefore 1024 samples late with respect to
# the noisy input. scripts/export_assets.py now trims correctly; until the clip
# is regenerated at the next model release, parity has to reproduce the old
# offset to stay a byte-level regression test. test_output_is_aligned_with_input
# below checks the property the clip cannot.
LEGACY_TRIM = 512


def _frame_by_frame_offline(den, noisy, trim):
    f = den.frame_size
    orig = noisy.shape[0]
    pad_div = (f - orig % f) % f
    orig_p = orig + pad_div
    x = np.pad(noisy, (0, 2 * f + pad_div)).astype(np.float32)
    out = [den.process_frame(x[k * f:(k + 1) * f]) for k in range(x.shape[0] // f)]
    y = np.concatenate(out)
    return y[trim:orig_p + trim]


def test_offline_parity_with_reference(data_dir, require_model):
    noisy, sr = sf.read(data_dir / "noisy_2s_48k.wav", dtype="float32")
    assert sr == SAMPLE_RATE
    ref, _ = sf.read(data_dir / "reference_2s_48k.wav", dtype="float32")
    den = Denoiser()
    out = _frame_by_frame_offline(den, noisy, LEGACY_TRIM)
    m = min(len(out), len(ref))
    assert np.max(np.abs(out[:m] - ref[:m])) < 1e-4


def test_output_is_aligned_with_input_after_trimming_the_group_delay(data_dir, require_model):
    """Trimming group_delay_samples must line the enhanced audio up with the input."""
    noisy, _ = sf.read(data_dir / "noisy_2s_48k.wav", dtype="float32")
    den = Denoiser()
    y = _frame_by_frame_offline(den, noisy, den.group_delay_samples)
    n = min(len(y), len(noisy))
    a = noisy[:n] - noisy[:n].mean()
    b = y[:n] - y[:n].mean()
    size = 1 << int(np.ceil(np.log2(2 * n)))
    cc = np.fft.irfft(np.fft.rfft(b, size) * np.conj(np.fft.rfft(a, size)), size)
    lag = int(np.argmax(cc[: size // 2]))
    assert lag == 0, (
        f"enhanced audio still lags the input by {lag} samples after trimming "
        f"{den.group_delay_samples}; group delay is mis-derived"
    )
