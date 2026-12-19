"""Describe a streaming DeepFilterNet graph from its declared tensor shapes.

The graph carries its own STFT, so hop size, FFT size, frequency-bin count and
algorithmic group delay are all properties *of the graph*. Reading them off the
shapes keeps the library honest about a re-exported model instead of repeating
constants that were true for one particular export.

Kept free of onnxruntime so it can be tested without the model asset.
"""
from __future__ import annotations

from dataclasses import dataclass

from ._meta import CANONICAL_FFT_SIZE, CANONICAL_HOP_SIZE, SAMPLE_RATE


@dataclass(frozen=True)
class Framing:
    hop_size: int
    fft_size: int
    n_freqs: int
    group_delay_frames: int

    @property
    def group_delay_samples(self) -> int:
        return self.group_delay_frames * self.hop_size

    @property
    def latency_ms(self) -> float:
        return 1000.0 * self.group_delay_samples / SAMPLE_RATE

    @property
    def frame_rate_ms(self) -> float:
        return 1000.0 * self.hop_size / SAMPLE_RATE

    @property
    def is_canonical(self) -> bool:
        return self.hop_size == CANONICAL_HOP_SIZE and self.fft_size == CANONICAL_FFT_SIZE


def derive_framing(shapes: dict[str, tuple[int, ...]]) -> Framing:
    """Derive framing from the graph's input shapes.

    ``shapes`` maps input name -> static shape, as reported by
    ``InferenceSession.get_inputs()``.

    * ``input_frame`` is one hop.
    * ``analysis_mem`` holds the STFT overlap, ``fft_size - hop_size``.
    * ``rolling_erb_buf`` is ``conv_lookahead + 1`` frames deep.

    Group delay is the STFT overlap-add delay (``overlap / hop`` hops) plus the
    encoder's ``conv_lookahead``. The deep-filter lookahead is already absorbed
    by ``rolling_spec_buf_y`` (``df_order + df_lookahead`` deep) and costs no
    extra hops. For the shipped graph this gives 1 + 2 = 3 hops, matching its
    measured impulse delay of 1536 samples.
    """
    hop = int(shapes["input_frame"][0])
    if hop <= 0:
        raise ValueError("input_frame must have a static length")

    overlap = int(shapes.get("analysis_mem", (0,))[0])
    fft = hop + overlap if overlap > 0 else 2 * hop
    stft_hops = max(1, round(overlap / hop)) if overlap > 0 else 1

    erb_buf = shapes.get("rolling_erb_buf", ())
    conv_lookahead = int(erb_buf[-2]) - 1 if len(erb_buf) >= 2 and int(erb_buf[-2]) > 0 else 0
    conv_lookahead = max(0, conv_lookahead)

    return Framing(
        hop_size=hop,
        fft_size=fft,
        n_freqs=fft // 2 + 1,
        group_delay_frames=int(stft_hops + conv_lookahead),
    )


def non_canonical_warning(f: Framing) -> str | None:
    """Message describing how a non-canonical grid degrades enhancement, or None."""
    if f.is_canonical:
        return None
    return (
        f"This graph runs DeepFilterNet weights on a {f.fft_size}-point STFT with a "
        f"{f.hop_size}-sample hop ({f.n_freqs} frequency bins, {f.frame_rate_ms:.2f} ms frame "
        f"rate). DeepFilterNet3 was trained at fft_size={CANONICAL_FFT_SIZE} / "
        f"hop_size={CANONICAL_HOP_SIZE} ({CANONICAL_FFT_SIZE // 2 + 1} bins, "
        f"{1000.0 * CANONICAL_HOP_SIZE / SAMPLE_RATE:.2f} ms). The ERB filter bank is rebuilt "
        "from the bin width and so compensates, but the deep-filtering stage addresses its "
        f"first nb_df bins positionally: those coefficients land "
        f"{abs(100 * (1 - CANONICAL_FFT_SIZE / f.fft_size)):.2f}% "
        f"{'low' if f.fft_size > CANONICAL_FFT_SIZE else 'high'} in frequency, and the "
        "recurrent stages advance at the wrong frame rate. Expect reduced enhancement quality. "
        "Pass warn_on_non_canonical_grid=False to silence."
    )
