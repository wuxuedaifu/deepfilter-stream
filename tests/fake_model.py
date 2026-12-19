"""A torch-free, ONNX-free stand-in for ``DeepFilterModel``.

The real model is a 13-in/13-out ONNX graph that is downloaded on first use.
That download is optional in CI, so every model-dependent test used to skip
silently and the framing / alignment logic had no coverage at all.

``FakeModel`` mimics the parts of ``DeepFilterModel`` that ``Denoiser`` touches
and behaves like a denoiser with a *known* algorithmic group delay: it emits its
input delayed by ``delay_frames`` hops, scaled by ``gain`` (``gain=0`` is a
perfect suppressor, ``gain=1`` a bypass). Because the delay is known exactly,
tests can assert on alignment instead of guessing.
"""
from __future__ import annotations

import numpy as np

STATE_SHAPES = {
    "erb_norm_state": (32,),
    "band_unit_norm_state": (1, 96, 1),
    "analysis_mem": (512,),
    "synthesis_mem": (512,),
    "rolling_erb_buf": (1, 1, 3, 32),
    "rolling_feat_spec_buf": (1, 2, 3, 96),
    "rolling_c0_buf": (1, 64, 5, 96),
    "rolling_spec_buf_x": (5, 513, 2),
    "rolling_spec_buf_y": (7, 513, 2),
    "enc_hidden": (1, 1, 256),
    "erb_dec_hidden": (2, 1, 256),
    "df_dec_hidden": (2, 1, 256),
}


class _FakeSession:
    def __init__(self, owner) -> None:
        self._o = owner

    def run(self, output_names, feeds):
        o = self._o
        frame = np.asarray(feeds["input_frame"], dtype=np.float32).reshape(-1)
        # the delay line lives in the *caller-threaded* state, exactly like the
        # real graph's analysis/synthesis memories, so chunk size cannot matter.
        line = np.asarray(feeds["_delay_line"], dtype=np.float32).reshape(-1)
        buf = np.concatenate([line, frame])
        out = buf[: o.frame_size] * o.gain
        new_line = buf[o.frame_size :]
        states = [np.asarray(feeds[n], dtype=np.float32) for n in o.input_names[1:-1]]
        return [out.astype(np.float32), *states, new_line.astype(np.float32)]


class FakeModel:
    def __init__(self, frame_size: int = 512, delay_frames: int = 3, gain: float = 0.0) -> None:
        self.frame_size = int(frame_size)
        self.sample_rate = 48000
        self.delay_frames = int(delay_frames)
        # the graph's own algorithmic delay, the same contract DeepFilterModel exposes
        self.group_delay_frames = int(delay_frames)
        self.gain = float(gain)
        self.input_names = ["input_frame", *STATE_SHAPES, "_delay_line"]
        self.output_names = [
            "enhanced_audio_frame",
            *(f"new_{n}" for n in STATE_SHAPES),
            "new__delay_line",
        ]
        self.session = _FakeSession(self)

    def initial_states(self) -> dict:
        st = {n: np.zeros(s, dtype=np.float32) for n, s in STATE_SHAPES.items()}
        st["_delay_line"] = np.zeros(self.delay_frames * self.frame_size, dtype=np.float32)
        return st

    def new_stream(self, atten_lim_db: float | None = None):
        from deepfilter_stream.denoiser import Denoiser

        return Denoiser(model=self, atten_lim_db=atten_lim_db)
