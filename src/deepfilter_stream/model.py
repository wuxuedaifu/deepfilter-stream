"""Shared, thread-safe DeepFilterNet ONNX session; mints per-stream Denoiser objects."""
from __future__ import annotations

import warnings

import numpy as np
import onnxruntime as ort

from . import assets
from ._meta import SAMPLE_RATE
from .framing import derive_framing, non_canonical_warning


class DeepFilterModel:
    """Loads the streaming DeepFilterNet ONNX graph and describes its timing.

    The graph carries its own STFT inside it, so every timing property the
    library reports (hop, FFT size, frequency-bin count, algorithmic group
    delay) is *derived from the graph's declared tensor shapes* rather than
    hardcoded. That way a re-exported model with different framing is
    described correctly instead of silently mis-described.
    """

    def __init__(
        self,
        model_path: str | None = None,
        providers: list | None = None,
        intra_op_num_threads: int | None = None,
        inter_op_num_threads: int | None = None,
        group_delay_frames: int | None = None,
        warn_on_non_canonical_grid: bool = True,
    ) -> None:
        paths = assets.ensure_assets()
        onnx_path = model_path or str(paths["onnx"])

        so = ort.SessionOptions()
        if intra_op_num_threads is not None:
            so.intra_op_num_threads = intra_op_num_threads
        if inter_op_num_threads is not None:
            so.inter_op_num_threads = inter_op_num_threads
        self.session = ort.InferenceSession(
            onnx_path, sess_options=so, providers=providers or ["CPUExecutionProvider"]
        )
        self.input_names = [i.name for i in self.session.get_inputs()]
        self.output_names = [o.name for o in self.session.get_outputs()]
        self._shapes = {
            i.name: tuple(int(d) if isinstance(d, int) else -1 for d in i.shape)
            for i in self.session.get_inputs()
        }
        self.frame_size = self._shapes["input_frame"][0]
        self.sample_rate = SAMPLE_RATE

        # --- framing + group delay, read off the graph ---------------------
        self.framing = derive_framing(self._shapes)
        self.fft_size = self.framing.fft_size
        self.n_freqs = self.framing.n_freqs

        declared = self._shapes.get("rolling_spec_buf_x", (0, 0, 0))[1]
        if declared > 0 and declared != self.n_freqs:
            warnings.warn(
                f"model declares {declared} frequency bins but its analysis memory implies "
                f"{self.n_freqs} (fft_size={self.fft_size}); timing properties may be wrong.",
                RuntimeWarning,
                stacklevel=2,
            )

        if warn_on_non_canonical_grid:
            msg = non_canonical_warning(self.framing)
            if msg:
                warnings.warn(msg, RuntimeWarning, stacklevel=2)

        self.group_delay_frames = (
            int(group_delay_frames)
            if group_delay_frames is not None
            else self.framing.group_delay_frames
        )

        with np.load(paths["initial_states"]) as z:
            # keep in input order (skip input_frame at index 0)
            self._init = {name: z[name].astype(np.float32) for name in self.input_names[1:]}

    @property
    def group_delay_samples(self) -> int:
        return self.group_delay_frames * self.frame_size

    @property
    def latency_ms(self) -> float:
        return 1000.0 * self.group_delay_samples / self.sample_rate

    def initial_states(self) -> dict:
        return {k: v.copy() for k, v in self._init.items()}

    def new_stream(self, atten_lim_db: float | None = None):
        from .denoiser import Denoiser
        return Denoiser(model=self, atten_lim_db=atten_lim_db)
