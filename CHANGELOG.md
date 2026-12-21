# Changelog

## 0.2.0 - 2026-12-21

### Fixed

- **`atten_lim_db` mixed an undelayed dry copy into the enhanced output.** The dry
  path was delayed by one hop (512 samples) while the graph's real group delay is
  three hops (1536 samples), so the dry copy led the wet copy by 1024 samples —
  21.3 ms of pre-echo, and partial cancellation of the speech the dry mix exists to
  protect. Measured at `atten_lim_db=20`: speech level −17.05 dB before, −15.76 dB
  after. The dry path is now delayed by the full group delay, derived from the
  graph rather than assumed.

  This affects only callers that pass `atten_lim_db`. It defaults to `None`, and
  with defaults the output is bit-identical to 0.1.0.

### Added

- `Framing` and `derive_framing()` (`deepfilter_stream.framing`): hop size, FFT
  size, bin count and group delay read off the graph's declared tensor shapes
  instead of hardcoded constants. Importable without onnxruntime.
- `DeepFilterModel.framing`, `.fft_size`, `.n_freqs`, `.group_delay_frames`,
  `.group_delay_samples`, `.latency_ms`.
- `DeepFilterModel(group_delay_frames=..., warn_on_unknown_grid=...)` for graphs
  re-exported onto another STFT grid.
- A warning for STFT grids no DeepFilterNet weights were trained or finetuned for.
  The two known grids — upstream 480/960 and the torchDF 512/1024 variant this
  package ships — do not warn.
- `live.py`: `--cushion-ms` (default 30; `0` restores 0.1.0 behaviour) holds a
  playback reserve before output starts, and re-primes after an underflow.
  `--max-latency-ms` (default 200) bounds the backlog so a device whose real rate
  differs from its nominal one cannot grow the delay without limit. Dropouts and
  dropped samples are reported on exit.

### Changed

- `latency_ms` now reports the real algorithmic delay — **32 ms** (1536 samples,
  3 hops: one hop of overlap-add plus two of conv lookahead). 0.1.0 reported
  10.67 ms, which was one hop and wrong.

### Documentation

- Explained why the hop is 512 rather than the canonical 480: grazder raised it to
  make the FFT a power of two and finetuned DeepFilterNet3 for 3 epochs to adapt it
  to the new filter bank. An earlier draft of these notes called the 512 grid a
  misconfiguration; it is not, and `NOTICE` now credits that export explicitly.

### Testing

- Python 3.9 is now in the CI matrix. The package has always claimed `>=3.9` but
  only 3.10 and 3.12 were tested; 3.9 passes (48/48).
- Model-free tests no longer depend on the ONNX asset, and CI fails rather than
  skipping when the model cannot be fetched.

### Known issues

- The reference clip in `tests/data` is 1024 samples late relative to its input.
  `tests/test_parity.py` compensates with `LEGACY_TRIM`; the clip will be
  regenerated at the next model release.

## 0.1.0

Initial release.
