# deepfilter-stream

Real-time streaming noise cancellation with DeepFilterNet3 on ONNX Runtime.

`deepfilter-stream` wraps the [DeepFilterNet3](https://github.com/Rikorose/DeepFilterNet)
model (arXiv:2110.05588) in a minimal, dependency-light Python API. It ships the model as an
ONNX graph so that inference runs entirely on CPU via ONNX Runtime — no PyTorch required.
The library is designed for low-latency, real-time pipelines: a single stream runs at roughly
**7x faster than real-time** on a modern CPU core, measured end-to-end algorithmic latency is
**~32 ms**, and a single machine can run **16+ concurrent real-time streams** on a typical CPU.

## Installation

```bash
pip install deepfilter-stream
```

The ONNX model (~13 MB) downloads automatically on first use and is cached in the user's
platform cache directory. See [Model download](#model-download) below.

## Quickstart

### Library API

```python
from deepfilter_stream import DeepFilterModel, Denoiser

# Option A: shared model, one stream per thread
model = DeepFilterModel()
stream = model.new_stream(atten_lim_db=None)  # or atten_lim_db=20.0 to blend in dry signal

# Feed arbitrary-length chunks at any sample rate; returns enhanced float32 mono
import numpy as np
noisy = np.random.randn(9600).astype(np.float32)  # 0.2 s at 48 kHz
enhanced = stream.process(noisy, sr=48000)

# Flush any buffered tail at end of file
tail = stream.flush()

# Reset stream state without reloading the model (e.g. next utterance)
stream.reset()

# Option B: standalone Denoiser (loads its own model internally)
denoiser = Denoiser()
enhanced = denoiser.process(noisy, sr=48000)
```

### Frame-by-frame API (lowest latency)

```python
model = DeepFilterModel()
stream = model.new_stream()

frame_size = stream.frame_size   # 512 samples at 48 kHz
frame = np.zeros(frame_size, dtype=np.float32)
enhanced_frame = stream.process_frame(frame)
```

### Live demo (mic -> denoise -> speakers)

> **Warning: wear headphones** to avoid feedback when using the live demo.

```bash
deepfilter-stream                          # use default mic/speakers
deepfilter-stream --list-devices           # list audio devices
deepfilter-stream --input-device 2 --output-device 4
deepfilter-stream --atten-lim-db 20       # blend 20 dB noise reduction with dry signal
```

## API reference

| Symbol | Description |
|---|---|
| `DeepFilterModel(model_path=None, providers=None, intra_op_num_threads=None, inter_op_num_threads=None)` | Loads the ONNX session. Thread-safe; share across threads. |
| `model.new_stream(atten_lim_db=None)` | Returns a new `Denoiser` stream bound to this model. |
| `stream.process(samples, sr)` | Process a chunk of audio (any length, any sample rate). Returns float32 mono at `sr`. |
| `stream.flush()` | Drain buffered tail; call at end of file/clip. |
| `stream.process_frame(frame)` | Process exactly one 512-sample frame at 48 kHz. |
| `stream.reset()` | Reset stream state (GRU hidden states + buffers). |
| `stream.sample_rate` | `48000` |
| `stream.frame_size` | `512` |
| `stream.latency_ms` | Full algorithmic delay of the graph (**32 ms** for the shipped model). |
| `stream.group_delay_samples` | The same figure in samples (1536 = 3 hops). |
| `model.framing` | Hop, FFT size, bin count and group delay, read off the ONNX graph. |

## Latency

- **Hop size:** 512 samples @ 48 kHz = **10.67 ms** per frame.
- **Algorithmic delay:** **1536 samples = 3 hops = 32 ms.** One hop comes from the STFT
  overlap-add, two from the encoder's convolutional lookahead. `latency_ms` reports this
  full figure; it is derived from the graph's tensor shapes, not hardcoded, so a
  re-exported model is described correctly.
- **Real-world latency** adds device/buffer round-trip time on top of the algorithmic offset.

If you mix the dry signal back in (`atten_lim_db`), the library delays the dry copy by the
same 1536 samples. Versions before this fix delayed it by one hop, putting a raw copy of the
noisy input 21 ms *ahead* of the enhanced copy — audible as pre-echo and as noise the
denoiser appeared not to remove.

## Performance

Measured on a single CPU core (no GPU required):

| Metric | Value |
|---|---|
| Single-stream RTF | ~0.145 (~7x faster than real-time) |
| Concurrent real-time streams | 16+ on a typical CPU |
| Hop duration | 10.67 ms (512 samples @ 48 kHz) |
| Algorithmic delay | 32 ms (1536 samples, 3 hops) |

## Concurrency

The `DeepFilterModel` session is **thread-safe and shareable**. Each `Denoiser` stream holds
its own GRU hidden state and is **not** thread-safe — use **one stream per thread**.

```python
from deepfilter_stream import DeepFilterModel

# For servers with many concurrent streams, limit ONNX intra-op threads
# so that thread contention across streams does not reduce throughput:
model = DeepFilterModel(intra_op_num_threads=1)

# Each worker thread gets its own stream; model is shared
def worker():
    stream = model.new_stream()
    # ... process audio
```

## Why the hop is 512, not 480

Upstream DeepFilterNet3 is trained at `fft_size = 960`, `hop_size = 480` — 481 bins, exactly
10.00 ms per frame at 48 kHz (`DeepFilterNet3/config.ini`, `[df]`). The graph shipped here runs
at **1024 / 512** (513 bins, 10.67 ms).

That is not a misconfiguration. It is [grazder's `torchDF`
export](https://github.com/grazder/DeepFilterNet/tree/torchDF_main/torchDF), which raised the
hop to make the FFT a power of two and **finetuned the model for 3 epochs to adapt it to the
new filter bank** (checkpoint `model_123.ckpt.best`). The ONNX this package downloads is
byte-identical to that export — sha256 `b758c49d…`, pinned in `_meta.ASSETS`. The ERB filter
bank is rebuilt from the actual bin width at load time, so the 32 band edges land close to
where they belong, and the weights were fitted to that rebuilt bank.

One consequence is worth knowing: `nb_df = 96` is a **bin count**, so the deep-filtering stage
covers 0–4800 Hz at 960 but **0–4500 Hz at 1024**. Upstream picked 96 bins to reach the
paper's f_DF ≈ 5 kHz; this variant's deep filtering spans ~300 Hz less. `framing.df_band_hz`
reports it.

`DeepFilterModel` warns only if a graph is framed on a grid *no* DeepFilterNet release was
fitted to (see `_meta.KNOWN_GRIDS`); 480/960 and 512/1024 both load silently. Pass
`warn_on_unknown_grid=False` to silence it.

## Model download

The ONNX model is downloaded automatically on first use and cached under the platform cache
directory (e.g. `~/.cache/deepfilter-stream/dfn3-512-v1/` on Linux).

To use a local copy, set the environment variable:

```bash
export DEEPFILTER_STREAM_MODEL_DIR=/path/to/folder
# folder must contain: denoiser_model.onnx, initial_states.npz, meta.json
```

## Attribution

`deepfilter-stream` ships a DeepFilterNet3 ONNX graph it did not train or export.

- Original model and research — Hendrik Schröter et al.:
  <https://github.com/Rikorose/DeepFilterNet>
  arXiv:2110.05588, "DeepFilterNet: A Low Complexity Speech Enhancement Framework for
  Full-Band Audio based on Deep Filtering"; arXiv:2205.05474, "DeepFilterNet2".
- **The streaming ONNX graph this package downloads** — grazder's `torchDF` export:
  <https://github.com/grazder/DeepFilterNet/tree/torchDF_main/torchDF>
  A single fused graph with all 13 recurrent/buffer states exposed as inputs and outputs,
  finetuned for `hop_size = 512`. The released `denoiser_model.onnx` is byte-identical to
  that export (sha256 `b758c49d…`). All this package adds is framing, resampling, state
  threading and a live demo around it.

Dual-licensed under **MIT** and **Apache 2.0** (your choice). See `LICENSE` and `NOTICE`.
