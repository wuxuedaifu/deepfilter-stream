"""Real-time mic -> denoise -> speakers demo. Inference runs on a worker thread."""
from __future__ import annotations

import argparse
import queue
import sys
import threading

import numpy as np

from . import DeepFilterModel
from ._meta import SAMPLE_RATE


class OutputBuffer:
    """Playback FIFO with a priming cushion and a bounded backlog.

    The audio callback consumes a fixed block every period; the worker thread
    produces at the same average rate but at the mercy of the scheduler. With no
    cushion the queue sits at zero and any late block becomes a dropout, so this
    holds ``cushion`` samples in reserve before playback starts.

    After an underflow it re-primes rather than resuming immediately, so one late
    block costs one gap instead of putting the stream back on the knife edge.

    ``max_samples`` bounds added latency: if the producer runs ahead (a device
    whose real rate differs from its nominal one will do this indefinitely), the
    oldest samples are dropped rather than letting delay grow without limit.
    """

    def __init__(self, cushion: int = 0, max_samples: int | None = None) -> None:
        self.cushion = max(0, int(cushion))
        self.max_samples = int(max_samples) if max_samples else None
        self._data = np.zeros(0, dtype=np.float32)
        self._primed = self.cushion == 0
        self.underflows = 0
        self.dropped = 0
        self.lock = threading.Lock()

    @property
    def available(self) -> int:
        return self._data.shape[0]

    def push(self, y: np.ndarray) -> None:
        if not y.size:
            return
        self._data = np.concatenate([self._data, y])
        if self.max_samples is not None and self._data.shape[0] > self.max_samples:
            excess = self._data.shape[0] - self.max_samples
            self._data = self._data[excess:]
            self.dropped += excess

    def pull(self, n: int) -> np.ndarray:
        """Return n samples, or n samples of silence if not ready."""
        if not self._primed:
            if self._data.shape[0] < self.cushion + n:
                return np.zeros(n, dtype=np.float32)   # still filling; not a dropout
            self._primed = True
        if self._data.shape[0] < n:
            self.underflows += 1
            self._primed = self.cushion == 0           # re-prime before resuming
            return np.zeros(n, dtype=np.float32)
        out, self._data = self._data[:n].copy(), self._data[n:]
        return out


def _worker(stream, in_q: queue.Queue, out_buf: OutputBuffer, stop: threading.Event,
            device_rate: int):
    while not stop.is_set():
        try:
            block = in_q.get(timeout=0.1)
        except queue.Empty:
            continue
        y = stream.process(block, device_rate)
        if y.size:
            with out_buf.lock:
                out_buf.push(y)


def main(argv=None) -> int:
    import sounddevice as sd

    p = argparse.ArgumentParser(prog="deepfilter-stream")
    p.add_argument("--list-devices", action="store_true")
    p.add_argument("--input-device", default=None)
    p.add_argument("--output-device", default=None)
    p.add_argument("--atten-lim-db", type=float, default=None)
    p.add_argument("--blocksize", type=int, default=512, help="device frames per callback")
    p.add_argument("--cushion-ms", type=float, default=30.0,
                   help="playback reserve held before output starts, in ms. Absorbs worker "
                        "scheduling jitter at the cost of that much extra latency. 0 restores "
                        "the pre-0.2 behaviour of starting with an empty buffer.")
    p.add_argument("--max-latency-ms", type=float, default=200.0,
                   help="cap on buffered playback audio, in ms; older samples are dropped "
                        "beyond this so a device rate mismatch cannot grow the delay forever.")
    p.add_argument("--samplerate", type=int, default=SAMPLE_RATE)
    a = p.parse_args(argv)

    if a.list_devices:
        print(sd.query_devices())
        return 0

    print("WARNING: use headphones to avoid feedback (mic picking up the denoised output).")
    model = DeepFilterModel()
    stream = model.new_stream(atten_lim_db=a.atten_lim_db)

    in_q: queue.Queue = queue.Queue(maxsize=64)
    stop = threading.Event()

    def callback(indata, outdata, frames, time, status):  # noqa: ANN001
        if status:
            print(status, file=sys.stderr)
        try:
            in_q.put_nowait(indata[:, 0].copy())
        except queue.Full:
            pass
        with out_buf.lock:
            outdata[:, 0] = out_buf.pull(frames)   # never blocks; silence if not ready

    def open_stream(rate: int):
        return sd.Stream(
            samplerate=rate, blocksize=a.blocksize, dtype="float32",
            channels=1, callback=callback,
            device=(a.input_device, a.output_device),
        )

    out_buf = OutputBuffer()   # replaced below, once the device rate is known
    requested = a.samplerate
    try:
        sd_stream = open_stream(requested)
        rate = requested
    except Exception:
        rate = int(sd.query_devices(kind="input")["default_samplerate"])
        print(f"device rejected {requested} Hz; using {rate} Hz")
        sd_stream = open_stream(rate)

    out_buf.cushion = int(round(a.cushion_ms * rate / 1000.0))
    out_buf.max_samples = max(int(round(a.max_latency_ms * rate / 1000.0)),
                              out_buf.cushion + a.blocksize)
    out_buf._primed = out_buf.cushion == 0

    t = threading.Thread(target=_worker, args=(stream, in_q, out_buf, stop, rate), daemon=True)
    t.start()

    try:
        with sd_stream:
            print(f"Running at {rate} Hz, blocksize {a.blocksize}, "
                  f"cushion {a.cushion_ms:.0f} ms. Algorithmic delay "
                  f"{stream.latency_ms:.0f} ms. Ctrl+C to stop.")
            threading.Event().wait()
    except KeyboardInterrupt:
        print("\nstopping...")
    finally:
        stop.set()
        if out_buf.underflows or out_buf.dropped:
            print(f"{out_buf.underflows} dropout(s), {out_buf.dropped} sample(s) dropped to "
                  f"hold the latency cap. Raise --cushion-ms if dropouts were audible.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
