"""Regenerate model assets (initial_states.npz, meta.json) and a reference clip.

Pure onnxruntime + numpy; no torch/df/libdf needed. Run from repo root:
    python scripts/export_assets.py --onnx tests/data/denoiser_model.onnx \
        --wav tests/data/noisy_2s_48k.wav --out tests/data --ref-name reference_2s_48k.wav

The reference clip is trimmed by the graph's full group delay, so it lines up
sample-for-sample with the noisy input. The clip released alongside
``dfn3-512-v1`` predates this and is 1024 samples (2 hops) late; regenerate it
at the next model release.

Note on release artifacts
--------------------------
The canonical release artifacts are the committed files
``tests/data/{denoiser_model.onnx, initial_states.npz, meta.json}``.
Their sha256 digests are pinned in ``deepfilter_stream._meta.ASSETS`` and the
binaries are uploaded to the GitHub Release.  Running this script regenerates
``initial_states.npz`` (and optionally a new reference clip) but the
regenerated ``meta.json`` may differ from the committed one in formatting.
Use this script to refresh ``initial_states.npz`` or the reference audio only;
do **not** use it to re-stamp the release ``meta.json`` or update
``_meta.ASSETS`` unless you are cutting a new model release.
"""
import argparse, json, hashlib, pathlib
import numpy as np
import onnxruntime as ort
import soundfile as sf

from deepfilter_stream.framing import derive_framing

LINSPACE_ERB = (-60.0, -90.0)
LINSPACE_DF = (0.001, 0.0001)


def init_states(inputs, nb_bands, nb_df):
    st = {}
    for name, meta in inputs.items():
        if name == "input_frame":
            continue
        shape = [int(x) for x in meta.shape]
        if name == "erb_norm_state":
            st[name] = np.linspace(*LINSPACE_ERB, nb_bands, dtype=np.float32).reshape(shape)
        elif name == "band_unit_norm_state":
            st[name] = np.linspace(*LINSPACE_DF, nb_df, dtype=np.float32).reshape(shape)
        else:
            st[name] = np.zeros(shape, dtype=np.float32)
    return st


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--onnx", required=True)
    ap.add_argument("--wav", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--ref-name", default="reference_48k.wav")
    a = ap.parse_args()
    out = pathlib.Path(a.out)

    sess = ort.InferenceSession(a.onnx, providers=["CPUExecutionProvider"])
    inputs = {i.name: i for i in sess.get_inputs()}
    out_names = [o.name for o in sess.get_outputs()]
    shapes = {n: tuple(int(d) if isinstance(d, int) else -1 for d in i.shape)
              for n, i in inputs.items()}
    fr = derive_framing(shapes)
    fsz, fft = fr.hop_size, fr.fft_size
    # Trim the graph's FULL algorithmic delay, not just the STFT overlap. The
    # overlap is only the first hop of it; the encoder's conv lookahead adds
    # more. Trimming `fft - fsz` leaves the reference late by the remainder,
    # which silently mis-aligns anything that compares it with the input.
    d = fr.group_delay_samples
    nb_bands = int(np.prod(inputs["erb_norm_state"].shape))
    nb_df = int(np.prod(inputs["band_unit_norm_state"].shape))

    states = init_states(inputs, nb_bands, nb_df)
    np.savez(out / "initial_states.npz", **states)

    noisy, sr = sf.read(a.wav, dtype="float32")
    if noisy.ndim > 1:
        noisy = noisy.mean(axis=1)
    orig = noisy.shape[0]; pad_div = (fsz - orig % fsz) % fsz; orig_p = orig + pad_div
    x = np.pad(noisy, (0, d + pad_div)).astype(np.float32)
    st = init_states(inputs, nb_bands, nb_df)
    buf = np.empty((x.shape[0] // fsz) * fsz, dtype=np.float32)
    for k in range(x.shape[0] // fsz):
        feeds = {"input_frame": x[k * fsz:(k + 1) * fsz], **st}
        res = sess.run(out_names, feeds)
        buf[k * fsz:(k + 1) * fsz] = res[0]
        for nm, val in zip(list(inputs)[1:], res[1:]):
            st[nm] = val
    enh = buf[d:orig_p + d]
    sf.write(out / a.ref_name, enh, sr, subtype="PCM_16")

    def h(p): return hashlib.sha256(pathlib.Path(p).read_bytes()).hexdigest()
    (out / "meta.json").write_text(json.dumps({
        "model": "DeepFilterNet3_torchDF", "sample_rate": sr,
        "frame_size": fsz, "fft_size": fft, "n_freqs": fr.n_freqs,
        "nb_bands": nb_bands, "nb_df": nb_df,
        "group_delay_frames": fr.group_delay_frames,
        "group_delay_samples": fr.group_delay_samples,
        "input_names": list(inputs), "output_names": out_names,
        "sha256": {"onnx": h(a.onnx), "initial_states": h(out / "initial_states.npz")},
    }, indent=2))
    print("wrote", a.ref_name)


if __name__ == "__main__":
    main()
