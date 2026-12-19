"""Package version + model release metadata (single source of truth)."""

__version__ = "0.1.0"

# Fixed audio contract for the shipped DeepFilterNet3 torchDF model.
SAMPLE_RATE = 48000

# STFT grids that DeepFilterNet weights have actually been trained or finetuned
# for, keyed by (hop_size, fft_size) at 48 kHz:
#
#   (480, 960)   upstream DeepFilterNet3 (DeepFilterNet3/config.ini, [df]):
#                481 bins, exactly 10.00 ms per frame.
#   (512, 1024)  the torchDF streaming variant this package ships. grazder
#                raised the hop from 480 to 512 to make the FFT a power of two
#                and *finetuned the model for 3 epochs to adapt it to the new
#                filter bank* (torchDF/README.md, torchDF_main branch);
#                513 bins, 10.67 ms per frame, checkpoint model_123.ckpt.best.
#
# A graph on some other grid still loads -- the ERB filter bank is rebuilt from
# the bin width and nothing has a bin-dependent shape -- but its weights would
# never have seen that filter bank, and the deep-filtering stage indexes its
# first nb_df bins positionally. DeepFilterModel warns for grids not listed here.
KNOWN_GRIDS = {
    (480, 960): "upstream DeepFilterNet3",
    (512, 1024): "DeepFilterNet3 torchDF (finetuned for hop 512)",
}
CANONICAL_FFT_SIZE = 960
CANONICAL_HOP_SIZE = 480

# Model release. Assets are attached to a GitHub Release on this repo.
# Filled in at first release (Task 11). sha256 verified on download.
MODEL_VERSION = "dfn3-512-v1"
RELEASE_TAG = "model-dfn3-512-v1"
RELEASE_BASE_URL = (
    "https://github.com/wuxuedaifu/deepfilter-stream/releases/download/" + RELEASE_TAG
)
ASSETS = {
    "denoiser_model.onnx": "b758c49d6708a5b7979e3de185705a8a4915076c862fb17b1b304d9a72b75cdc",
    # initial_states / meta sha256 are stamped during Task 4 asset staging.
    "initial_states.npz": "1165503707b8859a6b650b6bb0dc5b6c55d30c2779d87502f97a77102b5d3872",
    "meta.json": "f069011a01849629ad23fbb1d00f4417cf106d5e316e3f7fbcba65cce3440818",
}
