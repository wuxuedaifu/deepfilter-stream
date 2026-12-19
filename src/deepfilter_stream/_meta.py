"""Package version + model release metadata (single source of truth)."""

__version__ = "0.1.0"

# Fixed audio contract for the shipped DeepFilterNet3 torchDF model.
SAMPLE_RATE = 48000

# DeepFilterNet3's training-time STFT grid (DeepFilterNet3/config.ini, [df]):
#   sr = 48000, fft_size = 960, hop_size = 480  ->  481 bins, 10.00 ms frame rate.
# A graph framed differently still runs, because the ERB filter bank is rebuilt
# from the bin width, but the deep-filtering stage indexes bins positionally and
# the recurrent stages assume the training frame rate. DeepFilterModel compares
# the loaded graph against these and warns when they differ.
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
