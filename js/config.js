/**
 * Central application configuration. Models must be Transformers.js-compatible
 * Whisper repositories containing ONNX weights.
 */
export const MODEL_CONFIG = {
    // Match the user's local Whisper Medium model when GPU acceleration exists.
    webgpu: {
        // Xenova's export is explicitly built for the Transformers.js v3
        // generation contract used by this application.
        id: "Xenova/whisper-medium",
        name: "Whisper Medium",
        dtype: {
            encoder_model: "fp16",
            decoder_model_merged: "q4f16",
        },
    },
    // Medium's q8 weights are too large for a reliable browser CPU fallback.
    wasm: {
        id: "Xenova/whisper-small",
        name: "Whisper Small",
        dtype: "q8",
    },
};

export const AUDIO_SAMPLE_RATE = 16_000;
export const CHUNK_LENGTH_S = 30;
export const STRIDE_LENGTH_S = 5;
// Files longer than this use the bounded-memory media-element decoder in Auto
// mode. It captures a few minutes, pauses, transcribes, then releases the PCM.
export const LONG_AUDIO_THRESHOLD_S = 20 * 60;
export const STREAM_BATCH_LENGTH_S = 5 * 60;
export const DEFAULT_LANGUAGE = "";

// Backends are tried in order. WebGPU is used only when an adapter is available.
export const BACKEND_PREFERENCE = ["wasm"];

// A conservative default keeps the page and the rest of the browser responsive.
// The user can raise this before loading the model.
export const DEFAULT_WASM_THREADS = 2;

// Pinning the CDN version prevents a future library release changing behavior.
export const TRANSFORMERS_VERSION = "3.8.1";

export const SUPPORTED_EXTENSIONS = new Set(["wav", "mp3", "ogg", "oga", "webm", "m4a", "mp4", "aac", "flac"]);
