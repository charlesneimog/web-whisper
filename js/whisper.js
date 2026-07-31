import {
  BACKEND_PREFERENCE,
  CHUNK_LENGTH_S,
  MODEL_CONFIG,
  STRIDE_LENGTH_S,
  WASM_THREAD_FRACTION,
} from "./config.js";

// A direct CDN ES-module import keeps this project build-free. Transformers.js
// uses ONNX Runtime Web internally for both its WebGPU and WASM execution paths.
import { env, pipeline } from "https://cdn.jsdelivr.net/npm/@huggingface/transformers@3.8.1";

let transcriber = null;
let loadingPromise = null;
let activeBackend = null;
let activeModel = null;

env.useBrowserCache = true;
env.allowRemoteModels = true;

const logicalProcessors = Math.max(1, Number(navigator.hardwareConcurrency) || 2);
const requestedWasmThreads = Math.max(1, Math.floor(logicalProcessors * WASM_THREAD_FRACTION));
env.backends.onnx.wasm.numThreads = requestedWasmThreads;

function wasmThreadInfo() {
  const supported = globalThis.crossOriginIsolated === true
    && typeof globalThis.SharedArrayBuffer !== "undefined";
  return {
    active: supported ? requestedWasmThreads : 1,
    requested: requestedWasmThreads,
    logicalProcessors,
    supported,
  };
}

console.info("[Whisper] Runtime capabilities", {
  webgpuAvailable: "gpu" in navigator,
  crossOriginIsolated: globalThis.crossOriginIsolated === true,
  logicalProcessors,
  wasmThreadsIfSelected: wasmThreadInfo().active,
});

/** Ask the browser not to evict downloaded model files under storage pressure. */
async function prepareModelStorage() {
  if (!navigator.storage) return { persistent: false };

  try {
    const alreadyPersistent = await navigator.storage.persisted?.();
    if (alreadyPersistent) return { persistent: true };

    const persistent = await navigator.storage.persist?.();
    return { persistent: Boolean(persistent) };
  } catch {
    // Model caching still works when persistence is unavailable or denied.
    return { persistent: false };
  }
}

async function hasWebGPU() {
  if (!("gpu" in navigator)) return false;
  try {
    return Boolean(await navigator.gpu.requestAdapter());
  } catch {
    return false;
  }
}

/** Detect the fastest available configured ONNX Runtime Web backend. */
export async function detectBackend() {
  for (const backend of BACKEND_PREFERENCE) {
    if (backend === "webgpu" && await hasWebGPU()) return "webgpu";
    if (backend === "wasm") return "wasm";
  }
  throw new Error("No supported inference backend is configured.");
}

function fileKind(name = "") {
  const lower = name.toLowerCase();
  if (lower.includes("encoder")) return "encoder";
  if (lower.includes("decoder")) return "decoder";
  return "model data";
}

/**
 * Download and initialize the singleton ASR pipeline. Model assets use the
 * browser Cache API, so later page visits normally read them from local cache.
 */
export function loadModel(onProgress = () => {}) {
  if (transcriber) return Promise.resolve({
    backend: activeBackend,
    model: activeModel,
    cached: true,
    threads: activeBackend === "wasm" ? wasmThreadInfo() : null,
  });
  if (loadingPromise) return loadingPromise;

  loadingPromise = (async () => {
    const storage = await prepareModelStorage();
    let backend = await detectBackend();
    let fellBack = false;
    const fileProgress = new Map();

    console.info(`[Whisper] Loading ${MODEL_CONFIG[backend].name} with ${backend.toUpperCase()}`, {
      model: MODEL_CONFIG[backend].id,
      dtype: MODEL_CONFIG[backend].dtype,
      ...(backend === "wasm" ? { threads: wasmThreadInfo() } : {}),
    });

    const progressCallback = (event) => {
      const name = event.file ?? "model files";
      if (event.status === "progress") {
        fileProgress.set(name, {
          loaded: Number(event.loaded) || 0,
          total: Number(event.total) || 0,
        });
      }
      const totals = [...fileProgress.values()].reduce(
        (sum, item) => ({ loaded: sum.loaded + item.loaded, total: sum.total + item.total }),
        { loaded: 0, total: 0 },
      );
      const percent = totals.total > 0 ? totals.loaded / totals.total * 100 : Number(event.progress) || 0;
      onProgress({
        status: event.status,
        file: name,
        kind: fileKind(name),
        percent,
        loaded: totals.loaded,
        total: totals.total,
        backend,
        fallback: fellBack,
        threads: backend === "wasm" ? wasmThreadInfo() : null,
      });
    };

    const createPipeline = (device) => pipeline("automatic-speech-recognition", MODEL_CONFIG[device].id, {
      device,
      dtype: MODEL_CONFIG[device].dtype,
      progress_callback: progressCallback,
    });

    try {
      transcriber = await createPipeline(backend);
    } catch (webgpuError) {
      if (backend !== "webgpu" || !BACKEND_PREFERENCE.includes("wasm")) throw webgpuError;
      console.warn("[Whisper] WebGPU initialization failed; retrying with WASM.", webgpuError);
      backend = "wasm";
      fellBack = true;
      console.info(`[Whisper] Loading ${MODEL_CONFIG[backend].name} with WASM`, {
        model: MODEL_CONFIG[backend].id,
        dtype: MODEL_CONFIG[backend].dtype,
        threads: wasmThreadInfo(),
      });
      onProgress({
        status: "fallback",
        backend,
        fallback: true,
        percent: 0,
        error: webgpuError,
        threads: wasmThreadInfo(),
      });
      fileProgress.clear();
      transcriber = await createPipeline(backend);
    }

    activeBackend = backend;
    activeModel = MODEL_CONFIG[backend].name;
    console.info(`[Whisper] Ready: ${activeModel} on ${activeBackend.toUpperCase()}`, {
      persistentCache: storage.persistent,
      ...(backend === "wasm" ? { threads: wasmThreadInfo().active } : {}),
    });
    return {
      backend,
      model: activeModel,
      cached: false,
      persistent: storage.persistent,
      threads: backend === "wasm" ? wasmThreadInfo() : null,
    };
  })();

  loadingPromise = loadingPromise.catch((error) => {
    loadingPromise = null;
    transcriber = null;
    activeBackend = null;
    activeModel = null;
    throw error;
  });
  return loadingPromise;
}

/**
 * Run long-form Whisper inference. Chunking bounds peak memory and lets long
 * recordings fit the model's 30-second input window; overlap (stride) prevents
 * clipped words at chunk boundaries.
 */
export async function transcribe(audio, options = {}, onProgress = () => {}) {
  if (!transcriber) throw new Error("Load the model before transcribing.");
  if (!(audio instanceof Float32Array) || audio.length === 0) {
    throw new TypeError("Prepared audio must be a non-empty Float32Array.");
  }

  const duration = audio.length / 16_000;
  const advance = CHUNK_LENGTH_S - 2 * STRIDE_LENGTH_S;
  const totalChunks = duration <= CHUNK_LENGTH_S
    ? 1
    : 1 + Math.ceil((duration - CHUNK_LENGTH_S) / advance);
  let completedChunks = 0;
  let lastTokenCount = 0;

  console.info(`[Whisper] Starting transcription on ${activeBackend.toUpperCase()}`, {
    model: activeModel,
    durationSeconds: Number(duration.toFixed(1)),
    totalChunks,
    chunkLengthSeconds: CHUNK_LENGTH_S,
    strideSeconds: STRIDE_LENGTH_S,
    ...(activeBackend === "wasm" ? { threads: wasmThreadInfo().active } : {}),
  });

  onProgress({
    phase: "start",
    completedChunks,
    totalChunks,
    tokenCount: lastTokenCount,
  });

  const result = await transcriber(audio, {
    language: options.language || undefined,
    task: options.task || "transcribe",
    chunk_length_s: CHUNK_LENGTH_S,
    stride_length_s: STRIDE_LENGTH_S,
    return_timestamps: Boolean(options.returnTimestamps),
    force_full_sequences: false,
    // Constrain degenerate token loops such as "A A A" or a short phrase
    // repeated hundreds of times. A small beam also improves noisy speech.
    num_beams: 2,
    no_repeat_ngram_size: 3,
    repetition_penalty: 1.12,
    max_new_tokens: 160,
    callback_function: (beams) => {
      const tokenCount = beams?.[0]?.output_token_ids?.length ?? lastTokenCount;
      if (tokenCount !== lastTokenCount) {
        lastTokenCount = tokenCount;
        onProgress({ phase: "tokens", completedChunks, totalChunks, tokenCount });
      }
    },
    chunk_callback: () => {
      completedChunks = Math.min(completedChunks + 1, totalChunks);
      console.info(`[Whisper] Chunk ${completedChunks}/${totalChunks} complete (${Math.round(completedChunks / totalChunks * 100)}%)`);
      onProgress({ phase: "chunk", completedChunks, totalChunks, tokenCount: lastTokenCount });
    },
  });

  console.info(`[Whisper] Transcription complete on ${activeBackend.toUpperCase()}`);
  onProgress({ phase: "done", completedChunks: totalChunks, totalChunks, tokenCount: lastTokenCount });
  return markLowQualityResult(result);
}

/** Detect output that is overwhelmingly repetitive instead of useful speech. */
function markLowQualityResult(result) {
  const text = String(result?.text ?? result ?? "").trim();
  const words = text.toLocaleLowerCase().match(/[\p{L}\p{N}]+/gu) ?? [];
  if (words.length < 30) return result;

  const uniqueRatio = new Set(words).size / words.length;
  const trigrams = words.slice(0, -2).map((word, index) =>
    `${word}\u0000${words[index + 1]}\u0000${words[index + 2]}`
  );
  const trigramCounts = new Map();
  for (const trigram of trigrams) {
    trigramCounts.set(trigram, (trigramCounts.get(trigram) ?? 0) + 1);
  }
  const mostRepeatedTrigram = Math.max(0, ...trigramCounts.values());

  if (uniqueRatio < 0.12 || mostRepeatedTrigram >= 8) {
    return {
      ...(typeof result === "object" ? result : {}),
      text: "",
      lowQuality: true,
    };
  }
  return result;
}

export function isModelLoaded() {
  return Boolean(transcriber);
}

export function getBackend() {
  return activeBackend;
}
