import { AUDIO_SAMPLE_RATE, DEFAULT_LANGUAGE } from "./config.js";
import { decodeAudio, getAudioMetadata, mixToMono, resample } from "./audio.js";
import { detectBackend, isModelLoaded, loadModel, transcribe } from "./whisper.js";
import {
    enableButtons,
    getElements,
    initTheme,
    setActivity,
    showAudio,
    showResult,
    updateBackend,
    updateProgress,
    updateStatus,
} from "./ui.js";

const ui = getElements();
initTheme();
const state = {
    decodedAudio: null,
    selectedFile: null,
    objectUrl: null,
    busy: false,
};

ui.language.value = DEFAULT_LANGUAGE;

function syncButtons() {
    enableButtons({
        modelLoaded: isModelLoaded(),
        fileReady: Boolean(state.decodedAudio),
        busy: state.busy,
    });
}

function setBusy(busy) {
    state.busy = busy;
    setActivity(busy);
    syncButtons();
}

function bytes(value) {
    if (!Number.isFinite(value) || value <= 0) return "";
    const units = ["B", "KB", "MB", "GB"];
    const index = Math.min(Math.floor(Math.log(value) / Math.log(1024)), units.length - 1);
    return `${(value / 1024 ** index).toFixed(index > 1 ? 1 : 0)} ${units[index]}`;
}

function friendlyError(error, context) {
    const raw = `${error?.message ?? error}`;
    const message = raw.toLowerCase();
    if (context === "model" && (typeof error === "number" || /^\d+$/.test(raw))) {
        return "ONNX Runtime could not initialize the model. The browser may be low on memory; close other tabs and try loading it again.";
    }
    if (message.includes("out of memory") || message.includes("allocation") || message.includes("memory")) {
        return "The model ran out of memory. Close other tabs, try a shorter recording, or use a smaller model in config.js.";
    }
    if (message.includes("fetch") || message.includes("network") || message.includes("download")) {
        return "The model download failed. Check your connection and make sure the model is publicly accessible.";
    }
    if (message.includes("onnx") || message.includes("session") || message.includes("tensor")) {
        return "ONNX Runtime could not run the model on this device. Reload the page to try the WASM fallback.";
    }
    return context === "model" ? `The model could not be loaded: ${raw}` : raw;
}

/** Decode a newly selected file once, retaining its AudioBuffer for transcription. */
async function selectFile(file) {
    if (!file) return;
    setBusy(true);
    updateProgress(null);
    updateStatus("Decoding audio…", { detail: file.name });
    try {
        const decoded = await decodeAudio(file);
        if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
        state.objectUrl = URL.createObjectURL(file);
        state.selectedFile = file;
        state.decodedAudio = decoded;
        showAudio(file, getAudioMetadata(decoded), state.objectUrl);
        updateProgress(0);
        updateStatus(
            isModelLoaded()
                ? "Audio ready. Start transcription when you’re ready."
                : "Audio ready. Load the model to continue.",
        );
    } catch (error) {
        state.selectedFile = null;
        state.decodedAudio = null;
        updateProgress(0);
        updateStatus(friendlyError(error, "audio"), { error: true });
    } finally {
        setBusy(false);
    }
}

ui.fileInput.addEventListener("change", () => selectFile(ui.fileInput.files?.[0]));

for (const eventName of ["dragenter", "dragover"]) {
    ui.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        if (!state.busy) ui.dropZone.classList.add("dragging");
    });
}

for (const eventName of ["dragleave", "drop"]) {
    ui.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        ui.dropZone.classList.remove("dragging");
    });
}

ui.dropZone.addEventListener("drop", (event) => {
    if (!state.busy) selectFile(event.dataTransfer?.files?.[0]);
});

ui.loadButton.addEventListener("click", async () => {
    setBusy(true);
    updateProgress(null);
    updateStatus("Loading model…", { detail: "Checking the browser cache and model repository." });
    try {
        const info = await loadModel((progress) => {
            if (progress.status === "fallback") {
                updateBackend("wasm", true, progress.threads.active);
                updateProgress(0);
                updateStatus("WebGPU initialization failed. Falling back to WASM…", {
                    detail: progress.threads.supported
                        ? `Using ${progress.threads.active} of ${progress.threads.logicalProcessors} logical processors.`
                        : "WASM threading needs cross-origin isolation; using one processor.",
                });
                return;
            }
            updateBackend(progress.backend, progress.fallback, progress.threads?.active);
            const measurable = progress.status === "progress" && (progress.total > 0 || progress.percent > 0);
            updateProgress(measurable ? progress.percent : null);
            const action = progress.status === "progress" ? "Downloading" : "Preparing";
            const transfer = progress.total ? `${bytes(progress.loaded)} / ${bytes(progress.total)}` : progress.file;
            updateStatus(`${action} ${progress.kind}…`, { detail: transfer });
        });
        updateBackend(info.backend, false, info.threads?.active);
        updateProgress(100);
        updateStatus("Model ready.", {
            detail: `${info.model}${
                info.threads ? ` · ${info.threads.active} CPU thread${info.threads.active === 1 ? "" : "s"}` : ""
            } · ${
                info.persistent
                    ? "Saved in persistent browser cache for future visits."
                    : "Saved in browser cache for future visits."
            }`,
        });
    } catch (error) {
        updateProgress(0);
        updateStatus(friendlyError(error, "model"), { error: true });
    } finally {
        setBusy(false);
    }
});

ui.transcribeButton.addEventListener("click", async () => {
    if (!state.decodedAudio || !isModelLoaded()) return;
    setBusy(true);
    showResult("");
    updateProgress(2);
    updateStatus("Preparing audio…");

    try {
        const mono = mixToMono(state.decodedAudio);
        let prepared = mono;
        if (state.decodedAudio.sampleRate !== AUDIO_SAMPLE_RATE) {
            updateProgress(6);
            updateStatus("Resampling…", {
                detail: `${state.decodedAudio.sampleRate.toLocaleString()} Hz → ${AUDIO_SAMPLE_RATE.toLocaleString()} Hz`,
            });
            prepared = await resample(mono, state.decodedAudio.sampleRate, AUDIO_SAMPLE_RATE);
        }

        updateProgress(null);
        updateStatus("Running inference…", { detail: "The first chunk can take a little longer." });
        const result = await transcribe(
            prepared,
            {
                language: ui.language.value,
                task: ui.task.value,
                returnTimestamps: ui.timestamps.checked,
            },
            (progress) => {
                const percent = (progress.completedChunks / progress.totalChunks) * 100;
                if (progress.phase === "start") {
                    updateProgress(0);
                    updateStatus(`Processing chunk 1 of ${progress.totalChunks}…`, {
                        detail: `0 of ${progress.totalChunks} chunks complete · 0%`,
                    });
                } else if (progress.phase === "tokens") {
                    updateProgress(percent);
                    updateStatus(
                        `Decoding chunk ${Math.min(progress.completedChunks + 1, progress.totalChunks)} of ${progress.totalChunks}…`,
                        {
                            detail: `${progress.completedChunks} of ${progress.totalChunks} chunks complete · ${Math.round(percent)}% · ${progress.tokenCount} tokens`,
                        },
                    );
                } else if (progress.phase === "chunk") {
                    updateProgress(percent);
                    const nextChunk = Math.min(progress.completedChunks + 1, progress.totalChunks);
                    updateStatus(
                        progress.completedChunks === progress.totalChunks
                            ? "Finalizing transcript…"
                            : `Processing chunk ${nextChunk} of ${progress.totalChunks}…`,
                        {
                            detail: `${progress.completedChunks} of ${progress.totalChunks} chunks complete · ${Math.round(percent)}%`,
                        },
                    );
                }
            },
        );

        showResult(result);
        updateProgress(100);
        if (result?.lowQuality) {
            updateStatus("The model detected a repetitive, unreliable transcript.", {
                error: true,
                detail: "Choose the spoken language explicitly and check that the recording contains clear speech, then try again.",
            });
        } else {
            updateStatus("Finished.", {
                detail: `Processed ${(prepared.length / AUDIO_SAMPLE_RATE).toFixed(1)} seconds of audio locally.`,
            });
        }
    } catch (error) {
        updateProgress(0);
        updateStatus(friendlyError(error, "inference"), { error: true });
    } finally {
        setBusy(false);
    }
});

ui.copyButton.addEventListener("click", async () => {
    try {
        await navigator.clipboard.writeText(ui.transcription.value);
        const previous = ui.copyButton.textContent;
        ui.copyButton.textContent = "Copied";
        window.setTimeout(() => {
            ui.copyButton.textContent = previous;
        }, 1_200);
    } catch {
        ui.transcription.select();
        updateStatus("Select the transcript and copy it manually.");
    }
});

window.addEventListener("beforeunload", () => {
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
});

// Backend detection is lightweight; the model itself is never loaded until click.
detectBackend()
    .then(updateBackend)
    .catch(() => updateStatus("This browser cannot run WebGPU or WASM inference.", { error: true }));

syncButtons();
