import {
    AUDIO_SAMPLE_RATE, DEFAULT_LANGUAGE, LONG_AUDIO_THRESHOLD_S, STREAM_BATCH_LENGTH_S,
} from "./config.js";
import {
    decodeAudio, getAudioMetadata, mixToMono, openLowMemoryAudio, primeLowMemoryAudio,
    probeAudio, resample, suspendLowMemoryAudio,
} from "./audio.js";
import {
    configureWasmThreads, detectBackend, getWasmThreadInfo, isModelLoaded, loadModel, transcribe,
} from "./whisper.js";
import { AudioQueue } from "./queue.js";
import { downloadMarkdown, markdownFileName, saveMarkdown, transcriptMarkdown } from "./markdown.js";
import {
    enableButtons, getElements, initTheme, renderQueue, setActivity,
    showAudio, showResult, updateBackend, updateProgress, updateQueueProgress, updateStatus,
} from "./ui.js";

const ui = getElements();
initTheme();
const state = {
    selectedId: null,
    objectUrl: null,
    busy: false,
    active: false,
    directory: null,
    followActive: false,
    displayedResult: null,
    wakeLock: null,
};
const usedNames = new Set();
const queue = new AudioQueue({
    prepare: ensureModel,
    process: processAudio,
    save: saveTranscript,
    onChange: refreshQueue,
});

ui.language.value = DEFAULT_LANGUAGE;
const initialThreadInfo = getWasmThreadInfo();
const selectableThreads = initialThreadInfo.supported ? initialThreadInfo.logicalProcessors : 1;
const recommendedThreads = initialThreadInfo.supported ? initialThreadInfo.requested : 1;
for (let threads = 1; threads <= selectableThreads; threads += 1) {
    const option = document.createElement("option");
    option.value = String(threads);
    option.textContent = `${threads} thread${threads === 1 ? "" : "s"}${threads === recommendedThreads ? " (recommended)" : ""}`;
    option.selected = threads === recommendedThreads;
    ui.threadCount.append(option);
}
ui.folderButton.hidden = typeof window.showDirectoryPicker !== "function";
if (ui.folderButton.hidden) {
    ui.saveDestination.textContent = "Each completed transcript downloads as a separate .md file. Allow multiple downloads when prompted. You can also download each transcript from the queue.";
}

function syncButtons() {
    const busy = state.busy || queue.running;
    const pending = queue.items.filter((item) => item.status === "queued").length;
    enableButtons({ modelLoaded: isModelLoaded(), fileReady: pending > 0, busy });
    ui.transcribeButton.textContent = queue.running ? "Processing…" : `Start queue${pending ? ` (${pending})` : ""}`;
    ui.folderButton.disabled = busy;
    ui.downloadButton.disabled = !queue.items.find((item) => item.id === state.selectedId)?.markdown;
    if (state.active !== busy) {
        state.active = busy;
        setActivity(busy);
    }
}

function refreshQueue() {
    const active = queue.items.find((item) => !["queued", "completed", "failed"].includes(item.status));
    if (state.followActive && active && active.id !== state.selectedId) selectItem(active.id);
    if (state.selectedId !== null && !queue.items.some((item) => item.id === state.selectedId)) {
        selectItem(queue.items[0]?.id ?? null);
    }
    renderQueue(queue.items, state.selectedId, state.busy || queue.running);
    updateQueueProgress(queue.items);
    const selected = queue.items.find((item) => item.id === state.selectedId);
    if (selected) {
        if (selected.metadata) showAudio(selected.file, selected.metadata, state.objectUrl);
        if (state.displayedResult !== selected.result) {
            state.displayedResult = selected.result;
            showResult(selected.result);
        }
        ui.resultNote.textContent = selected.error || (selected.saveError
            ? `Automatic saving failed: ${selected.saveError} Use Download .md to save it.`
            : selected.savedAs || (selected.status === "queued" ? "Waiting in queue." : "Processing audio…"));
        ui.resultNote.classList.toggle("error", Boolean(selected.error || selected.saveError));
    }
    syncButtons();
}

function selectItem(id) {
    const item = queue.items.find((entry) => entry.id === id);
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
    state.selectedId = item?.id ?? null;
    state.objectUrl = item ? URL.createObjectURL(item.file) : null;
    state.displayedResult = item?.result ?? null;
    ui.resultFileName.textContent = item?.file.name ?? "Select a recording from the queue";
    showResult(item?.result ?? "");
    if (item) showAudio(item.file, item.metadata, state.objectUrl);
    else {
        ui.fileName.textContent = "No files queued";
        ui.audioPlayer.removeAttribute("src");
        ui.audioPanel.hidden = true;
        ui.resultNote.textContent = "";
        ui.resultNote.classList.remove("error");
    }
}

function addFiles(files) {
    if (!files?.length) return;
    const added = queue.add(files);
    if (state.selectedId === null) selectItem(added[0].id);
    refreshQueue();
    if (!state.busy && !queue.running) {
        updateProgress(0);
        updateStatus("Audio queued. Start the queue when you’re ready.", {
            detail: "The model loads automatically. Each recording saves to its own Markdown file.",
        });
    }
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
    if (message.includes("out of memory") || message.includes("allocation failed") || message.includes("memory limit")) {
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

async function ensureModel() {
    configureWasmThreads(ui.threadCount.value);
    if (isModelLoaded()) return;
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
            detail: `${info.model} · Saved in ${info.persistent ? "persistent " : ""}browser cache for future visits.`,
        });
    } catch (error) {
        throw new Error(friendlyError(error, "model"), { cause: error });
    }
}

function shouldUseLowMemory(duration) {
    if (ui.processingMode.value === "low-memory") return true;
    if (ui.processingMode.value === "fast") return false;
    return duration >= LONG_AUDIO_THRESHOLD_S;
}

function shiftedChunks(result, offsetSeconds) {
    if (!Array.isArray(result?.chunks)) return [];
    return result.chunks.map((chunk) => ({
        ...chunk,
        timestamp: (chunk.timestamp ?? []).map((time) => Number.isFinite(time) ? time + offsetSeconds : time),
    }));
}

const yieldToBrowser = () => new Promise((resolve) => window.setTimeout(resolve, 50));

async function requestWakeLock() {
    if (document.visibilityState !== "visible" || !navigator.wakeLock?.request) return;
    if (state.wakeLock && !state.wakeLock.released) return;
    state.wakeLock = await navigator.wakeLock.request("screen").catch(() => null);
}

/** Decode and infer a bounded five-minute batch at a time. */
async function processLowMemoryAudio(item, metadata, options, update) {
    const decoder = await openLowMemoryAudio(item.file);
    metadata = decoder.metadata;
    update({ metadata, status: "streaming" });
    const textParts = [];
    const chunks = [];
    let omittedBatches = 0;
    let transcribedSeconds = 0;

    try {
        for (;;) {
            updateProgress(transcribedSeconds / metadata.duration * 100);
            updateStatus("Decoding a low-memory batch…", {
                detail: `${item.file.name} · playback runs in real time and pauses during inference`,
            });
            const batch = await decoder.read(STREAM_BATCH_LENGTH_S, (capture) => {
                update({ status: "streaming" });
                updateStatus("Decoding a low-memory batch…", {
                    detail: `${item.file.name} · captured ${capture.seconds.toFixed(1)} / ${capture.duration.toFixed(1)}s · bounded memory`,
                });
                updateProgress(transcribedSeconds / capture.duration * 100);
            });
            if (!batch) break;

            update({ status: "transcribing" });
            updateStatus("Transcribing the captured batch…", {
                detail: `${item.file.name} · ${batch.startSeconds.toFixed(1)}–${batch.endSeconds.toFixed(1)}s`,
            });
            let prepared = batch.samples;
            if (metadata.sampleRate !== AUDIO_SAMPLE_RATE) {
                prepared = await resample(prepared, metadata.sampleRate, AUDIO_SAMPLE_RATE);
            }
            const result = await transcribe(prepared, options, (progress) => {
                const completedSeconds = Math.min(
                    batch.endSeconds,
                    batch.startSeconds + progress.completedSeconds,
                );
                const percent = completedSeconds / metadata.duration * 100;
                update({ progress: percent });
                updateProgress(percent);
                updateStatus(
                    progress.completedChunks === progress.totalChunks
                        ? "Finalizing the current batch…"
                        : "Transcribing a low-memory batch…",
                    { detail: `${item.file.name} · ${completedSeconds.toFixed(1)} / ${metadata.duration.toFixed(1)}s complete · ${progress.tokenCount} tokens in current segment` },
                );
            });

            if (result?.lowQuality) {
                omittedBatches += 1;
            } else {
                const text = String(result?.text ?? "").trim();
                if (text) textParts.push(text);
                chunks.push(...shiftedChunks(result, batch.startSeconds));
                update({ result: { text: textParts.join(" "), chunks: [...chunks] } });
            }
            transcribedSeconds = batch.endSeconds;
            // Drop the batch Float32Array before the next capture and give the
            // renderer/GC a turn after sustained inference.
            await yieldToBrowser();
        }
    } finally {
        decoder.close();
    }

    if (!textParts.length && omittedBatches) {
        throw new Error("The model detected an unreliable transcript in every audio batch. Choose the spoken language explicitly, check the recording, and retry this file.");
    }
    return {
        result: { text: textParts.join(" ").trim(), chunks, omittedBatches },
        metadata,
    };
}

/** Decode only the current recording; release its PCM buffers when this job ends. */
async function processAudio(item, update) {
    let context = "audio";
    try {
        const options = {
            language: ui.language.value,
            task: ui.task.value,
            returnTimestamps: ui.timestamps.checked,
        };

        let probed = null;
        if (ui.processingMode.value !== "fast") {
            updateProgress(null);
            updateStatus("Reading audio metadata…", { detail: item.file.name });
            probed = await probeAudio(item.file);
            update({ metadata: probed });
        }

        if (probed && shouldUseLowMemory(probed.duration)) {
            context = "inference";
            const processed = await processLowMemoryAudio(item, probed, options, update);
            return {
                ...processed,
                markdown: transcriptMarkdown(item.file.name, processed.result, options),
                outputName: item.outputName || markdownFileName(item.file.name, usedNames),
            };
        }

        updateProgress(null);
        updateStatus("Decoding audio…", { detail: item.file.name });
        const decoded = await decodeAudio(item.file);
        const metadata = getAudioMetadata(decoded);
        update({ metadata });
        const mono = mixToMono(decoded);
        let prepared = mono;
        if (decoded.sampleRate !== AUDIO_SAMPLE_RATE) {
            updateStatus("Resampling…", { detail: item.file.name });
            prepared = await resample(mono, decoded.sampleRate, AUDIO_SAMPLE_RATE);
        }
        context = "inference";
        update({ status: "transcribing" });
        updateProgress(null);
        updateStatus("Running inference…", { detail: item.file.name });
        const result = await transcribe(prepared, options, (progress) => {
            const percent = progress.percent;
            update({ progress: percent });
            updateProgress(percent);
            const index = queue.items.indexOf(item) + 1;
            updateStatus(
                progress.phase === "start" ? "Preparing audio features…"
                    : progress.completedChunks === progress.totalChunks
                    ? "Finalizing transcript…"
                    : `Transcribing file ${index} of ${queue.items.length}…`,
                { detail: `${item.file.name} · ${progress.completedSeconds.toFixed(1)} / ${progress.duration.toFixed(1)}s complete · ${progress.tokenCount} tokens in current segment` },
            );
        });
        if (result?.lowQuality) {
            throw new Error("The model detected an unreliable transcript. Choose the spoken language explicitly, check the recording, and retry this file.");
        }
        return {
            result,
            metadata,
            markdown: transcriptMarkdown(item.file.name, result, options),
            outputName: item.outputName || markdownFileName(item.file.name, usedNames),
        };
    } catch (error) {
        throw new Error(friendlyError(error, context), { cause: error });
    }
}

async function saveTranscript(item) {
    updateStatus("Saving Markdown…", { detail: item.file.name });
    if (state.directory) {
        const name = await saveMarkdown(state.directory, item.outputName, item.markdown);
        return `Saved ${name} to ${state.directory.name}.`;
    }
    downloadMarkdown(item.outputName, item.markdown);
    return `Download requested: ${item.outputName}.`;
}

ui.fileInput.addEventListener("change", () => {
    addFiles(ui.fileInput.files);
    ui.fileInput.value = "";
});

for (const eventName of ["dragenter", "dragover"]) {
    ui.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        ui.dropZone.classList.add("dragging");
    });
}
for (const eventName of ["dragleave", "drop"]) {
    ui.dropZone.addEventListener(eventName, (event) => {
        event.preventDefault();
        ui.dropZone.classList.remove("dragging");
    });
}
ui.dropZone.addEventListener("drop", (event) => addFiles(event.dataTransfer?.files));

ui.queueList.addEventListener("click", (event) => {
    const button = event.target.closest("button[data-action]");
    if (!button) return;
    const id = Number(button.dataset.id);
    if (button.dataset.action === "select") {
        state.followActive = false;
        selectItem(id);
        refreshQueue();
    } else if (button.dataset.action === "remove") queue.remove(id);
    else if (button.dataset.action === "retry") queue.retry(id);
});

ui.folderButton.addEventListener("click", async () => {
    state.busy = true;
    syncButtons();
    try {
        state.directory = await window.showDirectoryPicker({ mode: "readwrite" });
        ui.saveDestination.textContent = `Save each Markdown file to: ${state.directory.name}`;
        ui.folderButton.textContent = "Change folder";
    } catch (error) {
        if (error.name !== "AbortError") updateStatus(`Could not choose a save folder: ${error.message}`, { error: true });
    } finally {
        state.busy = false;
        refreshQueue();
    }
});

ui.loadButton.addEventListener("click", async () => {
    state.busy = true;
    syncButtons();
    try {
        await ensureModel();
    } catch (error) {
        updateProgress(0);
        updateStatus(error.message, { error: true });
    } finally {
        state.busy = false;
        refreshQueue();
    }
});

ui.transcribeButton.addEventListener("click", async () => {
    if (state.busy || queue.running) return;
    state.followActive = true;
    // Prime the media context during the click even if model loading follows.
    primeLowMemoryAudio().catch(() => {});
    try {
        await requestWakeLock();
        await queue.run();
        const completed = queue.items.filter((item) => item.status === "completed").length;
        const failed = queue.items.filter((item) => item.status === "failed").length;
        const unsaved = queue.items.filter((item) => item.saveError).length;
        const lastItem = queue.items.at(-1);
        updateProgress(lastItem?.status === "failed" ? lastItem.progress : 100);
        updateStatus(failed || unsaved ? "Queue finished with issues." : "Queue finished.", {
            error: Boolean(failed || unsaved),
            detail: `${completed} completed · ${failed} failed${unsaved ? ` · ${unsaved} need manual saving` : ""}`,
        });
    } catch (error) {
        updateProgress(0);
        updateStatus(error.message, { error: true });
    } finally {
        await state.wakeLock?.release?.().catch(() => {});
        state.wakeLock = null;
        await suspendLowMemoryAudio().catch(() => {});
    }
});

ui.downloadButton.addEventListener("click", () => {
    const item = queue.items.find((entry) => entry.id === state.selectedId);
    if (item?.markdown) downloadMarkdown(item.outputName, item.markdown);
});

ui.copyButton.addEventListener("click", async () => {
    try {
        await navigator.clipboard.writeText(ui.transcription.value);
        const previous = ui.copyButton.textContent;
        ui.copyButton.textContent = "Copied";
        window.setTimeout(() => { ui.copyButton.textContent = previous; }, 1_200);
    } catch {
        ui.transcription.select();
        updateStatus("Select the transcript and copy it manually.");
    }
});

window.addEventListener("beforeunload", (event) => {
    if (queue.running) {
        event.preventDefault();
        event.returnValue = "";
    }
});
window.addEventListener("pagehide", () => {
    if (state.objectUrl) URL.revokeObjectURL(state.objectUrl);
});
document.addEventListener("visibilitychange", () => {
    if (queue.running && document.visibilityState === "visible") requestWakeLock();
});

detectBackend()
    .then((backend) => updateBackend(backend, false, backend === "wasm" ? getWasmThreadInfo().active : 1))
    .catch(() => updateStatus("This browser cannot run WebGPU or WASM inference.", { error: true }));
refreshQueue();
