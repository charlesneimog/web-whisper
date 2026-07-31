const elements = {
    fileInput: document.querySelector("#file-input"),
    dropZone: document.querySelector("#drop-zone"),
    fileName: document.querySelector("#file-name"),
    audioPanel: document.querySelector("#audio-panel"),
    audioPlayer: document.querySelector("#audio-player"),
    metaDuration: document.querySelector("#meta-duration"),
    metaRate: document.querySelector("#meta-rate"),
    metaChannels: document.querySelector("#meta-channels"),
    language: document.querySelector("#language-select"),
    task: document.querySelector("#task-select"),
    timestamps: document.querySelector("#timestamps-checkbox"),
    loadButton: document.querySelector("#load-model-button"),
    transcribeButton: document.querySelector("#transcribe-button"),
    copyButton: document.querySelector("#copy-button"),
    status: document.querySelector("#status-text"),
    statusLine: document.querySelector(".status-line"),
    activityIndicator: document.querySelector("#activity-indicator"),
    elapsedTime: document.querySelector("#elapsed-time"),
    progress: document.querySelector("#progress-bar"),
    progressLabel: document.querySelector("#progress-label"),
    progressDetail: document.querySelector("#progress-detail"),
    backend: document.querySelector("#backend-badge"),
    transcription: document.querySelector("#transcription"),
    segmentsPanel: document.querySelector("#segments-panel"),
    segmentsList: document.querySelector("#segments-list"),
    themeButton: document.querySelector("#theme-button"),
};

let activityStartedAt = 0;
let activityTimer = null;

export function getElements() {
    return elements;
}

export function updateStatus(message, { error = false, detail = "" } = {}) {
    elements.status.textContent = message;
    elements.progressDetail.textContent = detail;
    elements.statusLine.classList.toggle("error", error);
}

/** Make long downloads and model initialization visibly active. */
export function setActivity(active) {
    window.clearInterval(activityTimer);
    activityTimer = null;
    elements.statusLine.classList.toggle("working", active);
    elements.elapsedTime.hidden = !active;

    if (!active) return;
    activityStartedAt = performance.now();
    const updateElapsed = () => {
        const seconds = Math.floor((performance.now() - activityStartedAt) / 1_000);
        elements.elapsedTime.textContent = `${seconds}s`;
    };
    updateElapsed();
    activityTimer = window.setInterval(updateElapsed, 1_000);
}

/** Set determinate progress, or pass null to show an animated inference state. */
export function updateProgress(percent) {
    if (percent === null) {
        elements.progress.removeAttribute("value");
        elements.progressLabel.textContent = "Working";
        return;
    }
    const bounded = Math.max(0, Math.min(100, Number(percent) || 0));
    elements.progress.value = bounded;
    elements.progressLabel.textContent = `${Math.round(bounded)}%`;
}

export function enableButtons({ modelLoaded, fileReady, busy }) {
    elements.loadButton.disabled = busy || modelLoaded;
    elements.transcribeButton.disabled = busy || !modelLoaded || !fileReady;
    elements.fileInput.disabled = busy;
    elements.language.disabled = busy;
    elements.task.disabled = busy;
    elements.timestamps.disabled = busy;
}

export function updateBackend(backend, fallback = false, threads = 1) {
    const name = backend === "webgpu" ? "WebGPU" : "WASM";
    const threadLabel = backend === "wasm" && threads > 1 ? ` · ${threads} threads` : "";
    elements.backend.textContent = `${name}${fallback ? " fallback" : ""}${threadLabel}`;
}

export function initTheme() {
    const stored = localStorage.getItem("whisper-theme");
    const preferred = window.matchMedia("(prefers-color-scheme: light)").matches ? "light" : "dark";
    setTheme(stored === "light" || stored === "dark" ? stored : preferred);
    elements.themeButton.addEventListener("click", () => {
        const next = document.documentElement.dataset.theme === "dark" ? "light" : "dark";
        setTheme(next);
        localStorage.setItem("whisper-theme", next);
    });
}

function setTheme(theme) {
    document.documentElement.dataset.theme = theme;
    const nextTheme = theme === "dark" ? "light" : "dark";
    elements.themeButton.setAttribute("aria-label", `Switch to ${nextTheme} theme`);
    elements.themeButton.querySelector(".theme-icon").textContent = theme === "dark" ? "☼" : "☾";
}

export function showAudio(file, metadata, objectUrl) {
    elements.fileName.textContent = file.name;
    elements.audioPlayer.src = objectUrl;
    elements.audioPanel.hidden = false;
    elements.metaDuration.textContent = formatDuration(metadata.duration);
    elements.metaRate.textContent = `${metadata.sampleRate.toLocaleString()} Hz`;
    elements.metaChannels.textContent = String(metadata.channels);
}

function formatTime(seconds) {
    if (!Number.isFinite(seconds)) return "—";
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const secs = seconds % 60;
    const base = `${String(minutes).padStart(2, "0")}:${secs.toFixed(1).padStart(4, "0")}`;
    return hours ? `${String(hours).padStart(2, "0")}:${base}` : base;
}

function formatDuration(seconds) {
    const whole = Math.round(seconds);
    const minutes = Math.floor(whole / 60);
    const secs = whole % 60;
    return `${minutes}:${String(secs).padStart(2, "0")}`;
}

/** Render final text and optional Whisper timestamp chunks without using HTML strings. */
export function showResult(result) {
    const text = typeof result === "string" ? result : (result?.text ?? "");
    elements.transcription.value = text.trim();
    elements.copyButton.disabled = !elements.transcription.value;
    elements.segmentsList.replaceChildren();

    const chunks = typeof result === "object" && Array.isArray(result?.chunks) ? result.chunks : [];
    elements.segmentsPanel.hidden = chunks.length === 0;
    for (const chunk of chunks) {
        const item = document.createElement("li");
        const time = document.createElement("span");
        const content = document.createElement("span");
        time.className = "timestamp";
        const [start, end] = chunk.timestamp ?? [NaN, NaN];
        time.textContent = `${formatTime(start)} — ${formatTime(end)}`;
        content.textContent = String(chunk.text ?? "").trim();
        item.append(time, content);
        elements.segmentsList.append(item);
    }
}
