import { AUDIO_SAMPLE_RATE, SUPPORTED_EXTENSIONS } from "./config.js";

let sharedAudioContext = null;
let streamingAudioContext = null;

function validateAudioFile(file) {
    if (!(file instanceof File)) {
        throw new TypeError("Please choose a valid audio file.");
    }

    const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
    const claimsAudioMime = file.type.startsWith("audio/");
    if (!SUPPORTED_EXTENSIONS.has(extension) && !claimsAudioMime) {
        throw new Error("Unsupported file type. Choose WAV, MP3, OGG, WebM, M4A, AAC, or FLAC.");
    }
}

/** Return one reusable decoding context, avoiding repeated hardware allocation. */
function getAudioContext() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) {
        throw new Error("This browser does not provide the Web Audio API.");
    }
    sharedAudioContext ??= new AudioContextClass();
    return sharedAudioContext;
}

/** Validate by extension/MIME, then decode any browser-supported audio container. */
export async function decodeAudio(file) {
    validateAudioFile(file);

    try {
        const encodedAudio = await file.arrayBuffer();
        return await getAudioContext().decodeAudioData(encodedAudio);
    } catch (error) {
        throw new Error(
            "The browser could not decode this audio file. The codec may not be supported or the file may be damaged.",
            { cause: error },
        );
    }
}

function createStreamingContext() {
    const AudioContextClass = window.AudioContext || window.webkitAudioContext;
    if (!AudioContextClass) throw new Error("This browser does not provide the Web Audio API.");
    try {
        return new AudioContextClass({ sampleRate: AUDIO_SAMPLE_RATE, latencyHint: "playback" });
    } catch {
        // Some Safari versions reject a requested sample rate. The bounded
        // batches are resampled after capture when the hardware rate is used.
        return new AudioContextClass({ latencyHint: "playback" });
    }
}

/**
 * Create/resume the low-memory context while handling a user click. Browsers
 * may otherwise reject audio playback after a long asynchronous model load.
 */
export function primeLowMemoryAudio() {
    streamingAudioContext ??= createStreamingContext();
    return streamingAudioContext.resume();
}

/** Release the audio device after a queue while keeping the context reusable. */
export function suspendLowMemoryAudio() {
    return streamingAudioContext?.suspend?.() ?? Promise.resolve();
}

function waitForMediaMetadata(media) {
    if (media.readyState >= HTMLMediaElement.HAVE_METADATA) return Promise.resolve();
    return new Promise((resolve, reject) => {
        const cleanup = () => {
            media.removeEventListener("loadedmetadata", loaded);
            media.removeEventListener("error", failed);
        };
        const loaded = () => { cleanup(); resolve(); };
        const failed = () => {
            cleanup();
            reject(new Error("The browser could not read this audio file's metadata or codec."));
        };
        media.addEventListener("loadedmetadata", loaded, { once: true });
        media.addEventListener("error", failed, { once: true });
        media.load();
    });
}

/** Read duration without expanding the complete recording into PCM memory. */
export async function probeAudio(file) {
    validateAudioFile(file);
    const media = document.createElement("audio");
    const url = URL.createObjectURL(file);
    media.preload = "metadata";
    media.src = url;
    try {
        await waitForMediaMetadata(media);
        if (!Number.isFinite(media.duration) || media.duration <= 0) {
            throw new Error("The audio file does not report a usable duration.");
        }
        return { duration: media.duration, sampleRate: null, channels: null, frames: null };
    } finally {
        media.removeAttribute("src");
        media.load();
        URL.revokeObjectURL(url);
    }
}

/**
 * Incrementally decode through an HTMLMediaElement. Only one caller-selected
 * batch is retained as mono PCM, so multi-hour compressed files do not expand
 * into a multi-gigabyte AudioBuffer. Capture intentionally runs at real time;
 * inference pauses playback, keeping CPU and memory pressure bounded.
 */
export async function openLowMemoryAudio(file) {
    validateAudioFile(file);
    streamingAudioContext ??= createStreamingContext();
    await streamingAudioContext.resume();

    const context = streamingAudioContext;
    const media = document.createElement("audio");
    const url = URL.createObjectURL(file);
    media.preload = "auto";
    media.src = url;
    media.playsInline = true;
    try {
        await waitForMediaMetadata(media);
    } catch (error) {
        media.removeAttribute("src");
        media.load();
        URL.revokeObjectURL(url);
        throw error;
    }
    if (!Number.isFinite(media.duration) || media.duration <= 0) {
        media.removeAttribute("src");
        media.load();
        URL.revokeObjectURL(url);
        throw new Error("The audio file does not report a usable duration.");
    }

    const source = context.createMediaElementSource(media);
    // ScriptProcessor is deliberately used as a compatibility fallback here:
    // it lets a build-free static site consume decoded PCM incrementally.
    const processor = context.createScriptProcessor(4096, 1, 1);
    const silentOutput = context.createGain();
    silentOutput.gain.value = 0;
    source.connect(processor);
    processor.connect(silentOutput);
    silentOutput.connect(context.destination);

    const sampleRate = context.sampleRate;
    const totalSamples = Math.ceil(media.duration * sampleRate);
    let deliveredSamples = 0;
    let pending = new Float32Array(0);
    let closed = false;
    let exhausted = false;

    async function read(maxSeconds, onProgress = () => {}) {
        if (closed) throw new Error("The low-memory audio decoder is closed.");
        const remaining = totalSamples - deliveredSamples;
        if (exhausted || remaining <= 0) return null;
        const targetLength = Math.min(remaining, Math.ceil(maxSeconds * sampleRate));
        const output = new Float32Array(targetLength);
        let written = Math.min(pending.length, targetLength);
        if (written) output.set(pending.subarray(0, written));
        pending = pending.subarray(written).slice();

        if (written < targetLength) await new Promise((resolve, reject) => {
            let settled = false;
            let lastProgressAt = -Infinity;
            const finish = () => {
                if (settled) return;
                settled = true;
                media.pause();
                processor.onaudioprocess = null;
                media.removeEventListener("ended", ended);
                media.removeEventListener("error", failed);
                resolve();
            };
            const ended = () => {
                exhausted = true;
                finish();
            };
            const failed = () => {
                if (settled) return;
                settled = true;
                processor.onaudioprocess = null;
                media.removeEventListener("ended", ended);
                media.removeEventListener("error", failed);
                reject(new Error("The browser stopped while decoding this audio file."));
            };
            media.addEventListener("ended", ended, { once: true });
            media.addEventListener("error", failed, { once: true });
            processor.onaudioprocess = (event) => {
                if (settled) return;
                const input = event.inputBuffer.getChannelData(0);
                const count = Math.min(input.length, targetLength - written);
                output.set(input.subarray(0, count), written);
                written += count;
                if (count < input.length) pending = input.slice(count);
                const now = performance.now();
                if (now - lastProgressAt >= 500 || written >= targetLength) {
                    onProgress({
                        capturedSamples: deliveredSamples + written,
                        totalSamples,
                        seconds: (deliveredSamples + written) / sampleRate,
                        duration: totalSamples / sampleRate,
                        percent: (deliveredSamples + written) / totalSamples * 100,
                    });
                    lastProgressAt = now;
                }
                if (written >= targetLength) finish();
            };
            media.play().catch((error) => {
                if (settled) return;
                settled = true;
                processor.onaudioprocess = null;
                media.removeEventListener("ended", ended);
                media.removeEventListener("error", failed);
                reject(new Error("The browser blocked low-memory audio playback. Start the queue again and keep this tab active.", { cause: error }));
            });
        });

        if (written === 0) return null;
        const startSeconds = deliveredSamples / sampleRate;
        deliveredSamples += written;
        return {
            samples: written === output.length ? output : output.slice(0, written),
            startSeconds,
            endSeconds: deliveredSamples / sampleRate,
        };
    }

    function close() {
        if (closed) return;
        closed = true;
        media.pause();
        processor.onaudioprocess = null;
        source.disconnect();
        processor.disconnect();
        silentOutput.disconnect();
        media.removeAttribute("src");
        media.load();
        URL.revokeObjectURL(url);
        pending = new Float32Array(0);
    }

    return {
        read,
        close,
        metadata: {
            duration: media.duration,
            sampleRate,
            channels: 1,
            frames: totalSamples,
            lowMemory: true,
        },
    };
}

/**
 * Mix every source channel with equal weight. Whisper models are trained on a
 * single waveform, so mono avoids treating left/right channels as separate audio.
 */
export function mixToMono(audioBuffer) {
    const { numberOfChannels, length } = audioBuffer;
    if (numberOfChannels === 1) {
        return audioBuffer.getChannelData(0);
    }

    const mono = new Float32Array(length);
    const scale = 1 / numberOfChannels;
    for (let channel = 0; channel < numberOfChannels; channel += 1) {
        const data = audioBuffer.getChannelData(channel);
        for (let sample = 0; sample < length; sample += 1) {
            mono[sample] += data[sample] * scale;
        }
    }
    return mono;
}

/**
 * Resample with the browser's band-limited Web Audio renderer. Whisper expects
 * 16 kHz because its feature extractor and learned time scale were trained at
 * that rate; passing another rate would make speech run at the wrong speed.
 */
export async function resample(samples, sourceRate, targetRate = AUDIO_SAMPLE_RATE) {
    if (sourceRate === targetRate) return samples;
    if (!Number.isFinite(sourceRate) || sourceRate <= 0 || samples.length === 0) {
        throw new Error("The decoded audio has an invalid sample rate or no samples.");
    }

    const outputLength = Math.ceil((samples.length * targetRate) / sourceRate);
    const OfflineContext = window.OfflineAudioContext || window.webkitOfflineAudioContext;
    if (!OfflineContext) {
        throw new Error("This browser cannot resample audio with OfflineAudioContext.");
    }

    const context = new OfflineContext(1, outputLength, targetRate);
    const sourceBuffer = context.createBuffer(1, samples.length, sourceRate);
    sourceBuffer.copyToChannel(samples, 0);
    const source = context.createBufferSource();
    source.buffer = sourceBuffer;
    source.connect(context.destination);
    source.start(0);
    const rendered = await context.startRendering();
    return rendered.getChannelData(0);
}

/** Extract the user-facing properties of a decoded Web Audio buffer. */
export function getAudioMetadata(audioBuffer) {
    return {
        duration: audioBuffer.duration,
        sampleRate: audioBuffer.sampleRate,
        channels: audioBuffer.numberOfChannels,
        frames: audioBuffer.length,
    };
}
