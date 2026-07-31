import { AUDIO_SAMPLE_RATE, SUPPORTED_EXTENSIONS } from "./config.js";

let sharedAudioContext = null;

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
    if (!(file instanceof File)) {
        throw new TypeError("Please choose a valid audio file.");
    }

    const extension = file.name.split(".").pop()?.toLowerCase() ?? "";
    const claimsAudioMime = file.type.startsWith("audio/");
    if (!SUPPORTED_EXTENSIONS.has(extension) && !claimsAudioMime) {
        throw new Error("Unsupported file type. Choose WAV, MP3, OGG, WebM, M4A, AAC, or FLAC.");
    }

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
