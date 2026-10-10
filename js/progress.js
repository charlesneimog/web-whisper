import { CHUNK_LENGTH_S, STRIDE_LENGTH_S } from "./config.js";

/** Transformers.js v3 calls put for generated tokens and end for each audio window. */
export class AudioProgressStreamer {
    constructor(duration, onProgress, now = () => performance.now()) {
        this.duration = duration;
        this.advance = CHUNK_LENGTH_S - 2 * STRIDE_LENGTH_S;
        this.totalChunks = duration <= CHUNK_LENGTH_S ? 1
            : 1 + Math.ceil((duration - CHUNK_LENGTH_S) / this.advance);
        this.completedChunks = 0;
        this.tokenCount = 0;
        this.nextIsPrompt = true;
        this.onProgress = onProgress;
        this.now = now;
        this.lastNotification = -Infinity;
    }

    report(phase) {
        const completedSeconds = this.completedChunks >= this.totalChunks ? this.duration
            : this.completedChunks === 0 ? 0
                : Math.min(this.duration, this.completedChunks * this.advance + STRIDE_LENGTH_S);
        const currentChunk = Math.min(this.completedChunks + 1, this.totalChunks);
        const startSeconds = (currentChunk - 1) * this.advance;
        this.onProgress({
            phase, completedChunks: this.completedChunks, totalChunks: this.totalChunks,
            tokenCount: this.tokenCount, currentChunk,
            completedSeconds, duration: this.duration,
            startSeconds, endSeconds: Math.min(this.duration, startSeconds + CHUNK_LENGTH_S),
            percent: completedSeconds / this.duration * 100,
        });
        this.lastNotification = this.now();
    }

    put(tokens) {
        if (this.nextIsPrompt) {
            this.nextIsPrompt = false;
            this.tokenCount = 0;
            this.report("decoding");
            return;
        }
        this.tokenCount += tokens[0]?.length ?? 0;
        // Keep long recordings responsive without rebuilding UI on every token.
        if (this.now() - this.lastNotification >= 100) this.report("tokens");
    }

    end() {
        this.completedChunks = Math.min(this.completedChunks + 1, this.totalChunks);
        this.report("chunk");
        this.nextIsPrompt = true;
    }
}
