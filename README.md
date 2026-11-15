# Web Whisper

Private audio transcription in your browser with Whisper and Transformers.js.

1. Add one or more audio files with the file picker or drag and drop. Additional uploads join the queue.
2. Set the language, transcription or translation task, and optional timestamps.
3. Choose a save folder if your browser supports it. Otherwise, each completed transcript downloads as a separate Markdown file; allow multiple downloads if the browser asks.
4. Click **Start queue**. The model loads automatically and recordings are decoded and transcribed one at a time. You can add more files while processing.

For recordings longer than 20 minutes, **Automatic** processing uses a bounded-memory path intended for multi-hour audio. It captures five minutes of mono audio at a time in real time, pauses playback while that batch is transcribed, releases its PCM data, and then continues. This is intentionally slower than full-file decoding, but avoids expanding a two-hour recording into several large in-memory buffers. Choose **Low memory** to use this path for every file, or **Fast** to retain whole-file decoding. Keep the tab visible when possible and leave the device awake until it finishes.

The **CPU threads** setting is applied when the WASM model loads. The conservative default is two threads; one is the gentlest option, while higher values may transcribe faster but make the browser less responsive. Threading above one requires cross-origin isolation, which the included service worker enables on supported browsers.

Select any queue entry to preview its audio, read or copy its transcript, and download its `.md` file again. Failed recordings show an error and can be retried without rerunning completed files. Failed saves retain the transcript for manual download. Markdown filenames follow the audio filename, with suffixes added to avoid collisions or overwriting files in the chosen folder.

The current file bar measures completed audio, accounting for overlapping inference windows. Animated activity, elapsed time, and generated token counts show ongoing decoding between those updates. The queue bar tracks all processed recordings, including failed entries. Keep the tab open until processing finishes.

Serve this directory with a static HTTP server and open it in a browser. The first model load needs internet access; model files are cached for future visits. Audio stays on your device.

Run the queue, Markdown export, and progress regression checks with a recent Node.js version (tested with Node.js 26):

```sh
node --test --test-isolation=none tests/*.test.mjs
```

The inference test substitutes the model runtime to verify the Transformers.js v3 streamer contract without downloading model weights.
