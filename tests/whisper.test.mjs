import assert from "node:assert/strict";
import { registerHooks } from "node:module";
import test from "node:test";

test("Whisper uses supported streamer events for every window and preserves inference options", async () => {
    const loader = registerHooks({
        resolve(specifier, context, nextResolve) {
            if (!specifier.startsWith("https://cdn.jsdelivr.net/npm/@huggingface/transformers@")) {
                return nextResolve(specifier, context);
            }
            const source = `
                export const env = { backends: { onnx: { wasm: {} } } };
                export async function pipeline() { return globalThis.whisperTestPipeline; }
            `;
            return { url: `data:text/javascript,${encodeURIComponent(source)}`, shortCircuit: true };
        },
    });
    let options;
    globalThis.whisperTestPipeline = async (audio, passedOptions) => {
        options = passedOptions;
        const count = audio.length <= 480_000 ? 1 : 1 + Math.ceil((audio.length - 480_000) / 320_000);
        for (let index = 0; index < count; index++) {
            // Match v3's model.generate contract: prompt, generated tokens, end.
            passedOptions.streamer.put([[1n, 2n, 3n]]);
            passedOptions.streamer.put([[4n]]);
            passedOptions.streamer.end();
        }
        return { text: "A clear transcript.", chunks: [{ timestamp: [0, 2], text: "A clear transcript." }] };
    };
    try {
        const {
            configureWasmThreads, getWasmThreadInfo, loadModel, transcribe, isModelLoaded,
        } = await import("../js/whisper.js?streamer-test");
        assert.equal(isModelLoaded(), false);
        await assert.rejects(transcribe(new Float32Array(1)), /Load the model/);
        assert.equal(configureWasmThreads(1).requested, 1);
        assert.equal(getWasmThreadInfo().requested, 1);
        await loadModel();
        if (getWasmThreadInfo().logicalProcessors > 1) {
            assert.throws(() => configureWasmThreads(2), /cannot be changed/);
        }
        const events = [];
        const result = await transcribe(new Float32Array(60 * 16_000), {
            language: "portuguese", task: "translate", returnTimestamps: true,
        }, (progress) => events.push(progress));
        assert.equal(result.text, "A clear transcript.");
        assert.deepEqual(events.filter((event) => event.phase === "chunk").map((event) => event.completedSeconds), [25, 45, 60]);
        assert.equal(events.at(-1).phase, "done");
        assert.equal(events.at(-1).percent, 100);
        assert.equal(options.language, "portuguese");
        assert.equal(options.task, "translate");
        assert.equal(options.return_timestamps, true);
        assert.equal(options.chunk_length_s, 30);
        assert.equal(options.stride_length_s, 5);
        assert.equal(options.callback_function, undefined);
        assert.equal(options.chunk_callback, undefined);
        await assert.rejects(transcribe(new Float32Array(0)), /non-empty/);
    } finally {
        loader.deregister();
        delete globalThis.whisperTestPipeline;
    }
});
