import assert from "node:assert/strict";
import test from "node:test";
import { AudioQueue } from "../js/queue.js";

const files = (...names) => names.map((name) => ({ name }));

test("runs sequentially, saves separately, and includes files added during processing", async () => {
    let release;
    const gate = new Promise((resolve) => { release = resolve; });
    let active = 0;
    let maximum = 0;
    let preparations = 0;
    const processed = [];
    const saved = [];
    const queue = new AudioQueue({
        prepare: async () => { preparations++; },
        process: async (item, update) => {
            maximum = Math.max(maximum, ++active);
            update({ status: "transcribing", progress: 50 });
            processed.push(item.file.name);
            if (processed.length === 1) await gate;
            active--;
            return { result: { text: item.file.name } };
        },
        save: async (item) => { saved.push(item.result.text); return `${item.file.name}.md`; },
    });
    queue.add(files("first.wav", "second.wav"));
    const running = queue.run();
    await Promise.resolve();
    await queue.run(); // A second start must not launch another model or job.
    queue.add(files("third.wav"));
    release();
    await running;
    assert.equal(maximum, 1);
    assert.equal(preparations, 1);
    assert.deepEqual(processed, ["first.wav", "second.wav", "third.wav"]);
    assert.deepEqual(saved, processed);
    assert.ok(queue.items.every((item) => item.status === "completed"));
    assert.equal(queue.running, false);
    await queue.run();
    assert.equal(saved.length, 3); // Completed jobs are never transcribed or saved again.
});

test("continues after a file fails, removes waiting files, and retries failures", async () => {
    let fail = true;
    const queue = new AudioQueue({
        prepare: async () => {},
        process: async (item) => {
            queue.remove(item.id); // An active file cannot be removed.
            if (item.file.name === "broken.wav" && fail) throw new Error("Damaged audio");
            return { result: { text: "Transcript" } };
        },
        save: async () => "saved.md",
    });
    const [broken, removed] = queue.add(files("broken.wav", "removed.wav", "valid.wav"));
    queue.remove(removed.id);
    await queue.run();
    assert.deepEqual(queue.items.map((item) => item.status), ["failed", "completed"]);
    assert.equal(broken.error, "Damaged audio");
    fail = false;
    queue.retry(broken.id);
    await queue.run();
    assert.ok(queue.items.every((item) => item.status === "completed"));
    assert.equal(broken.error, "");
});

test("retains transcripts when saving fails and continues with the next recording", async () => {
    const queue = new AudioQueue({
        prepare: async () => {},
        process: async (item) => ({ result: { text: item.file.name }, markdown: "# Transcript" }),
        save: async (item) => {
            if (item.file.name === "first.wav") throw new Error("Permission revoked");
            return "second.md";
        },
    });
    queue.add(files("first.wav", "second.wav"));
    await queue.run();
    assert.equal(queue.items[0].saveError, "Permission revoked");
    assert.equal(queue.items[0].markdown, "# Transcript");
    assert.equal(queue.items[0].status, "completed");
    assert.equal(queue.items[1].savedAs, "second.md");
});

test("model loading failure leaves files queued and allows a new start", async () => {
    let fail = true;
    const queue = new AudioQueue({
        prepare: async () => { if (fail) throw new Error("Offline"); },
        process: async () => ({ result: { text: "Recovered" } }),
        save: async () => "saved.md",
    });
    queue.add(files("recording.wav"));
    await assert.rejects(queue.run(), /Offline/);
    assert.equal(queue.running, false);
    assert.equal(queue.items[0].status, "queued");
    fail = false;
    await queue.run();
    assert.equal(queue.items[0].status, "completed");
});
