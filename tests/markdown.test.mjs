import assert from "node:assert/strict";
import test from "node:test";
import { markdownFileName, saveMarkdown, transcriptMarkdown } from "../js/markdown.js";

test("creates one Markdown document with the source name, transcript, and optional timestamps", () => {
    const result = { text: " Olá mundo! ", chunks: [{ text: " Olá mundo! ", timestamp: [0, 2.5] }] };
    const options = { language: "portuguese", task: "translate", returnTimestamps: true };
    const markdown = transcriptMarkdown("[Interview].mp3", result, options);
    assert.match(markdown, /^# \\\[Interview\\\]\.mp3/);
    assert.match(markdown, /Language: portuguese/);
    assert.match(markdown, /Task: Translate to English/);
    assert.match(markdown, /## Transcript\n\nOlá mundo!/);
    assert.match(markdown, /\*\*00:00\.0 — 00:02\.5\*\* Olá mundo!/);
    assert.doesNotMatch(transcriptMarkdown("a.wav", result), /## Timestamps/);
});

test("reserves safe distinct filenames, including case and suffix collisions", () => {
    const names = new Set();
    const generated = ["meeting.wav", "meeting.mp3", "MEETING.wav", "meeting (2).wav", "a/b:c?.wav", "CON.wav", ".wav"]
        .map((name) => markdownFileName(name, names));
    assert.deepEqual(generated, ["meeting.md", "meeting (2).md", "MEETING (3).md", "meeting (2) (2).md", "a_b_c_.md", "_CON.md", "transcript.md"]);
    const unicodeName = markdownFileName(`${"録音🎤".repeat(60)}.wav`, names);
    assert.ok(new TextEncoder().encode(unicodeName).length < 200);
    assert.ok(!unicodeName.includes("\ufffd"));
});

test("folder saving avoids existing files and awaits write completion", async () => {
    const entries = new Map([["meeting.md", "Existing transcript"], ["MEETING (2).MD", "Another transcript"]]);
    const directory = {
        async *keys() { yield* entries.keys(); },
        async getFileHandle(name) {
            return { async createWritable() {
                let contents;
                return {
                    async write(value) { contents = value; },
                    async close() { entries.set(name, contents); },
                    async abort() {},
                };
            } };
        },
    };
    const name = await saveMarkdown(directory, "meeting.md", "# New transcript\n");
    assert.equal(name, "meeting (3).md");
    assert.equal(entries.get("meeting.md"), "Existing transcript");
    assert.equal(entries.get(name), "# New transcript\n");
});

test("folder write failures abort the pending write and reach the queue", async () => {
    let aborted = false;
    const directory = {
        async *keys() {},
        async getFileHandle() { return { async createWritable() { return {
            async write() { throw new Error("Disk full"); },
            async close() { assert.fail("A failed write must not be committed"); },
            async abort() { aborted = true; },
        }; } }; },
    };
    await assert.rejects(saveMarkdown(directory, "recording.md", "Text"), /Disk full/);
    assert.ok(aborted);
});
