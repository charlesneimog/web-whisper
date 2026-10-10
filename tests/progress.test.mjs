import assert from "node:assert/strict";
import test from "node:test";
import { AudioProgressStreamer } from "../js/progress.js";

test("tracks real v3 streamer events, counts completed audio once across overlapping windows", () => {
    const events = [];
    let time = 0;
    const streamer = new AudioProgressStreamer(60, (event) => events.push(event), () => time);
    streamer.report("start");
    assert.equal(events.at(-1).totalChunks, 3);
    for (let chunk = 0; chunk < 3; chunk++) {
        streamer.put([[1n, 2n, 3n]]); // Prompt, excluded from generated token counts.
        assert.equal(events.at(-1).tokenCount, 0);
        time += 100;
        streamer.put([[4n]]);
        assert.equal(events.at(-1).phase, "tokens");
        assert.equal(events.at(-1).tokenCount, 1);
        streamer.end();
    }
    assert.deepEqual(events.filter((event) => event.phase === "chunk").map((event) => event.completedSeconds), [25, 45, 60]);
    assert.equal(events.at(-1).percent, 100);
    assert.equal(events.at(-1).completedChunks, 3);
});

test("short recordings report real activity before reaching 100% at completion", () => {
    const events = [];
    const streamer = new AudioProgressStreamer(2.5, (event) => events.push(event));
    streamer.put([[1n]]);
    assert.equal(events.at(-1).phase, "decoding");
    assert.equal(events.at(-1).percent, 0);
    assert.equal(events.at(-1).totalChunks, 1);
    streamer.put([[2n]]);
    streamer.end();
    assert.equal(events.at(-1).tokenCount, 1);
    assert.equal(events.at(-1).completedSeconds, 2.5);
    assert.equal(events.at(-1).percent, 100);
});

test("throttles token updates without losing token counts", () => {
    const events = [];
    let time = 0;
    const streamer = new AudioProgressStreamer(31, (event) => events.push(event), () => time);
    streamer.put([[1n]]);
    for (let index = 0; index < 50; index++) streamer.put([[2n]]);
    assert.equal(events.length, 1);
    time = 100;
    streamer.put([[3n]]);
    assert.equal(events.at(-1).tokenCount, 51);
    assert.equal(events.length, 2);
    streamer.end();
    assert.equal(events.at(-1).totalChunks, 2);
    assert.equal(events.at(-1).percent, 25 / 31 * 100);
});
