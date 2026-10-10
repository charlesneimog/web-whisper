function escapeMarkdown(value) {
    return String(value).replace(/[\\`*_{}\[\]<>()#!|]/g, "\\$&").replace(/[\r\n]+/g, " ");
}

function formatTimestamp(seconds) {
    if (!Number.isFinite(seconds)) return "—";
    const hours = Math.floor(seconds / 3600);
    const minutes = Math.floor((seconds % 3600) / 60);
    const rest = (seconds % 60).toFixed(1).padStart(4, "0");
    return `${hours ? `${String(hours).padStart(2, "0")}:` : ""}${String(minutes).padStart(2, "0")}:${rest}`;
}

export function transcriptMarkdown(fileName, result, options = {}) {
    const text = typeof result === "string" ? result : (result?.text ?? "");
    const lines = [
        `# ${escapeMarkdown(fileName)}`,
        "",
        `- Language: ${escapeMarkdown(options.language || "Auto-detect")}`,
        `- Task: ${options.task === "translate" ? "Translate to English" : "Transcribe"}`,
        "",
        "## Transcript",
        "",
        String(text).trim(),
    ];
    if (options.returnTimestamps && result?.chunks?.length) {
        lines.push("", "## Timestamps", "");
        for (const chunk of result.chunks) {
            const [start, end] = chunk.timestamp ?? [];
            lines.push(`- **${formatTimestamp(start)} — ${formatTimestamp(end)}** ${String(chunk.text ?? "").trim()}`);
        }
    }
    return `${lines.join("\n")}\n`;
}

/** Reserve names across the queue, including collisions between suffixed filenames. */
export function markdownFileName(audioName, usedNames) {
    const sanitized = audioName.replace(/\.[^.]+$/, "").replace(/[<>:"/\\|?*\u0000-\u001f]/g, "_")
        .replace(/[. ]+$/g, "").trim();
    // Keep UTF-8 filenames comfortably below the common 255-byte filesystem limit.
    const encoder = new TextEncoder();
    let stem = "";
    let length = 0;
    for (const character of sanitized) {
        length += encoder.encode(character).length;
        if (length > 180) break;
        stem += character;
    }
    stem = stem.replace(/[. ]+$/g, "") || "transcript";
    const base = /^(con|prn|aux|nul|com[1-9]|lpt[1-9])(?:\.|$)/i.test(stem) ? `_${stem}` : stem;
    let name = `${base}.md`;
    let suffix = 2;
    while (usedNames.has(name.toLocaleLowerCase())) name = `${base} (${suffix++}).md`;
    usedNames.add(name.toLocaleLowerCase());
    return name;
}

export function downloadMarkdown(name, markdown) {
    const url = URL.createObjectURL(new Blob([markdown], { type: "text/markdown;charset=utf-8" }));
    const link = document.createElement("a");
    link.href = url;
    link.download = name;
    document.body.append(link);
    link.click();
    link.remove();
    window.setTimeout(() => URL.revokeObjectURL(url), 60_000);
}

/** Never overwrite a file already present in the chosen destination. */
export async function saveMarkdown(directory, name, markdown) {
    const usedNames = new Set();
    for await (const entryName of directory.keys()) usedNames.add(entryName.toLocaleLowerCase());
    const availableName = markdownFileName(name, usedNames);
    const handle = await directory.getFileHandle(availableName, { create: true });
    const writable = await handle.createWritable();
    try {
        await writable.write(markdown);
        await writable.close();
    } catch (error) {
        await writable.abort().catch(() => {});
        throw error;
    }
    return availableName;
}
