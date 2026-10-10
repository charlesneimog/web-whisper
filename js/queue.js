/** Process one recording at a time, keeping only files and results between jobs. */
export class AudioQueue {
    constructor({ prepare, process, save, onChange = () => {} }) {
        this.items = [];
        this.running = false;
        this.nextId = 1;
        this.prepare = prepare;
        this.process = process;
        this.save = save;
        this.onChange = onChange;
    }

    add(files) {
        const added = Array.from(files, (file) => ({
            id: this.nextId++, file, status: "queued", progress: 0,
            result: null, metadata: null, error: "", saveError: "", savedAs: "",
        }));
        this.items.push(...added);
        this.onChange();
        return added;
    }

    remove(id) {
        this.items = this.items.filter((item) => item.id !== id || item.status !== "queued");
        this.onChange();
    }

    retry(id) {
        const item = this.items.find((entry) => entry.id === id);
        if (item?.status !== "failed") return;
        Object.assign(item, { status: "queued", progress: 0, error: "" });
        this.onChange();
    }

    async run() {
        if (this.running || !this.items.some((item) => item.status === "queued")) return;
        this.running = true;
        this.onChange();
        try {
            await this.prepare();
            // Re-read the queue after every job so newly uploaded files join this run.
            let item;
            while ((item = this.items.find((entry) => entry.status === "queued"))) {
                const update = (changes) => {
                    Object.assign(item, changes);
                    this.onChange();
                };
                update({ status: "decoding", progress: 0 });
                try {
                    Object.assign(item, await this.process(item, update));
                    update({ status: "saving", progress: 100 });
                    try {
                        item.savedAs = await this.save(item);
                    } catch (error) {
                        // A save failure must not discard a usable transcript or stop the queue.
                        item.saveError = String(error?.message ?? error);
                    }
                    update({ status: "completed" });
                } catch (error) {
                    update({ status: "failed", error: String(error?.message ?? error) });
                }
            }
        } finally {
            this.running = false;
            this.onChange();
        }
    }
}
