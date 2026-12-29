/* Hosted transport: all drawing requests execute locally in a dedicated worker. */
const worker = new Worker(new URL("./browser-worker.js", import.meta.url));
let next = 0;
const pending = new Map();
worker.onmessage = ({ data }) => {
  const entry = pending.get(data.id);
  if (!entry) return;
  pending.delete(data.id);
  clearTimeout(entry.timer);
  if (data.error) entry.reject(new Error(data.error));
  else entry.resolve(data.value);
};
worker.onerror = () => {
  for (const entry of pending.values()) {
    clearTimeout(entry.timer);
    entry.reject(new Error("Browser reference engine failed to start. Reload to retry."));
  }
  pending.clear();
};
function request(operation, body = {}) {
  return new Promise((resolve, reject) => {
    const id = ++next;
    const timer = setTimeout(() => {
      pending.delete(id);
      reject(new Error("Reference engine timed out. Reload to start a new session."));
    }, 120000);
    pending.set(id, { resolve, reject, timer });
    worker.postMessage({ id, operation, body });
  });
}
function blob(value) {
  const raw = Uint8Array.from(atob(value.bytes), c => c.charCodeAt(0));
  return new Blob([raw], {type: value.mime});
}
globalThis.graphiteTransport = {
  async api(path, body) {
    if (path === "/api/config") return request("config");
    if (path === "/api/generate") return request("generate", body);
    if (path === "/api/import") return request("import", body);
    if (path === "/api/edit") return request("edit", body);
    const match = /^\/api\/snapshot\/([a-f0-9]{64})$/.exec(path);
    if (match) return request("snapshot", {id: match[1]});
    throw new Error("Unsupported browser operation.");
  },
  async asset(id, operation, params) {
    const normalized = Object.fromEntries(new URLSearchParams(params));
    return blob(await request(operation, {id, params: normalized}));
  },
};
await import("./studio.js");
