/* Only allowlisted Python source and fixed operations are loaded inside this worker. */
importScripts("./pyodide/pyodide.js");
const sources = ["__init__.py", "core.py", "geometry.py", "lettering.py", "render.py", "operator.py", "browser.py"];
const ready = (async () => {
  const py = await loadPyodide({ indexURL: new URL("./pyodide/", self.location.href).href });
  await py.loadPackage(["numpy", "pillow"]);
  py.FS.mkdirTree("/studio/graphite_field");
  for (const name of sources) {
    const response = await fetch("./python/" + name);
    if (!response.ok) throw new Error("Reference engine source unavailable.");
    py.FS.writeFile("/studio/graphite_field/" + name, new Uint8Array(await response.arrayBuffer()));
  }
  py.runPython("import sys; sys.path.insert(0, '/studio'); from graphite_field.browser import dispatch");
  return py.globals.get("dispatch");
})();
let work = Promise.resolve();
self.onmessage = ({ data }) => {
  // Serialized use of one Python interpreter and its per-tab history.
  work = work.then(async () => {
    try {
      const call = await ready;
      const response = JSON.parse(call(data.operation, JSON.stringify(data.body)));
      self.postMessage({ id: data.id, ...response });
    } catch (error) {
      self.postMessage({ id: data.id, error: String(error.message ?? error) });
    }
  });
};
