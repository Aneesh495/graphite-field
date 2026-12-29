import assert from "node:assert/strict";
import { readFile } from "node:fs/promises";
import { execFileSync } from "node:child_process";
import { loadPyodide } from "../build/pages/pyodide/pyodide.mjs";

const py = await loadPyodide({indexURL: process.cwd() + "/build/pages/pyodide/"});
await py.loadPackage(["numpy", "pillow"]);
py.FS.mkdirTree("/studio/graphite_field");
for (const n of ["__init__.py", "core.py", "geometry.py", "lettering.py", "render.py", "operator.py", "browser.py"]) {
  py.FS.writeFile("/studio/graphite_field/" + n, new Uint8Array(await readFile("build/pages/python/" + n)));
}
py.runPython("import sys; sys.path.insert(0,'/studio'); from graphite_field.browser import dispatch");
const call = py.globals.get("dispatch");
const raw = (op, body) => JSON.parse(call(op, JSON.stringify(body)));
const run = (op, body) => {
  const data = raw(op, body);
  assert.equal(data.error, undefined);
  return data.value;
};
try {
  const args = {prompt: 'One sphere at left. Sign reads "FIELD 2".', controls: {seed: 42}};
  const d = run("generate", args);
  assert(d.strokes.length > 50);
  const expected = execFileSync("python3", ["-c", "import json,sys; from graphite_field.operator import generate; a=json.loads(sys.argv[1]); print(generate(a['prompt'], a['controls']).identity)", JSON.stringify(args)], {encoding:"utf8"}).trim();
  assert.equal(d.drawing_id, expected, "reference drawing identity must equal native reference");
  const png = run("image", {id:d.id, params:{w:320,h:256}});
  assert.deepEqual(Buffer.from(png.bytes, "base64").subarray(0, 8), Buffer.from([137,80,78,71,13,10,26,10]));
  const edited = run("edit", {id:d.id, action:"stroke", mark:d.strokes[0].id, pressure:.3});
  assert.equal(edited.parent, d.id);
  assert.equal(run("snapshot",{id:d.id}).drawing_id, d.drawing_id);
  const j = run("export", {id:edited.id, params:{format:"json"}});
  const imported = run("import", Buffer.from(j.bytes,"base64").toString("utf8"));
  assert.equal(imported.drawing_id, edited.drawing_id);
  assert.match(raw("image", {id:d.id, params:{w:10000,h:10000}}).error, /dimensions/);
  console.log("WASM reference identity matches native; PNG, edit, undo, JSON import/export, bound passed.");
} finally { call.destroy(); }
