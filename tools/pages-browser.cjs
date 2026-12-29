const assert = require("node:assert/strict");
const { spawn } = require("node:child_process");
const { readFile } = require("node:fs/promises");
const { chromium } = require("playwright");
const { join } = require("node:path");

(async () => {
  const production = process.argv.includes("--production");
  const base = production ? "https://aneesh495.github.io/graphite-field/" : "http://127.0.0.1:9193/";
  const root = join(__dirname, "..", "build", "pages");
  const server = production ? null : spawn("python3", ["-m", "http.server", "9193", "--bind", "127.0.0.1", "--directory", root], {stdio: "ignore"});
  const browser = await chromium.launch({headless: true});
  const errors = [];
  try {
    if (!production) {
      for (let i = 0; i < 60; i++) {
        try { if ((await fetch(base)).ok) break; } catch {}
        await new Promise(r => setTimeout(r, 100));
      }
    }
    const page = await browser.newPage({viewport: {width: 1280, height: 850}, acceptDownloads: true});
    page.on("pageerror", err => errors.push(err.message));
    page.on("request", req => { if (!req.url().startsWith(base) && !req.url().startsWith("blob:") && !req.url().startsWith("data:")) errors.push("Unexpected request " + req.url()); });
    if (production) {
      for (const name of ["index.html", "studio.js", "browser-worker.js", "browser-transport.js", "python/browser.py", "python/render.py"]) {
        const response = await fetch(base + name + "?revision=" + Date.now());
        assert(response.ok, name);
        assert.deepEqual(Buffer.from(await response.arrayBuffer()), await readFile(join(root, name)));
      }
    }
    await page.goto(base, {waitUntil: "domcontentloaded"});
    await page.waitForFunction(() => document.getElementById("engine-label").textContent === "Reference engine", undefined, {timeout: 120000});
    const loaded = () => page.waitForFunction(() => {
      const im = document.getElementById("canvas-image");
      return im.complete && im.naturalWidth === 960 && im.src.startsWith("blob:");
    }, undefined, {timeout: 120000});
    await loaded();
    const firstImage = await page.locator("#canvas-image").getAttribute("src");
    await page.getByText("Edit a stroke", {exact:true}).click();
    await page.locator("#stroke-pressure").fill("0.3");
    await page.locator("#apply-stroke").click();
    await page.waitForFunction(() => document.getElementById("status").textContent === "Stroke pressure updated");
    await page.waitForFunction(old => document.getElementById("canvas-image").src !== old, firstImage, {timeout:120000});
    await loaded();
    await page.locator("#undo").click();
    await page.waitForFunction(() => document.getElementById("status").textContent === "Previous drawing restored");
    await page.locator("[data-view=print]").click();
    await page.locator("#format").selectOption("json");
    const downloading = page.waitForEvent("download", {timeout: 120000});
    await page.locator("#download").click();
    const download = await downloading;
    const result = JSON.parse(await readFile(await download.path(), "utf8"));
    assert(result.strokes.length > 100);
    await page.locator("[data-view=canvas]").click();
    await page.locator("#prompt").fill("One sphere at left. Sign reads \"FIELD 2\".");
    await page.locator("#generate").click();
    await page.waitForFunction(() => document.getElementById("drawing-title").textContent === "Sphere study");
    await page.setViewportSize({width: 390,height:844});
    assert(await page.evaluate(() => document.documentElement.scrollWidth <= innerWidth));
    assert.deepEqual(errors, []);
    console.log((production ? "Production" : "Local") + " browser: real Python WASM rendering, edit, undo, JSON export, prompt regeneration and mobile; no external requests.");
  } finally {
    await browser.close();
    server?.kill();
  }
})().catch(e => { console.error(e); process.exitCode = 1; });
