"""Build a self-contained Pages distribution with pinned browser runtime assets."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DIST = ROOT / "build" / "pages"
RUNTIME = "https://cdn.jsdelivr.net/pyodide/v0.27.7/full/"
SOURCES = ("__init__.py", "core.py", "geometry.py", "lettering.py", "render.py", "operator.py", "browser.py")


def main():
    manifest = json.loads((ROOT / "tools/pyodide-runtime.json").read_text())
    cache = Path(sys.argv[1]) if len(sys.argv) > 1 else ROOT / "build" / "pyodide-cache"
    cache.mkdir(parents=True, exist_ok=True)
    if DIST.exists():
        shutil.rmtree(DIST)
    (DIST / "pyodide").mkdir(parents=True)
    (DIST / "python").mkdir()
    for name, expected in manifest.items():
        source = cache / name
        if not source.is_file() or hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            subprocess.run(["curl", "--fail", "--silent", "--show-error", "--location", "--retry", "2",
                            "--max-time", "240", RUNTIME + name, "-o", str(source)], check=True)
        if hashlib.sha256(source.read_bytes()).hexdigest() != expected:
            raise SystemExit(f"Runtime digest mismatch: {name}")
        shutil.copyfile(source, DIST / "pyodide" / name)
    for name in SOURCES:
        shutil.copyfile(ROOT / "graphite_field" / name, DIST / "python" / name)
    for name in ("studio.js", "studio.css", "browser-worker.js", "browser-transport.js"):
        shutil.copyfile(ROOT / "graphite_field/web" / name, DIST / name)
    html = (ROOT / "graphite_field/web/index.html").read_text()
    html = html.replace('<link rel="icon" href="/favicon.ico">', '<link rel="icon" href="data:,">')
    html = html.replace('href="/studio.css"', 'href="./studio.css"').replace('src="/studio.js"', 'src="./browser-transport.js"')
    html = html.replace('href="/" aria-label="Graphite Field home"', 'href="./" aria-label="Graphite Field home"')
    html = html.replace('Loading the studio</span>', 'Loading the local Python reference engine…</span>')
    html = html.replace('title="Generation engine">Studio</span>', 'title="Generation engine">Browser reference studio</span>')
    html = html.replace('id="status" role="status" aria-live="polite"', 'id="status" role="status" aria-live="polite"')
    html = html.replace('<div class="status-line">', '<p class="browser-note">Runs in this tab. Reference engine only; no model or server. Download drawings before closing.</p><div class="status-line">')
    (DIST / "index.html").write_text(html)
    with (DIST / "studio.css").open("a") as css:
        css.write("\n.browser-note { margin: .6rem 0; font-size: .78rem; color: #625b51; }\n")
    (DIST / ".nojekyll").touch()
    # Never ship training corpus, checkpoints, private drawings or package servers.
    print(f"Built self-contained reference studio with {len(SOURCES)} exact Python sources.")


if __name__ == "__main__":
    main()
