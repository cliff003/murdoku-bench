// The kit's SVG-to-PNG rasterizer (called by vision/kit_raster.py; not by Murdoku Lab).
//
// Same engine as Murdoku Lab's murdoku_lab/visual/rasterize_svg.mjs (@resvg/resvg-js, pinned to
// 2.6.2 by package.json / package-lock.json in this directory), but system fonts are OFF: only the
// font files named by --fonts (the sha-checked DejaVu manifest, fonts.json) are loaded, and every
// generic family resolves to DejaVu Sans, so a frame renders to the same bytes on every node.
// @resvg is resolved from KIT_RASTER_ROOT (default: this directory, after `npm ci`).
//
//   node rasterize.mjs --fonts '["/path/DejaVuSans.ttf", ...]' < in.svg > out.png
//   node rasterize.mjs --fonts '[...]' --zoom 1.3 < in.svg > out.png
//   node rasterize.mjs --version      prints {"node": ..., "resvg": ...}
//
// --zoom Z (optional; 0 < Z <= 4) renders the vector document natively at Z times its size
// (resvg fitTo zoom). Without it the Resvg options are exactly the unscaled ones (no fitTo key),
// so the default output bytes do not change.
import { createRequire } from "node:module";
import path from "node:path";
import { fileURLToPath } from "node:url";

const here = path.dirname(fileURLToPath(import.meta.url));
const root = process.env.KIT_RASTER_ROOT || here;
const require = createRequire(path.join(root, "package.json"));
const FAMILY = "DejaVu Sans";

function fail(code, message) {
  process.stderr.write(`rasterize.mjs: ${message}\n`);
  process.exit(code);
}

let resvg;
try {
  resvg = require("@resvg/resvg-js");
} catch (error) {
  fail(3, `cannot load @resvg/resvg-js under ${root} (run npm ci there): ${error}`);
}

if (process.argv.includes("--version")) {
  const { version } = require("@resvg/resvg-js/package.json");
  process.stdout.write(JSON.stringify({ node: process.version, resvg: version, root }) + "\n");
  process.exit(0);
}

const at = process.argv.indexOf("--fonts");
if (at < 0 || at + 1 >= process.argv.length) fail(2, "--fonts '[...]' is required");
let fontFiles;
try {
  fontFiles = JSON.parse(process.argv[at + 1]);
} catch (error) {
  fail(2, `--fonts is not a JSON list: ${error}`);
}
if (!Array.isArray(fontFiles) || fontFiles.length === 0) fail(2, "--fonts lists no font files");

let zoom = null;
const zoomAt = process.argv.indexOf("--zoom");
if (zoomAt >= 0) {
  const text = zoomAt + 1 < process.argv.length ? process.argv[zoomAt + 1] : "";
  zoom = /^[0-9]+(\.[0-9]+)?$/.test(text) ? Number(text) : NaN;
  if (!Number.isFinite(zoom) || zoom <= 0 || zoom > 4) fail(2, `--zoom must be a number in (0, 4], got ${JSON.stringify(text)}`);
}

const chunks = [];
for await (const chunk of process.stdin) chunks.push(chunk);
const svg = Buffer.concat(chunks).toString("utf8");
try {
  const options = {
    font: {
      loadSystemFonts: false,
      fontFiles,
      defaultFontFamily: FAMILY,
      sansSerifFamily: FAMILY,
      serifFamily: FAMILY,
      monospaceFamily: FAMILY,
      cursiveFamily: FAMILY,
      fantasyFamily: FAMILY,
    },
    logLevel: "error",
  };
  if (zoom !== null) options.fitTo = { mode: "zoom", value: zoom };
  const rendered = new resvg.Resvg(svg, options);
  process.stdout.write(rendered.render().asPng());
} catch (error) {
  fail(4, `render failed: ${error}`);
}
