/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// scripts/make-html-project.mjs — a sketch as an open-ended web page folder.
//
//   node scripts/make-html-project.mjs path/to/sketch.uto [out-dir]
//   node scripts/make-html-project.mjs path/to/source.txt [out-dir]
//
// Writes <out-dir> (default: ./<sketch-name>/) holding:
//
//   index.html      the page, with the sketch and its settings inside it
//   main.js         the boot code — plain, short, meant to be edited
//   utomata.min.js  the engine, copied from dist/ (run `npm run build:lib` first)
//
// Nothing else: no player, no build step. The folder is a starting point for
// a web page, not a frozen export. Template: examples/html-project/.
import fs from "node:fs/promises";
import path from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = path.resolve(path.dirname(fileURLToPath(import.meta.url)), "..");
const TEMPLATE = path.join(ROOT, "examples", "html-project");
const ENGINE = path.join(ROOT, "dist", "utomata.min.js");

const [file, outArg] = process.argv.slice(2);
if (!file) {
  console.error("usage: node scripts/make-html-project.mjs <sketch.uto | source.txt> [out-dir]");
  process.exit(1);
}

// --- read the sketch: a .uto project, or plain source ------------------------
const text = await fs.readFile(file, "utf8");
let name = path.basename(file).replace(/\.[^.]+$/, "");
let source = text;
let settings = {};
try {
  const project = JSON.parse(text);
  name = project.meta?.name || name;
  source = project.source?.text ?? "";
  settings = {
    seed: project.runtime?.seed,
    targetFps: project.runtime?.targetFps,
    activeViewport: project.view?.activeViewport,
    camera: project.view?.camera,
  };
} catch { /* not JSON: plain source */ }

// Project files keep editor tabs as "<!-- tab: name -->" lines; the engine reads one program.
source = source.split("\n").filter((l) => !/^\s*<!--\s*tab:/.test(l)).join("\n").trim();
if (/<\/script/i.test(source)) throw new Error("the sketch contains '</script', which cannot sit inside a <script> tag");
settings = Object.fromEntries(Object.entries(settings).filter(([, v]) => v != null));

// --- fill the template -------------------------------------------------------
const escapeHtml = (s) => s.replace(/&/g, "&amp;").replace(/</g, "&lt;");
let html = await fs.readFile(path.join(TEMPLATE, "index.html"), "utf8");
html = html
  .replace(/<title>[\s\S]*?<\/title>/, () => `<title>${escapeHtml(name)}</title>`)
  .replace(/(<script type="text\/utomata" id="sketch">\n)[\s\S]*?(\n<\/script>)/, (_, a, b) => a + source + b)
  .replace(/(<script type="application\/json" id="settings">\n)[\s\S]*?(\n<\/script>)/,
    (_, a, b) => a + JSON.stringify(settings, null, 2).replace(/</g, "\\u003c") + b);

const slug = name.trim().replace(/[^A-Za-z0-9_-]+/g, "-").replace(/^-+|-+$/g, "") || "sketch";
const out = path.resolve(outArg || slug);
await fs.mkdir(out, { recursive: true });
await fs.writeFile(path.join(out, "index.html"), html);
await fs.copyFile(path.join(TEMPLATE, "main.js"), path.join(out, "main.js"));
await fs.copyFile(ENGINE, path.join(out, "utomata.min.js"));

console.log(`[html-project] ${name} → ${out}`);
const rel = path.relative(process.cwd(), out);
console.log(`[html-project]   cd ${rel && !rel.startsWith("..") ? rel : out} && python3 -m http.server`);
