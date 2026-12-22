/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { readdirSync, readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";

// ---------------------------------------------------------------------------
// The example pages never run in CI (they need a GPU), so nothing else would
// catch a typo in a sketch or a page that drifted from the library. This test
// is device-free:
//   1. every sketch in a page compiles clean: any template literal holding a
//      block with `dim =` (`<expr>` stands for a swept expression);
//   2. every page loads the engine as "utomata" through an import map that
//      points at ../src/index.js or ../dist/utomata(.min).js;
//   3. markup basics: balanced <div>s, every id a script looks up exists, the
//      shared stylesheet is linked, and the index lists every page.
// ---------------------------------------------------------------------------

const here = dirname(fileURLToPath(import.meta.url));
const dir = join(here, "..", "..", "examples");

const compileClean = (label, source) => {
  const res = new UtoCompiler().compileUtoProgram(source);
  const errors = res?.errors ?? [];
  assert.equal(errors.length, 0,
    `${label}: ${errors.length} compile error(s):\n` + errors.map((e) => "  - " + (e.message || JSON.stringify(e))).join("\n"));
};

const pages = readdirSync(dir).filter((f) => f.endsWith(".html") && f !== "index.html");
assert.ok(pages.length > 0, "examples/ contains pages");
const index = readFileSync(join(dir, "index.html"), "utf8");
let checked = 0;

for (const file of pages) {
  const html = readFileSync(join(dir, file), "utf8");
  const label = `examples/${file}`;

  // Literals, including ones nested in another literal (a worker's code is a
  // string, its sketch an escaped literal inside it).
  const literals = [];
  for (const m of html.replaceAll("\\`", "\u0001").matchAll(/`([^`]*)`/g)) {
    const parts = m[1].split("\u0001");
    literals.push(parts.filter((_, k) => k % 2 === 0).join(""), ...parts.filter((_, k) => k % 2 === 1));
  }
  for (const text of literals) {
    if (!/\bdim\s*=/.test(text) || text.includes("${") || text.includes("import ")) continue;
    compileClean(label, text.replaceAll("<expr>", "dot(R,D)"));
    checked++;
  }

  const script = html.split('<script type="module">')[1] ?? "";
  if (/new Utomata\(|import\("utomata"\)/.test(script)) {
    assert.match(html, /"utomata":\s*"\.\.\/(src\/index\.js|dist\/utomata(\.min)?\.js)"/,
      `${label}: needs an import map entry "utomata" → ../src/index.js or ../dist/utomata(.min).js`);
    assert.match(script, /from "utomata"|import\("utomata"\)|import\.meta\.resolve\("utomata"\)/,
      `${label}: must import the engine as "utomata"`);
  }

  assert.match(html, /<link rel="stylesheet" href="style\.css">/, `${label}: links style.css`);
  assert.ok(index.includes(`href="${file}"`), `examples/index.html: does not list ${file}`);

  const body = html.split("<body>")[1]?.split("<script")[0] ?? "";
  const opens = (body.match(/<div\b/g) || []).length;
  const closes = (body.match(/<\/div>/g) || []).length;
  assert.equal(opens, closes, `${label}: unbalanced <div> (${opens} open, ${closes} close)`);

  const declared = new Set([...html.matchAll(/\bid="([^"]+)"/g)].map((m) => m[1]));
  const referenced = [...script.matchAll(/getElementById\("([^"]+)"\)/g)].map((m) => m[1]);
  const missing = referenced.filter((id) => !declared.has(id));
  assert.equal(missing.length, 0, `${label}: script references missing id(s): ${missing.join(", ")}`);
}

for (const m of index.matchAll(/href="([^"]+\.html)"/g)) {
  assert.ok(pages.includes(m[1]), `examples/index.html: links a missing page ${m[1]}`);
}

console.log(`test-examples: ${checked} sketch(es) compile clean across ${pages.length} page(s)`);
