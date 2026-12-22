/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// scripts/build-lib.mjs
// ============================================================================
// The CANONICAL build of utomata — the files other projects use:
//
//   dist/utomata.js           the whole public API in one readable ES module
//   dist/utomata.min.js       the same, minified, with a source map
//   dist/utomata.min.js.map
//
// src/index.js stays the live entry for Node, Deno and bundlers.
//
// No obfuscation. Every file carries a banner with the version and a build
// stamp. The stamp is a hash of the bundled source — never the clock or the
// commit — so identical engines carry identical stamps no matter who built
// them.
//
// After writing, the script imports both files back and checks they export
// exactly what src/index.js exports.
//
//   node scripts/build-lib.mjs
//
// The label font's licence (OFL) must travel with every copy of its glyphs, so
// each file ends with it.
//
// Tooling: esbuild, a dev dependency (`npm install`). The library itself has
// no dependencies.
// ============================================================================

import { fileURLToPath, pathToFileURL } from "node:url";
import { createHash } from "node:crypto";
import path from "node:path";
import fs from "node:fs/promises";
import esbuild from "esbuild";

const __dirname = path.dirname(fileURLToPath(import.meta.url));
const LIB_ROOT = path.resolve(__dirname, "..");
const ENTRY = path.join(LIB_ROOT, "src", "index.js");
const OUT_DIR = path.join(LIB_ROOT, "dist");

const banner = ({ version, stamp, minified }) => [
  "/*!",
  ` * utomata v${version}${minified ? " (minified)" : ""} — a GPU engine for field-based computation.`,
  ` * Build ${stamp} · https://utomata.net`,
  " * Copyright (c) 2026 Lior Ben-Gai. License: MPL-2.0, https://mozilla.org/MPL/2.0/",
  " * Source: https://github.com/labofbabel/utomata",
  " * Label glyphs: the Dogica font by Roberto Mocci, SIL OFL 1.1 (license at the end of this file).",
  " *",
  " *   import { Utomata } from \"./utomata.js\";",
  " *   const u = new Utomata(canvas);   // or { canvas, device } / { device } / {}",
  " *   await u.init();",
  " *   u.compile(source, { set: true });",
  " *   await u.whenCompiled();",
  " *   u.start();",
  " */",
  "",
].join("\n");

async function main() {
  const fontLicense = await fs.readFile(path.join(LIB_ROOT, "src", "assets", "Dogica-OFL.txt"), "utf8");
  const footer = `/*!\n * Label glyphs only (the rest of this file is MPL-2.0):\n *\n${fontLicense.trimEnd().split("\n").map((l) => ` * ${l}`.trimEnd()).join("\n")}\n */\n`;
  const pkg = JSON.parse(await fs.readFile(path.join(LIB_ROOT, "package.json"), "utf8"));
  const version = pkg.version || "0.0.0";

  const common = {
    entryPoints: [ENTRY],
    bundle: true,
    format: "esm",
    platform: "neutral",     // browsers, workers, Deno, Node — no Node built-ins
    target: "es2022",
    legalComments: "none",
    write: false,
    logLevel: "warning",
  };

  // Readable build first: its text is the identity both files are stamped with.
  const readable = await esbuild.build({ ...common, minify: false });
  const readableCode = readable.outputFiles[0].text;
  const stamp = createHash("sha256").update(readableCode).digest("hex").slice(0, 12);

  const minified = await esbuild.build({
    ...common,
    minify: true,
    sourcemap: "external",
    outfile: path.join(OUT_DIR, "utomata.min.js"),   // names the .map; nothing is written by esbuild
  });
  const minCode = minified.outputFiles.find((f) => f.path.endsWith(".js")).text;
  const minMap = minified.outputFiles.find((f) => f.path.endsWith(".map")).text;

  await fs.mkdir(OUT_DIR, { recursive: true });
  const files = {
    "utomata.js": banner({ version, stamp, minified: false }) + readableCode + footer,
    "utomata.min.js": banner({ version, stamp, minified: true }).replace(/\n \*\n \*   [\s\S]*? \*\/\n$/, "\n */\n")
      + minCode.replace(/\n?\/\/# sourceMappingURL=.*\n?$/, "\n") + footer + "//# sourceMappingURL=utomata.min.js.map\n",
    "utomata.min.js.map": minMap,
  };
  for (const [name, text] of Object.entries(files)) {
    await fs.writeFile(path.join(OUT_DIR, name), text);
  }

  // --- self-check: both bundles export exactly what the source does ---------
  const names = (mod) => Object.keys(mod).sort().join(",");
  const src = await import(pathToFileURL(ENTRY).href);
  for (const name of ["utomata.js", "utomata.min.js"]) {
    const built = await import(pathToFileURL(path.join(OUT_DIR, name)).href + `?stamp=${stamp}`);
    if (names(built) !== names(src)) {
      throw new Error(`dist/${name} exports [${names(built)}] but src/index.js exports [${names(src)}]`);
    }
    if (built.UTOMATA_VERSION !== version) {
      throw new Error(`dist/${name} reports version ${built.UTOMATA_VERSION}, package.json says ${version}`);
    }
  }

  const { gzipSync } = await import("node:zlib");
  const kb = (s) => `${(Buffer.byteLength(s) / 1024).toFixed(0)} KB`;
  const gz = (s) => `${(gzipSync(s).length / 1024).toFixed(0)} KB gzipped`;
  console.log(`[build-lib] utomata v${version} · build ${stamp}`);
  console.log(`[build-lib]   dist/utomata.js       ${kb(files["utomata.js"])}`);
  console.log(`[build-lib]   dist/utomata.min.js   ${kb(files["utomata.min.js"])} (${gz(files["utomata.min.js"])}, + source map)`);
  console.log(`[build-lib]   exports: ${names(src).split(",").join(", ")}`);
}

main().catch((err) => {
  console.error(`[build-lib] ${err?.stack || err}`);
  process.exit(1);
});
