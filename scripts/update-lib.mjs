/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// scripts/update-lib.mjs
// =============================================================================
// Rebuild every generated file from source:
//
//   npm run update:lib                 # dist/ (with feeder.json) and docs/LANGUAGE.md
//   npm run update:lib -- patch        # bump the version first (also minor,
//                                      #  major, prerelease, or an exact
//                                      #  version such as 0.2.0-beta.1)
//
// A bump also updates UTOMATA_VERSION in src/index.js and the CDN link in
// README.md, then builds, so the new version lands in the build banner.
//   npm run update:lib -- --dry        # print the plan, run nothing
// =============================================================================

import { execSync } from "node:child_process";
import { statSync, readFileSync, writeFileSync } from "node:fs";
import { resolve, dirname } from "node:path";
import { fileURLToPath } from "node:url";

const ROOT = resolve(dirname(fileURLToPath(import.meta.url)), "..");
const args = process.argv.slice(2);
const dry = args.includes("--dry");
const SEMVER = /^\d+\.\d+\.\d+(-[0-9A-Za-z.-]+)?$/;
const bump = args.find((a) => ["patch", "minor", "major", "prerelease"].includes(a) || SEMVER.test(a)) || null;
const unknown = args.filter((a) => a !== "--dry" && a !== bump);

if (unknown.length) {
   console.error(`[update-lib] unknown argument(s): ${unknown.join(" ")}`);
   console.error("[update-lib] usage: npm run update:lib -- [patch|minor|major|prerelease|<version>] [--dry]");
   process.exit(1);
}

const steps = [
   bump && {
      label: `version bump (${bump})`,
      cmd: `npm version ${bump} --no-git-tag-version`,
   },
   bump && {
      label: "version in src/index.js and README.md",
      run: syncVersion,
   },
   {
      label: "dist/feeder.json (language feed)",
      cmd: "node scripts/export-feed.mjs",
   },
   {
      label: "docs/LANGUAGE.md (language reference, from the feed)",
      cmd: "node scripts/build-lang-ref.mjs",
   },
   {
      label: "dist/utomata.js + utomata.min.js (canonical library build)",
      cmd: "node scripts/build-lib.mjs",
   },
].filter(Boolean);

console.log(`[update-lib] plan:${dry ? " (dry run)" : ""}`);
for (const s of steps) console.log(`  - ${s.label}${s.cmd ? `   →  ${s.cmd}` : ""}`);
if (dry) process.exit(0);

for (const s of steps) {
   console.log(`\n[update-lib] ${s.label}`);
   if (s.run) s.run();
   else execSync(s.cmd, { cwd: ROOT, stdio: "inherit" });
}

// The version lives in package.json; the engine and the README repeat it.
function syncVersion() {
   const { version } = JSON.parse(readFileSync(resolve(ROOT, "package.json"), "utf8"));
   const edit = (file, pattern, replacement) => {
      const p = resolve(ROOT, file);
      const before = readFileSync(p, "utf8");
      const after = before.replace(pattern, replacement);
      if (after === before && !before.includes(version)) throw new Error(`[update-lib] no version found in ${file}`);
      writeFileSync(p, after);
   };
   edit("src/index.js", /(export const UTOMATA_VERSION = ")[^"]+(")/, `$1${version}$2`);
   edit("README.md", /(npm\/utomata@)[^/\s"']+/g, `$1${version}`);
   console.log(`  ${version}`);
}

const mtime = (p) => {
   try { return statSync(resolve(ROOT, p)).mtime.toISOString().slice(0, 19).replace("T", " "); }
   catch { return "missing"; }
};

console.log("\n[update-lib] done — artifacts:");
console.log(`  dist/feeder.json         ${mtime("dist/feeder.json")}`);
console.log(`  docs/LANGUAGE.md         ${mtime("docs/LANGUAGE.md")}`);
console.log(`  dist/utomata.js          ${mtime("dist/utomata.js")}`);
console.log(`  dist/utomata.min.js      ${mtime("dist/utomata.min.js")}`);
// Skipped quietly outside a git checkout (a downloaded copy builds too).
try {
   const changed = execSync("git status --short package.json package-lock.json src/index.js README.md dist/ docs/LANGUAGE.md", { cwd: ROOT, encoding: "utf8", stdio: ["ignore", "pipe", "ignore"] });
   console.log(`\n[update-lib] git status (what your commit should include):\n${changed}`);
} catch { /* not a git checkout */ }
