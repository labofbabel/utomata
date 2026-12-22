/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// scripts/export-feed.mjs
// Write the language feed (getSyntaxFeed()) to dist/feeder.json, the file
// editors, highlighters and docs generators read; npm users import it as
// `utomata/feeder.json`. It is the same object the engine returns at runtime.
//
//   node scripts/export-feed.mjs                 # write dist/feeder.json
//   node scripts/export-feed.mjs --check         # is dist/feeder.json current?
//   node scripts/export-feed.mjs --out path.json # write another path
//   node scripts/export-feed.mjs --stdout        # print it, write nothing

import { writeFileSync, readFileSync, mkdirSync, existsSync } from "node:fs";
import { dirname, resolve, relative } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";

import { getSyntaxFeed } from "../src/index.js";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, "..");

const DEFAULT_OUT = resolve(REPO, "dist", "feeder.json");

function parseArgs(argv) {
   const args = { out: null, stdout: false, check: false };
   for (let i = 0; i < argv.length; i++) {
      if (argv[i] === "--stdout") args.stdout = true;
      else if (argv[i] === "--check") args.check = true;
      else if (argv[i] === "--out") args.out = argv[++i];
   }
   return args;
}

const { out, stdout, check } = parseArgs(process.argv.slice(2));

const feed = getSyntaxFeed();
const json = JSON.stringify(feed, null, 2) + "\n";
const sha = createHash("sha256").update(json).digest("hex").slice(0, 12);

if (stdout) {
   process.stdout.write(json);
   process.exit(0);
}

const target = out ? resolve(process.cwd(), out) : DEFAULT_OUT;

if (check) {
   let current = "";
   try {
      current = readFileSync(target, "utf8");
   } catch {}
   if (current !== json) {
      console.error(`✗ ${relative(REPO, target)} is out of date: run \`npm run build\`.`);
      process.exit(1);
   }
   console.log(`✓ ${relative(REPO, target)} is current (sha256:${sha}).`);
   process.exit(0);
}

const dir = dirname(target);
if (!existsSync(dir)) mkdirSync(dir, { recursive: true });
writeFileSync(target, json);

const cats = feed.symbols.reduce((m, s) => ((m[s.category] = (m[s.category] || 0) + 1), m), {});
console.log(`feed → ${relative(process.cwd(), target)}`);
console.log(`  ${feed.symbols.length} symbols · sha256:${sha}`);
console.log(`  ${Object.entries(cats).map(([k, v]) => `${k}:${v}`).join(" ")}`);
