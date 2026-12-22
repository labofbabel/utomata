/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { fileURLToPath } from "node:url";
import { dirname, join } from "node:path";
import { UTOMATA_VERSION } from "../../src/index.js";

// Hosts stamp UTOMATA_VERSION into the files they save, so a drifted constant
// would mislabel those files permanently.
const here = dirname(fileURLToPath(import.meta.url));
const pkg = JSON.parse(readFileSync(join(here, "..", "..", "package.json"), "utf8"));

assert.equal(
   UTOMATA_VERSION, pkg.version,
   `UTOMATA_VERSION ("${UTOMATA_VERSION}") has drifted from package.json ("${pkg.version}") — update src/index.js`
);

// The README's CDN line pins a version; it must name the one being published.
const readme = readFileSync(join(here, "..", "..", "README.md"), "utf8");
for (const [, v] of readme.matchAll(/npm\/utomata@([^/\s"']+)/g)) {
   assert.equal(v, pkg.version, `README.md pins utomata@${v}; package.json is ${pkg.version}`);
}

console.log(`Version export and README pin match package.json (${UTOMATA_VERSION})`);
