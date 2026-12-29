/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-capsule.mjs
// =============================================================================
// Format-regression guard for the blob codec (src/core/UtoBlobCodec.js — the
// pure functions). The v1 outer format is a "forever" contract: shared links
// and stored blobs must keep decoding. These invariants protect it:
//
//   - canonicalizeProgram (TIGHT) is idempotent  → stable content hash.
//   - formatProgram (READABLE) round-trips: canonicalize(format(x)) === canonicalize(x).
//   - comments and tab markers are fully removed; `dim=` and `dim = ` unify.
//   - the { v, settings, source } envelope round-trips (settings opaque).
//   - a frozen fixture pins the exact tight + readable forms (catches drift).
//   - LATT-style `{...}` inside a property stays on one line (not a block).
// =============================================================================

import assert from "node:assert";
import {
   canonicalizeProgram, formatProgram, hashProgram,
   encode, decode, encodeBytes, decodeBytes, CAPSULE_VERSION,
} from "../../src/core/UtoBlobCodec.js";

let checks = 0;
const ok = (cond, msg) => { assert.ok(cond, msg); checks++; };

// --- invariants across real-world-shaped sketches ---
import { SKETCHES } from "./fixtures/sketches.mjs";

for (const [f, src] of Object.entries(SKETCHES)) {
   const tight = canonicalizeProgram(src);
   ok(tight === canonicalizeProgram(tight), `${f}: tight idempotent`);
   ok(canonicalizeProgram(formatProgram(src)) === tight, `${f}: format round-trips to tight`);
   ok(!/\/\//.test(tight) && !/<!--/.test(tight), `${f}: no comments/markers in tight`);

   const settings = { camera: { mode: "ORBIT" }, seed: "12345", uniforms: [{ name: "$p", value: [1] }] };
   const back = await decode(await encode({ source: src, settings }));
   ok(JSON.stringify(back.settings) === JSON.stringify(settings), `${f}: settings opaque round-trip`);
   ok(canonicalizeProgram(back.source) === tight, `${f}: decoded source is the same program`);
   ok((await hashProgram(src)) === (await hashProgram(back.source)), `${f}: hash stable through blob`);
}

// --- dedup: whitespace-only differences unify ---
ok(canonicalizeProgram("#A{dim=(2,2,1);}") === canonicalizeProgram("#A { dim = ( 2, 2, 1 ) ; }"),
   "spacing-only variants share one tight form");

// --- version byte present + enforced ---
const bytes = await encodeBytes({ source: "#A{set=C;}" });
ok(bytes[0] === CAPSULE_VERSION, "capsule bytes start with the version");
bytes[0] = 99;
await assert.rejects(() => decodeBytes(bytes), /unsupported capsule version/, "unknown version rejected");

// --- frozen fixtures: exact tight + readable forms are stable ---
// If either must change, the format changed — bump CAPSULE_VERSION and keep a
// v1 decoder; do not silently edit these.
const SRC = `// c\n#A{ dim=(2,2,1);\n set = C; } // x\n<!-- tab: t -->\n&v = add(1, 2);`;
ok(canonicalizeProgram(SRC) === `#A{dim=(2,2,1);set=C;}&v=add(1,2);`, "frozen TIGHT form stable");
ok(formatProgram(SRC) ===
   `#A{\n   dim = (2, 2, 1);\n   set = C;\n}\n\n&v = add(1, 2);\n`, "frozen READABLE form stable");

// --- trigger predicates: keep comparison operators intact ---
{
   const trigger = "@save(#A.step % 10 == 0){ emit(#A, frames); }";
   const pretty = formatProgram(trigger);
   ok(pretty.includes("#A.step%10==0"), "trigger equality operator stays intact");
   ok(!pretty.includes("= ="), "trigger equality is not split by assignment spacing");
   ok(canonicalizeProgram(pretty) === canonicalizeProgram(trigger), "trigger format round-trips to tight");
}

// --- LATT: braces inside a property are expression syntax, not blocks ---
// The whole property must stay on ONE line up to its `;`; only the field
// block's own `{ }` structure the output.
{
   const latt = "#boats{ run = (LATT[mlt(C.x,0.1)]{ dot(nrm(D), R) }, LATT[mlt(C.x,0.2)]{ dot(nrm(D), R) }, 0); dom = UNIT; }";
   const pretty = formatProgram(latt);
   const runLine = pretty.split("\n").find((l) => l.includes("run ="));
   ok(runLine.trim().endsWith(";"), "LATT property is a single line ending in ;");
   ok(runLine.includes("}, LATT") && runLine.includes("}, 0);"), "LATT braces + commas stay inline");
   ok((pretty.match(/\n/g) || []).length <= 6, "no spurious newlines from LATT braces");
   ok(canonicalizeProgram(pretty) === canonicalizeProgram(latt), "LATT format still round-trips to tight");
}

console.log(`Capsule format invariants passed (${checks} checks)`);
