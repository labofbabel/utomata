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

// --- fixtures ---
// The tight form is frozen: if it must change, the format changed — bump
// CAPSULE_VERSION and keep a v1 decoder. The readable form is only a view.
const SRC = `// c\n#A{ dim=(2,2,1);\n set = C; } // x\n<!-- tab: t -->\n&v = add(1, 2);`;
ok(canonicalizeProgram(SRC) === `#A{dim=(2,2,1);set=C;}&v=add(1,2);`, "frozen TIGHT form stable");
ok(formatProgram(SRC) ===
   `#A {\n   dim = (2, 2, 1);\n   set = C;\n}\n\n&v = add(1, 2);\n`, "readable form");

// --- trigger predicates: keep comparison operators intact ---
{
   const trigger = "@save(#A.step % 10 == 0){ emit(#A, frames); }";
   const pretty = formatProgram(trigger);
   ok(pretty === "@save(#A.step % 10 == 0) {\n   emit(#A, frames);\n}\n", "trigger conditions are spaced out");
   ok(!pretty.includes("= ="), "trigger equality is not split by assignment spacing");
   ok(canonicalizeProgram(pretty) === canonicalizeProgram(trigger), "trigger format round-trips to tight");
}

// --- braces in an expression are not blocks, in a property or in a macro ---
{
   const source = "&k=mlt(#A.SUM[(-1,-1),(1,1)]{V},2);#A{run=(LATT[C]{dot(R,D)},&k,0);}";
   ok(formatProgram(source) === `&k = mlt(#A.SUM[(-1, -1), (1, 1)]{ V }, 2);

#A {
   run = (LATT[C]{ dot(R, D) }, &k, 0);
}
`, "short bodies stay on their line");
}

// --- long expressions open their last brackets, one argument per line ---
{
   const source = "&a=1;&b=2;$u=3;&height=add(LATT[mlt(C,4)]{dot(R,D)},mlt(LATT[mlt(C,8)]{dot(R,D)},0.5),0.25);"
      + "&count=#positions.SUM[(-1,-1),(1,1)]{mlt(lrg(&distance,&radius),fof(&distance,&radius))};";
   ok(formatProgram(source) === `&a = 1;
&b = 2;

$u = 3;

&height = add(
   LATT[mlt(C, 4)]{ dot(R, D) },
   mlt(LATT[mlt(C, 8)]{ dot(R, D) }, 0.5),
   0.25
);

&count = #positions.SUM[(-1, -1), (1, 1)]{
   mlt(lrg(&distance, &radius), fof(&distance, &radius))
};
`, "long expressions are laid out over lines");
}

// --- the readable form is the same program, whatever it is given ---
for (const source of ["", "#A{", "#A{run=(1", "&a=(1;2);", "&a=1,2;", "&p=dim=(2,2);#A{&p;run=1;}", "};;", "#A{run=1}",
   "@a(#A[0,0].x>-1){emit(#A,k);end();}", "foo", "&a=)(;", "#A{run=(1,,2,);}", "&a=[](){};", "#A{run=<cam>;};"]) {
   const pretty = formatProgram(source);
   ok(canonicalizeProgram(pretty) === canonicalizeProgram(source), `${source}: nothing lost`);
   ok(formatProgram(pretty) === pretty, `${source}: stable`);
}

console.log(`Capsule format invariants passed (${checks} checks)`);
