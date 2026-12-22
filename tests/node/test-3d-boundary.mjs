/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-3d-boundary.mjs
// =============================================================================
// Structural tripwire for the 2D/3D boundary: there is exactly ONE 3D branch point —
// Field._is3D() — and depth handling goes through Field._containDepth().
// Scattered `size[2] > 1`-style branching at call sites is forbidden; this
// scan fails the suite if any appears outside the allowlist.
//
// When 3D passes land, branch sites must consume field._is3D() (or policy
// values derived from it), never re-derive from size[2]. Extend the
// allowlist ONLY for the predicate/clamp implementation itself.
//
//   run: node tests/node/test-3d-boundary.mjs
// =============================================================================

// fileURLToPath, not .pathname: on Windows .pathname yields "/C:/…",
// which resolves to "C:\\C:\\…" and fails. This is the standard trap.
import { fileURLToPath } from "node:url";
import assert from "node:assert/strict";
import { readFileSync, readdirSync, statSync } from "node:fs";
import { join, relative, sep } from "node:path";

const SRC = fileURLToPath(new URL("../../src", import.meta.url));

// Files allowed to touch depth directly, with the reason on record.
const ALLOWLIST = new Set([
   "core/Field.js",            // _is3D() + _containDepth() + resize plumbing
   "core/fieldDims.js",        // the predicate itself, on a plain size array
]);

// Branch-shaped depth access: RELATIONAL comparisons against [2] of
// size/dim arrays (the "is this 3D?" shape). Equality change-detection
// (`a.size[2] !== b.size[2]`) and plain data plumbing (copies,
// depthOrArrayLayers: 1 literals) are fine — the tripwire targets the
// 2D-vs-3D DECISION, which belongs to Field._is3D() alone.
const BRANCH_RE = /(?:size|dim|Size|Dim)\w*\[2\]\s*[><]=?|\[2\]\s*>\s*1/;

function* walk(dir) {
   for (const name of readdirSync(dir)) {
      const p = join(dir, name);
      if (statSync(p).isDirectory()) yield* walk(p);
      else if (p.endsWith(".js")) yield p;
   }
}

const offenders = [];
for (const file of walk(SRC)) {
   // Forward slashes regardless of platform: node:path gives "core\\Field.js" on
   // Windows, which would miss every allowlist key and report the allowed file
   // as an offender. The allowlist is authored in one spelling, so normalize to
   // it rather than spelling every key twice.
   const rel = relative(SRC, file).split(sep).join("/");
   if (ALLOWLIST.has(rel)) continue;

   const lines = readFileSync(file, "utf8").split("\n");
   lines.forEach((line, i) => {
      const code = line.split("//")[0]; // ignore comments
      if (BRANCH_RE.test(code)) offenders.push(`${rel}:${i + 1}: ${line.trim()}`);
   });
}

assert.deepEqual(
   offenders,
   [],
   `Depth branching outside Field._is3D():\n  ${offenders.join("\n  ")}\n` +
   `Use field._is3D() (or a policy derived from it) instead of comparing size[2].`
);

// The predicate and clamp must exist where the allowlist says they do.
const fieldSrc = readFileSync(join(SRC, "core/Field.js"), "utf8");
assert.ok(fieldSrc.includes("_is3D()"), "Field._is3D() must exist");
assert.ok(fieldSrc.includes("_containDepth("), "Field._containDepth() must exist");

console.log("3D boundary tripwire passed (single branch point holds)");
