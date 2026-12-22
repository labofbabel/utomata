/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/test-blobcodec.mjs
// =============================================================================
// Guards the UtoBlobCodec facade member (src/core/UtoBlobCodec.js): the
// stateful "latest valid program" policy + encode/decode. Uses a stub core (a
// real Utomata needs a GPU) that mimics the two fields the codec reads —
// _lastUserSource and _emitSystemEvent — so this stays runtime-free.
// =============================================================================

import assert from "node:assert";
import { UtoBlobCodec, canonicalizeProgram } from "../../src/core/UtoBlobCodec.js";

let checks = 0;
const ok = (c, m) => { assert.ok(c, m); checks++; };

function makeCore() {
   return { _lastUserSource: null, events: [], _emitSystemEvent(n, p, c) { this.events.push({ n, p, c }); } };
}
const warned = (core, name) => core.events.some((e) => e.n === name && e.c?.severity === "warning");

const GOOD = "#A{ dim = (8,8,1); set = C; run = add(#, 0.1); }";
const SETTINGS = { camera: { mode: "ORBIT" }, seed: "42" };

// nothing compiled yet → no blob, warned
{
   const core = makeCore();
   const codec = new UtoBlobCodec(core);
   ok((await codec.encodeBlob(SETTINGS)) === null, "no valid program → null blob");
   ok(warned(core, "blob.noProgram"), "no-program warning emitted");
   ok(codec.hasValidProgram() === false, "hasValidProgram false initially");
}

// clean compile noted → blob encodes the valid source + settings; decodes back
{
   const core = makeCore();
   const codec = new UtoBlobCodec(core);
   core._lastUserSource = GOOD;
   codec.noteValidSource(GOOD);                 // orchestrator does this on clean compile
   const blob = await codec.encodeBlob(SETTINGS);
   ok(typeof blob === "string" && blob.length > 0, "valid program → blob string");
   ok(!warned(core, "blob.staleExport"), "no stale warning when current == valid");

   const decoded = await codec.decodeBlob(blob);
   ok(JSON.stringify(decoded.settings) === JSON.stringify(SETTINGS), "settings round-trip");
   ok(canonicalizeProgram(decoded.source) === canonicalizeProgram(GOOD), "program round-trip");
   ok(decoded.v === 1, "capsule version present");
}

// erroring edit after a clean compile → still exports last valid, but warns
{
   const core = makeCore();
   const codec = new UtoBlobCodec(core);
   core._lastUserSource = GOOD;
   codec.noteValidSource(GOOD);
   core._lastUserSource = "#A{ dim = (8,8,1); run = oops(; }"; // live program now broken
   const blob = await codec.encodeBlob(SETTINGS);
   ok(blob !== null, "stale export still returns a blob");
   ok(warned(core, "blob.staleExport"), "stale export warns");
   const decoded = await codec.decodeBlob(blob);
   ok(canonicalizeProgram(decoded.source) === canonicalizeProgram(GOOD), "stale export is the LAST VALID program");
}

// content hash is stable + settings-independent
{
   const core = makeCore();
   const codec = new UtoBlobCodec(core);
   core._lastUserSource = GOOD;
   codec.noteValidSource(GOOD);
   const h1 = await codec.programHash();
   const h2 = await codec.programHash();
   ok(h1 && h1 === h2 && h1.length === 64, "programHash stable SHA-256 hex");
}

console.log(`UtoBlobCodec (facade member) invariants passed (${checks} checks)`);
