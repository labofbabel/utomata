/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-field-params.mjs
// =============================================================================
// Locks in the Field parameter-normalization and containment invariants
// (pure logic in src/core/fieldParamNormalize.js — AUDIT C3). Both halves of
// the F32/I32 rename breakage would have been caught here:
//   - the lexicon `default:` slot must be an INTERNAL value, and
//   - Field's config boundary must accept INTERNAL values first-class
//     (the compiler hands it already-resolved internals).
//
//   run: node tests/node/test-field-params.mjs
// =============================================================================

import assert from "node:assert/strict";

import {
   resolveEnumParam,
   resolveScaleParam,
   intContainmentReasons,
   storeContainmentReason,
} from "../../src/core/fieldParamNormalize.js";
import { UTO_DEFAULTS } from "../../src/lang/UtoDefaults.js";

// ---------------------------------------------------------------------------
// 1. resolveEnumParam: internal first-class, dsl convenience, default on null,
//    garbage rejected — for every Field enum param.
// ---------------------------------------------------------------------------

// [kind, internal, dsl spelling (where it differs)]
// NOTE: the authored numeric type is the unified `mode` knob (F32/I32/F16/U8),
// resolved upstream by resolveFieldMode (see test-lexicon). Field itself stores
// the internal pair — `arith` (FLOAT/INT) + `store` (F32/F16/U8) — both
// internal-only enums (no dsl spellings; internal value == accepted spelling).
const ENUM_CASES = [
   ["arith", "FLOAT", "FLOAT"],
   ["arith", "INT", "INT"],
   ["store", "F32", "F32"],
   ["store", "F16", "F16"],
   ["store", "U8", "U8"],
   ["stateDom", "UNIT", "UNIT"],
   ["stateDom", "SIGNED", "SIGNED"],
   ["stateDom", "REAL", "REAL"],
   ["coordDom", "UNIT", "UNIT"],
   ["coordDom", "SIGNED", "SIGNED"],
   ["sample", "SOURCE", "SOURCE"],
   ["sample", "DEST", "DEST"],
   ["bound", "WRAP", "WRAP"],
   ["bound", "CLAMP", "CLAMP"],
];

for (const [kind, internal, dsl] of ENUM_CASES) {
   assert.equal(resolveEnumParam(kind, internal), internal, `${kind}: internal "${internal}" accepted`);
   assert.equal(resolveEnumParam(kind, dsl), internal, `${kind}: dsl "${dsl}" -> "${internal}"`);
}

// Defaults are internal values, returned for null input.
assert.equal(resolveEnumParam("arith", null), "FLOAT", "arith default is internal FLOAT");
assert.equal(resolveEnumParam("store", null), "F32", "store default is internal F32");
assert.equal(resolveEnumParam("coordDom", null), "SIGNED", "coordDom default");

// Garbage rejected; coordDom has no REAL (lexicon-enforced).
assert.equal(resolveEnumParam("arith", "float64"), null, "garbage arith rejected");
assert.equal(resolveEnumParam("coordDom", "REAL"), null, "coordDom REAL rejected");
assert.equal(resolveEnumParam("store", "F64"), null, "garbage store rejected");

// ---------------------------------------------------------------------------
// 2. Scale lock.
// ---------------------------------------------------------------------------

const locked = UTO_DEFAULTS.field.scale;
assert.deepEqual(resolveScaleParam(null), { value: locked, coerced: false, requested: null });
assert.equal(resolveScaleParam(locked).coerced, false, "locked value passes uncoerced");
assert.equal(resolveScaleParam(1024).coerced, true, "divergent scale flagged for the loud warning");
assert.equal(resolveScaleParam(1024).value, locked, "divergent scale coerced to the lock");

// ---------------------------------------------------------------------------
// 3. INT containment rules.
// ---------------------------------------------------------------------------

assert.deepEqual(
   intContainmentReasons({ requestedMode: "FLOAT", stateDom: "REAL", hasLattices: true }),
   [], "FLOAT fields are never demoted"
);
assert.deepEqual(
   intContainmentReasons({ requestedMode: "INT", stateDom: "UNIT", hasLattices: false }),
   [], "clean INT passes"
);
assert.equal(
   intContainmentReasons({ requestedMode: "INT", stateDom: "UNIT", hasLattices: true }).length,
   1, "INT + LATT demotes"
);
assert.equal(
   intContainmentReasons({ requestedMode: "INT", stateDom: "REAL", hasLattices: false }).length,
   1, "INT + REAL stateDom demotes"
);
assert.equal(
   intContainmentReasons({ requestedMode: "INT", stateDom: "REAL", hasLattices: true }).length,
   2, "reasons accumulate"
);
assert.equal(
   intContainmentReasons({ requestedMode: "INT", stateDom: "UNIT", hasLattices: false, is3D: true }).length,
   1, "INT + 3D demotes (3D is FLOAT-only)"
);
assert.deepEqual(
   intContainmentReasons({ requestedMode: "INT", stateDom: "UNIT", hasLattices: false, is3D: false }),
   [], "2D INT unaffected by the 3D rule"
);

// ---------------------------------------------------------------------------
// 4. Store containment rules.
// ---------------------------------------------------------------------------

assert.equal(storeContainmentReason({ requestedStore: "F32", mode: "INT", stateDom: "REAL" }), null,
   "F32 store always fine");
assert.equal(storeContainmentReason({ requestedStore: "F16", mode: "FLOAT", stateDom: "SIGNED" }), null,
   "F16 has no domain constraint");
assert.ok(storeContainmentReason({ requestedStore: "F16", mode: "INT", stateDom: "UNIT" }),
   "INT requires F32 store");
assert.ok(storeContainmentReason({ requestedStore: "U8", mode: "FLOAT", stateDom: "SIGNED" }),
   "U8 requires UNIT stateDom");
assert.equal(storeContainmentReason({ requestedStore: "U8", mode: "FLOAT", stateDom: "UNIT" }), null,
   "U8 + UNIT passes");

console.log("Field param normalization + containment invariants passed");
