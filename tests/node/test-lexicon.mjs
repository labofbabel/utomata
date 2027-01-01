/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-lexicon.mjs
// =============================================================================
// The rules the lexicon, its queries and the defaults must keep. No GPU.
//
//   run: node tests/node/test-lexicon.mjs
//
// What it guards:
//   1. Canonical DSL: every `dsl` array (props + enum values) has exactly ONE
//      spelling. No overloading.
//   2. No internal-name leak: authoring an internal name (iScl, primitive,
//      target, size, bounds, domain) resolves to null and is rejected.
//   3. resolvePropName is strict + total (the normalizeEnum analogue).
//   4. normalizeEnum is strict; trimmed spellings (float, surface, ICOSPHERE)
//      are rejected; coordDom has no REAL.
//   5. UTO_IDENTIFIERS is built from DSL spellings, not internal keys.
//   6. Defaults are internal-keyed; the bound/domain cleanup holds; formation
//      expression-slot defaults parse through the normal AST path.
// =============================================================================

import assert from "node:assert/strict";

import { UTO, UTO_IDENTIFIERS } from "../../src/lang/UtoLexicon.js";
import { resolvePropName, normalizeEnum, resolveFieldMode } from "../../src/lang/lexiconQueries.js";
import { UTO_DEFAULTS, FORMATION_EXPR_SLOTS } from "../../src/lang/UtoDefaults.js";
import { Feeder } from "../../src/lang/feeder.js";
import { buildFormationProgram } from "../../src/compiler/FormationProgramBuilder.js";

const ENTITIES = ["field", "formation", "viewport"];

// ---------------------------------------------------------------------------
// 1. Canonical DSL — exactly one spelling per token. Internal-only enums
//    (arith/store) are NOT authored and carry no dsl, so they are exempt.
// ---------------------------------------------------------------------------
for (const [kind, e] of Object.entries(UTO.enums)) {
   if (e.internal) {
      for (const [val, spec] of Object.entries(e.values)) {
         assert.ok(!spec.dsl, `internal enum ${kind}.${val} must not declare a dsl spelling`);
      }
      continue;
   }
   for (const [val, spec] of Object.entries(e.values)) {
      assert.equal(
         (spec.dsl || []).length, 1,
         `enum ${kind}.${val} must have exactly one dsl spelling, got ${JSON.stringify(spec.dsl)}`
      );
   }
}
// A property has its full name first, the one tools show, and may have one short
// name.
const SHORT = {
   field: { stateDom: ["value_domain", "val_dom"], coordDom: ["coord_domain", "coord_dom"] },
   formation: {
      color: ["color", "col"], displace: ["displace", "disp"], position: ["position", "pos"],
      rotation: ["rotation", "rot"], scale: ["scale", "scl"], rotationUnit: ["rotation_unit", "rot_unit"],
      coordDom: ["coord_domain", "coord_dom"], iPos: ["i_position", "i_pos"], iRot: ["i_rotation", "i_rot"],
      iScl: ["i_scale", "i_scl"], iPiv: ["i_pivot", "i_piv"], iTex: ["i_texture", "i_tex"], iGeo: ["i_geometry", "i_geo"], iRes: ["i_resolution", "i_res"],
   },
   viewport: {
      position: ["position", "pos"], projection: ["projection", "proj"],
      background: ["background", "bg"], lightDir: ["light_direction", "light_dir"],
   },
};
for (const entity of ENTITIES) {
   const taken = new Set();
   for (const [prop, spec] of Object.entries(UTO.schema[entity])) {
      if (SHORT[entity][prop]) assert.deepEqual([...spec.dsl], SHORT[entity][prop], `${entity}.${prop}`);
      else assert.equal((spec.dsl || []).length, 1, `prop ${entity}.${prop} must have one spelling, got ${JSON.stringify(spec.dsl)}`);
      for (const name of spec.dsl) {
         assert.ok(!taken.has(name), `${entity}: "${name}" names two properties`);
         taken.add(name);
      }
   }
}
// The same for everything else that is read by name, and the feed keeps the order.
for (const reads of [UTO.fieldReads, UTO.viewportReads, ...Object.values(UTO.schema)]) {
   for (const [name, { dsl }] of Object.entries(reads)) {
      for (const alias of dsl.slice(1)) assert.ok(alias.length < dsl[0].length, `${name}: ${dsl[0]} is the full name of ${alias}`);
   }
}
for (const [name, { dsl }] of Object.entries(UTO.viewportReads)) {
   if (UTO.schema.viewport[name]) assert.deepEqual([...dsl], [...UTO.schema.viewport[name].dsl], `^cam.${dsl[0]}`);
}
for (const s of Feeder.byCategory("property")) assert.deepEqual([...s.dsl], [...UTO.schema[s.meta.entity][s.internal].dsl], s.internal);
// What is no longer recommended says so, for tools that offer names.
assert.deepEqual(Feeder.byCategory("constant").filter((s) => s.meta.legacy).map((s) => s.internal), ["TWO_PI"]);

// ---------------------------------------------------------------------------
// 2 + 3. resolvePropName is strict and total: DSL spelling -> internal, and
// everything else (internal names, legacy aliases, typos) -> null.
// ---------------------------------------------------------------------------
// Authored DSL spelling resolves to its internal name.
for (const entity of ENTITIES) {
   for (const [internal, spec] of Object.entries(UTO.schema[entity])) {
      for (const dsl of spec.dsl) {
         assert.equal(
            resolvePropName(entity, dsl), internal,
            `resolvePropName(${entity}, "${dsl}") should be "${internal}"`
         );
      }
   }
}

// Internal names are NOT authorable (unless the internal name IS the dsl spelling).
for (const entity of ENTITIES) {
   for (const [internal, spec] of Object.entries(UTO.schema[entity])) {
      if (!spec.dsl.includes(internal)) {
         assert.equal(
            resolvePropName(entity, internal), null,
            `internal name "${internal}" must NOT be authorable in ${entity}`
         );
      }
   }
}

// Specific high-value rejections (the bugs that motivated the pass).
assert.equal(resolvePropName("formation", "iScl"), null, "iScl (internal) rejected");
assert.equal(resolvePropName("formation", "i_scl"), "iScl", "i_scl (dsl) accepted");
assert.equal(resolvePropName("formation", "primitive"), null, "primitive (internal) rejected");
assert.equal(resolvePropName("formation", "shape"), "primitive", "shape (dsl) accepted");
assert.equal(resolvePropName("viewport", "target"), null, "target (internal) rejected");
assert.equal(resolvePropName("viewport", "look"), "target", "look (dsl) accepted");
assert.equal(resolvePropName("field", "size"), null, "size (legacy alias) rejected");
assert.equal(resolvePropName("field", "dim"), "dim", "dim accepted (internal == dsl)");
assert.equal(resolvePropName("formation", "bogus_xyz"), null, "unknown prop rejected");

// ---------------------------------------------------------------------------
// 4. normalizeEnum. NOTE: enum resolution is intentionally CASE-INSENSITIVE
//    (unlike prop names), so the dsl-trim removed alternate *words*, not case
//    variants — "float" still resolves to FLOAT. Canonical = one word, any case.
// ---------------------------------------------------------------------------
// `mode` is the unified authored numeric-type enum (F32/I32/F16/U8). Its
// canonical keys ARE the authored spellings (internal == dsl here).
assert.equal(normalizeEnum("mode", "F32"), "F32", "F32 -> F32");
assert.equal(normalizeEnum("mode", "f32"), "F32", "case-insensitive: f32 -> F32");
assert.equal(normalizeEnum("mode", "I32"), "I32", "I32 -> I32");
assert.equal(normalizeEnum("mode", "U8"), "U8", "U8 -> U8");

// The internal arithmetic enum is `arith` (FLOAT/INT) — NOT authored, and its
// keys are not `mode` spellings.
assert.equal(normalizeEnum("mode", "FLOAT"), null, "arith value FLOAT is not a mode spelling");
assert.equal(normalizeEnum("mode", "INT"), null, "arith value INT is not a mode spelling");

// The enum default is the canonical value, returned verbatim for null input.
assert.equal(normalizeEnum("mode", null), "F32", "mode default is F32");
assert.equal(normalizeEnum("arith", null), "FLOAT", "arith default is FLOAT");

// Trimmed alternate-WORD spellings are rejected.
assert.equal(normalizeEnum("mode", "uint"), null, "trimmed word 'uint' rejected");
assert.equal(normalizeEnum("mode", "fixed"), null, "trimmed word 'fixed' rejected");
assert.equal(normalizeEnum("sample", "src"), null, "trimmed word 'src' rejected");
assert.equal(normalizeEnum("sample", "SOURCE"), "SOURCE", "canonical SOURCE accepted");
assert.equal(normalizeEnum("stateDom", "unit11"), null, "trimmed word 'unit11' rejected");

// Internal key used as a spelling is rejected when it differs from the dsl word.
assert.equal(normalizeEnum("shape", "ICO"), "ICOSPHERE", "ICO (dsl) -> ICOSPHERE (internal)");
assert.equal(normalizeEnum("shape", "ICOSPHERE"), null, "internal ICOSPHERE rejected as a spelling");

// bound supports WRAP | CLAMP | ZERO.
assert.equal(normalizeEnum("bound", "ZERO"), "ZERO", "bound ZERO is a valid spelling");
assert.ok(UTO.enums.bound.values.ZERO, "bound enum defines ZERO");

// coordDom no longer defines REAL at all.
assert.equal(UTO.enums.coordDom.values.REAL, undefined, "coordDom must not define REAL");
assert.equal(normalizeEnum("coordDom", "REAL"), null, "coordDom REAL rejected");
assert.equal(normalizeEnum("stateDom", "REAL"), "REAL", "stateDom REAL still valid");

// ---------------------------------------------------------------------------
// 4b. The unified authored `mode` knob fans out into the internal config pair
//     { mode: <arith>, store }. The internal arith/store enums stay separate.
// ---------------------------------------------------------------------------
assert.deepEqual(resolveFieldMode("F32"), { mode: "FLOAT", store: "F32" }, "mode F32 -> {FLOAT,F32}");
assert.deepEqual(resolveFieldMode("I32"), { mode: "INT",   store: "F32" }, "mode I32 -> {INT,F32}");
assert.deepEqual(resolveFieldMode("F16"), { mode: "FLOAT", store: "F16" }, "mode F16 -> {FLOAT,F16}");
assert.deepEqual(resolveFieldMode("U8"),  { mode: "FLOAT", store: "U8"  }, "mode U8 -> {FLOAT,U8}");
assert.deepEqual(resolveFieldMode("u8"),  { mode: "FLOAT", store: "U8"  }, "mode is case-insensitive");
assert.deepEqual(resolveFieldMode(null),  { mode: "FLOAT", store: "F32" }, "mode default -> {FLOAT,F32}");
assert.equal(resolveFieldMode("F64"), null, "garbage mode rejected");

// Every `mode` value must fan out into a pair that is itself a valid internal
// (arith, store) value — the maps cannot drift from the internal enums.
for (const [spelling, v] of Object.entries(UTO.enums.mode.values)) {
   assert.ok(v.maps && v.maps.arith && v.maps.store, `mode ${spelling} declares a maps pair`);
   assert.ok(UTO.enums.arith.values[v.maps.arith], `mode ${spelling}.maps.arith is a valid internal arith`);
   assert.ok(UTO.enums.store.values[v.maps.store], `mode ${spelling}.maps.store is a valid internal store`);
}

// arith/store are internal-only — excluded from the authored feed/highlighter.
assert.equal(UTO.enums.arith.internal, true, "arith is internal-only");
assert.equal(UTO.enums.store.internal, true, "store is internal-only");

// `eps` is an authored vec3 field property (per-channel comparison tolerance).
assert.equal(UTO.schema.field.eps.kind, "vec", "eps is a vec property (no scalar type)");
assert.equal(resolvePropName("field", "eps"), "eps", "eps is authorable");
assert.deepEqual(UTO_DEFAULTS.field.eps, [0.0001, 0.0001, 0.0001], "eps default is 1e-4 per channel");

// ---------------------------------------------------------------------------
// 5. UTO_IDENTIFIERS is DSL-spellings, not internal keys.
// ---------------------------------------------------------------------------
assert.ok(UTO_IDENTIFIERS.has("ICO"), "ICO (dsl) is a known identifier");
assert.ok(!UTO_IDENTIFIERS.has("ICOSPHERE"), "ICOSPHERE (internal key) is not");
assert.ok(UTO_IDENTIFIERS.has("INSTANCE"), "INSTANCE is a known identifier");
assert.ok(!UTO_IDENTIFIERS.has("instance"), "lowercase instance is not");

// ---------------------------------------------------------------------------
// 6. Defaults: internal-keyed, bound/domain cleanup holds, expr-slot defaults
//    parse through the normal AST path.
// ---------------------------------------------------------------------------
// bound unified; bounds/domain removed.
assert.equal(UTO_DEFAULTS.field.bound, "WRAP", "field default bound present");
assert.ok(!("bounds" in UTO_DEFAULTS.field), "field default `bounds` removed (unified on bound)");
assert.ok(!("domain" in UTO_DEFAULTS.field), "field default `domain` removed (split into stateDom/coordDom)");

// Every exported expr slot has a string default in UTO_DEFAULTS.formation. A picture has none.
assert.equal(UTO_DEFAULTS.formation.iTex, null);
for (const slot of FORMATION_EXPR_SLOTS.filter((s) => s !== "iTex")) {
   assert.equal(
      typeof UTO_DEFAULTS.formation[slot], "string",
      `formation expr default ${slot} must be a DSL string`
   );
}

// FormationProgramBuilder parses those defaults into ASTs (no authored slots).
const prog = buildFormationProgram({
   utomata: {},
   formationName: "t",
   slotsFromCompiler: {},
});
assert.equal(prog.slots.scale.ast.type, "vector", "default scale parses to a vector AST");
assert.equal(prog.slots.iPos.ast.type, "identifier", "default iPos (C) parses to an identifier AST");
assert.equal(prog.slots.iPos.source, "C", "default iPos source is C (formation projection builtin)");

console.log("Lexicon / bridge / defaults invariants passed");
