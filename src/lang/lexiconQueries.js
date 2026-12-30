/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// lexiconQueries.js
// =============================================================================
// Compiler-facing convenience layer over the canonical lexicon (UtoLexicon.js).
//
// Compiler classes import their language-vocabulary checks from HERE rather
// than hardcoding keyword lists or reaching into the lexicon's raw tables. The
// goal:
//   - call sites read as intent  (isReducerOp(x))  not data plumbing
//   - the lexicon stays a pure, structural source of truth
//   - guard logic derived from the lexicon lives in one place
//
// This layer introduces NO new vocabulary. It only exposes the lexicon
// ergonomically. If you find yourself wanting to add a NEW name here, it
// belongs in the lexicon instead.
// =============================================================================

import { UTO, UTO_VIEWPORT_READS, normalizeEnum, resolveFieldMode } from "./UtoLexicon.js";

const REDUCERS = UTO.grammar.reducers;
const LATTICE = UTO.grammar.lattice;


// ---- Enum resolution --------------------------------------------------------
// Re-exported so the compiler's property readers resolve accepted spellings
// against the single canonical source.
export { normalizeEnum };

// Fan-out resolver for the unified authored `mode` knob (F32/I32/F16/U8) ->
// internal { mode, store } pair. The compiler is its only caller (field-config
// boundary).
export { resolveFieldMode };

/** Canonical default value for an enum (e.g. enumDefault("arith") -> "FLOAT"). */
export function enumDefault(kind) {
   return UTO.enums[kind].default;
}

/** Accepted operator spellings (canonical names plus declared aliases). */
export function getOperatorNames() {
   return Object.entries(UTO.operators).flatMap(([name, spec]) => [
      name,
      ...(spec.aliases ?? []),
   ]);
}

/** Mathematical constant names (PI, TAU, …) available as bare identifiers. */
export function getConstantNames() {
   return Object.keys(UTO.constants);
}

/** Whether `<name>` is an input the engine has built in. */
export function isBuiltinStream(name) {
   return Object.hasOwn(UTO.streams, name);
}


// ---- Kernel symbol bindings (DSL builtin -> WGSL identifier) -----------------
// The single translation point between the DSL's contextual identifiers and the
// WGSL variable names the kernel emits. Backend codegen names its locals and
// resolves body symbols through these, so the two layers stay decoupled.

// Reverse map (built once): DSL builtin spelling -> internal (backend) key.
const _BUILTIN_BY_DSL = (() => {
   const m = {};
   for (const [backend, b] of Object.entries(UTO.builtins)) {
      for (const sp of b.dsl) m[sp] = backend;
   }
   return m;
})();

/** WGSL identifier a DSL builtin lowers to, e.g. builtinBackend("N") -> "sampleValue". */
export function builtinBackend(name) {
   const backend = _BUILTIN_BY_DSL[name];
   if (!backend) {
      throw new Error(`[bridge] Unknown builtin identifier "${name}".`);
   }
   return backend;
}

/**
 * The WGSL identifier for a built-in addressed by its STABLE INTERNAL key
 * (validated against the lexicon). Use this in codegen that needs a built-in's
 * WGSL var name — it is independent of the DSL spelling, so renaming the DSL
 * (e.g. N -> V) does not affect it. e.g. backendName("sampleValue") -> "sampleValue".
 */
export function backendName(key) {
   if (!UTO.builtins[key]) {
      throw new Error(`[bridge] Unknown builtin backend key "${key}".`);
   }
   return key;
}

/**
 * Builtins valid in a given scope ("cell" | "reducer" | "lattice" | "formation"),
 * one { dsl, backend, role } record per accepted spelling — used to build a
 * reducer/lattice body's symbol map (DSL spelling -> WGSL local) from the lexicon.
 */
export function builtinsForScope(scope) {
   const out = [];
   for (const [backend, b] of Object.entries(UTO.builtins)) {
      if (b.scope !== scope) continue;
      for (const sp of b.dsl) out.push({ dsl: sp, backend, role: b.role });
   }
   return out;
}

/**
 * A frozen { NAME: "NAME" } constant object for an enum's canonical values,
 * e.g. enumConstants("arith") -> { FLOAT:"FLOAT", INT:"INT" }. Lets backend
 * code keep its `FIELD_MODE.FLOAT`-style named access while sourcing the value
 * set from the single canonical lexicon.
 */
export function enumConstants(kind) {
   return Object.freeze(
      Object.fromEntries(Object.keys(UTO.enums[kind].values).map((c) => [c, c]))
   );
}

/** Authored enum spellings accepted for an enum kind, in declaration order. */
export function enumAcceptedNames(kind) {
   const values = UTO.enums[kind]?.values;
   if (!values) return [];
   return Object.values(values).flatMap((v) => [...(v.dsl ?? [])]);
}

/** Preferred authored spelling for an internal enum value. */
export function enumDisplayName(kind, internalValue) {
   return UTO.enums[kind]?.values?.[internalValue]?.dsl?.[0] ?? internalValue;
}


// ---- Property-name resolution ----------------------------------------------
// Property aliases (e.g. authored `size` -> canonical `dim`) are declared in
// the lexicon schema. The compiler resolves authored names through these
// helpers instead of hardcoding alias spellings, so the set of accepted names
// is owned by the single source of truth.

/**
 * Authored spellings accepted for an internal property name.
 * e.g. propAcceptedNames("field", "dim") -> ["dim", "size"]
 */
export function propAcceptedNames(entity, internalName) {
   const spec = UTO.schema[entity]?.[internalName];
   return spec ? [...spec.dsl] : [internalName];
}

// Reverse map (built once): DSL spelling -> internal property name, per entity.
// Built ONLY from the explicit `dsl` arrays — never from internal names. A prop
// with no `dsl` is therefore unauthorable, which is correct: the lexicon must
// declare the authored spelling(s) explicitly. Nothing is auto-accepted.
const _PROP_BY_DSL = (() => {
   const out = {};
   for (const [entity, props] of Object.entries(UTO.schema)) {
      const m = {};
      for (const [internalName, spec] of Object.entries(props)) {
         for (const sp of (spec.dsl ?? [])) m[sp] = internalName;
      }
      out[entity] = m;
   }
   return out;
})();

/**
 * STRICT, TOTAL resolver: authored DSL spelling -> internal property name, or
 * null if `authored` is not a declared DSL spelling for `entity`. This is the
 * single lexicon boundary for property names — the analogue of normalizeEnum.
 * Internal names and typos resolve to null (callers must error). No passthrough.
 */
export function resolvePropName(entity, authored) {
   return _PROP_BY_DSL[entity]?.[authored] ?? null;
}

/**
 * LEAKY / DEPRECATED. Returns the input unchanged when unknown (passthrough),
 * which lets internal names and typos slip past the lexicon boundary. Retained
 * only until the compiler routes through resolvePropName(); do not add callers.
 */
export function canonicalPropName(entity, authored) {
   return _PROP_BY_DSL[entity]?.[authored] ?? authored;
}

/**
 * Read a property record from a `props` bag by canonical name, trying every
 * accepted authored spelling (canonical first). Returns null if none present.
 */
export function readAuthoredProp(props, entity, canonical) {
   if (!props) return null;
   for (const name of propAcceptedNames(entity, canonical)) {
      if (props[name] != null) return props[name];
   }
   return null;
}


// ---- Trigger vocabulary -----------------------------------------------------

/** Action verbs accepted in trigger bodies, in declaration order. */
export function getTriggerActionNames() {
   return Object.keys(UTO.triggers.actions);
}

/** Field properties usable in a trigger predicate (e.g. `#A.step`). */
export function getTriggerPredicateProps() {
   return [...UTO.triggers.predicate.fieldProps];
}

/** Bare identifiers that denote the global scheduler clock (e.g. step, tick). */
export function getTriggerClockIdents() {
   return [...UTO.triggers.predicate.clockIdents];
}

/** Comparison operators accepted in trigger predicates (today: ==). */
export function getTriggerPredicateOperators() {
   return [...UTO.triggers.predicate.operators];
}

/** Components selectable on a single-cell field predicate (`#A[x,y].<c>`). */
export function getTriggerCellComponents() {
   return [...UTO.triggers.predicate.cellComponents];
}

/** Threshold operators for single-cell field predicates (`#A[x,y].x < v`). */
export function getTriggerCellOperators() {
   return [...UTO.triggers.predicate.cellOperators];
}


// ---- Reducer vocabulary -----------------------------------------------------

export function isReducerOp(value) {
   return Object.hasOwn(REDUCERS.ops, value);
}

export function isReducerShape(value) {
   return Object.hasOwn(REDUCERS.shapes, value);
}

/** Canonical reducer shape names (parser validity source of truth). */
export function getReducerShapes() {
   return Object.keys(REDUCERS.shapes);
}

/**
 * Argument count for a (shape, mode) pair, or null if the shape is unknown.
 *
 * Arity is lexicon-owned so the PARSER and the WGSL EMITTER cannot drift: the
 * parser rejects a bad count as a source-located diagnostic, and the emitter
 * keeps its own guard as a last line of defense. Before this existed only the
 * emitter checked, and it throws a bare Error with no range — which reached
 * the user as a crash rather than a compile error.
 */
export function reducerArity(shape, mode) {
   const rec = REDUCERS.shapes[String(shape || "").toUpperCase()];
   if (!rec || !rec.args) return null;
   return rec.args[mode === "abs" ? "abs" : "rel"] ?? null;
}

export function reducerDefaultShape() {
   return REDUCERS.defaultShape;
}

/** Reduction operator names (SUM/AVG/MIN/MAX), in canonical order. */
export function getReducerOps() {
   return Object.keys(REDUCERS.ops);
}


// ---- Lattice vocabulary -----------------------------------------------------

export function isLatticeKind(value) {
   return Object.hasOwn(LATTICE.kinds, value);
}

/** Canonical lattice geometry names (parser validity source of truth). */
export function getLatticeGeometries() {
   return Object.keys(LATTICE.tags.geometry.words);
}

/** The group a LATT tag belongs to and its canonical word, or null if it is not a tag. */
export function latticeTag(value) {
   for (const [group, { words, aliases }] of Object.entries(LATTICE.tags)) {
      const word = aliases && Object.hasOwn(aliases, value) ? aliases[value] : value;
      if (Object.hasOwn(words, word)) return { group, word };
   }
   return null;
}

/** Every LATT tag, group by group. */
export function getLatticeTags() {
   return Object.values(LATTICE.tags).flatMap(({ words }) => Object.keys(words));
}

/** What each group is when a LATT has no tag from it: { geometry, blend }. */
export function latticeTagDefaults() {
   return Object.fromEntries(Object.entries(LATTICE.tags).map(([group, t]) => [group, t.default]));
}

const VIEWPORT_READ_WORDS = new Map(Object.entries(UTO_VIEWPORT_READS)
   .flatMap(([prop, { dsl, map }]) => dsl.map((word) => [word, { prop, map: Boolean(map) }])));

/** What `^cam.<word>` reads: { prop, map }, or null. See UTO_VIEWPORT_READS. */
export const viewportReadOf = (word) => VIEWPORT_READ_WORDS.get(word) ?? null;

/** What a viewport lookup reads: "cam", "cam.depth" or "cam.normal". */
export const viewportRead = (node) => (node.map ? `${node.viewportName}.${node.map}` : node.viewportName);
