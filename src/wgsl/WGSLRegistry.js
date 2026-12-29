/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// WGSLRegistry.js
// Dispatcher for mode-specific WGSL lowering registries.
//
// Each mode lives in its own file:
//   - WGSLRegistry_f32.js  (float / vec3<f32>)
//   - WGSLRegistry_i32.js  (int / vec3<i32> signed fixed-point)
//
// Consumers that don't care which mode they're in (the field expression
// emitter, the profile-aware preamble builder) import from here and use
// getFunctionTable(mode) / getPreamble(mode).
//
// Consumers that are mode-locked (the formation backend, which is
// strictly float) should import from WGSLRegistry_f32.js directly to
// guarantee the int code is never reachable from their bundle.

import {
   WGSL_FUNCTIONS_FLOAT,
   WGSL_PREAMBLE_FLOAT,
   vec3f,
   scalarf,
} from "./WGSLRegistry_f32.js";

import {
   WGSL_FUNCTIONS_INT,
   WGSL_PREAMBLE_INT,
   vec3i,
   scalari,
} from "./WGSLRegistry_i32.js";

import { getOperatorNames, getInputBuiltinNames } from "../lang/lexiconQueries.js";


// =========================================================
// Operator vocabulary cross-check (guardrail)
// =========================================================
//
// The lexicon (UTO.operators) is the operator validity source of truth; the
// registries below are the lowerings. They must agree: an operator the
// compiler accepts must have a lowering in BOTH modes, and a lowering must
// correspond to a real operator. This load-time check warns on drift so the
// static tables can't silently diverge. The INT table is held to the same
// parity contract as FLOAT.
function _assertOperatorVocabularyConsistent() {
   const lex = new Set(getOperatorNames());

   // `input`-category builtins (INPUT) are parse-time constructs: they lower to
   // a stream-flagged lookup, not a registry function call, so they
   // intentionally have no FLOAT/INT lowering. Exclude them from the parity
   // check (they are never emitted as a call).
   for (const name of getInputBuiltinNames()) lex.delete(name);
   lex.delete("mat");   // a list of lights, taken apart by ViewportProgramBuilder

   const tables = [
      ["FLOAT", WGSL_FUNCTIONS_FLOAT],
      ["INT", WGSL_FUNCTIONS_INT],
   ];

   for (const [label, table] of tables) {
      const reg = new Set(Object.keys(table));

      const missingLowering = [...lex].filter((k) => !reg.has(k));
      const missingVocabulary = [...reg].filter((k) => !lex.has(k));

      if (missingLowering.length) {
         console.warn(
            `[WGSLRegistry] Lexicon operators without a ${label} lowering: ${missingLowering.join(", ")}`
         );
      }
      if (missingVocabulary.length) {
         console.warn(
            `[WGSLRegistry] ${label} lowerings absent from the lexicon: ${missingVocabulary.join(", ")}`
         );
      }
   }
}

_assertOperatorVocabularyConsistent();


// =========================================================
// Mode constants
// =========================================================

const WGSL_MODE_FLOAT = "float";
const WGSL_MODE_INT = "int";

export const WGSL_MODES = Object.freeze({
   FLOAT: WGSL_MODE_FLOAT,
   INT: WGSL_MODE_INT,
});


// =========================================================
// Re-export typed-arg helpers
// =========================================================
//
// The emitter imports these from WGSLRegistry.js for convenience so it
// doesn't need to know which mode-specific file each lives in.

export { vec3f, scalarf, vec3i, scalari };



export function applySwizzle(expr, swizzle) {
  if (!swizzle) return expr;
  return `(${expr}).${swizzle}`;
}

// =========================================================
// Function tables (mode-keyed)
// =========================================================

// Backwards-compatible default float table.
// Existing compiler code that does WGSL_FUNCTIONS["add"] keeps working.
export const WGSL_FUNCTIONS = WGSL_FUNCTIONS_FLOAT;

export const WGSL_FUNCTION_TABLES = Object.freeze({
   [WGSL_MODE_FLOAT]: WGSL_FUNCTIONS_FLOAT,
   [WGSL_MODE_INT]: WGSL_FUNCTIONS_INT,
});

export function getFunctionTable(mode = WGSL_MODE_FLOAT) {
   const table = WGSL_FUNCTION_TABLES[mode];

   if (!table) {
      throw new Error(
         `[WGSLRegistry] Unknown or unsupported WGSL function mode "${mode}". ` +
         `Available function table modes: ${Object.keys(WGSL_FUNCTION_TABLES).join(", ")}`
      );
   }

   return table;
}


// =========================================================
// Preambles (mode-keyed)
// =========================================================

// Backwards-compatible default float preamble.
export const WGSL_PREAMBLE_COMMON = WGSL_PREAMBLE_FLOAT;

export const WGSL_PREAMBLES = Object.freeze({
   [WGSL_MODE_FLOAT]: WGSL_PREAMBLE_FLOAT,
   [WGSL_MODE_INT]: WGSL_PREAMBLE_INT,
});

export function getPreamble(mode = WGSL_MODE_FLOAT) {
   const preamble = WGSL_PREAMBLES[mode];

   if (preamble === undefined) {
      throw new Error(
         `[WGSLRegistry] Unknown or unsupported WGSL preamble mode "${mode}". ` +
         `Available preamble modes: ${Object.keys(WGSL_PREAMBLES).join(", ")}`
      );
   }

   return preamble;
}




// =========================================================
// Mode helpers
// =========================================================

export function isRecognizedWGSLMode(mode) {
   return mode === WGSL_MODE_FLOAT || mode === WGSL_MODE_INT;
}

export function isAvailableWGSLFunctionMode(mode) {
   return Object.prototype.hasOwnProperty.call(WGSL_FUNCTION_TABLES, mode);
}

export function isAvailableWGSLPreambleMode(mode) {
   return Object.prototype.hasOwnProperty.call(WGSL_PREAMBLES, mode);
}

export function isKnownWGSLMode(mode) {
   return isAvailableWGSLFunctionMode(mode);
}

