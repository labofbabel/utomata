/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// fieldParamNormalize.js
// =============================================================================
// PURE field-parameter normalization and containment decisions.
//
// Field.js needs a GPUDevice to construct, which made its param logic
// untestable headlessly — both F32-rename leaks would have been unit-caught
// here. This module holds the decision logic as pure functions; Field keeps
// identity (names in error messages) and side effects (diagnostics events,
// texture transitions).
//
// LEXICON BOUNDARY: Field's config is an INTERNAL API. The compiler resolves
// authored DSL spellings to internal enum values exactly once; UTO_DEFAULTS
// and system fields are internal-valued too. So resolveEnumParam accepts
// INTERNAL values first-class, plus authored DSL spellings as a convenience
// for direct JS-API callers.
//
// Tested by tests/node/test-field-params.mjs (part of `npm test`).
// =============================================================================

import { normalizeEnum, enumConstants } from "../lang/lexiconQueries.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

/**
 * Resolve an enum param: authored spelling or null -> internal (default for
 * null), or an exact internal value passed through. Returns null for
 * anything else (caller throws with its own identity/context).
 */
export function resolveEnumParam(kind, raw) {
   const resolved = normalizeEnum(kind, raw);
   if (resolved) return resolved;
   if (typeof raw === "string" && enumConstants(kind)[raw]) return raw;
   return null;
}

/**
 * SCALE POLICY: the
 * fixed-point scale is locked project-wide. Returns the locked value plus
 * whether the request was coerced (caller warns loudly).
 */
export function resolveScaleParam(raw) {
   const locked = UTO_DEFAULTS.field.scale;
   if (raw === undefined || raw === null) {
      return { value: locked, coerced: false, requested: null };
   }
   const n = Number(raw);
   return { value: locked, coerced: n !== locked, requested: raw };
}

/**
 * INT containment rules. Given the REQUESTED
 * mode and the field's current program/params, returns the list of reasons
 * the field cannot run INT (empty = INT is fine). Pure: re-derivable every
 * update, so demotions are never sticky.
 */
export function intContainmentReasons({ requestedMode, stateDom, hasLattices, is3D }) {
   if (requestedMode !== "INT") return [];

   const reasons = [];
   if (hasLattices) {
      reasons.push("LATT is FLOAT-only for now");
   }
   if (stateDom === "REAL") {
      reasons.push("stateDom REAL has no bounded fixed-point representation");
   }
   if (is3D) {
      reasons.push("3D fields are FLOAT-only for now");
   }
   return reasons;
}

/**
 * Store containment rules. Given the REQUESTED
 * store and the field's effective mode/stateDom, returns the demotion
 * reason or null (= the requested store is fine).
 */
export function storeContainmentReason({ requestedStore, mode, stateDom }) {
   if (!requestedStore || requestedStore === "F32") return null;

   if (mode === "INT") {
      return "I32 mode requires F32 storage (fixed-point texels)";
   }
   if (requestedStore === "U8" && stateDom !== "UNIT") {
      return `store U8 requires stateDom UNIT (got ${stateDom})`;
   }
   return null;
}
