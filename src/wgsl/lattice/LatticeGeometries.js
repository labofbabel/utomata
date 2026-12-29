/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// LatticeGeometries.js
// =============================================================================
// Registry of lattice geometry descriptors (see LattRect.js for the
// descriptor contract). The reducer emitter resolves `LATT.<GEOMETRY>` here.
//
// Two authorities, cross-checked at load:
//   - The LEXICON (UTO.grammar.lattice.tags.geometry) decides what is
//     AUTHORABLE — the parser validates against it.
//   - This REGISTRY decides what is LOWERABLE — the emitter dispatches on it.
// They must agree. The load-time guardrail below warns on drift, mirroring
// the operator-vocabulary check in WGSLRegistry.js.
//
// Adding a geometry (built-in or, eventually, plugin):
//   1. Add the name to UTO_GRAMMAR.lattice.tags.geometry in the lexicon
//      (data-only edit — the parser needs nothing else).
//   2. Create the descriptor file and register it below.
// Registration is the ONLY sanctioned extension point — never edit lexicon
// tables from plugin code, and never special-case a geometry in the emitter.
// =============================================================================

import { getLatticeGeometries } from "../../lang/lexiconQueries.js";
import { LATT_RECT } from "./LattRect.js";
import { LATT_CUBE } from "./LattCube.js";
import { LATT_LINE } from "./LattLine.js";
import { LATT_TRI } from "./LattTri.js";

const REGISTRY = new Map();

export function registerLatticeGeometry(descriptor) {
   if (
      !descriptor ||
      typeof descriptor.name !== "string" ||
      typeof descriptor.emitScaffold !== "function"
   ) {
      throw new Error(
         `[LatticeGeometries] Invalid descriptor: expected { name: string, emitScaffold: function }.`
      );
   }
   if (REGISTRY.has(descriptor.name)) {
      throw new Error(
         `[LatticeGeometries] Geometry "${descriptor.name}" is already registered.`
      );
   }
   REGISTRY.set(descriptor.name, descriptor);
}

/** Resolve a geometry descriptor by internal name, or null. */
export function getLatticeGeometry(name) {
   return REGISTRY.get(name) ?? null;
}

// ---- Built-in geometries ----------------------------------------------------

registerLatticeGeometry(LATT_LINE);
registerLatticeGeometry(LATT_RECT);
registerLatticeGeometry(LATT_TRI);
registerLatticeGeometry(LATT_CUBE);

// ---- Lexicon <-> registry guardrail ------------------------------------------

(function _assertGeometryVocabularyConsistent() {
   const lex = new Set(getLatticeGeometries());
   const reg = new Set(REGISTRY.keys());

   const missingLowering = [...lex].filter((g) => !reg.has(g));
   const missingVocabulary = [...reg].filter((g) => !lex.has(g));

   if (missingLowering.length) {
      console.warn(
         `[LatticeGeometries] Lexicon geometries without a registered descriptor: ${missingLowering.join(", ")}`
      );
   }
   if (missingVocabulary.length) {
      console.warn(
         `[LatticeGeometries] Registered geometries absent from the lexicon: ${missingVocabulary.join(", ")}`
      );
   }
})();
