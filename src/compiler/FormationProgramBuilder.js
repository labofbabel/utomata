/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FormationProgramBuilder.js
//
// Build a high-level, backend-agnostic "program IR" for a single Formation.
// Pure AST / metadata logic: no WebGPU, no WGSL.
//
// NOTE: slot ASTs now come from the compiler. We do NOT parse slot
// expressions here any more; we only *analyze* ASTs.

import { UtoAST } from "./UtoAST.js";
import { UTO_DEFAULTS, FORMATION_EXPR_SLOTS } from "../lang/UtoDefaults.js";
import { enumDefault } from "../lang/lexiconQueries.js";

const EXPR_SLOTS = new Set(FORMATION_EXPR_SLOTS);

/**
 * Build a complete program description for a Formation.
 *
 * @param {object} opts
 *   - utomata:        the Utomata instance (for aliases, fields, uniforms, etc.)
 *   - formationName:  name of this formation (string)
 *   - type:           "surface" | "instances" | "graph" | ... (for future use)
 *   - slotsFromCompiler: {
 *        position?: { src: string, ast: any } | null,
 *        rotation?: { src: string, ast: any } | null,
 *        scale?:    { src: string, ast: any } | null,
 *        displace?: { src: string, ast: any } | null,
 *        color?:    { src: string, ast: any } | null,
 *     }
 *
 * @returns {object} program IR:
 *   {
 *     formationName,
 *     type,
 *     slots: {
 *       position: { source, ast, fieldDeps, uniforms, functions },
 *       rotation: { ... },
 *       scale:    { ... },
 *       displace: { ... },
 *       color:    { ... },
 *     },
 *     fieldDeps: string[],   // union of all slots + alias bodies
 *     uniforms:  string[],   // union of all slots + alias bodies (bare names, no '$')
 *     functions: string[],   // union of all slots + alias bodies
 *     aliases:   { [name]: { name, source, ast } }, // alias closure used
 *     aliasOrder: string[],  // in utomata.addAlias() order, filtered to closure
 *   }
 */
export function buildFormationProgram({
  utomata,
  formationName,
  type = enumDefault("formationType"),
  rotationUnit = enumDefault("rotationUnit"),
  coordDom = enumDefault("coordDom"),
  shade = enumDefault("shade"),
  sampleFilter = enumDefault("sampleFilter"),
  sample = enumDefault("sample"),
  slotsFromCompiler = {}
}) {
  const slotNames = Object.keys(UTO_DEFAULTS.formation);
  const slots = {};
  const slotASTs = [];

  // Build per-slot records from compiler ASTs
  for (const slotName of slotNames) {

    const compiledSlot = slotsFromCompiler[slotName] || null;
    let src = compiledSlot?.src || "";
    let ast = compiledSlot?.ast || null;

    // No authored expression: fall back to this slot's default DSL string from
    // UtoDefaults, compiled through the same parse path as authored exprs.
    if (!ast && EXPR_SLOTS.has(slotName)) {
      const defaultSrc = UTO_DEFAULTS.formation[slotName];
      if (typeof defaultSrc === "string" && defaultSrc.trim()) {
        src = defaultSrc;
        ast = UtoAST.parse(defaultSrc);
      }
    }

    if (!ast) {
      slots[slotName] = {
        source: src || "",
        ast: null,
        fieldDeps: [],
        uniforms: [],
        functions: [],
      };
      continue;
    }

    slots[slotName] = {
      source: src,
      ast,
      fieldDeps: [],
      uniforms: [],
      functions: [],
    };

    slotASTs.push(ast);
  }

  // Build alias closure exactly like fields do, but over all slot ASTs
  const { aliasMap, aliasOrder } = buildFormationAliasClosure({
    utomata,
    slotASTs,
  });

  // Global unions
  const allFieldDeps = new Set();
  const allUniforms  = new Set();
  const allFunctions = new Set();

  // Analyze each slot AST
  for (const [slotName, slot] of Object.entries(slots)) {
    const ast = slot.ast;
    if (!ast) continue;

    const result = analyzeFormationAST({ ast });

    result.fieldDeps.forEach(f => allFieldDeps.add(f));
    result.uniforms.forEach(u => allUniforms.add(u));
    result.functions.forEach(fn => allFunctions.add(fn));

    slot.fieldDeps = result.fieldDeps;
    slot.uniforms  = result.uniforms;
    slot.functions = result.functions;
  }

  // Analyze alias bodies as well so deps inside aliases are visible
  for (const { ast } of aliasMap.values()) {
    if (!ast) continue;

    const result = analyzeFormationAST({ ast });
    result.fieldDeps.forEach(f => allFieldDeps.add(f));
    result.uniforms.forEach(u => allUniforms.add(u));
    result.functions.forEach(fn => allFunctions.add(fn));
  }

  // Expose aliases as a plain object
  const aliasesObj = aliasOrder.reduce((acc, name) => {
    const rec = aliasMap.get(name);
    if (rec) acc[name] = rec;
    return acc;
  }, {});

  return {
    formationName,
    type,
    rotationUnit,
    coordDom,
    shade,
    sampleFilter,
    sample,
    slots,
    fieldDeps: [...allFieldDeps],
    uniforms:  [...allUniforms],
    functions: [...allFunctions],
    aliases:   aliasesObj,
    aliasOrder,
  };
}

/**
 * Build a transitive alias closure for formations.
 *
 * Same semantics as the field version, but:
 *  - we scan *all slot ASTs* for &Alias references
 *
 * NOTE: aliasDef.ast may still be parsed lazily here. If you later want
 * the compiler to own alias ASTs as well, you can store them into
 * utomata.aliases and delete the lazy UtoAST.parse below.
 */
function buildFormationAliasClosure({ utomata, slotASTs }) {
  let allAliases = [];

  if (utomata?.aliases instanceof Map) {
    for (const [name, rec] of utomata.aliases.entries()) {
      allAliases.push({ name, ...rec });
    }
  } else if (Array.isArray(utomata?.aliases)) {
    allAliases = utomata.aliases;
  }

  const aliasByName = new Map();
  for (const a of allAliases) {
    if (a && a.name) aliasByName.set(a.name, a);
  }

  const collectAliasNames = (root, outSet) => {
    UtoAST.walk(root, (node) => {
      if (node.type === "identifier" && typeof node.name === "string") {
        if (node.name.startsWith("&") && node.name.length > 1) {
          outSet.add(node.name.slice(1)); // strip leading '&'
        }
      }
    });
  };

  // Step 1: direct aliases used in any slot
  const directNames = new Set();
  for (const ast of slotASTs) {
    collectAliasNames(ast, directNames);
  }

  // Step 2: BFS transitive closure via alias ASTs
  const closureNames = new Set(directNames);
  const queue = [...directNames];

  const aliasMap = new Map(); // aliasName -> { name, source, ast }

  while (queue.length > 0) {
    const name = queue.pop();
    const aliasDef = aliasByName.get(name);
    if (!aliasDef) continue;

    // Ensure aliasDef.ast exists (lazy parse for now)
    if (!aliasDef.ast) {
      const src = aliasDef.source ?? "";
      aliasDef.ast = UtoAST.parse(src || "0.0");
    }

    aliasMap.set(name, {
      name,
      source: aliasDef.source ?? "",
      ast: aliasDef.ast,
    });

    const innerNames = new Set();
    collectAliasNames(aliasDef.ast, innerNames);
    for (const inner of innerNames) {
      if (!closureNames.has(inner)) {
        closureNames.add(inner);
        queue.push(inner);
      }
    }
  }

  // Step 3: aliasOrder in the same order as utomata.aliases
  const aliasOrder = allAliases
    .map(a => a?.name)
    .filter(n => n && closureNames.has(n));

  return { aliasMap, aliasOrder };
}

/**
 * Core AST analyzer for formations:
 *  - collect field deps (#A, #B, etc.)
 *  - collect uniforms ($time, $foo, etc.) as *bare* names
 *  - collect function names (add, mlt, vec, ...)
 */
function analyzeFormationAST({ ast }) {
  const fieldDeps = new Set();
  const uniforms  = new Set();
  const functions = new Set();

  if (!ast) {
    return {
      fieldDeps: [],
      uniforms: [],
      functions: [],
    };
  }

  UtoAST.walk(ast, (node) => {
    switch (node.type) {
      case "call":
        if (node.name) {
          functions.add(node.name);
        }
        break;

      case "vector":
        functions.add("vec");
        break;

      case "identifier": {
        const n = node.name;
        if (typeof n === "string") {
          if (n.startsWith("$") && n.length > 1) {
            uniforms.add(n.slice(1));
          }
          // '&Alias' is handled via alias closure, not here
        }
        break;
      }

      case "lookup": {
        const target = node.fieldName;
        if (target != null) {
          fieldDeps.add(target);
        }
        break;
      }

      case "fieldParam": {
        const target = node.fieldName;
        if (target != null) {
          fieldDeps.add(target);
        }
        break;
      }

      default:
        break;
    }
  });

  return {
    fieldDeps: [...fieldDeps],
    uniforms:  [...uniforms],
    functions: [...functions],
  };
}