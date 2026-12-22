/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FieldProgramBuilder.js
//
// Build a high-level, backend-agnostic "program IR" for a single Utomata Field.
// Pure AST / metadata logic: no WebGPU, no WGSL.
//
// NOTE:
// - When called from the compiler, setAST/runAST are already provided.
//   We DO NOT re-parse in that case.
// - When called from legacy JS APIs (no ASTs), we fall back to UtoAST.parse.

import { UtoAST } from "./UtoAST.js";
import { enumDefault } from "../lang/lexiconQueries.js";

/**
 * Build a complete program description for a single Field.
 *
 * @param {object} opts
 *   - utomata:   the Utomata instance (for global aliases, other fields, etc.)
 *   - fieldName: name of this field (string)
 *   - setSource: raw DSL source for set()
 *   - runSource: raw DSL source for run(); null means no authored run()
 *   - size:      [sx, sy, sz] in cells
 *   - state:     1 for stateful (ping-pong), 0 for stateless
 *   - setAST:    AST for set() (from compiler) or null
 *   - runAST:    AST for run() (from compiler) or null
 *
 * @returns {object} program IR:
 *   {
 *     fieldName,
 *     size: [sx, sy, sz],
 *     state,
 *     set: { source, ast },
 *     run: { source, ast },
 *     aliases: { [name]: { name, source, ast } },
 *     dependencies: string[],      // other field names this field samples
 *     fieldParamDependencies: string[], // other field names read as metadata
 *     usesSelf: boolean,           // whether it reads its own previous state (# or #A with A==self)
 *     functions: string[],         // e.g. 'add', 'rand', 'vec', 'NOIZ'
 *     uniforms: string[],          // bare names, e.g. ['time', 'field_A_size']
 *     reducers: any[],             // all reducers found
 *     LATT: any[],               // all LATT(...) blocks
 *     fieldLookups: any[],         // all #... lookups
 *   }
 */
export function buildFieldProgram({
  utomata,
  fieldName,
  setSource,
  runSource,
  size,
  state,
  setAST,
  runAST,
  mode = enumDefault("arith"),
  store = enumDefault("store"),
  scale = 65536,
  sample,
  coordDom,
  stateDom,
  bound,
}) {
  const setSrc = (setSource ?? "").trim();
  const hasRun = runSource != null;
  const runSrc = hasRun ? String(runSource ?? "").trim() : null;

  // 1) Normalize ASTs: use compiler-provided when present; otherwise parse.
  const setAst =
    setAST && typeof setAST === "object"
      ? setAST
      : UtoAST.parse(setSrc || "vec(0.0)");

  const runAst =
    hasRun && runAST && typeof runAST === "object"
      ? runAST
      : hasRun
        ? UtoAST.parse(runSrc || "vec(0.0)")
        : setAst;


  // 2) Build alias closure (exactly like formations do, but for set/run)
  const { aliasMap, aliasOrder } = buildFieldAliasClosure({
    utomata,
    setAST: setAst,
    runAST: hasRun ? runAst : null,
  });

  // 3) Walk ASTs (set, authored run, aliases) to collect metadata.
  // Set-only fields keep a compile-valid fallback run AST for WGSL, but
  // metadata must not pretend an implicit run program exists.
  const {
    dependencies,
    fieldParamDependencies,
    viewportDependencies,
    usesSelf,
    functions,
    uniforms,
    reducers,
    lattices,
    fieldLookups,
  } = analyzeFieldASTs({
    fieldName,
    setAST: setAst,
    runAST: hasRun ? runAst : null,
    aliasMap,
  });

  // 4) Final IR object for WGSLFieldBackend
  return {
    fieldName,
    size: Array.isArray(size) ? [...size] : [256, 256, 1],
    state: state ?? 0,

    mode,
    store,
    scale,
    sample,
    coordDom,
    stateDom,
    bound,

    set: { source: setSrc, ast: setAst },
    hasRun,
    run: { source: hasRun ? runSrc : "", ast: runAst },

    aliases: aliasOrder.reduce((acc, name) => {
      const rec = aliasMap.get(name);
      if (rec) acc[name] = rec;
      return acc;
    }, {}),

    dependencies,
    fieldParamDependencies,
    viewportDependencies,
    usesSelf,
    functions,
    uniforms,
    lattices,
    reducers,
    fieldLookups,
  };
}

// ------------------------------------------------------------
// Alias closure / parsing (field version, parallel to formation)
// ------------------------------------------------------------

/**
 * Build a transitive closure of aliases used by this field.
 *
 * utomata.aliases is expected to be either:
 *   - Map(name -> { source, ast?, version? })
 *   - array of { name, source, ast? }
 *
 * We:
 *   - Find all &Name references in set/run ASTs.
 *   - For each referenced alias, ensure aliasDef.ast exists (lazy parse).
 *   - Recursively collect aliases referenced inside alias ASTs.
 *   - Preserve utomata.addAlias() order in aliasOrder.
 */
function buildFieldAliasClosure({ utomata, setAST, runAST }) {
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
    if (!root) return;
    UtoAST.walk(root, (node) => {
      if (node.type === "identifier" && typeof node.name === "string") {
        if (node.name.startsWith("&") && node.name.length > 1) {
          outSet.add(node.name.slice(1)); // strip leading '&'
        }
      }
    });
  };

  // Step 1: direct aliases used in set/run
  const directNames = new Set();
  collectAliasNames(setAST, directNames);
  collectAliasNames(runAST, directNames);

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

    // Nested alias references inside this alias AST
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
    .map((a) => a?.name)
    .filter((n) => n && closureNames.has(n));

  return { aliasMap, aliasOrder };
}

// ------------------------------------------------------------
// AST analysis: dependencies, functions, uniforms, etc.
// ------------------------------------------------------------

function analyzeFieldASTs({
  fieldName,
  setAST,
  runAST,
  aliasMap,
}) {
  const depNames = new Set();
  const fieldParamDepNames = new Set();
  const viewDepNames = new Set();

  let usesSelf = false;
  const functions = new Set();
  const uniforms = new Set();
  const reducers = [];
  const fieldLookups = [];
  const lattices = [];

  const visitNode = (node) => {
    switch (node.type) {
      case "call":
        // Standard function calls, e.g. add(...), pow(...), rand(...)
        if (node.name) {
          functions.add(node.name);
        }
        break;

      case "vector":
        // vec(...) literal implies use of "vec" family
        functions.add("vec");
        break;

      case "identifier": {
        const n = node.name;
        if (typeof n === "string") {
          // Uniforms: '$time', '$cursor', '$A1', etc.
          if (n.startsWith("$") && n.length > 1) {
            // store bare name: "time", "TEST"
            uniforms.add(n.slice(1));
          }
          // '&Alias' is handled via alias closure, not here.
        }
        break;
      }

      case "lookup":
        fieldLookups.push(node);

        // self vs dependency:
        // - '#' / '#@[...]' / '#.width' → fieldName === null
        // - '#A' / '#A[...]'           → fieldName === 'A'
        {
          const target = node.fieldName;
          if (target == null || target === fieldName) {
            usesSelf = true;
          } else {
            depNames.add(target);
          }
        }
        break;

      case "viewportLookup":
        {
          const target = node.viewportName;
          viewDepNames.add(target);
        }
        break;

      case "fieldParam": {
        // node.fieldName: null for '#.dim', 'A' for '#A.dim'
        // node.prop: 'dim' | 'step'
        const target = node.fieldName || fieldName;

        if (target !== fieldName) {
          fieldParamDepNames.add(target);

          // Cross-field step is dynamic and still travels via global uniforms.
          if (node.prop === "step") {
            uniforms.add(`field_${target}_step`);
          }
        }
        // For self (#.dim/#.step) we can derive from dims + sim.step.
        break;
      }

      case "reducer": {
        reducers.push(node);

        const target = node.fieldName;

        if (target == null || target === fieldName) {
          usesSelf = true;
        } else {
          depNames.add(target);
        }

        break;
      }

      case "lattice":
        lattices.push(node);

        if (node.kind) {
          functions.add(node.kind);
        }

        // coord/body are walked by UtoAST.walk if the walker is generic.
        // No manual recursion here unless UtoAST.walk does not descend unknown node fields.
        break;

      default:
        break;
    }
  };

  if (setAST) UtoAST.walk(setAST, visitNode);
  if (runAST) UtoAST.walk(runAST, visitNode);

  // Visit alias ASTs as well
  for (const { ast } of aliasMap.values()) {
    if (ast) UtoAST.walk(ast, visitNode);
  }

  return {
    dependencies: [...depNames],
    fieldParamDependencies: [...fieldParamDepNames],
    viewportDependencies: [...viewDepNames],
    usesSelf,
    functions: [...functions],
    uniforms: [...uniforms],
    reducers,
    lattices,
    fieldLookups,
  };
}
