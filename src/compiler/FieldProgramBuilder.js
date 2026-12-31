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

import { streamNameOf, viewportKey } from "../lang/streams.js";
import { UtoAST } from "./UtoAST.js";
import { enumDefault, viewportRead } from "../lang/lexiconQueries.js";

/**
 * Build a complete program description for a single Field.
 *
 * @param {object} opts
 *   - utomata:   the Utomata instance (for other fields, etc.)
 *   - fieldName: name of this field (string)
 *   - setSource: raw DSL source for set()
 *   - runSource: raw DSL source for run(); null means no authored run()
 *   - size:      [sx, sy, sz] in cells
 *   - state:     1 for stateful (ping-pong), 0 for stateless
 *   - setAST:    AST for set() (from compiler) or null
 *   - runAST:    AST for run() (from compiler) or null
 *   - rules:     what triggers may put in place of run: { key, src, ast }[]
 *
 * @returns {object} program IR:
 *   {
 *     fieldName,
 *     size: [sx, sy, sz],
 *     state,
 *     set: { source, ast },
 *     run: { source, ast },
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
  rules = [],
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

  // 2) Walk ASTs (set, authored run) to collect metadata.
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
  } = analyzeASTs(fieldName, [setAst, hasRun ? runAst : null, ...rules.map((rule) => rule.ast)]);

  // 3) Final IR object for WGSLFieldBackend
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
    rules,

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
// AST analysis: dependencies, functions, uniforms, etc.
// ------------------------------------------------------------

/** What the expressions of one block read. `fieldName`: the field they belong to, if any. */
export function analyzeASTs(fieldName, asts) {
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
        // "cam", "cam.depth" or "cam.normal": each is a texture of its own.
        viewDepNames.add(viewportRead(node));
        break;

      case "viewportValue":
        depNames.add(viewportKey(node.viewportName));
        break;

      case "fieldParam": {
        // node.fieldName: null for '#.dim', 'A' for '#A.dim'
        // node.prop: 'dim' | 'step'
        const target = node.fieldName || fieldName;

        if (target !== fieldName) {
          // A stream's size is read from its texture. The step of a field comes
          // with each dispatch (sim.steps, in this order).
          (streamNameOf(target) === null ? fieldParamDepNames : depNames).add(target);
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

  for (const ast of asts) if (ast) UtoAST.walk(ast, visitNode);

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
