/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ViewportProgramBuilder.js
//
// A viewport's properties sorted by who computes them: plain values here,
// values with a uniform at each render (`uniforms`), expressions on the GPU at
// each render (`expressions`).

import { analyzeASTs } from "./FieldProgramBuilder.js";
import { VIEWPORT_VALUES, expandLights, isPlainValue, plainValue, readsUniform } from "../render/viewportValues.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

export function buildViewportProgram({ utomata, viewportName, def }) {
  const D = UTO_DEFAULTS.viewport;
  const getUniform = (name) => utomata?.getUniformVec3?.(name) ?? null;

  const spec = {
    name: viewportName,
    camera: { projectionMode: D.projectionMode, baseFovY: D.baseFovY },
    shading: { doubleSided: D.doubleSided },
    __sources: { uniforms: {}, expressions: null },
  };

  const asts = expandLights(Object.fromEntries(
    Object.entries(def?.props ?? {}).map(([prop, p]) => [prop, p?.ast ?? null])));
  const expressions = {};
  for (const [prop, group, key] of VIEWPORT_VALUES) {
    const ast = asts[prop] ?? null;
    // An expression has no value yet: the viewport keeps the one it shows.
    if (ast && !isPlainValue(ast)) { expressions[prop] = ast; continue; }
    if (ast && readsUniform(ast)) spec.__sources.uniforms[prop] = ast;
    spec[group][key] = (ast && plainValue(ast, getUniform)) ?? [...D[prop]];
  }

  if (Object.keys(expressions).length) {
    spec.__sources.expressions = { asts: expressions, ...analyzeASTs(null, Object.values(expressions)) };
  }

  return { viewportName, spec, __compiledDef: def };
}
