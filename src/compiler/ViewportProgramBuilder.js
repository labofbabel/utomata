/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// ViewportProgramBuilder.js

import { normalize3 } from "../render/renderMath.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

export function buildViewportProgram({
  utomata,
  viewportName,
  def,
}) {
  const props = def?.props || {};
  const D = UTO_DEFAULTS.viewport;

  const readUniformVec3 = (name) => {
    if (!name) return null;
    const value = utomata?.getUniformVec3?.(name) ?? utomata?.getUniform?.(name) ?? null;
    return Array.isArray(value) ? value : null;
  };

  const containsUniformRef = (node) => {
    if (!node || typeof node !== "object") return false;

    if (node.type === "identifier" && typeof node.name === "string" && node.name.startsWith("$")) {
      return true;
    }

    for (const value of Object.values(node)) {
      if (Array.isArray(value) && value.some(containsUniformRef)) return true;
      if (value && typeof value === "object" && containsUniformRef(value)) return true;
    }

    return false;
  };

  // A `#A[x,y]` field-cell lookup also makes a prop dynamic: the value is read
  // back asynchronously (FieldSampleCache) and the viewport re-evaluates it each
  // frame, last-available. Coords are literal numbers (resolved CPU-side).
  const containsFieldCellLookup = (node) => {
    if (!node || typeof node !== "object") return false;
    if (node.type === "lookup") return true;
    for (const value of Object.values(node)) {
      if (Array.isArray(value) && value.some(containsFieldCellLookup)) return true;
      if (value && typeof value === "object" && containsFieldCellLookup(value)) return true;
    }
    return false;
  };

  const emitSource = (rec, fallback) => {
    if (!rec || !rec.ast) return null;
    if (!containsUniformRef(rec.ast) && !containsFieldCellLookup(rec.ast)) return null;

    return {
      src: rec.src ?? "",
      ast: rec.ast,
      fallback: fallback.slice(),
    };
  };

  const evalNodeScalar = (node, fallback = 0) => {
    if (!node) return fallback;

    if (node.type === "scalar") {
      const v = parseFloat(node.value);
      return Number.isFinite(v) ? v : fallback;
    }

    if (node.type === "unary" && node.op === "-") {
      return -evalNodeScalar(node.operand, fallback);
    }

    if (node.type === "identifier" && typeof node.name === "string" && node.name.startsWith("$")) {
      const v = readUniformVec3(node.name.slice(1));
      if (!v) return fallback;
      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "x";
      const channel = swizzle[0] || "x";
      const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
      const n = Number(v[index] ?? fallback);
      return Number.isFinite(n) ? n : fallback;
    }

    return fallback;
  };

  const evalVector = (rec, fallback, dim = 3) => {
    if (!rec || !rec.ast) return fallback.slice();

    const node = rec.ast;

    if (node.type === "identifier" && typeof node.name === "string" && node.name.startsWith("$")) {
      const v = readUniformVec3(node.name.slice(1));
      if (!v) return fallback.slice();

      const swizzle = typeof node.swizzle === "string" ? node.swizzle : "";
      const out = [];
      for (let i = 0; i < dim; i++) {
        const channel = swizzle[i] || swizzle[swizzle.length - 1] || ["x", "y", "z"][i] || "z";
        const index = channel === "y" ? 1 : channel === "z" ? 2 : 0;
        const n = Number(v[index] ?? fallback[i] ?? 0);
        out.push(Number.isFinite(n) ? n : fallback[i] ?? 0);
      }
      return out;
    }

    if (node.type !== "vector" || !Array.isArray(node.elements)) {
      return fallback.slice();
    }

    const out = [];
    let last = fallback[0] ?? 0;

    for (let i = 0; i < dim; i++) {
      const el = node.elements[i];

      if (el && el.type === "vector") {
        const inner = evalVector({ ast: el }, [last], 1);
        last = inner[0];
        out.push(last);
      } else if (el) {
        last = evalNodeScalar(el, last);
        out.push(last);
      } else {
        out.push(last);
      }
    }

    return out;
  };

  // Camera literals
  const eye = evalVector(props.position, D.position, 3);
  const target = evalVector(props.target, D.target, 3);
  const up = evalVector(props.up, D.up, 3);
  const projection = evalVector(props.projection, D.projection, 3);

  // Shading literals
  const background = evalVector(props.background, D.background, 3);
  const diffuseColor = evalVector(props.diffuseColor, D.diffuseColor, 3);
  const ambientColor = evalVector(props.ambientColor, D.ambientColor, 3);
  const lightDirRaw = evalVector(props.lightDir, D.lightDir, 3);
  const lightDir = normalize3(lightDirRaw);

  const spec = {
    name: viewportName,

    camera: {
      eye,
      target,
      up,
      projection,
      projectionMode: D.projectionMode,
      baseFovY: D.baseFovY,
    },

    shading: {
      background,
      lightDir,
      ambientColor,
      diffuseColor,
      doubleSided: D.doubleSided,
    },

    __sources: {
      camera: {
        eye: emitSource(props.position, D.position),
        target: emitSource(props.target, D.target),
        up: emitSource(props.up, D.up),
        projection: emitSource(props.projection, D.projection),
      },
      shading: {
        background: emitSource(props.background, D.background),
        lightDir: emitSource(props.lightDir, D.lightDir),
        ambientColor: emitSource(props.ambientColor, D.ambientColor),
        diffuseColor: emitSource(props.diffuseColor, D.diffuseColor),
      },
    },
  };

  return {
    viewportName,
    spec,
    __compiledDef: def,
  };
}
