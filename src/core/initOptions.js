/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// core/initOptions.js
// ============================================================================
// What the Utomata constructor accepts, normalized. Pure — no GPU, no DOM —
// so it is unit-tested headlessly (tests/node/test-init-options.mjs).
//
// An instance is described by two independent choices plus a clock:
//
//   canvas   given  → utomata configures it and draws into it
//            absent → no surface at all (compute only: batch, or another
//                     library samples the field textures)
//   device   given  → BORROWED: utomata runs on it but never destroys it
//            absent → OWNED: utomata requests its own in init(), destroys it
//                     in destroy()
//   clock    "auto"   → utomata runs its own requestAnimationFrame loop
//            "manual" → the host calls tick(timeMs) from its own loop
//            default: "auto" with a canvas, "manual" without
//
//   new Utomata(canvas)               ≡ new Utomata({ canvas })
//   new Utomata({ canvas, device })   several canvases on one shared device
//   new Utomata({ device })           guest inside another WebGPU app (three.js)
//   new Utomata({})                   compute only, own device (batch, tiles)
//
// Display options:
//   render    draw formations into the canvas        default: true with a canvas
//   overlay   the viewports' grids                   default: true
//   gizmo     axes in the corner of the canvas       default: false
//   controls  mouse + keyboard camera controls        default: true
// ============================================================================

export const CLOCK_MODES = Object.freeze(["auto", "manual"]);

const KNOWN_KEYS = new Set(["canvas", "device", "clock", "render", "overlay", "gizmo", "controls"]);

// Keys earlier drafts of this API used. Named so a stale call site gets a
// specific message instead of a silent ignore.
const RETIRED_KEYS = {
  mode: "init modes were removed — pass `canvas` and/or `device` instead",
  gpu: "pass a `device` instead of a `gpu`",
  adapter: "pass a `device` instead of an `adapter` (see Utomata.requestDevice)",
  queue: "the queue is taken from `device`",
  context: "pass the `canvas`; utomata configures its own context",
  renderTarget: "render-to-texture init was removed; read fields with getFieldTexture()",
  headless: "pass no `canvas` for a canvas-less instance",
  shared: "pass a `device` to share it",
};

export function isCanvasLike(value) {
  return Boolean(value) && typeof value.getContext === "function";
}

function isDeviceLike(value) {
  return Boolean(value) && typeof value.createBuffer === "function" && Boolean(value.queue);
}

/**
 * Normalize constructor input. Throws on values that cannot work; returns
 * `warnings` for things that were ignored.
 *
 * @param {HTMLCanvasElement|OffscreenCanvas|object|null|undefined} input
 * @returns {{ canvas, device, clock: "auto"|"manual", render: boolean,
 *             overlay: boolean, gizmo: boolean, controls: boolean, warnings: string[] }}
 */
export function normalizeInitOptions(input) {
  const opts = isCanvasLike(input) ? { canvas: input } : (input ?? {});
  if (typeof opts !== "object") {
    throw new TypeError("Utomata: expected a canvas or an options object.");
  }

  const warnings = [];
  for (const key of Object.keys(opts)) {
    if (KNOWN_KEYS.has(key)) continue;
    warnings.push(RETIRED_KEYS[key] ? `option '${key}' ignored: ${RETIRED_KEYS[key]}` : `unknown option '${key}' ignored`);
  }

  const canvas = opts.canvas ?? null;
  if (canvas !== null && !isCanvasLike(canvas)) {
    throw new TypeError("Utomata: `canvas` must be an HTMLCanvasElement or OffscreenCanvas.");
  }

  const device = opts.device ?? null;
  if (device !== null && !isDeviceLike(device)) {
    throw new TypeError("Utomata: `device` must be a GPUDevice.");
  }

  const clock = opts.clock ?? (canvas ? "auto" : "manual");
  if (!CLOCK_MODES.includes(clock)) {
    throw new TypeError(`Utomata: \`clock\` must be one of ${CLOCK_MODES.join(" | ")}, got '${clock}'.`);
  }

  let render = opts.render ?? Boolean(canvas);
  if (render && !canvas) {
    warnings.push("`render: true` needs a canvas; rendering stays off");
    render = false;
  }

  return {
    canvas,
    device,
    clock,
    render: Boolean(render),
    overlay: opts.overlay ?? true,
    gizmo: opts.gizmo ?? false,
    controls: opts.controls ?? true,
    warnings,
  };
}
