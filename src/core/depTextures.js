/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Field textures as shaders read them.
//
// A field (or stream) is sampled in its own format: texture_2d or texture_3d,
// f32 or i32. That kind is compiled into every shader that samples the field.
// When the field changes kind, its readers recompile; until then the texture
// no longer fits the old shader and must not be bound to it.

import { streamNameOf } from "../lang/streams.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

/**
 * Live properties of every field a program samples or reads metadata from.
 * They are compiled into its shader, so they are part of its key.
 */
export function resolveSources(utomata, program) {
   const { field: defaults } = UTO_DEFAULTS;
   const out = {
      dependencyModes: {},
      dependencyScales: {},
      dependencyDims: {},
      dependencyCoordDoms: {},
      dependencyStateDoms: {},
      dependencyBounds: {},
   };
   const names = new Set([
      ...(program?.dependencies || []),
      ...(program?.fieldParamDependencies || []),
   ]);
   for (const name of names) {
      const source = utomata.getFieldForLookup?.(name);
      const dims = source?.dim ?? source?.size;
      out.dependencyModes[name] = source?.getMode?.() ?? defaults.mode;
      out.dependencyScales[name] = source?.getScale?.() ?? defaults.scale;
      // The size of a stream is unknown (0): it changes when its camera starts.
      // A saved field in one has its own.
      out.dependencyDims[name] = streamNameOf(name) !== null && !source?.hasFixedSize?.() ? [0, 0, 1] : [...(Array.isArray(dims) ? dims : defaults.dim)];
      out.dependencyCoordDoms[name] = source?.coordDom ?? defaults.coordDom;
      out.dependencyStateDoms[name] = source?.stateDom ?? defaults.stateDom;
      out.dependencyBounds[name] = source?.bound ?? defaults.bound;
   }
   return out;
}

/** The texture kind of a field or stream: { is3D, isInt }. */
export function textureKind(source) {
   return {
      is3D: Boolean(source?._is3D?.()),
      isInt: source?.getMode?.() === "INT",
   };
}

/** The current view of `source` if it has the compiled `kind`, else null. */
export function viewOfKind(source, kind) {
   if (!source) return null;
   const live = textureKind(source);
   if (live.is3D !== Boolean(kind.is3D) || live.isInt !== Boolean(kind.isInt)) return null;
   return source.getTextureView() ?? null;
}

const constantViews = new WeakMap(); // device -> Map(key -> view)

/** A shared one-cell texture of the given kind holding `value` (0 or 1), alpha 1. */
export function constantView(device, { is3D = false, isInt = false }, value, scale) {
   let views = constantViews.get(device);
   if (!views) constantViews.set(device, (views = new Map()));
   const key = `${is3D ? 3 : 2}${isInt ? `i${scale}` : "f"}${value}`;
   let view = views.get(key);
   if (view) return view;

   const texture = device.createTexture({
      label: `Utomata constant ${key}`,
      size: { width: 1, height: 1, depthOrArrayLayers: 1 },
      dimension: is3D ? "3d" : "2d",
      format: isInt ? "rgba32sint" : "rgba32float",
      usage: GPUTextureUsage.TEXTURE_BINDING | GPUTextureUsage.COPY_DST,
   });
   const texel = isInt
      ? new Int32Array([value * scale, value * scale, value * scale, scale])
      : new Float32Array([value, value, value, 1]);
   device.queue.writeTexture(
      { texture },
      texel,
      { bytesPerRow: 16, rowsPerImage: 1 },
      { width: 1, height: 1, depthOrArrayLayers: 1 }
   );
   view = texture.createView();
   views.set(key, view);
   return view;
}
