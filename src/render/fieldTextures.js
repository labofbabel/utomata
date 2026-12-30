/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// The field textures a formation samples (@group(2)), shared by surfaces and
// instances.

import { streamNameOf, viewportNameOf } from "../lang/streams.js";
import { viewKeyFor } from "../core/viewKey.js";
import { viewOfKind, constantView } from "../core/depTextures.js";
import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

/** Live size and mode of each field dep, as WGSLFormationBackend options. */
export function resolveFieldDeps(formation) {
   const depDims = {};
   const depModes = {};
   for (const dep of formation.program?.fieldDeps ?? []) {
      const field = formation.utomata.getFieldForLookup(dep);
      if (!field) continue;
      const dims = field.size ?? field.dim;
      if (Array.isArray(dims)) depDims[dep] = [...dims];
      depModes[dep] = field.getMode();
   }
   return { depDims, depModes };
}

/**
 * Whether the committed pipeline can draw while its successor compiles: every
 * field it reads still exists, in the kind it was compiled for.
 */
export function canDrawCommitted(formation) {
   const { pipeline, utomata, bindingLayout } = formation;
   if (!pipeline) return false;
   const find = (name) => utomata.fields?.get(name) ??
      ((streamNameOf(name) ?? viewportNameOf(name)) !== null && utomata.getFieldForLookup(name));
   return (bindingLayout?.textureDeps ?? []).every((dep) => {
      const source = find(dep);
      return source && viewOfKind(source, bindingLayout.textureDepKinds[dep]);
   }) && (bindingLayout?.fieldUniforms ?? []).every((u) => !u.fieldName || find(u.fieldName));
}

/**
 * Select the bind group for the fields' current textures, building it once per
 * combination of views (a field that reads itself alternates between two).
 * `_textureDirty` clears the cache. Runs every frame.
 */
export function updateFieldTextureBindGroup(formation) {
   const { device, utomata, bindingLayout, textureBindGroupLayout } = formation;
   // The committed dep list, which matches the layout. Never the live program:
   // it may be a newer one that was rejected.
   const deps = bindingLayout?.textureDeps ?? [];
   if (!textureBindGroupLayout || deps.length === 0) {
      formation.textureBindGroup = null;
      return;
   }

   // A field that no longer has the compiled kind reads as white until the
   // recompile it triggered (markFieldTexturesDirty) lands.
   const views = deps.map((dep) => {
      const kind = bindingLayout.textureDepKinds[dep];
      return viewOfKind(utomata.getFieldForLookup(dep), kind)
         ?? constantView(device, kind, 1, UTO_DEFAULTS.field.scale);
   });

   formation._textureBindGroups ??= new Map();
   const cache = formation._textureBindGroups;
   const key = viewKeyFor(views);
   let bindGroup = cache.get(key);
   if (!bindGroup) {
      bindGroup = device.createBindGroup({
         layout: textureBindGroupLayout,
         entries: views.map((view, i) => ({ binding: i, resource: view })),
      });
      // Few combinations exist in practice; the cap stops growth under churn.
      if (cache.size >= 32) cache.clear();
      cache.set(key, bindGroup);
   }
   formation.textureBindGroup = bindGroup;
}
