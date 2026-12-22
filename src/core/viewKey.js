/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// viewKey.js
// =============================================================================
// Identity keys for GPUTextureView objects, for parity-sampling bind-group
// caches.
//
// A ping-pong field's presentable read view alternates between two STABLE
// view objects (FieldRuntime swaps by reference). A consumer binding several
// fields caches one bind group per *combination* of view identities; this
// module mints a small integer id per view object (WeakMap — ids die with
// their views) and joins them into a cache key.
//
// Combinations are bounded in practice: each ping-pong field contributes 2
// stable identities, slow-rate fields hold theirs for N ticks, and
// reallocation replaces the objects (old ids unreachable, old cache entries
// evicted by the consumer's dirty path).
// =============================================================================

const _viewIds = new WeakMap();
let _nextViewId = 1;

/** Stable small id for a view object (or 0 for null/undefined). */
export function viewId(view) {
   if (!view) return 0;
   let id = _viewIds.get(view);
   if (id === undefined) {
      id = _nextViewId++;
      _viewIds.set(view, id);
   }
   return id;
}

/** Cache key for an ordered list of views. */
export function viewKeyFor(views) {
   let key = "";
   for (const v of views) key += viewId(v) + "|";
   return key;
}
