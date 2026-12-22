/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// fieldDims.js
//
// THE 2D/3D predicate, on a plain size array, for code that has no Field yet
// (the compiler checks a size literal). Field._is3D() delegates here, so there
// is still one rule. tests/node/test-3d-boundary.mjs allowlists this file.

/** Depth as a Field stores it: a positive integer, 1 for flat fields. */
export function sizeDepth(size) {
   const z = Number(size?.[2] ?? 1);
   return Number.isFinite(z) ? Math.max(1, Math.trunc(z)) : 1;
}

/** True when a field of this size is a volume (depth > 1). */
export function sizeIs3D(size) {
   return sizeDepth(size) > 1;
}

/**
 * How many coordinates address one cell: 3 for a volume, 1 for a single row
 * (height 1), 2 otherwise.
 */
export function sizeDims(size) {
   if (sizeIs3D(size)) return 3;
   return Number(size?.[1] ?? 1) === 1 ? 1 : 2;
}
