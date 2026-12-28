/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// The DOM-free PNG encoder (src/core/png.js) must produce a file any decoder
// accepts. Node has CompressionStream + zlib, so decode it back here and
// compare pixels — no GPU, no DOM.
import assert from "node:assert/strict";
import { inflateSync } from "node:zlib";
import { encodePngRGBA } from "../../src/core/png.js";

const W = 37, H = 23;   // odd sizes on purpose
const rgba = new Uint8Array(W * H * 4);
for (let i = 0; i < rgba.length; i++) rgba[i] = (i * 31 + (i >> 7) * 7) & 0xff;

const png = await encodePngRGBA(rgba, W, H);
assert.deepEqual([...png.subarray(0, 8)], [0x89, 0x50, 0x4e, 0x47, 0x0d, 0x0a, 0x1a, 0x0a], "PNG signature");

// walk chunks
const dv = new DataView(png.buffer, png.byteOffset, png.byteLength);
let at = 8; const idat = []; let ihdr = null;
while (at < png.length) {
  const len = dv.getUint32(at); const type = String.fromCharCode(...png.subarray(at + 4, at + 8));
  const data = png.subarray(at + 8, at + 8 + len);
  if (type === "IHDR") ihdr = data; if (type === "IDAT") idat.push(data);
  at += 12 + len;
}
const hv = new DataView(ihdr.buffer, ihdr.byteOffset, 13);
assert.equal(hv.getUint32(0), W); assert.equal(hv.getUint32(4), H); assert.equal(ihdr[8], 8); assert.equal(ihdr[9], 6);

// un-filter (Up) and compare
const raw = inflateSync(Buffer.concat(idat.map((d) => Buffer.from(d))));
const stride = W * 4; const out = new Uint8Array(W * H * 4);
for (let y = 0; y < H; y++) {
  assert.equal(raw[y * (stride + 1)], 2, "row filter is Up");
  for (let x = 0; x < stride; x++) {
    const up = y > 0 ? out[(y - 1) * stride + x] : 0;
    out[y * stride + x] = (raw[y * (stride + 1) + 1 + x] + up) & 0xff;
  }
}
assert.deepEqual(out, rgba, "pixels round-trip");
console.log(`test-png: ${W}x${H} RGBA round-trips (${png.length} bytes)`);

// Deno has an OffscreenCanvas whose 2D context is null: the logger must use
// this encoder there.
{
   const { UtoLogger } = await import("../../src/core/UtoLogger.js");
   const saved = { ImageData: globalThis.ImageData, OffscreenCanvas: globalThis.OffscreenCanvas };
   globalThis.ImageData = class { constructor(data, width, height) { Object.assign(this, { data, width, height }); } };
   globalThis.OffscreenCanvas = class { getContext() { return null; } };
   try {
      const blob = await UtoLogger.prototype.imageDataToPngBlob(new ImageData(new Uint8ClampedArray(rgba), W, H));
      assert.equal(blob.type, "image/png");
      assert.deepEqual(new Uint8Array(await blob.arrayBuffer()), new Uint8Array(png));
      console.log("ok  no 2D context: falls back to the built-in encoder");
   } finally {
      Object.assign(globalThis, saved);
   }
}
