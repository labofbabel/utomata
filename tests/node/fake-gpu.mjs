/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/node/fake-gpu.mjs — just enough WebGPU for the readback path, in Node.
//
// Textures hold real bytes. copyTextureToBuffer is validated the way WebGPU
// validates it (bytesPerRow % 256, copy inside the texture and the buffer),
// and a failed validation is reported through error scopes while leaving the
// buffer as zeros, as a real device does. Counters record what a read cost:
// submits, explicit queue waits and buffer maps.

const BYTES = { rgba32float: 16, rgba32sint: 16, rgba16float: 8, rgba8unorm: 4 };

export function installGpuGlobals() {
   globalThis.GPUBufferUsage ??= { MAP_READ: 1, MAP_WRITE: 2, COPY_SRC: 4, COPY_DST: 8 };
   globalThis.GPUMapMode ??= { READ: 1, WRITE: 2 };
}

/** A texture whose texel (x, y, z) holds `texel(x, y, z)` → [r, g, b, a]. */
export function fakeTexture({ width, height = 1, depth = 1, format = "rgba32float", texel }) {
   const bpp = BYTES[format];
   const bytes = new Uint8Array(width * height * depth * bpp);
   const view = new DataView(bytes.buffer);
   for (let z = 0; z < depth; z++) {
      for (let y = 0; y < height; y++) {
         for (let x = 0; x < width; x++) {
            const at = ((z * height + y) * width + x) * bpp;
            texel(x, y, z).forEach((v, c) => {
               if (format === "rgba32sint") view.setInt32(at + c * 4, v, true);
               else if (format === "rgba8unorm") bytes[at + c] = Math.round(v * 255);
               else if (format === "rgba32float") view.setFloat32(at + c * 4, v, true);
               else throw new Error(`fake texture: no writer for ${format}`);
            });
         }
      }
   }
   return { width, height, depth, format, bpp, bytes };
}

/** A field as the logger sees it. */
export function fakeField(name, texture, extra = {}) {
   const size = [texture.width, texture.height, texture.depth];
   return {
      name,
      size,
      step: 7,
      mode: texture.format === "rgba32sint" ? "INT" : "FLOAT",
      store: texture.format === "rgba8unorm" ? "U8" : "F32",
      scale: 1,
      coordDom: "UNIT",
      stateDom: "UNIT",
      bound: "CLAMP",
      getTexture: () => texture,
      getWidth: () => size[0],
      getHeight: () => size[1],
      _is3D: () => size[2] > 1,
      ...extra,
   };
}

export function fakeDevice() {
   const stats = { submits: 0, waits: 0, maps: 0, buffers: 0, destroyed: 0, copies: 0 };
   const scopes = [];

   const report = (message) => {
      const scope = scopes.at(-1);
      if (scope && !scope.error) scope.error = { message };
   };

   const device = {
      stats,
      pushErrorScope: () => scopes.push({ error: null }),
      popErrorScope: async () => scopes.pop()?.error ?? null,

      createBuffer({ size }) {
         stats.buffers++;
         const data = new Uint8Array(size);
         let mapped = false;
         return {
            size,
            data,
            async mapAsync() { stats.maps++; await new Promise(setImmediate); mapped = true; },
            getMappedRange() {
               if (!mapped) throw new Error("fake GPU: getMappedRange before mapAsync");
               return data.buffer;
            },
            unmap() { mapped = false; },
            destroy() { stats.destroyed++; mapped = false; },
         };
      },

      createCommandEncoder() {
         const ops = [];
         let invalid = null;
         return {
            copyTextureToBuffer(src, dst, size) {
               const t = src.texture;
               const o = { x: 0, y: 0, z: 0, ...src.origin };
               const { width, height = 1, depthOrArrayLayers = 1 } = size;
               const rowsPerImage = dst.rowsPerImage ?? height;
               const offset = dst.offset ?? 0;
               const need = offset + ((depthOrArrayLayers - 1) * rowsPerImage + (height - 1)) * dst.bytesPerRow + width * t.bpp;
               if (dst.bytesPerRow % 256) invalid ??= "bytesPerRow is not a multiple of 256";
               else if (o.x + width > t.width || o.y + height > t.height || o.z + depthOrArrayLayers > t.depth) invalid ??= "copy is outside the texture";
               else if (need > dst.buffer.size) invalid ??= "copy is outside the buffer";
               ops.push({ t, o, width, height, layers: depthOrArrayLayers, dst, rowsPerImage, offset });
            },
            finish() {
               if (invalid) report(invalid);
               return { ops: invalid ? [] : ops };
            },
         };
      },
   };

   device.queue = {
      submit(commandBuffers) {
         stats.submits++;
         for (const cb of commandBuffers) {
            for (const op of cb.ops) {
               stats.copies++;
               const { t, o, width, height, layers, dst, rowsPerImage, offset } = op;
               for (let k = 0; k < layers; k++) {
                  for (let r = 0; r < height; r++) {
                     const from = (((o.z + k) * t.height + (o.y + r)) * t.width + o.x) * t.bpp;
                     const to = offset + (k * rowsPerImage + r) * dst.bytesPerRow;
                     dst.buffer.data.set(t.bytes.subarray(from, from + width * t.bpp), to);
                  }
               }
            }
         }
      },
      async onSubmittedWorkDone() { stats.waits++; },
   };

   return device;
}
