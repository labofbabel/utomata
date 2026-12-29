/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtoReader.js
//
// Reads field state back from the GPU and encodes it (TXT/JSONL, RAW, PNG).
//
// Every read goes through three steps, so several reads can share ONE GPU
// round trip (one encoder, one submit, the buffer maps awaited together):
//
//   plan    resolve the field, its size and which texels to copy (CPU only)
//   execute record every plan's copies, submit once, map every buffer
//   encode  decode the bytes and build the payload(s)
//
// produceMany() is that pipeline; produce() and emit() are produceMany() with
// one request. The scheduler hands it all the emit()s of one trigger at once.
//
// Coordinates follow one rule on every axis: x, y and z are positions in the
// field's coordDom (normalized), or texel indices with normalized:false /
// coordSpace:"texel", wrapped or clamped by the field's bound.
//
//   - a cell read (TXT/JSONL with coordinates) reads the cell at x, y (, z)
//   - a whole read (RAW, PNG, TXT fullField) reads whole planes: on a volume,
//     the plane through z, or every plane when z is not given. Each plane is
//     delivered as its own payload, numbered by `z`.

import { encodePngRGBA } from "./png.js";
import { UTO_DEFAULTS } from '../lang/UtoDefaults.js';

// One texel per 256-byte row: copyTextureToBuffer needs bytesPerRow % 256 == 0.
const CELL_STRIDE = 256;

export class UtoReader {
   constructor(utomata) {
      this.utomata = utomata;
      this.device = utomata.device;
      this.queue = utomata.queue || utomata.device?.queue || null;
   }

   // ------------------------------------------------------------------------
   // Public entry points
   // ------------------------------------------------------------------------

   /**
    * Read + encode `source`, optionally downloading / console-printing it
    * (download:true, print:false). A volume read as whole planes returns an
    * array of payloads, one per plane; everything else returns one payload.
    */
   async read(source, encoding = "TXT", options = {}) {
      const [result] = await this.produceMany([{ source, format: encoding, options }]);
      for (const payload of [result].flat()) {
         if (payload) this._present(payload, options);
      }
      return result;
   }

   /**
    * Read back + encode a field WITHOUT downloading or console-printing.
    * Returns the encoder payload: { blob, ... } for PNG, { bytes, values, ... }
    * for RAW, { samples, ... } for TXT, or an array of those (one per plane)
    * for a whole read of a volume. Used by outputs
    * (UtomataOrchestrator.emit), where the client owns what to do with the
    * bytes. JSONL maps to the TXT/sample path; the client serializes the line.
    *
    * @param {string} source  field ref, e.g. "#A"
    * @param {string} format  PNG | TXT | RAW | JSONL
    * @param {object} options encoder options (mapping/min/max/x/y/z/cells…).
    * @returns {Promise<object|object[]|null>}
    */
   async produce(source, format = "TXT", options = {}) {
      const [result] = await this.produceMany([{ source, format, options }]);
      return result;
   }

   /**
    * Several reads in one GPU round trip. Each request is
    * { source, format, options }; the results come back in the same order,
    * each one a payload, an array of plane payloads, or null (unknown field).
    * Invalid requests (bad coordinates, misused components) throw before any
    * GPU work starts.
    */
   async produceMany(requests) {
      const plans = requests.map((r) => this._planRequest(r));
      await this._execute(plans.filter(Boolean));
      const results = [];
      for (const plan of plans) {
         results.push(plan ? await this._encode(plan) : null);
      }
      return results;
   }

   /**
    * Whole planes of a field as one read object. On a volume: the plane
    * through options.z, or every plane. `values` are the decoded texels
    * (INT: the stored integers), planes stacked z-major.
    */
   async readField(field, options = {}) {
      const plan = this._planRead(field, options, "planes");
      if (!plan) return null;
      await this._execute([plan]);
      return this._decodePlanes(plan);
   }

   async readFieldTexel(field, options = {}) {
      const read = await this.readFieldTexels(field, {
         ...options,
         cells: options.cells ?? [options.z != null
            ? [options.x ?? 0.5, options.y ?? 0.5, options.z]
            : [options.x ?? 0.5, options.y ?? 0.5]],
      });

      return read?.samples?.[0] ?? null;
   }

   async readFieldTexels(field, options = {}) {
      const plan = this._planRead(field, options, "cells");
      if (!plan) return null;
      await this._execute([plan]);
      return this._decodeCells(plan);
   }

   /**
    * Record copies of single cells into `encoder`, as they are at this point of
    * it. Once it is submitted, takeCells() gives the values.
    * @param {{ key: string, field: object, x: number, y: number }[]} wanted
    */
   recordCells(encoder, wanted) {
      const plans = [];
      for (const { key, field, x, y } of wanted) {
         const plan = this._planRead(field, { cells: [[x, y]] }, "cells");
         if (plan) plans.push({ ...plan, key });
      }
      if (!plans.length) return null;
      const buffer = this.device.createBuffer({
         label: "UtoReader/cells",
         size: CELL_STRIDE * plans.length,
         usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
      });
      plans.forEach((plan, i) => this._recordCopies(encoder, { ...plan, buffer }, i * CELL_STRIDE));
      return { buffer, plans };
   }

   /** The values recordCells() copied, by key. Waits for the GPU. */
   async takeCells(record) {
      const { buffer, plans } = record;
      try {
         await buffer.mapAsync(GPUMapMode.READ);
         const bytes = new Uint8Array(buffer.getMappedRange().slice(0));
         return new Map(plans.map((plan, i) => [
            plan.key,
            this._decodeCells({ ...plan, padded: bytes.subarray(i * CELL_STRIDE) }).samples[0].value,
         ]));
      } finally {
         buffer.destroy();
      }
   }

   // ------------------------------------------------------------------------
   // Plan
   // ------------------------------------------------------------------------

   _planRequest({ source, format = "TXT", options = {} }) {
      const fmt = String(format || "TXT").toUpperCase();
      const enc = { JSONL: "TXT", TEXT: "TXT", IMG: "PNG", IMAGE: "PNG", BIN: "RAW", BINARY: "RAW" }[fmt] ?? fmt;
      if (!["TXT", "PNG", "RAW"].includes(enc)) {
         throw new Error(`[UtoReader] unsupported format "${format}"`);
      }

      const field = this._getFieldFromSource(source);
      if (!field) {
         console.warn(`[UtoReader] field not found for source:`, source);
         return null;
      }

      const component = options.component;
      if (component != null) {
         if (enc !== "TXT") {
            throw new Error("Reading one component requires a TXT or JSONL output");
         }
         if (!["x", "y", "z"].includes(component) || options.fullField || options.x == null || options.y == null) {
            throw new Error("Reading one component requires a sampled cell and .x, .y, or .z");
         }
      }

      const kind = enc === "TXT" && options.fullField !== true ? "cells" : "planes";
      const plan = this._planRead(field, options, kind);
      if (!plan) return null;
      plan.encoding = enc;
      plan.format = fmt;
      plan.options = options;
      return plan;
   }

   _planRead(field, options, kind) {
      const target = this._getFieldReadTarget(field, options);
      if (!target) return null;

      const zGiven = options.z != null || (Array.isArray(options.cells) && options.cells.some((c) => Array.isArray(c) && c.length > 2));
      if (zGiven && !target.is3D) {
         throw new Error(`[UtoReader] #${field.name} is not 3D: give no z coordinate`);
      }

      const plan = { field, target, kind };

      if (kind === "cells") {
         plan.cells = normalizeSampleCells({ ...target, options });
         if (!plan.cells.length) return null;
         plan.bufferSize = CELL_STRIDE * plan.cells.length;
      } else {
         plan.z0 = 0;
         plan.planes = target.depth;
         if (options.z != null) {
            plan.z0 = coordToTexel(options.z, target.depth, target, options);
            plan.planes = 1;
         }
         plan.unpaddedBytesPerRow = target.width * target.bytesPerPixel;
         plan.bytesPerRow = alignTo(plan.unpaddedBytesPerRow, 256);
         plan.bufferSize = plan.bytesPerRow * target.height * plan.planes;
      }

      return plan;
   }

   // ------------------------------------------------------------------------
   // Execute: one encoder, one submit, one map per buffer
   // ------------------------------------------------------------------------

   async _execute(plans) {
      if (!plans.length) return;

      const device = this.device;
      // A copy that fails validation leaves its buffer as zeros, and the map
      // still succeeds. The error scope turns that into a thrown error instead
      // of silent zeros. It costs one cheap promise, awaited with the maps.
      const scoped = typeof device.pushErrorScope === "function";
      if (scoped) device.pushErrorScope("validation");

      const encoder = device.createCommandEncoder({ label: "UtoReader/readback" });
      for (const plan of plans) {
         plan.buffer = device.createBuffer({
            label: `UtoReader/readback/${plan.field.name}`,
            size: plan.bufferSize,
            usage: GPUBufferUsage.COPY_DST | GPUBufferUsage.MAP_READ,
         });
         this._recordCopies(encoder, plan);
      }
      this.queue.submit([encoder.finish()]);

      // No onSubmittedWorkDone: mapAsync already waits for the copies that
      // write each buffer, so a second wait only adds a GPU round trip.
      const scope = scoped ? device.popErrorScope() : Promise.resolve(null);
      const settled = await Promise.allSettled([
         scope,
         ...plans.map((plan) => plan.buffer.mapAsync(GPUMapMode.READ)),
      ]);

      try {
         const failed = settled.find((s) => s.status === "rejected");
         if (failed) throw failed.reason;
         const gpuError = settled[0].value;
         if (gpuError) throw new Error(`[UtoReader] readback failed: ${gpuError.message}`);
         for (const plan of plans) {
            plan.padded = new Uint8Array(plan.buffer.getMappedRange().slice(0));
         }
      } finally {
         for (const plan of plans) {
            plan.buffer.destroy();
            plan.buffer = null;
         }
      }
   }

   _recordCopies(encoder, plan, base = 0) {
      const { texture, width, height } = plan.target;

      if (plan.kind === "cells") {
         plan.cells.forEach((cell, i) => {
            encoder.copyTextureToBuffer(
               { texture, origin: { x: cell.x, y: cell.y, z: cell.z } },
               { buffer: plan.buffer, offset: base + i * CELL_STRIDE, bytesPerRow: CELL_STRIDE, rowsPerImage: 1 },
               { width: 1, height: 1, depthOrArrayLayers: 1 },
            );
         });
         return;
      }

      encoder.copyTextureToBuffer(
         { texture, origin: { x: 0, y: 0, z: plan.z0 } },
         { buffer: plan.buffer, bytesPerRow: plan.bytesPerRow, rowsPerImage: height },
         { width, height, depthOrArrayLayers: plan.planes },
      );
   }

   // ------------------------------------------------------------------------
   // Decode
   // ------------------------------------------------------------------------

   _decodePlanes(plan) {
      const t = plan.target;
      // rowsPerImage == height, so the planes are just more padded rows.
      const bytes = unpackPaddedRows({
         paddedBytes: plan.padded,
         width: t.width,
         height: t.height * plan.planes,
         bytesPerPixel: t.bytesPerPixel,
         bytesPerRow: plan.bytesPerRow,
         unpaddedBytesPerRow: plan.unpaddedBytesPerRow,
      });

      return {
         ...readInfo(t),
         texture: t.texture,
         z0: plan.z0,
         planes: plan.planes,
         bytes,
         values: decodeFieldBytes(bytes, t.mode, t.store),
      };
   }

   _decodeCells(plan) {
      const t = plan.target;
      const samples = plan.cells.map((cell, i) => {
         const start = i * CELL_STRIDE;
         const raw = [...decodeFieldBytes(plan.padded.subarray(start, start + t.bytesPerPixel), t.mode, t.store)];
         const sample = { x: cell.x, y: cell.y, raw, value: toFieldUnits(raw, t) };
         if (t.is3D) sample.z = cell.z;
         return sample;
      });

      return { ...readInfo(t), texture: t.texture, samples };
   }

   /** Split a whole read into one 2D-shaped read per plane (views, no copies). */
   _splitPlanes(read) {
      const planeBytes = read.width * read.height * read.bytesPerPixel;
      const planeValues = read.width * read.height * 4;
      const out = [];
      for (let k = 0; k < read.planes; k++) {
         const plane = {
            ...read,
            planes: 1,
            bytes: read.bytes.subarray(k * planeBytes, (k + 1) * planeBytes),
            values: read.values.subarray(k * planeValues, (k + 1) * planeValues),
         };
         if (read.is3D) plane.z = read.z0 + k;
         out.push(plane);
      }
      return out;
   }

   // ------------------------------------------------------------------------
   // Encode
   // ------------------------------------------------------------------------

   async _encode(plan) {
      const { encoding, options } = plan;

      if (plan.kind === "cells") {
         return this._textPayload(this._decodeCells(plan), options);
      }

      const read = this._decodePlanes(plan);
      const planes = this._splitPlanes(read);
      const payloads = [];
      for (const plane of planes) {
         if (encoding === "RAW") payloads.push(this._rawPayload(plane, options));
         else if (encoding === "PNG") payloads.push(await this._pngPayload(plane, options));
         else payloads.push(this._textPayload(plane, options));
      }
      // A volume read as whole planes is a set of payloads, numbered by z.
      // A flat field, or one plane of a volume, is a single payload.
      return read.is3D && options.z == null ? payloads : payloads[0];
   }

   _textPayload(read, options) {
      const payload = {
         kind: "text",
         encoding: "TXT",
         ...payloadInfo(read),
         samples: read.samples ?? this.sampleFieldRead(read, options),
      };

      if (options.component != null) {
         const index = { x: 0, y: 1, z: 2 }[options.component];
         payload.samples = payload.samples.map((sample) => {
            if (sample.value?.[index] === undefined) throw new Error(`Sample has no ${options.component} component`);
            return { ...sample, value: sample.value[index] };
         });
      }

      // Whole-field reads (emit(#A, key) with no coords): a 2D array of
      // per-cell [r,g,b] values. Intended for small diagnostic fields like
      // histograms; large fields are read but warned about.
      if (options.fullField) {
         payload.field2D = this.fieldReadToArray(read);
      }

      return payload;
   }

   _rawPayload(read, options) {
      return {
         kind: "binary",
         encoding: read.encoding,
         filename: options.filename || defaultFilename(read, "bin"),
         ...payloadInfo(read),
         // `bytes` are the texels exactly as stored on the GPU (bit-exact).
         // `values` are in field units, like every other format: an INT
         // field's integers are divided by its scale (into float64, so no
         // precision is lost beyond that division).
         bytes: read.bytes,
         values: read.mode === "INT" ? Float64Array.from(read.values, (v) => v / read.scale) : read.values,
      };
   }

   async _pngPayload(read, options) {
      const imageData = this.fieldReadToImageData(read, options);
      const blob = await this.imageDataToPngBlob(imageData);

      return {
         kind: "image",
         encoding: "PNG",
         filename: options.filename || defaultFilename(read, "png"),
         ...payloadInfo(read),
         blob,
         imageData,
         samples: this.sampleFieldRead(read, options),
      };
   }

   /** The default emit() side effects: optional download + console print. */
   _present(payload, options) {
      if (options.download) {
         if (payload.kind === "binary") {
            this.downloadBlob(new Blob([payload.bytes], { type: "application/octet-stream" }), payload.filename);
         } else if (payload.kind === "image") {
            // OPT-IN, as for RAW. Producing an image and saving one are
            // separate acts: a host that asked for a blob so it could write
            // it with fs, hand it to a page, or feed it back in as a stream
            // never wanted a browser download, and a batch run least of all.
            this.downloadBlob(payload.blob, payload.filename);
         }
      }

      if (options.print !== false) {
         const shown = { ...payload };
         if (shown.bytes) shown.bytes = `[${shown.bytes.byteLength} bytes]`;
         if (shown.values) shown.values = `[${shown.values.length} values]`;
         if (shown.blob) shown.blob = `[Blob ${shown.blob.size} bytes]`;
         if (shown.imageData) shown.imageData = `[ImageData ${shown.imageData.width}x${shown.imageData.height}]`;
         console.log(`[UtoReader] ${payload.encoding} #${payload.field}`, shown);
      }
   }

   _getFieldReadTarget(field, options = {}) {
      if (!field || typeof field.getTexture !== "function") {
         console.warn(`[UtoReader] invalid field`);
         return null;
      }

      const texture = field.getTexture();

      if (!texture) {
         console.warn(`[UtoReader] field "${field.name}" has no texture`);
         return null;
      }

      const width = Number(field.getWidth?.() ?? field.size?.[0] ?? options.width ?? 1);
      const height = Number(field.getHeight?.() ?? field.size?.[1] ?? options.height ?? 1);
      const is3D = typeof field._is3D === "function" && field._is3D();
      const depth = is3D ? Number(field.size[2]) : 1;

      if (!Number.isInteger(width) || width < 1 || !Number.isInteger(height) || height < 1) {
         console.warn(`[UtoReader] invalid field dimensions for "${field.name}"`, {
            width,
            height,
         });
         return null;
      }

      const mode = field.getMode?.() ?? field.mode ?? UTO_DEFAULTS.field.mode;
      const scale = field.getScale?.() ?? field.scale ?? UTO_DEFAULTS.field.scale;
      const store = field.getStore?.() ?? field.store ?? UTO_DEFAULTS.field.store;
      const domain = field.stateDom ?? UTO_DEFAULTS.field.stateDom;
      const coordDom = field.coordDom ?? UTO_DEFAULTS.field.coordDom;
      const bound = field.bound ?? UTO_DEFAULTS.field.bound;

      // State texture format follows mode + store:
      // INT        -> rgba32sint   -> 16 bytes / pixel
      // FLOAT F32  -> rgba32float  -> 16 bytes / pixel
      // FLOAT F16  -> rgba16float  ->  8 bytes / pixel
      // FLOAT U8   -> rgba8unorm   ->  4 bytes / pixel
      let bytesPerPixel = 16;
      let encoding = mode === "INT" ? "rgba32sint" : "rgba32float";
      if (mode !== "INT" && store === "F16") {
         bytesPerPixel = 8;
         encoding = "rgba16float";
      } else if (mode !== "INT" && store === "U8") {
         bytesPerPixel = 4;
         encoding = "rgba8unorm";
      }

      return {
         field,
         texture,
         width,
         height,
         depth,
         is3D,
         mode,
         scale,
         store,
         encoding,
         domain,
         coordDom,
         bound,
         bytesPerPixel,
      };
   }


   /**
    * Whole field as a 2D array: field2D[y][x] = [r, g, b] (per the strict-vec3
    * convention; alpha dropped). INT values are divided by scale back to the
    * float-equivalent. Row order matches sampleFieldRead (domain order, no
    * flip). Guardrail: warns past FULL_FIELD_WARN_CELLS but still complies —
    * full-field text is meant for small diagnostic fields (e.g. histograms).
    */
   fieldReadToArray(read) {
      const FULL_FIELD_WARN_CELLS = 1024;
      const cellCount = read.width * read.height;

      if (cellCount > FULL_FIELD_WARN_CELLS) {
         console.warn(
            `[UtoReader] full-field text of "${read.field?.name ?? "?"}" is ${read.width}×${read.height} ` +
            `(${cellCount} cells) — large for JSON. Full-field text is intended for small ` +
            `diagnostic fields (e.g. histograms). Reading it anyway.`
         );
      }

      const inv = read.mode === "INT" ? 1 / read.scale : 1;
      const out = new Array(read.height);

      for (let y = 0; y < read.height; y++) {
         const row = new Array(read.width);
         for (let x = 0; x < read.width; x++) {
            const i = (y * read.width + x) * 4;
            row[x] = [
               read.values[i + 0] * inv,
               read.values[i + 1] * inv,
               read.values[i + 2] * inv,
            ];
         }
         out[y] = row;
      }

      return out;
   }

   sampleFieldRead(read, options = {}) {
      // A whole read is sampled within its own plane: x and y pick the cell,
      // the plane's z (if any) is reported with it.
      const { z: _z, cells, ...planeOptions } = options;
      const flatCells = Array.isArray(cells) ? cells.map((c) => (Array.isArray(c) ? c.slice(0, 2) : c)) : undefined;
      return normalizeSampleCells({
         width: read.width,
         height: read.height,
         coordDom: read.coordDom,
         bound: read.bound,
         options: flatCells ? { ...planeOptions, cells: flatCells } : planeOptions,
      }).map(({ x, y }) => {
         const index = (y * read.width + x) * 4;
         const raw = [
            read.values[index + 0],
            read.values[index + 1],
            read.values[index + 2],
            read.values[index + 3],
         ];

         const sample = { x, y, raw, value: toFieldUnits(raw, read) };
         if (read.z != null) sample.z = read.z;
         return sample;
      });
   }

   fieldReadToImageData(read, options = {}) {
      const out = new Uint8ClampedArray(read.width * read.height * 4);

      const mapping = options.mapping || "rgb";

      const min = Number.isFinite(options.min) ? Number(options.min) : 0;
      const max = Number.isFinite(options.max) ? Number(options.max) : 1;

      // Default: match Utomata/domain visual orientation.
      // Web image rows are top-down; field/domain rows are bottom-up.
      const flipY = options.flipY !== false;

      for (let y = 0; y < read.height; y++) {
         const srcY = flipY ? (read.height - 1 - y) : y;

         for (let x = 0; x < read.width; x++) {
            const src = (srcY * read.width + x) * 4;
            const dst = (y * read.width + x) * 4;

            let r = read.values[src + 0];
            let g = read.values[src + 1];
            let b = read.values[src + 2];

            if (read.mode === "INT") {
               r /= read.scale;
               g /= read.scale;
               b /= read.scale;
            }

            const nr = normalizeForImage(r, mapping, min, max);
            const ng = normalizeForImage(g, mapping, min, max);
            const nb = normalizeForImage(b, mapping, min, max);

            out[dst + 0] = Math.round(nr * 255);
            out[dst + 1] = Math.round(ng * 255);
            out[dst + 2] = Math.round(nb * 255);

            // Utomata has no semantic alpha channel.
            out[dst + 3] = 255;
         }
      }

      // ImageData exists in browsers (and workers); a plain object with the
      // same shape keeps DOM-free hosts (Deno, Node) on the same path.
      return typeof ImageData === "function"
         ? new ImageData(out, read.width, read.height)
         : { data: out, width: read.width, height: read.height };
   }

   /**
    * PNG-encode an RGBA image. Uses the platform's encoder when there is one
    * (a DOM canvas on the main thread, OffscreenCanvas in a worker) and the
    * built-in DOM-free encoder otherwise (Deno, Node).
    */
   async imageDataToPngBlob(imageData) {
      if (typeof document === "undefined") {
         if (typeof OffscreenCanvas === "function" && typeof ImageData === "function" && imageData instanceof ImageData) {
            const oc = new OffscreenCanvas(imageData.width, imageData.height);
            const ctx = oc.getContext("2d");
            // Deno has an OffscreenCanvas without a 2D context.
            if (ctx) {
               ctx.putImageData(imageData, 0, 0);
               return await oc.convertToBlob({ type: "image/png" });
            }
         }
         const png = await encodePngRGBA(imageData.data, imageData.width, imageData.height);
         return new Blob([png], { type: "image/png" });
      }

      const canvas = document.createElement("canvas");
      canvas.width = imageData.width;
      canvas.height = imageData.height;

      const ctx = canvas.getContext("2d");
      if (!ctx) {
         throw new Error(`[UtoReader] could not create 2D canvas context`);
      }

      ctx.putImageData(imageData, 0, 0);

      return await new Promise((resolve, reject) => {
         canvas.toBlob((blob) => {
            if (!blob) {
               reject(new Error(`[UtoReader] canvas.toBlob returned null`));
               return;
            }

            resolve(blob);
         }, "image/png");
      });
   }

   downloadBlob(blob, filename = "utomata-export.bin") {
      if (typeof document === "undefined") {
         console.warn(`[UtoReader] no document to download "${filename}" from; use { download: false } and handle the returned blob.`);
         return;
      }
      const url = URL.createObjectURL(blob);

      const a = document.createElement("a");
      a.href = url;
      a.download = filename;
      a.style.display = "none";

      document.body.appendChild(a);
      a.click();
      a.remove();

      setTimeout(() => {
         URL.revokeObjectURL(url);
      }, 1000);
   }

   _getFieldFromSource(source) {
      if (typeof source !== "string") return null;

      const name = source.startsWith("#") ? source.slice(1) : source;

      if (!name) return null;

      return this.utomata.getField(name);
   }
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

function alignTo(n, alignment) {
   return Math.ceil(n / alignment) * alignment;
}

function unpackPaddedRows({
   paddedBytes,
   width,
   height,
   bytesPerPixel,
   bytesPerRow,
   unpaddedBytesPerRow,
}) {
   const out = new Uint8Array(width * height * bytesPerPixel);

   for (let y = 0; y < height; y++) {
      const srcStart = y * bytesPerRow;
      const srcEnd = srcStart + unpaddedBytesPerRow;
      const dstStart = y * unpaddedBytesPerRow;

      out.set(paddedBytes.subarray(srcStart, srcEnd), dstStart);
   }

   return out;
}

function decodeRgba32Float(bytes) {
   const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
   const out = new Float32Array(bytes.byteLength / 4);

   for (let i = 0; i < out.length; i++) {
      out[i] = view.getFloat32(i * 4, true);
   }

   return out;
}

function decodeRgba32Sint(bytes) {
   const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
   const out = new Int32Array(bytes.byteLength / 4);

   for (let i = 0; i < out.length; i++) {
      out[i] = view.getInt32(i * 4, true);
   }

   return out;
}

// IEEE-754 half -> f32 (rgba16float readback; Float16Array is not yet
// universally available, so decode manually).
function f16BitsToF32(h) {
   const s = (h & 0x8000) ? -1 : 1;
   const e = (h & 0x7c00) >> 10;
   const f = h & 0x03ff;
   if (e === 0) return s * Math.pow(2, -14) * (f / 1024);
   if (e === 31) return f ? NaN : s * Infinity;
   return s * Math.pow(2, e - 15) * (1 + f / 1024);
}

function decodeRgba16Float(bytes) {
   const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
   const out = new Float32Array(bytes.byteLength / 2);

   for (let i = 0; i < out.length; i++) {
      out[i] = f16BitsToF32(view.getUint16(i * 2, true));
   }

   return out;
}

function decodeRgba8Unorm(bytes) {
   const out = new Float32Array(bytes.byteLength);

   for (let i = 0; i < out.length; i++) {
      out[i] = bytes[i] / 255;
   }

   return out;
}

/** Decode raw texel bytes per the field's mode + store. */
function decodeFieldBytes(bytes, mode, store) {
   if (mode === "INT") return decodeRgba32Sint(bytes);
   if (store === "F16") return decodeRgba16Float(bytes);
   if (store === "U8") return decodeRgba8Unorm(bytes);
   return decodeRgba32Float(bytes);
}

function clamp01(v) {
   if (!Number.isFinite(v)) return 0;
   return Math.min(1, Math.max(0, v));
}

function clampInt(v, lo, hi) {
   if (!Number.isFinite(v)) return lo;
   return Math.min(hi, Math.max(lo, v));
}

function normalizeSampleCells({
   width,
   height,
   depth = 1,
   is3D = false,
   coordDom = UTO_DEFAULTS.field.coordDom,
   bound = UTO_DEFAULTS.field.bound,
   options = {},
}) {
   const cells = [];

   if (Array.isArray(options.cells)) {
      for (const c of options.cells) {
         if (!Array.isArray(c)) continue;
         cells.push(c);
      }
   } else {
      cells.push([options.x ?? 0.5, options.y ?? 0.5, options.z ?? 0.5]);
   }

   const space = { coordDom, bound };

   return cells.map(([x0, y0 = 0.5, z0 = 0.5]) => ({
      x: coordToTexel(x0, width, space, options),
      y: coordToTexel(y0, height, space, options),
      z: is3D ? coordToTexel(z0, depth, space, options) : 0,
   }));
}

/**
 * One coordinate to a texel index, by the rule every axis shares: a position
 * in the field's coordDom (wrapped or clamped by its bound), or a texel index
 * with normalized:false / coordSpace:"texel" (clamped).
 */
function coordToTexel(value, dim, { coordDom, bound }, options = {}) {
   const useTexelCoords = options.normalized === false || options.coordSpace === "texel";
   const texel = useTexelCoords
      ? Math.round(Number(value))
      : domainCoordToTexel(Number(value), dim, coordDom, bound);
   return clampInt(texel, 0, dim - 1);
}

function domainCoordToTexel(value, dim, coordDom, bound) {
   let unit = domainCoordToUnit(value, coordDom);

   if (bound === "WRAP") {
      unit = fract(unit);
   } else {
      // CLAMP and ZERO both clamp here. (ZERO's GPU path returns 0 for an
      // out-of-bounds texel; this CPU single-cell readback can't index OOB,
      // so it clamps to the nearest edge — a minor diagnostic-only divergence.)
      unit = clampUnitForTexel(unit);
   }

   return Math.floor(unit * dim);
}

function domainCoordToUnit(value, coordDom) {
   const n = Number(value);
   if (!Number.isFinite(n)) return 0;

   if (coordDom === "SIGNED") {
      return n * 0.5 + 0.5;
   }

   // UNIT and temporary REAL behavior match the WGSL profile today.
   return n;
}

function fract(value) {
   const n = Number(value);
   if (!Number.isFinite(n)) return 0;
   return n - Math.floor(n);
}

function clampUnitForTexel(value) {
   if (!Number.isFinite(value)) return 0;
   return Math.min(0.999999, Math.max(0, value));
}

function normalizeForImage(v, mapping, min, max) {
   if (!Number.isFinite(v)) return 0;

   switch (mapping) {
      case "signed":
         // -1..1 -> 0..1
         return clamp01((v + 1) * 0.5);

      case "range": {
         const span = max - min;
         if (!Number.isFinite(span) || span === 0) return 0;
         return clamp01((v - min) / span);
      }

      case "raw":
      case "rgb":
      case "unit":
      default:
         // Direct RGB export: 0..1 -> 0..255, clamp outside range.
         return clamp01(v);
   }
}

/** The read-target facts a decoded read carries along. */
function readInfo(t) {
   return {
      field: t.field,
      width: t.width,
      height: t.height,
      depth: t.depth,
      is3D: t.is3D,
      mode: t.mode,
      scale: t.scale,
      store: t.store,
      encoding: t.encoding,
      domain: t.domain,
      coordDom: t.coordDom,
      bound: t.bound,
      bytesPerPixel: t.bytesPerPixel,
   };
}

/** The fields every payload starts with. `z` only on a plane of a volume. */
function payloadInfo(read) {
   const info = {
      field: read.field.name,
      width: read.width,
      height: read.height,
      depth: read.depth,
      mode: read.mode,
      scale: read.scale,
      domain: read.domain,
      step: read.field.step,
   };
   if (read.z != null) info.z = read.z;
   return info;
}

/** INT texels are stored scaled; field units divide the scale back out. */
function toFieldUnits(raw, read) {
   return read.mode === "INT" ? raw.map((v) => v / read.scale) : raw;
}

function defaultFilename(read, ext) {
   const step = String(read.field.step ?? 0).padStart(6, "0");
   const plane = read.z != null ? `_z${String(read.z).padStart(3, "0")}` : "";
   return `${read.field.name}_${step}${plane}.${ext}`;
}
