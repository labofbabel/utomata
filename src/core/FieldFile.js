/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FieldFile.js
//
// Saved fields, in and out: as a binary file (encodeField, decodeFields) and as
// lists of numbers for JSON (toLists, fromLists). Nothing else in the engine
// knows either form.
//
// The binary file. // A frame is a whole field at one step: a header of 64 bytes and its texels,
// exactly as the GPU stores them. A file is one frame or many: a sequence is
// its frames one after another, so a file grows by appending to it. All numbers
// are little-endian.
//
//    0  8 bytes  89 "UTO" 0D 0A 1A 0A
//    8  u32      version, 1
//   12  u8       type:         1 U8, 2 F16, 3 F32, 4 I32
//   13  u8       value_domain: 1 UNIT, 2 SIGNED, 3 REAL
//   14  u8       coord_domain: 1 UNIT, 2 SIGNED, 3 REAL
//   15  u8       bound:        1 WRAP, 2 CLAMP, 3 ZERO
//   16  3 × u32  width, height, depth
//   28  u32      0
//   32  f64      scale: a texel divided by it is the value (1, or that of an I32 field)
//   40  f64      step
//   48  12 bytes 0
//   60  u32      CRC-32 of the header up to here and the texels
//   64           the texels: 4 numbers for each cell (x, y, z and one that is
//                not used), x first, then y, then z

import { UTO_DEFAULTS } from "../lang/UtoDefaults.js";

const { stateDom: valueDomain, coordDom: coordDomain, bound: defaultBound } = UTO_DEFAULTS.field;
const DEFAULTS = { valueDomain, coordDomain, bound: defaultBound };

const MAGIC = [0x89, 0x55, 0x54, 0x4f, 0x0d, 0x0a, 0x1a, 0x0a];
const VERSION = 1;
const HEADER = 64;
const CRC_AT = 60;

const TYPES = [null, "U8", "F16", "F32", "I32"];
const VALUE_DOMAINS = [null, "UNIT", "SIGNED", "REAL"];
const COORD_DOMAINS = [null, "UNIT", "SIGNED", "REAL"];
const BOUNDS = [null, "WRAP", "CLAMP", "ZERO"];

/** The array the texels of a type are given as, and its texture format. F16 as its bits. */
export const FIELD_TYPES = Object.freeze({
   U8: { array: Uint8Array, cell: 4, format: "rgba8unorm" },
   F16: { array: Uint16Array, cell: 8, format: "rgba16float" },
   F32: { array: Float32Array, cell: 16, format: "rgba32float" },
   I32: { array: Int32Array, cell: 16, format: "rgba32sint" },
});

/**
 * One frame as bytes.
 * @param {object} frame
 *   type "U8" | "F16" | "F32" | "I32"; width, height = 1, depth = 1;
 *   data: a typed array of 4 numbers for each cell, as the GPU stores them;
 *   scale, step, valueDomain, coordDomain, bound.
 * @returns {Uint8Array}
 */
export function encodeField(frame) {
   const {
      type, width, height = 1, depth = 1, data, step = 0,
      scale = type === "I32" ? 65536 : 1,
      valueDomain = "REAL", coordDomain = "UNIT", bound = "WRAP",
   } = frame;

   const kind = FIELD_TYPES[type];
   if (!kind) throw new Error(`[encodeField] unknown type "${type}", use U8, F16, F32 or I32`);
   for (const n of [width, height, depth]) {
      if (!Number.isInteger(n) || n < 1 || n > 0xffffffff) throw new Error(`[encodeField] the size (${width}, ${height}, ${depth}) needs whole numbers from 1 on`);
   }
   if (!Number.isFinite(scale) || scale <= 0) throw new Error(`[encodeField] scale must be above 0, got ${scale}`);
   if (!Number.isFinite(step)) throw new Error(`[encodeField] step must be a number, got ${step}`);
   const size = width * height * depth * kind.cell;
   if (!ArrayBuffer.isView(data) || data.byteLength !== size) {
      throw new Error(`[encodeField] ${type} of (${width}, ${height}, ${depth}) needs ${size} bytes, got ${data?.byteLength ?? typeof data}`);
   }

   const out = new Uint8Array(HEADER + size);
   const view = new DataView(out.buffer);
   out.set(MAGIC, 0);
   view.setUint32(8, VERSION, true);
   out[12] = codeOf(TYPES, type, "type");
   out[13] = codeOf(VALUE_DOMAINS, valueDomain, "valueDomain");
   out[14] = codeOf(COORD_DOMAINS, coordDomain, "coordDomain");
   out[15] = codeOf(BOUNDS, bound, "bound");
   view.setUint32(16, width, true);
   view.setUint32(20, height, true);
   view.setUint32(24, depth, true);
   view.setFloat64(32, scale, true);
   view.setFloat64(40, step, true);
   out.set(new Uint8Array(data.buffer, data.byteOffset, size), HEADER);
   view.setUint32(CRC_AT, checksum(out, 0, out.length), true);
   return out;
}

/**
 * The frames of a file, in order. Throws if it is not one, if it is damaged or
 * cut off, or if its frames differ in type or size. Each is
 * { type, width, height, depth, data, scale, step, valueDomain, coordDomain, bound },
 * where `data` looks into the bytes given, without a copy when they are aligned.
 * @param {ArrayBuffer|ArrayBufferView} file
 * @returns {object[]}
 */
export function decodeFields(file) {
   let bytes = bytesOf(file);
   if (!bytes) throw new Error("[decodeFields] expected an ArrayBuffer or its bytes");
   if (bytes.byteOffset % 4) bytes = bytes.slice();   // the texels are read as 32-bit numbers
   if (!bytes.length || MAGIC.some((b, i) => bytes[i] !== b)) throw new Error("[decodeFields] this is not a field saved by utomata");

   const view = new DataView(bytes.buffer, bytes.byteOffset, bytes.byteLength);
   const frames = [];
   for (let at = 0; at < bytes.length;) {
      const fail = (why) => { throw new Error(`[decodeFields] frame ${frames.length}: ${why}`); };
      if (bytes.length - at < HEADER) fail("the file is cut off");
      if (MAGIC.some((b, i) => bytes[at + i] !== b)) fail("the file is damaged");
      const version = view.getUint32(at + 8, true);
      if (version !== VERSION) fail(`it has version ${version} of the format, this utomata reads ${VERSION}`);

      const type = TYPES[bytes[at + 12]];
      const [width, height, depth] = [16, 20, 24].map((i) => view.getUint32(at + i, true));
      const size = type ? width * height * depth * FIELD_TYPES[type].cell : 0;
      if (!size) fail("the file is damaged");
      const end = at + HEADER + size;
      if (end > bytes.length) fail("the file is cut off");
      if (checksum(bytes, at, end) !== view.getUint32(at + CRC_AT, true)) fail("the file is damaged");

      const frame = {
         type, width, height, depth,
         data: new FIELD_TYPES[type].array(bytes.buffer, bytes.byteOffset + at + HEADER, size / FIELD_TYPES[type].array.BYTES_PER_ELEMENT),
         scale: view.getFloat64(at + 32, true),
         step: view.getFloat64(at + 40, true),
         valueDomain: VALUE_DOMAINS[bytes[at + 13]],
         coordDomain: COORD_DOMAINS[bytes[at + 14]],
         bound: BOUNDS[bytes[at + 15]],
      };
      const first = frames[0];
      if (first && ["type", "width", "height", "depth", "scale"].some((k) => frame[k] !== first[k])) {
         fail(`it is ${type} of (${width}, ${height}, ${depth}), the first is ${first.type} of (${first.width}, ${first.height}, ${first.depth})`);
      }
      frames.push(frame);
      at = end;
   }
   return frames;
}

/**
 * A field as nested lists: a cell is [x, y, z], a row is a list of cells, a 2D
 * field a list of rows from the bottom up, a 3D field a list of those. A 1D
 * field is a 2D one with a single row.
 * @param {{ width, height, depth, values }} read  `values` has 4 for each cell
 */
export function toLists({ width, height, depth = 1, values }) {
   const list = (n, item) => Array.from({ length: n }, (_, i) => item(i));
   const planes = list(depth, (z) => list(height, (y) => list(width, (x) => {
      const i = ((z * height + y) * width + x) * 4;
      return [values[i], values[i + 1], values[i + 2]];
   })));
   return depth > 1 ? planes : planes[0];
}

/**
 * The field that toLists gave the lists of, as an F32 frame. Also takes a
 * single row of cells, one cell, or a number, which fills a cell. A cell with
 * fewer numbers repeats its last one; null, as JSON writes it, is not a number.
 */
export function fromLists(source) {
   const isCell = (v) => Array.isArray(v) && v.length > 0 && !v.some(Array.isArray);
   let grid = typeof source === "number" ? [source] : source;
   let depth = 0;
   for (let v = grid; !isCell(v); v = v[0]) {
      if (!Array.isArray(v) || !v.length || ++depth > 3) throw new Error("[fromLists] expected a number, a cell [x, y, z], or lists of cells: a row, rows, or layers of rows");
   }
   for (; depth < 3; depth++) grid = [grid];

   const [height, width] = [grid[0].length, grid[0][0].length];
   const data = new Float32Array(grid.length * height * width * 4);
   let at = 0;
   const same = (list, n) => { if (!Array.isArray(list) || list.length !== n) throw new Error("[fromLists] every row, and every layer, needs the same number of cells"); };
   for (const layer of grid) {
      same(layer, height);
      for (const row of layer) {
         same(row, width);
         for (const cell of row) {
            if (!isCell(cell) || cell.length > 4 || cell.some((v) => v !== null && typeof v !== "number")) {
               throw new Error(`[fromLists] a cell is a list of one to three numbers, got ${JSON.stringify(cell)?.slice(0, 60)}`);
            }
            for (let c = 0; c < 3; c++) data[at + c] = cell[Math.min(c, cell.length - 1)] ?? NaN;
            data[at + 3] = 1;
            at += 4;
         }
      }
   }
   const { valueDomain, coordDomain, bound } = DEFAULTS;
   return { type: "F32", width, height, depth: grid.length, data, scale: 1, step: 0, valueDomain, coordDomain, bound };
}

/** An ArrayBuffer, or any view of one, as bytes. Null for anything else. */
export function bytesOf(source) {
   if (source instanceof Uint8Array) return source;
   if (ArrayBuffer.isView(source)) return new Uint8Array(source.buffer, source.byteOffset, source.byteLength);
   return Object.prototype.toString.call(source) === "[object ArrayBuffer]" ? new Uint8Array(source) : null;
}

function codeOf(names, name, what) {
   const code = names.indexOf(name);
   if (code < 1) throw new Error(`[encodeField] unknown ${what} "${name}", use ${names.slice(1).join(", ")}`);
   return code;
}

// CRC-32 (as in PNG and zip), eight bytes at a time.
const CRC = (() => {
   const tables = Array.from({ length: 8 }, () => new Uint32Array(256));
   for (let n = 0; n < 256; n++) {
      let c = n;
      for (let k = 0; k < 8; k++) c = c & 1 ? 0xedb88320 ^ (c >>> 1) : c >>> 1;
      tables[0][n] = c;
   }
   for (let t = 1; t < 8; t++) {
      for (let n = 0; n < 256; n++) tables[t][n] = tables[0][tables[t - 1][n] & 0xff] ^ (tables[t - 1][n] >>> 8);
   }
   return tables;
})();

function crc32(bytes, from, to, crc) {
   const [t0, t1, t2, t3, t4, t5, t6, t7] = CRC;
   let i = from;
   for (; i + 8 <= to; i += 8) {
      const a = crc ^ (bytes[i] | bytes[i + 1] << 8 | bytes[i + 2] << 16 | bytes[i + 3] << 24);
      crc = t7[a & 0xff] ^ t6[a >>> 8 & 0xff] ^ t5[a >>> 16 & 0xff] ^ t4[a >>> 24]
         ^ t3[bytes[i + 4]] ^ t2[bytes[i + 5]] ^ t1[bytes[i + 6]] ^ t0[bytes[i + 7]];
   }
   for (; i < to; i++) crc = t0[(crc ^ bytes[i]) & 0xff] ^ (crc >>> 8);
   return crc;
}

/** Of a frame in `bytes`, without the place the checksum itself is at. */
const checksum = (bytes, from, to) => ~crc32(bytes, from + HEADER, to, crc32(bytes, from, from + CRC_AT, -1)) >>> 0;
