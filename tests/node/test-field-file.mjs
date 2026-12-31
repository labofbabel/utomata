/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Fields as files (src/core/FieldFile.js): what goes in comes out, bit by bit,
// and a file that is damaged, cut off or something else is refused.
import assert from "node:assert/strict";
import { crc32 } from "node:zlib";
import { encodeField, decodeFields } from "../../src/index.js";

const ARRAYS = { U8: Uint8Array, F16: Uint16Array, F32: Float32Array, I32: Int32Array };
const SHAPES = [[1, 1, 1], [7, 1, 1], [1, 7, 1], [5, 3, 1], [1, 1, 4], [3, 2, 5]];
const same = (a, b) => assert.deepEqual(new Uint8Array(a.buffer, a.byteOffset, a.byteLength), new Uint8Array(b.buffer, b.byteOffset, b.byteLength));
let seed = 1;
const noise = (n) => Uint8Array.from({ length: n }, () => (seed = Math.imul(seed, 1103515245) + 12345 >>> 0) >>> 16);
const frameOf = (type, [width, height, depth], step = 0) => {
   const cells = width * height * depth * 4;
   return {
      type, width, height, depth, step,
      data: new ARRAYS[type](noise(cells * ARRAYS[type].BYTES_PER_ELEMENT).buffer),   // any bits, NaN too
      scale: type === "I32" ? 65536 : 1, valueDomain: "SIGNED", coordDomain: "UNIT", bound: "ZERO",
   };
};
const join = (...files) => new Uint8Array(files.flatMap((f) => [...f]));

for (const type of Object.keys(ARRAYS)) {
   for (const shape of SHAPES) {
      const frames = [0, 1, 12345678901].map((step) => frameOf(type, shape, step));
      const files = frames.map(encodeField);
      for (const [i, file] of files.entries()) {
         const [got, ...more] = decodeFields(file);
         assert.equal(more.length, 0);
         assert.ok(got.data instanceof ARRAYS[type]);
         same(got.data, frames[i].data);
         assert.deepEqual({ ...got, data: 0 }, { ...frames[i], data: 0 });
         same(encodeField(got), file);
      }
      const all = join(...files);
      const seq = decodeFields(all);
      assert.equal(seq.length, 3);
      seq.forEach((got, i) => { same(got.data, frames[i].data); assert.equal(got.step, frames[i].step); });

      // At an odd place in a larger buffer, as Node gives small files; and as an ArrayBuffer.
      const odd = new Uint8Array(all.length + 5);
      odd.set(all, 3);
      same(decodeFields(odd.subarray(3, 3 + all.length))[2].data, frames[2].data);
      same(decodeFields(all.buffer)[1].data, frames[1].data);
   }
}

const file = encodeField(frameOf("U8", [3, 2, 1]));
const two = join(file, file);
// The format is what the comment in FieldFile.js says, with the CRC-32 everyone uses.
assert.equal(Buffer.from(file).readUInt32LE(60), crc32(file.subarray(64), crc32(file.subarray(0, 60))));
assert.deepEqual([...file.subarray(0, 28)], [0x89, 0x55, 0x54, 0x4f, 13, 10, 26, 10, 1, 0, 0, 0, 1, 2, 1, 3, 3, 0, 0, 0, 2, 0, 0, 0, 1, 0, 0, 0]);

// Any one bit that changes, and any length but the right ones.
for (let bit = 0; bit < file.length * 8; bit++) {
   const bad = file.slice();
   bad[bit >> 3] ^= 1 << (bit & 7);
   assert.throws(() => decodeFields(bad), /not a field saved by utomata|damaged|cut off|version/, `bit ${bit}`);
}
for (let n = 0; n < two.length; n++) {
   if (n !== file.length) assert.throws(() => decodeFields(two.subarray(0, n)), /not a field saved|cut off/, `length ${n}`);
}
assert.throws(() => decodeFields(join(file, [1, 2, 3])), /frame 1: the file is cut off/);
assert.throws(() => decodeFields(join(file, new Uint8Array(100))), /frame 1: the file is damaged/);
assert.throws(() => decodeFields(join(file, encodeField(frameOf("U8", [2, 3, 1])))), /frame 1: it is U8 of \(2, 3, 1\), the first is U8 of \(3, 2, 1\)/);
for (const other of [null, "x", {}, new Float32Array(9)]) assert.throws(() => decodeFields(other), /expected an ArrayBuffer|not a field saved/);

const good = frameOf("F32", [2, 2, 1]);
for (const [change, why] of [
   [{ type: "F64" }, /unknown type "F64"/], [{ width: 0 }, /whole numbers from 1/], [{ width: 1.5 }, /whole numbers/],
   [{ width: 3 }, /needs 96 bytes, got 64/], [{ data: [1, 2] }, /needs 64 bytes/], [{ scale: 0 }, /scale/], [{ bound: "X" }, /unknown bound "X", use WRAP/],
]) assert.throws(() => encodeField({ ...good, ...change }), why);
const least = decodeFields(encodeField({ type: "I32", width: 1, data: new Int32Array(4) }))[0];
assert.deepEqual({ ...least, data: 0 }, { type: "I32", width: 1, height: 1, depth: 1, data: 0, scale: 65536, step: 0, valueDomain: "REAL", coordDomain: "UNIT", bound: "WRAP" });

// As lists, for JSON.
import { fromLists, toLists } from "../../src/core/FieldFile.js";
for (const [width, height, depth] of SHAPES) {
   const values = Float32Array.from({ length: width * height * depth * 4 }, (_, i) => (i % 4 === 3 ? 1 : Math.sin(i * 999) * 10 ** (i % 60 - 30)));
   const lists = toLists({ width, height, depth, values });
   const back = fromLists(JSON.parse(JSON.stringify(lists)));
   assert.deepEqual([back.type, back.width, back.height, back.depth], ["F32", width, height, depth]);
   same(back.data, values);
}
const cells = (v) => { const f = fromLists(v); return [f.width, f.height, f.depth, ...f.data].join(); };
assert.equal(cells(2), "1,1,1,2,2,2,1");
assert.equal(cells([1, 2]), "1,1,1,1,2,2,1", "(a, b) is (a, b, b)");
assert.equal(cells([1, 2, 3]), "1,1,1,1,2,3,1");
assert.equal(cells([[1], [2, 3]]), "2,1,1,1,1,1,1,2,3,3,1", "a row");
assert.equal(cells([[1, null, 3]]), "1,1,1,1,NaN,3,1");
for (const [bad, why] of [
   [[], /expected a number/], [[[]], /expected/], ["x", /expected/], [null, /expected/], [[[[[[1]]]]], /expected/], [[1, 2, 3, 4, 5], /one to three numbers/],
   [["a"], /one to three numbers/], [[[1], 2], /one to three/], [[[[1], [2]], [[1]]], /same number of cells/], [[[[1]], [1]], /same number|one to three/],
]) assert.throws(() => fromLists(bad), why, JSON.stringify(bad));

console.log("ok  fields as files: every type and shape, sequences, and damaged files");
