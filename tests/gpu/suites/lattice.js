/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/lattice.js — LATT inside other constructs, against the same
// thing written without nesting.

import { runSketch } from "../harness.js";

export const title = "lattice";

// #B holds a different value in every cell, so a wrong cell shows.
const B = `#B { dim = (9, 9); val_dom = REAL; run = (add(C.x, 2), mlt(C.y, 3), rand(1)); }
#W { dim = (5, 5, 4); run = C; }`;
const GEOMETRIES = ["LINE", "RECT", "TRI", "CUBE"];
const HERE = `#B.SUM.BOX((0, 0), (0, 0))`;   // visits only the running cell: V = #B, U = I = C
const NOISE = `LATT[mlt(C, 4)]{ dot(R, D) }`;

const SAME = [
   { label: "a LATT's coordinate uses the P of the LATT around it",
     nested: `LATT.RECT.LINEAR[C]{ LATT[add((0.25, 0.5), mlt(P, 0))]{ R } }`,
     flat: `LATT[(0.25, 0.5)]{ R }` },
   { label: "a LATT's coordinate uses the R of the LATT around it",
     nested: `LATT.RECT.LINEAR[(0, 0)]{ LATT[mlt(R, 4)]{ R } }`,
     flat: `LATT[LATT.RECT.LINEAR[(0, 0)]{ mlt(R, 4) }]{ R }` },
   { label: "a LATT in a LATT's coordinate",
     nested: `LATT[add(mlt(C, 4), ${NOISE})]{ R }`,
     flat: `LATT[add(${NOISE}, mlt(C, 4))]{ R }` },
   { label: "a LATT in a reducer uses I",
     nested: `${HERE}{ LATT[mlt(I, 4)]{ dot(R, D) } }`, flat: NOISE },
   { label: "a LATT in a reducer uses U",
     nested: `${HERE}{ LATT[mlt(U, 4)]{ dot(R, D) } }`, flat: NOISE },
   { label: "a LATT's body in a reducer uses V",
     nested: `${HERE}{ LATT[mlt(C, 4)]{ mlt(R, V) } }`,
     flat: `mlt(LATT[mlt(C, 4)]{ R }, #B)` },
   { label: "a reducer in a LATT uses P",
     nested: `LATT.RECT.LINEAR[C]{ ${HERE}{ mlt(V, add(P, 1)) } }`,
     flat: `mlt(#B, LATT.RECT.LINEAR[C]{ add(P, 1) })` },
   { label: "a reducer in a reducer uses the outer I for its centre, not its own",
     nested: `${HERE}{ #B.SUM.RAD[I, (0.3)]{ add(V, 1) } }`,
     flat: `#B.SUM.RAD[C, (0.3)]{ add(V, 1) }` },
   { label: "three deep",
     nested: `${HERE}{ LATT.RECT.LINEAR[(0, 0)]{ LATT[add(V, P)]{ R } } }`,
     flat: `LATT[#B]{ R }` },
   { label: "LATTs that differ only in their coordinate stay apart",
     nested: `add(LATT[mlt(C, 4)]{ R }, LATT[mlt(C, 9)]{ R })`,
     flat: `add(LATT[mlt(C, 4)]{ mlt(R, 1) }, LATT[mlt(C, 9)]{ add(R, 0) })` },
   { label: "tags go in any order",
     nested: `LATT.LINEAR.CUBE[mlt(C, 4)]{ dot(R, D) }`, flat: `LATT.CUBE.LINEAR[mlt(C, 4)]{ dot(R, D) }`, tolerance: 0 },
   { label: "a blend alone keeps the default geometry",
     nested: `LATT.LINEAR[mlt(C, 4)]{ dot(R, D) }`, flat: `LATT.RECT.LINEAR[mlt(C, 4)]{ dot(R, D) }`, tolerance: 0 },
   { label: "a bare number is a coordinate",
     nested: `LATT.CUBE[0.3]{ mlt(R, D) }`, flat: `LATT.CUBE[(0.3, 0.3, 0.3)]{ mlt(R, D) }` },
];

// dot(R, D) noise with the quintic blend, as LATT computes it (seed 0).
const hash = (x) => {
   x = (x ^ 61) ^ (x >>> 16);
   x = (x + (x << 3)) | 0;
   x ^= x >>> 4;
   x = Math.imul(x, 668265263);
   return (x ^ (x >>> 15)) >>> 0;
};
const random = ([x, y, z], cube, channel) =>
   hash(Math.imul(x, 374761393) ^ Math.imul(y, 668265263) ^ (cube ? Math.imul(z, 2654435761) : 0) ^ Math.imul(channel, 2246822519)) / 4294967295 * 2 - 1;
const noise = (p, cube) => {
   const axes = cube ? [0, 1, 2] : [0, 1];
   const cell = p.map(Math.floor);
   let sum = 0;
   for (let corner = 0; corner < 1 << axes.length; corner++) {
      const step = [corner & 1, (corner >> 1) & 1, corner >> 2];
      const point = cell.map((c, a) => (c + step[a]) | 0);
      let weight = 1, value = 0;
      for (const a of axes) {
         const f = p[a] - cell[a], t = f * f * f * (f * (f * 6 - 15) + 10);
         weight *= step[a] ? t : 1 - t;
         value += random(point, cube, a + 1) * (f - step[a]);
      }
      sum += weight * value;
   }
   return sum;
};

// LINE and TRI at (x, y), from every lattice point near it. The body is
// (dot(R, D), R.y * dot(D, D), D.x - D.y).
const search = (geometry, tag, x, y) => {
   const tri = geometry === "TRI";
   const v = tri ? y * Math.fround(1.1547005383792515) : 0;   // row, and place along it
   const u = tri ? x - v / 2 : x;
   const [i0, j0] = [Math.floor(u), Math.floor(v)];
   const near = [];
   for (let j = tri ? -3 : 0; j <= (tri ? 4 : 0); j++) for (let i = -4; i <= 5; i++) {
      const [a, b] = [u - i0 - i, v - j0 - j];
      const D = tri ? [a + b / 2, b * Math.sqrt(3) / 2] : [a, 0];
      const R = [1, 2].map((c) => random([(i0 + i) | 0, (j0 + j) | 0], false, c));
      near.push({ D, d: Math.hypot(...D), value: [R[0] * D[0] + R[1] * D[1], R[1] * (D[0] ** 2 + D[1] ** 2), D[0] - D[1]] });
   }
   near.sort((a, b) => a.d - b.d);
   const fold = (fn, points) => [0, 1, 2].map((c) => points.map((p) => p.value[c]).reduce(fn));

   if (["MIN", "MAX", "SUM"].includes(tag)) {
      const [c] = near;
      const reach = tri ? 1.8 : 1.1;
      const window = near.filter((p) => Math.hypot(p.D[0] - c.D[0], p.D[1] - c.D[1]) < reach);
      return fold({ MIN: (a, b) => Math.min(a, b), MAX: (a, b) => Math.max(a, b), SUM: (a, b) => a + b }[tag], window);
   }
   // Blend: the nearest points are the corners around (x, y); a weight is the
   // distance to the opposite side.
   const corners = near.slice(0, tri ? 3 : 2);
   const weights = corners.map((p, k) => {
      if (!tri) return corners[1 - k].d;
      const [q, r] = corners.filter((_, m) => m !== k);
      return Math.abs(q.D[0] * r.D[1] - q.D[1] * r.D[0]) / (Math.sqrt(3) / 2);
   }).map((t) => (tag === "LINEAR" ? t : t * t * t * (t * (t * 6 - 15) + 10)));
   const total = weights.reduce((a, b) => a + b, 0);
   return [0, 1, 2].map((c) => corners.reduce((sum, p, k) => sum + p.value[c] * weights[k], 0) / total);
};

const cells = (f) => {
   const out = [];
   for (let z = 0; z < f.depth; z++) for (let y = 0; y < f.height; y++) for (let x = 0; x < f.width; x++) out.push(...f.at(x, y, z));
   return out;
};

export default async function lattice({ check }) {
   const same = async (label, { nested, flat, props = "val_dom = REAL;", dim = "(9, 9)", tolerance = 1e-5 }) => {
      const { fields, rejected } = await runSketch(
         `${B}\n#nested { dim = ${dim}; ${props} run = ${nested}; }\n#flat { dim = ${dim}; ${props} run = ${flat}; }`,
         { ticks: 3, read: ["nested", "flat"] });
      const failed = Object.values(rejected).flat()[0];
      if (failed) return check(false, label, failed);
      const a = cells(fields.nested), b = cells(fields.flat);
      const off = Math.max(...a.map((v, i) => Math.abs(v - b[i])));
      const varies = new Set(b).size > 1;
      check(varies && off <= tolerance, label, varies ? `differs by ${off}` : "the reference is one flat value, so this proves nothing");
   };

   for (const { label, ...c } of SAME) await same(label, c);

   await same("in a volume, a LATT in a reducer uses I", {
      dim: "(5, 5, 4)", nested: `#W.SUM.BOX((0, 0, 0), (0, 0, 0)){ LATT.CUBE[mlt(I, 4)]{ dot(R, D) } }`,
      flat: `LATT.CUBE[mlt(C, 4)]{ dot(R, D) }`,
   });
   await same("in I32, a reducer in a reducer uses the outer V and I", {
      props: "mode = I32;", tolerance: 1e-3,
      nested: `${HERE}{ add(${HERE}{ 0.25 }, #B.SUM.RAD[I, (0.3)]{ mlt(V, 0.1) }) }`,
      flat: `add(0.25, #B.SUM.RAD[C, (0.3)]{ mlt(V, 0.1) })`,
   });

   // GLOBAL and LOCAL agree near the origin, whatever the coordinate is written with.
   for (const coord of [
      "C", "0.7", "mlt(C, 8)", "mlt(8.3, C)", "mlt(C, -8)", "-mlt(C, 5)", "-C", "add(C, 1, C)", "mlt(C, 3, C)", "add(C)",
      "sub(mlt(C, 5), (0.3, 7, 2))", "div(add(C, 1), 0.13)", "div(C, -0.2)", "div(3, add(C, 2))",
      "mlt(add(C, 1), add(C.yxz, -2))", "mlt(add(C, 1), 4).yx", "mlt(add(C, 1), 4).z", "(mlt(C.x, 4), C.y)",
      "(add(mlt(C.x, 6), step), mlt(C.y, 6), mlt(step, 0.01))", "((mlt(C.y, 3)))", "mlt(sin(mlt(C, 3)), 4)",
      "add(mlt(C, 4), LATT[mlt(C, 3)]{ R })", "mlt(#B, 0.7)", "mlt(C, 70000, 0.0001)",
   ]) {
      const latt = (geometry, tag) => `LATT.${tag}.${geometry}[${coord}]{ add(mlt(R, D), mlt(P, 0.01), LATT.LOCAL[(C.x, 0.3)]{ R }) }`;
      const field = (geometry, tag) => `#${geometry}_${tag} { dim = (9, 9); val_dom = REAL; run = ${latt(geometry, tag)}; }`;
      const { fields, rejected } = await runSketch(
         [B, ...GEOMETRIES.flatMap((g) => [field(g, "GLOBAL"), field(g, "LOCAL")])].join("\n"),
         { read: GEOMETRIES.flatMap((g) => [`${g}_GLOBAL`, `${g}_LOCAL`]) });
      for (const g of GEOMETRIES) {
         const failed = rejected[`${g}_GLOBAL`] ?? rejected[`${g}_LOCAL`];
         const [a, b] = failed ? [] : [cells(fields[`${g}_GLOBAL`]), cells(fields[`${g}_LOCAL`])];
         const off = failed ? Infinity : Math.max(...a.map((v, k) => Math.abs(v - b[k])));
         check(off <= 2e-5 && new Set(b).size > 1, `${g}[${coord}]: GLOBAL as LOCAL`, failed ?? `differs by ${off}`);
      }
   }

   // Far away, against the same noise computed here in double precision.
   for (const [geometry, cube] of [["RECT", false], ["CUBE", true]]) {
      for (const [far, scale] of [[0, 8], [1e6, 8], [1e8, 8], [-1e8, 8], [1e8, 2.5]]) {
         const { fields, rejected } = await runSketch(
            `#A { dim = (16, 16); val_dom = REAL; run = LATT.${geometry}[mlt(add(C, (${far}, ${-far}, 0.25)), ${scale})]{ dot(R, D) }; }`, { read: ["A"] });
         const failed = rejected.A;
         let off = failed ? Infinity : 0;
         for (let y = 0; !failed && y < 16; y++) for (let x = 0; x < 16; x++) {
            const c = (i) => (i + 0.5) / 8 - 1;
            const want = noise([(c(x) + far) * scale, (c(y) - far) * scale, 0.25 * scale], cube);
            off = Math.max(off, Math.abs(fields.A.at(x, y)[0] - want));
         }
         check(off < 1e-6, `${geometry} noise ${far * scale} cells out is exact`, failed ?? `differs by ${off}`);
      }
   }

   // MIN, MAX, SUM: every point next to the nearest one, near and far.
   for (const [geometry, cube] of [["RECT", false], ["CUBE", true]]) {
      const reach = cube ? [-1, 0, 1] : [0];
      for (const op of ["MIN", "MAX", "SUM"]) for (const [tag, far] of [["GLOBAL", 0], ["LOCAL", 0], ["GLOBAL", 1e8]]) {
         const { fields, rejected } = await runSketch(
            `#A { dim = (16, 16); val_dom = REAL; run = LATT.${op}.${tag}.${geometry}[mlt(add(C, (${far}, ${-far}, 0.3)), 5)]{ (dot(D, D), mlt(R.x, D.y), dot(R, D)) }; }`, { read: ["A"] });
         const failed = rejected.A;
         let off = failed ? Infinity : 0;
         for (let y = 0; !failed && y < 16; y++) for (let x = 0; x < 16; x++) {
            const p = [((x + 0.5) / 8 - 1 + far) * 5, ((y + 0.5) / 8 - 1 - far) * 5, 5 * Math.fround(0.3)];
            const nearest = p.map((v) => Math.floor(v + 0.5));
            const all = [];
            for (const dz of reach) for (const dy of [-1, 0, 1]) for (const dx of [-1, 0, 1]) {
               const point = [nearest[0] + dx, nearest[1] + dy, nearest[2] + dz];
               const D = [p[0] - point[0], p[1] - point[1], cube ? p[2] - point[2] : 0];
               const R = [1, 2, 3].map((c) => random(point.map((v) => v | 0), cube, c));
               const dot = (a, b) => a[0] * b[0] + a[1] * b[1] + a[2] * b[2];
               all.push([dot(D, D), R[0] * D[1], dot(R, D)]);
            }
            const fold = { MIN: Math.min, MAX: Math.max, SUM: (...v) => v.reduce((a, b) => a + b, 0) }[op];
            const got = fields.A.at(x, y);
            for (const c of [0, 1, 2]) off = Math.max(off, Math.abs(got[c] - fold(...all.map((v) => v[c]))));
         }
         check(off < 2e-5, `${geometry}.${op}.${tag} ${far * 5} cells out`, failed ?? `differs by ${off}`);
      }
   }
   await same("MIN inside a reducer uses V", {
      nested: `${HERE}{ LATT.MIN[mlt(I, 4)]{ mlt(dot(D, D), V, V) } }`, flat: `mlt(LATT.MIN[mlt(C, 4)]{ dot(D, D) }, #B, #B)`,
   });

   // LINE and TRI, against a search over all points nearby.
   for (const geometry of ["LINE", "TRI"]) {
      for (const tag of ["LINEAR", "QUINTIC", "MIN", "MAX", "SUM"]) {
         const cases = [["GLOBAL", 0], ["LOCAL", 0], ["GLOBAL", 1e8], ["GLOBAL", -1e8]];
         const { fields, rejected } = await runSketch(cases.map(([precision, far], k) =>
            `#A${k} { dim = (16, 16); val_dom = REAL; run = LATT.${geometry}.${tag}.${precision}[mlt(add(C, (${far}, ${-far}, 0.3)), 5)]{ (dot(R, D), mlt(R.y, dot(D, D)), sub(D.x, D.y)) }; }`).join("\n"),
         { read: cases.map((_, k) => `A${k}`) });
         for (const [k, [precision, far]] of cases.entries()) {
            const failed = rejected[`A${k}`];
            let off = failed ? Infinity : 0;
            for (let y = 0; !failed && y < 16; y++) for (let x = 0; x < 16; x++) {
               const want = search(geometry, tag, ((x + 0.5) / 8 - 1 + far) * 5, ((y + 0.5) / 8 - 1 - far) * 5);
               const got = fields[`A${k}`].at(x, y);
               for (const c of [0, 1, 2]) off = Math.max(off, Math.abs(got[c] - want[c]));
            }
            check(off < 2e-5, `${geometry}.${tag}.${precision} ${far * 5} cells out`, failed ?? `differs by ${off}`);
         }
      }
   }
   for (const geometry of GEOMETRIES) {
      const lane = { LINE: "x", CUBE: "xyz" }[geometry] ?? "xy";
      await same(`${geometry}: blending P linearly gives the coordinate back`, {
         nested: `LATT.LINEAR.${geometry}[mlt(C, (4, 5, 6))]{ P }.${lane}`, flat: `mlt(C, (4, 5, 6)).${lane}`,
      });
      await same(`${geometry}: weights add up to 1`, { nested: `add(LATT.${geometry}[mlt(C, 4)]{ 1 }, C)`, flat: `add(C, 1)` });
   }

   // The same LATT drawn by a surface and computed by a field.
   for (const [label, expr] of [
      ["a nested LATT", `add(mlt(LATT[mlt(C, 3)]{ LATT[mlt(add(P, C), 0.7)]{ R } }, 0.4), 0.5)`],
      ["MIN on RECT", `mlt(LATT.MIN[mlt(C, 3)]{ len(sub(D, mlt(R, (0.5, 0.5, 0)))) }, 0.7)`],
      ["TRI", `add(mlt(LATT.TRI[mlt(C, 3)]{ dot(R, D) }, 0.6), 0.5)`],
      ["MIN on CUBE", `mlt(LATT.MIN.CUBE[mlt(C, 3)]{ len(sub(D, mlt(R, 0.5))) }, 0.7)`],
   ]) {
      const { fields: f, rejected } = await runSketch(`~s { col = ${expr}; }
^v { ~s; light = (0); fill = (1); }
#img { dim = (9, 9); val_dom = UNIT; run = ^v; }
#ref { dim = (9, 9); val_dom = UNIT; run = ${expr}; }`, {
         ticks: 4, read: ["img", "ref"], until: (g) => g.img && Math.abs(g.img.at(4, 4)[0] - g.ref.at(4, 4)[0]) < 0.02,
      });
      const failed = Object.values(rejected).flat()[0];
      const off = failed ? 1 : Math.max(...cells(f.img).map((v, i) => Math.abs(v - cells(f.ref)[i])));
      check(!failed && off < 1.5 / 255, `${label} is the same in a formation and a field`, failed ?? `differs by ${off}`);
   }
}
