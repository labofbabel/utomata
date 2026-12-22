/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/reducers-3d.js — every reducer, every dimension.
//
// Running field 1D / 2D / 3D × source 1D / 2D / 3D / itself × relative or
// absolute × BOX or RAD × sample SOURCE or DEST × bound, with bodies V, U
// and I. Each result is checked cell by cell against a CPU model of the
// rules, which treats x, y and z identically:
//
//   - The window walks the source's grid under SOURCE (reducing over
//     another field) and the running field's grid otherwise, with that
//     grid's bound.
//   - An axis of the walked grid with one cell is one slice; RAD leaves it
//     out of the membership test.
//   - A flat field's z is its layer's centre (unit 0.5).
//   - Under ZERO a read outside the field is 0 on any axis with more than
//     one cell; U and I are still the visited positions.
//
// Sizes differ between running fields and sources so SOURCE and DEST
// really differ. The source's bound differs from the running field's, so a
// reducer that used the wrong one fails.

import { runSketch } from "../harness.js";

export const title = "Reducers, every dimension";

const RUN = { r1: [3, 1, 1], r2: [3, 2, 1], r3: [2, 3, 3] };
const SRC = { s1: [5, 1, 1], s2: [5, 4, 1], s3: [4, 3, 5] };
const BOUNDS = ["WRAP", "CLAMP", "ZERO"];
const NEXT_BOUND = { WRAP: "CLAMP", CLAMP: "ZERO", ZERO: "WRAP" };
const BODIES = ["V", "U", "I"];

// Windows. Values are chosen off cell edges, so float rounding can't decide
// which cells are in.
const WINDOWS = {
   relBOX: { abs: false, shape: "BOX", src: ".SUM((-1,-1,-1),(2,1,1))", lo: [-1, -1, -1], hi: [2, 1, 1] },
   relRAD: { abs: false, shape: "RAD", src: ".SUM.RAD((1.5,1.2,1.3))", r: [1.5, 1.2, 1.3] },
   absBOX: { abs: true, shape: "BOX", src: ".SUM[(-1.37,-0.61,-1.23),(-0.29,0.52,0.66)]",
             lo: [-1.37, -0.61, -1.23], hi: [-0.29, 0.52, 0.66] },
   absRAD: { abs: true, shape: "RAD", src: ".SUM.RAD[(0.13,-0.07,0.21),(0.71,0.83,0.57)]",
             c: [0.13, -0.07, 0.21], r: [0.71, 0.83, 0.57] },
};

const dimsText = ([w, h, d]) => (d > 1 ? `(${w}, ${h}, ${d})` : `(${w}, ${h})`);
const AX = [0, 1, 2];

// ---- CPU model ----------------------------------------------------------

function wrapIndex(t, n, bound) {
   if (bound === "WRAP") return ((t % n) + n) % n;
   if (bound === "CLAMP") return Math.min(n - 1, Math.max(0, t));
   return t; // ZERO: raw; the read decides
}

// C of texel t in a field of size n (SIGNED); a flat field's z is 0.
const coordOf = (t, n) => AX.map((a) => (a === 2 && n[2] === 1 ? 0 : ((t[a] + 0.5) / n[a]) * 2 - 1));

// The guarded read of a source holding C.
function readC(s, n) {
   for (const a of AX) {
      if (n[a] > 1 && (s[a] < 0 || s[a] >= n[a])) return [0, 0, 0];
   }
   return coordOf(AX.map((a) => Math.min(Math.max(s[a], 0), n[a] - 1)), n);
}

/**
 * Expected SUM{body} at running cell `cell`.
 * c: { R, S, self, walkSrc, runBound, srcBound, win, body }
 */
function expect(c, cell) {
   const { R, S, walkSrc, win, body } = c;
   const W = walkSrc ? S : R;                       // walked grid
   const wBound = walkSrc ? c.srcBound : c.runBound;
   const walk3 = W[2] > 1;
   const axes = walk3 ? AX : [0, 1];
   const runUnit = AX.map((a) => (a === 2 && R[2] === 1 ? 0.5 : (cell[a] + 0.5) / R[a]));

   // Positions in the walked grid, as raw (unwrapped) indices per axis.
   const ranges = [];
   if (!win.abs) {
      for (const a of AX) {
         if (!axes.includes(a) || W[a] === 1) { ranges.push([0]); continue; }
         const lo = win.shape === "BOX" ? Math.round(win.lo[a]) : -Math.floor(win.r[a]);
         const hi = win.shape === "BOX" ? Math.round(win.hi[a]) : Math.floor(win.r[a]);
         const r = []; for (let o = lo; o <= hi; o++) r.push(o); ranges.push(r);
      }
   } else {
      for (const a of AX) {
         if (!axes.includes(a)) { ranges.push([0]); continue; }
         const p0 = win.shape === "BOX" ? win.lo[a] : win.c[a] - win.r[a];
         const p1 = win.shape === "BOX" ? win.hi[a] : win.c[a] + win.r[a];
         const k0 = Math.floor((p0 * 0.5 + 0.5) * W[a]);
         const k1 = Math.floor((p1 * 0.5 + 0.5) * W[a]);
         const count = Math.max(0, Math.min(k1 - k0 + 1, W[a]));
         const r = []; for (let k = 0; k < count; k++) r.push(k0 + k); ranges.push(r);
      }
   }

   let sum = [0, 0, 0];
   for (const oz of ranges[2]) for (const oy of ranges[1]) for (const ox of ranges[0]) {
      const o = [ox, oy, oz];

      // Relative RAD: membership on the walked axes, by offset.
      if (!win.abs && win.shape === "RAD") {
         let q = 0;
         for (const a of axes) q += (o[a] * o[a]) / Math.max(win.r[a] * win.r[a], 1e-8);
         if (q > 1) continue;
      }

      // Walked-grid position → source texel s and running-grid position b.
      let s, b;
      if (walkSrc) {
         s = AX.map((a) => {
            if (a === 2 && S[2] === 1) return 0;
            const base = win.abs ? 0 : Math.floor(runUnit[a] * S[a]);
            return wrapIndex(base + o[a], S[a], c.srcBound);
         });
      } else {
         b = AX.map((a) => {
            if (a === 2 && R[2] === 1) return 0;
            const base = win.abs ? 0 : cell[a];
            return wrapIndex(base + o[a], R[a], wBound);
         });
         s = c.self ? b : AX.map((a) => {
            if (a === 2 && S[2] === 1) return 0;
            if (a === 2 && R[2] === 1) return Math.floor(0.5 * S[2]);
            return Math.floor(((b[a] + 0.5) / R[a]) * S[a]);
         });
      }

      const U = coordOf(s, S);
      const I = walkSrc
         ? AX.map((a) => (a === 2 && S[2] === 1 ? 0 : ((s[a] + 0.5) / S[a]) * 2 - 1))
         : coordOf(b, R);

      // Absolute RAD: membership in the running field's frame (I), on the
      // walked axes with more than one cell.
      if (win.abs && win.shape === "RAD") {
         let q = 0;
         for (const a of axes) {
            if (W[a] === 1) continue;
            const d = I[a] - win.c[a];
            q += (d * d) / Math.max(win.r[a] * win.r[a], 1e-8);
         }
         if (q > 1) continue;
      }

      const v = body === "V" ? readC(s, S) : body === "U" ? U : I;
      sum = sum.map((x, i) => x + v[i]);
   }
   return sum;
}

// ---- cases ----------------------------------------------------------------

function cases() {
   const out = [];
   for (const [rk, R] of Object.entries(RUN)) {
      for (const sk of [...Object.keys(SRC), "self"]) {
         const self = sk === "self";
         const S = self ? R : SRC[sk];
         for (const [wk, win] of Object.entries(WINDOWS)) {
            for (const sample of self ? ["SOURCE"] : ["SOURCE", "DEST"]) {
               for (const runBound of BOUNDS) {
                  const srcBound = self ? runBound : NEXT_BOUND[runBound];
                  for (const body of BODIES) {
                     out.push({
                        name: `X_${rk}_${sk}_${wk}_${sample}_${runBound}_${body}`,
                        label: `${rk} over ${self ? "itself" : sk} ${wk} ${sample} ${runBound} {${body}}`,
                        R, S, self, walkSrc: !self && sample === "SOURCE",
                        sample, runBound, srcBound, win, wk, body, sk,
                     });
                  }
               }
            }
         }
      }
   }
   return out;
}

function sketchFor(list) {
   const lines = [];
   for (const [sk, S] of Object.entries(SRC)) {
      for (const bound of BOUNDS) {
         lines.push(`#${sk}_${bound} { dim = ${dimsText(S)}; val_dom = REAL; bound = ${bound}; run = C; }`);
      }
   }
   for (const c of list) {
      const target = c.self ? "#" : `#${c.sk}_${c.srcBound}`;
      const set = c.self ? " set = C;" : "";
      lines.push(`#${c.name} { dim = ${dimsText(c.R)}; val_dom = REAL; bound = ${c.runBound}; sample = ${c.sample};${set} run = ${target}${c.win.src}{${c.body}}; }`);
   }
   return lines.join("\n");
}

const near3 = (a, b) => a.every((v, i) => Math.abs(v - b[i]) <= 1e-3 + 1e-4 * Math.abs(b[i]));

export default async function reducers3d({ check }) {
   const all = cases();
   // A field over itself needs exactly one run tick after set (2 ticks);
   // a field over another needs 3 (see harness notes). One sketch each, per
   // running dims, to keep sketches small.
   for (const rk of Object.keys(RUN)) {
      for (const self of [false, true]) {
         const list = all.filter((c) => c.name.startsWith(`X_${rk}_`) && c.self === self);
         const { fields, rejected } = await runSketch(sketchFor(list), {
            ticks: self ? 2 : 3,
            read: list.map((c) => c.name),
         });
         for (const c of list) {
            if (rejected[c.name]) { check(false, c.label, `rejected: ${rejected[c.name][0].slice(0, 400)}`); continue; }
            const f = fields[c.name];
            let bad = null;
            for (let k = 0; k < c.R[2] && !bad; k++) {
               for (let j = 0; j < c.R[1] && !bad; j++) {
                  for (let i = 0; i < c.R[0] && !bad; i++) {
                     const got = f.at(i, j, k);
                     const want = expect(c, [i, j, k]);
                     if (!near3(got, want)) {
                        bad = `cell (${i},${j},${k}) got ${got.map((v) => +v.toFixed(4))}, want ${want.map((v) => +v.toFixed(4))}`;
                     }
                  }
               }
            }
            check(!bad, c.label, bad ?? "");
         }
      }
   }
}
