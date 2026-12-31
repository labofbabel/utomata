/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/edges.js: i_position = arr(a, b) stretches an instance from
// a to b. The picture of a viewport is compared with the rectangle between the
// two points, worked out here, and with the same instance placed by hand.

import { Utomata } from "../../../src/index.js";
import { gpuDevice, runSketch, problems } from "../harness.js";

export const title = "Edges: i_position = arr(a, b)";

const W = 64;
const PIXEL = 2 / W;
const at = (i) => (i + 0.5) * PIXEL - 1;

const scene = (edges, view = "light = 0; fill = 1;") => `${edges}
#S { dim = (${W}, ${W}); value_domain = REAL; run = ^cam; }
^cam { background = 0; projection = (0.1, 9, 0); ${view} }`;

const vec = (v) => `(${v.map((n) => n.toFixed(4)).join(", ")})`;

/** How far a point is outside the rectangle around a-b; negative inside. */
function outside([x, y], [ax, ay], [bx, by], width, reach = 1) {
   const dx = bx - ax, dy = by - ay, length = Math.hypot(dx, dy);
   const px = x - (ax + bx) / 2, py = y - (ay + by) / 2;
   const along = Math.abs(px * dx + py * dy) / length, across = Math.abs(px * dy - py * dx) / length;
   return Math.max(along - (length * reach) / 2, across - width / 2);
}

/** Compare the picture with a list of [a, b] rectangles; null when it fits. */
function misfit(img, edges, width, reach) {
   let inside = 0;
   for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) {
      const d = Math.min(1e9, ...edges.map(([a, b]) => outside([at(i), at(j)], a, b, width, reach)));
      if (Math.abs(d) < PIXEL) continue;   // on the border
      const lit = img.at(i, j)[0] > 0.5;
      if (d < 0) inside++;
      if (lit !== d < 0) return `pixel (${i}, ${j}) is ${lit ? "drawn" : "empty"}, ${Math.abs(d).toFixed(3)} ${d < 0 ? "inside" : "outside"}`;
   }
   return edges.length && !inside ? "the test looked at nothing" : null;
}

export default async function edges({ check }) {
   const draw = async (label, text, test, view, ticks = 5) => {
      const { fields, rejected } = await runSketch(scene(text, view), { ticks, read: ["S"] });
      const failed = Object.values(rejected).flat()[0];
      const bad = failed ? `rejected: ${failed}` : test(fields.S);
      check(!bad, label, bad ?? "");
      return fields.S;
   };

   // ---- one edge, in all directions, for all shapes that fill their width ----
   const WAYS = [
      [[-0.6, -0.3, 0], [0.5, 0.7, 0]], [[0.5, 0.7, 0], [-0.6, -0.3, 0]], [[-0.8, 0, 0], [0.8, 0, 0]], [[0.8, 0.1, 0], [-0.7, 0.1, 0]],
      [[0, -0.8, 0], [0, 0.6, 0]], [[0.2, 0.8, 0], [0.2, -0.6, 0]], [[-0.5, 0.5, 0.4], [0.6, -0.4, -0.3]], [[0.7, 0.2, -0.5], [0.1, 0.4, 0.5]],
   ];
   for (const shape of ["QUAD", "CUBE"]) {
      for (const [a, b] of WAYS.slice(0, shape === "QUAD" ? 8 : 6)) {
         await draw(`${shape} from ${vec(a)} to ${vec(b)}`,
            `~e { dim = 1; shape = ${shape}; i_position = arr(${vec(a)}, ${vec(b)}); i_scale = (0.1, 1, 0.1); }`,
            (img) => misfit(img, [[a, b]], 0.2));
      }
   }
   const [a, b] = WAYS[0], one = (props, dim = "1") => `~e { dim = ${dim}; ${props} }`;
   const edge = `i_position = arr(${vec(a)}, ${vec(b)});`;
   for (const shape of ["CONE", "ICO", "SPHERE"]) {
      await draw(`${shape} reaches both points and no further`, one(`shape = ${shape}; ${edge} i_scale = (0.15, 1, 0.15);`), (img) => {
         let far = 0;
         for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) {
            if (img.at(i, j)[0] < 0.5) continue;
            const p = [at(i), at(j)];
            if (outside(p, a, b, 0.3) > PIXEL) return `pixel (${i}, ${j}) is outside`;
            far = Math.max(far, Math.abs((p[0] - (a[0] + b[0]) / 2) * (b[0] - a[0]) + (p[1] - (a[1] + b[1]) / 2) * (b[1] - a[1])) / Math.hypot(b[0] - a[0], b[1] - a[1]));
         }
         const half = Math.hypot(b[0] - a[0], b[1] - a[1]) / 2;
         return far > half - 3 * PIXEL ? null : `reaches ${far.toFixed(3)} of ${half.toFixed(3)}`;
      });
   }

   // ---- the length does not depend on dim or coord_dom, the width is a cell's -
   await draw("dim = (8, 3): the length is the same, the width an eighth", one(`${edge} i_scale = (0.8, 1, 1);`, "(8, 3)"), (img) => misfit(img, [[a, b]], 0.2));
   await draw("coord_dom = UNIT", one(`coord_dom = UNIT; ${edge} i_scale = (0.2, 1, 1);`), (img) => misfit(img, [[a, b]], 0.2));
   await draw("i_scale.y = 0.5 is half the way, in the middle", one(`${edge} i_scale = (0.1, 0.5, 1);`), (img) => misfit(img, [[a, b]], 0.2, 0.5));
   await draw("a macro", `&edge = arr(&here, &there); &here = ${vec(a)}; &there = ${vec(b)};\n${one("i_position = &edge; i_scale = (0.1, 1, 1);")}`, (img) => misfit(img, [[a, b]], 0.2));
   await draw("one number for a point", one("i_position = arr(0, 0.5); i_scale = (0.1, 1, 1);"), (img) => misfit(img, [[[0, 0], [0.5, 0.5]]], 0.2));
   await draw("the formation's own transform comes after", one(`position = (0.2, -0.1, 0); scale = 0.5; ${edge} i_scale = (0.2, 1, 1);`),
      (img) => misfit(img, [[a, b].map((p) => [p[0] / 2 + 0.2, p[1] / 2 - 0.1])], 0.2));
   for (const z of [1, -1]) {
      await draw(`straight ${z > 0 ? "to the front" : "to the back"}, seen from the side`,
         one(`shape = CUBE; rotation_unit = SIGNED; rotation = (0, 0.5, 0); i_position = arr((0, 0.3, ${-0.6 * z}), (0, 0.3, ${0.5 * z})); i_scale = (0.1, 1, 0.1);`),
         (img) => misfit(img, [[[-0.6 * z, 0.3], [0.5 * z, 0.3]]], 0.2));
   }

   // ---- nothing to draw ------------------------------------------------------
   await draw("twice the same point draws nothing", one(`shape = CUBE; i_position = arr(${vec(a)}, ${vec(a)});`), (img) => misfit(img, [], 0));

   // ---- one edge per instance, from fields ------------------------------------
   {
      const text = `#from { dim = 7; value_domain = REAL; set = mlt(0.9, srand(1)); run = #; }
#to { dim = 7; value_domain = REAL; set = mlt(0.9, srand(2)); run = #; }
~e { dim = 7; i_position = arr(#from[C.x], #to[C.x]); i_scale = (0.6, 1, 1); }`;
      const { fields, rejected } = await runSketch(scene(text), { ticks: 5, read: ["S", "from", "to"] });
      const failed = Object.values(rejected).flat()[0];
      // The points differ in depth too: from the front an edge keeps its width.
      const list = failed ? [] : Array.from({ length: 7 }, (_, k) => [fields.from.at(k, 0), fields.to.at(k, 0)]);
      const bad = failed ?? misfit(fields.S, list, 1.2 / 7);
      check(!bad, "seven edges between the cells of two fields", bad ?? "");
   }

   // ---- light: the same picture as an instance placed by hand ------------------
   {
      const view = "fill = 0.1; light = (0.9, 0.6, 0.3); light_direction = (1, -2, -1); position = (0.7, 0.9, 2);";
      const SAME = [
         ["upwards", "i_position = arr((0.1, -0.5, 0), (0.1, 0.7, 0)); i_scale = (0.2, 1, 0.1);", "i_position = (0.1, 0.1, 0); i_scale = (0.2, 0.6, 0.1);"],
         ["to the right", "i_position = arr((-0.5, 0, 0), (0.7, 0, 0)); i_scale = (0.2, 1, 0.1);", "i_position = (0.1, 0, 0); i_scale = (0.2, 0.6, 0.1); i_rotation = (0, 0, -0.5);"],
         ["rolled by i_rotation", "i_position = arr((0, -0.5, 0), (0, 0.7, 0)); i_scale = (0.2, 1, 0.1); i_rotation = (0, 0.2, 0);", "i_position = (0, 0.1, 0); i_scale = (0.2, 0.6, 0.1); i_rotation = (0, 0.2, 0);"],
         ["with a pivot", "i_position = arr((0, -0.5, 0), (0, 0.7, 0)); i_scale = (0.2, 1, 0.1); i_pivot = (0.5, 0, 0);", "i_position = (0, 0.1, 0); i_scale = (0.2, 0.6, 0.1); i_pivot = (0.5, 0, 0);"],
      ];
      for (const [label, edge, hand] of SAME) {
         const pictures = [];
         for (const props of [edge, hand]) {
            const { fields, rejected } = await runSketch(scene(one(`shape = CUBE; rotation_unit = SIGNED; ${props}`), view), { ticks: 5, read: ["S"] });
            const failed = Object.values(rejected).flat()[0];
            if (failed) { check(false, `lit, ${label}`, `rejected: ${failed}`); break; }
            pictures.push(fields.S);
         }
         if (pictures.length < 2) continue;
         let off = 0, lit = 0;
         for (let j = 0; j < W; j++) for (let i = 0; i < W; i++) {
            const [p, q] = pictures.map((f) => f.at(i, j));
            if (q[0] > 0) lit++;
            if (p.some((v, c) => Math.abs(v - q[c]) > 2 / 255)) off++;
         }
         check(lit > 100 && off <= 6, `lit, ${label}: as placed by hand`, `${off} of ${lit} pixels differ`);
      }
   }

   // ---- mistakes, and changing a running sketch -------------------------------
   {
      const u = new Utomata({ device: await gpuDevice() });
      await u.init();
      const codes = (text) => problems(u.compile(text)).map((e) => e.code).join() || "none";
      for (const [text, want] of [
         ["~e { i_position = arr(1); }", "WRONG_ARGUMENT_COUNT"],
         ["~e { i_position = arr(0, 1, 2); }", "WRONG_ARGUMENT_COUNT"],
         ["~e { i_position = arr(0, 1, 2, 3); }", "WRONG_ARGUMENT_COUNT"],
         ["~e { i_position = add(arr(0, 1), 1); }", "MISPLACED_ARR"],
         ["~e { i_position = arr(0, 1).x; }", "MISPLACED_ARR"],
         ["~e { i_position = arr(0, arr(0, 1)); }", "MISPLACED_ARR"],
         ["~e { position = arr(0, 1); }", "MISPLACED_ARR"],
         ["~e { i_scale = arr(0, 1); }", "MISPLACED_ARR"],
         ["#A { set = arr(0, 1); }", "MISPLACED_ARR"],
         ["~e { i_position = mat(0, 1); }", "UNKNOWN_FUNCTION"],
      ]) check(codes(text) === want, text, `got ${codes(text)}, want ${want}`);
      check(codes("~e { i_position = arr(0, 1); }") === "none", "two points are fine");
      u.destroy();
   }
}
