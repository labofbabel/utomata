/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/formations.js — formations sample fields like fields do.
//
// A volume #vol (4 × 4 × 5, coord_dom = UNIT) holds its own layer's z in
// every cell: layer k reads (k + 0.5) / 5, so 0.1, 0.3, 0.5, 0.7, 0.9. A
// formation colours itself from #vol, a viewport renders it into a small
// field, and the centre pixel says which layer the formation read.
//
// The rule is the field rule: a
// single-layer formation, like a flat field, sits at its layer's centre, so
// it reads the volume's middle plane; an omitted z is the element's own z;
// an axis with one layer keeps a DEST z offset in that layer.

import { runSketch } from "../harness.js";

export const title = "Formations sample like fields";

const VOL = `#vol { dim = (4, 4, 5); coord_dom = UNIT; val_dom = UNIT; run = z(C); }`;
const VIEW = `^v { light = (0); fill = (1); }
#img { dim = (9, 9); val_dom = UNIT; run = ^v; }`;

const LAYER = (k) => (k + 0.5) / 5;

// Drawn = grey, not the viewport's default background (0.05, 0.05, 0.15),
// which shows until the formation's pipeline is ready. A UNIT formation
// spans [0, 1], a quarter of the view, so its cases read a pixel there.
const drawnAt = ([x, y]) => (f) => f.img && Math.abs(f.img.at(x, y)[2] - f.img.at(x, y)[0]) < 0.05;

const CASES = [
   { label: "bare #vol on a surface reads the middle plane",
     form: `~s { col = #vol; }`, want: LAYER(2) },
   { label: "absolute #vol[x, y] with z omitted reads the middle plane",
     form: `~s { col = #vol[C.x, C.y]; }`, want: LAYER(2) },
   { label: "absolute #vol[C] (UNIT C) reads the middle plane",
     form: `~s { coord_dom = UNIT; col = #vol[C]; }`, want: LAYER(2), px: [6, 6] },
   { label: "relative #vol(0, 0, 1), SOURCE, steps one layer up from the middle",
     form: `~s { col = #vol(0, 0, 1); }`, want: LAYER(3) },
   { label: "relative #vol(0, 0, 1), DEST, stays in a single-layer surface's layer",
     form: `~s { sample = DEST; col = #vol(0, 0, 1); }`, want: LAYER(2) },
   { label: "C.z of a single-layer surface (UNIT) is its layer centre",
     form: `~s { coord_dom = UNIT; col = z(C); }`, want: 0.5, px: [6, 6] },
   { label: "LATT.RECT on a surface ignores the coordinate's z",
     form: `~s { col = LATT.RECT[(C.x, C.y, 50)]{ add(D.z, 0.5) }; }`, want: 0.5 },
   { label: "a flat instance lattice reads the middle plane",
     form: `~i { type = INSTANCE; dim = (1, 1, 1); col = #vol; }`, want: LAYER(2) },
];

export default async function formations({ check }) {
   // The field rule, for reference: a flat field reading the volume bare.
   {
      const { fields, rejected } = await runSketch(`${VOL}\n#f { dim = (1, 1); val_dom = UNIT; run = #vol; }`, {
         ticks: 3, read: ["f"],
      });
      const got = rejected.f ? null : fields.f.at(0, 0)[2];
      check(got != null && Math.abs(got - LAYER(2)) < 1e-4,
         "reference: a flat field reads the volume's middle plane",
         rejected.f ? `rejected: ${rejected.f[0]}` : `got ${got}, want ${LAYER(2)}`);
   }

   // RECT is a 2D lattice: the coordinate's z never reaches D. CUBE keeps it.
   {
      const field = (name, dim, geometry, z) =>
         `#${name} { dim = ${dim}; val_dom = REAL; run = LATT.${geometry}[(mlt(C.x, 4), mlt(C.y, 4), ${z})]{ (dot(R, D), D.z, 0) }; }`;
      const { fields: f, rejected } = await runSketch([
         field("flat", "(8, 8)", "RECT", 0), field("deep", "(8, 8)", "RECT", 50),
         field("volume", "(8, 8, 4)", "RECT", "C.z"), field("cube", "(8, 8)", "CUBE", 0.5),
      ].join("\n"), { ticks: 2, read: ["flat", "deep", "volume", "cube"] });
      const failed = Object.values(rejected).flat()[0];
      const every = (test) => !failed && Array.from({ length: 64 }, (_, i) => [i % 8, i >> 3]).every(([x, y]) => test(x, y));
      check(every((x, y) => f.deep.at(x, y).join() === f.flat.at(x, y).join() && f.deep.at(x, y)[1] === 0),
         "LATT.RECT ignores the coordinate's z", failed);
      check(every((x, y) => [0, 1, 2, 3].every((z) => f.volume.at(x, y, z).join() === f.volume.at(x, y, 0).join())),
         "LATT.RECT in a volume is the same on every layer", failed);
      check(every((x, y) => f.cube.at(x, y)[1] !== undefined) && f.cube.at(1, 1)[0] !== f.flat.at(1, 1)[0],
         "LATT.CUBE still uses z", failed);
   }

   // A surface's dim is (x, y), as in a field: these need 16 divisions along
   // one axis and one along the other, or their curve is a straight line.
   {
      const wave = "mlt(0.6, sin(mlt(4, ";
      const along = {
         x: `displace = (C.x, add(mlt(C.y, 0.3), ${wave}C.x)))), 0);`,
         y: `displace = (add(mlt(C.x, 0.3), ${wave}C.y)))), C.y, 0);`,
      };
      const cells = "#A { dim = (4, 2); value_domain = REAL; set = rand(1, 2, 3); }";
      const pairs = [
         ["dim = (16, 1) divides a surface along x", `~s { dim = (16, 1); ${along.x} }`, `~s { dim = (16, 16); ${along.x} }`],
         ["dim = (1, 16) divides a surface along y", `~s { dim = (1, 16); ${along.y} }`, `~s { dim = (16, 16); ${along.y} }`],
         ["sample = DEST steps one division along x", `${cells}\n~s { dim = (4, 2); sample = DEST; color = #A(1, 0); }`, `${cells}\n~s { dim = (4, 2); color = #A(1, 0); }`],
         ["sample = DEST steps one division along y", `${cells}\n~s { dim = (4, 2); sample = DEST; color = #A(0, 1); }`, `${cells}\n~s { dim = (4, 2); color = #A(0, 1); }`],
         ["i_texture on one quad is the field on a surface", `${cells}\n~s { i_texture = #A; }`, `${cells}\n~s { color = #A; }`],
         ["i_texture is multiplied by color", `${cells}\n~s { i_texture = #A; color = (1, 0.5, 0.2); }`, `${cells}\n~s { color = mlt(#A, (1, 0.5, 0.2)); }`],
         ["i_texture with filter = INTERP", `${cells}\n~s { i_texture = #A; filter = INTERP; }`, `${cells}\n~s { color = #A; filter = INTERP; }`],
         ["i_texture of an I32 field, one channel", `${cells.replace("REAL", "UNIT; mode = I32")}\n~s { i_texture = #A.y; }`, `${cells.replace("REAL", "UNIT; mode = I32")}\n~s { color = #A.y; }`],
         ["i_texture: each instance shows the whole field", `${cells}\n~s { dim = (2, 2); i_texture = #A; }`,
            `${cells}\n~s { color = #A[sub(mlt(frc(add(C, 1)), 2), 1)]; }`],
         ["i_texture on a cube, from the front", `${cells}\n~s { shape = CUBE; i_texture = #A; } ^o { position = (0, 0, 3); projection = (0.1, 9, 0); light = 0; fill = 1; background = (0, 0, 1); }`,
            `${cells}\n~s { color = #A; } ^o { position = (0, 0, 3); projection = (0.1, 9, 0); light = 0; fill = 1; background = (0, 0, 1); }`, "^o"],
         ["i_texture of a volume: a layer for each instance", `#V { dim = (4, 4, 4); value_domain = REAL; set = rand(1, 2, 3); }\n~s { dim = (2, 2); i_texture = #V; }`,
            `#V { dim = (4, 4, 4); value_domain = REAL; set = rand(1, 2, 3); }
             ~s { color = #V[(sub(mlt(frc(add(C, 1)), 2), 1).x, sub(mlt(frc(add(C, 1)), 2), 1).y, add(-0.75, mlt(0.5, add(stp(0, C.x), mlt(2, stp(0, C.y))).x)))]; }`],
      ];
      const view = "^v { light = 0; fill = 1; background = (0, 0, 1); }\n#img { dim = (48, 48); value_domain = UNIT; run = ^v; }";
      const draw = async (source, shown = "^v") => {
         const all = (img) => Array.from({ length: 48 * 48 }, (_, i) => img.at(i % 48, Math.floor(i / 48)).map((v) => Math.round(v * 255)).join());
         const { fields, rejected } = await runSketch(`${source}\n${view.replace("run = ^v", `run = ${shown}`)}`, {
            ticks: 4, read: ["img"], until: (f) => f.img && all(f.img).some((p) => p !== "0,0,255"),
         });
         if (rejected.img || rejected.s) throw new Error((rejected.img ?? rejected.s)[0]);
         return all(fields.img);
      };
      for (const [label, a, b, shown] of pairs) {
         try {
            const [got, want] = [await draw(a, shown), await draw(b, shown)];
            const wrong = got.filter((p, i) => p !== want[i]).length;
            // The diagonals of the quads differ, so a pixel on the edge may too.
            check(want.some((p) => p !== "0,0,255") && wrong <= 12, label, `${wrong} pixels differ`);
         } catch (err) {
            check(false, label, String(err?.message ?? err).slice(0, 400));
         }
      }
   }

   for (const c of CASES) {
      const px = c.px ?? [4, 4];
      let got = null, detail = "";
      try {
         const { fields, rejected } = await runSketch(`${VOL}\n${c.form}\n${VIEW}`, {
            ticks: 4, read: ["img"], until: drawnAt(px),
         });
         if (rejected.img) detail = `rejected: ${rejected.img[0]}`;
         else got = fields.img.at(...px);
      } catch (err) {
         detail = String(err?.message ?? err).slice(0, 400);
      }
      // 8-bit render target: allow one step.
      const ok = got && got.every((v) => Math.abs(v - c.want) < 1.5 / 255);
      check(ok, c.label, detail || `pixel (${px}) ${got?.map((v) => +v.toFixed(3))}, want ${c.want}`);
   }
}
