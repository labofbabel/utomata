/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// tests/gpu/suites/repeats.js: a macro that holds others many times. Shaders write
// a repeat once; the values must be those of the same calculation spread over
// fields, where nothing repeats.

import { runSketch } from "../harness.js";

export const title = "Repeats: large macros, in every place an expression can stand";

const LEVELS = 9;   // 2 to the 9th copies of the first macro
const up = (x) => `add(mlt(${x}, 0.6), mlt(sin(${x}), 0.4))`;
const macros = (first) => `&m0 = ${first};\n${Array.from({ length: LEVELS }, (_, i) => `&m${i + 1} = ${up(`&m${i}`)};`).join("\n")}\n&m = &m${LEVELS};\n`;

/** The same as &m, a field for every level. */
const spread = (name, first, props) => Array.from({ length: LEVELS + 1 }, (_, i) =>
   `#${name}${i === LEVELS ? "" : i} { ${props} run = ${i ? up(`#${name}${i - 1}`) : first}; }`).join("\n");

const SEEN = `^v { position = (0, 0, 2); projection = (0.1, 9, 0); background = 0; light = 0; fill = 1; }`;

// [label, the rule with &m, the rule with #m, properties, what else is there]
const CASES = [
   ["run", "&m", "#m"],
   ["set", "&m", "#m", "", "", "set"],
   ["an offset", "#src(mlt(&m, 9))", "#src(mlt(#m, 9))"],
   ["a place", "#src[&m]", "#src[#m]"],
   ["a pick", "pick(idx(C).x, &m, mlt(&m, #src.AVG((-1, -1), (1, 1))), C)", "pick(idx(C).x, #m, mlt(#m, #src.AVG((-1, -1), (1, 1))), C)"],
   ["the body of a reducer", "#src.SUM((-1, -1), (1, 1)){ mlt(V, &m, 0.1) }", "#src.SUM((-1, -1), (1, 1)){ mlt(V, #m, 0.1) }"],
   ["the offsets of a reducer", "#src.AVG(mlt(&m, -3), add(1, mlt(&m, 2)))", "#src.AVG(mlt(#m, -3), add(1, mlt(#m, 2)))"],
   ["the region of a reducer", "#src.AVG[sub(C, &m), add(C, &m)]", "#src.AVG[sub(C, #m), add(C, #m)]"],
   ["a round reducer", "#src.AVG.RAD(add(1, &m))", "#src.AVG.RAD(add(1, #m))"],
   ["a round region", "#src.AVG.RAD[mlt(&m, 0.3), add(0.4, &m)]", "#src.AVG.RAD[mlt(#m, 0.3), add(0.4, #m)]"],
   ["inside two reducers", "#src.SUM((-1, 0), (1, 0)){ mlt(0.1, V, #src.MAX((0, -1), (0, 1)){ mlt(V, &m) }) }",
      "#src.SUM((-1, 0), (1, 0)){ mlt(0.1, V, #src.MAX((0, -1), (0, 1)){ mlt(V, #m) }) }"],
   ["the coordinate of a LATT", "LATT[mlt(&m, 4)]{ R }", "LATT[mlt(#m, 4)]{ R }"],
   ["the body of a LATT", "LATT[mlt(C, 3)]{ mlt(R, &m) }", "LATT[mlt(C, 3)]{ mlt(R, #m) }"],
];

export default async function repeats({ check }) {
   for (const [kind, props, dims] of [
      ["2D", "dim = (9, 7); value_domain = REAL;", [9, 7, 1]],
      ["3D", "dim = (9, 7, 3); value_domain = REAL;", [9, 7, 3]],
      ["I32", "dim = (9, 7); mode = I32; value_domain = SIGNED;", [9, 7, 1]],
      ["DEST, ZERO", "dim = (9, 7); value_domain = REAL; sample = DEST; bound = ZERO;", [9, 7, 1]],
   ]) {
      const cases = CASES.filter(([, rule]) => kind !== "I32" || !rule.includes("LATT"));
      const first = "add(mlt(C, 0.6), 0.3)";   // within -1..1, which I32 can store
      const lines = [macros(first), spread("m", first, props), `#src { ${props} set = mlt(0.8, srand(4)); run = #; }`];
      cases.forEach(([, a, b], i) => lines.push(`#a${i} { ${props} ${CASES[i][5] === "set" ? `set = ${a}; run = #;` : `run = ${a};`} }`, `#b${i} { ${props} run = ${b}; }`));
      const { fields, rejected } = await runSketch(lines.join("\n"), { ticks: LEVELS + 4, read: cases.flatMap((_, i) => [`a${i}`, `b${i}`]) });
      cases.forEach(([label], i) => {
         const refused = rejected[`a${i}`] ?? rejected[`b${i}`];
         if (refused) { check(false, `${kind}: ${label}`, `rejected: ${refused[0]}`); return; }
         let bad = null;
         const values = new Set();
         for (let z = 0; z < dims[2]; z++) for (let y = 0; y < dims[1]; y++) for (let x = 0; x < dims[0]; x++) {
            const a = fields[`a${i}`].at(x, y, z), b = fields[`b${i}`].at(x, y, z);
            values.add(a[0].toFixed(3));
            if (!bad && a.some((v, c) => !(Math.abs(v - b[c]) < 2e-3))) bad = `cell (${x}, ${y}, ${z}) got ${a.map((v) => v.toFixed(4))}, want ${b.map((v) => v.toFixed(4))}`;
         }
         check(!bad && values.size > 3, `${kind}: ${label}`, bad ?? `only ${values.size} different values`);
      });
   }

   // ---- formations and viewports: the same picture ----------------------------
   const first = "add(mlt(C, 2.5), 0.3)";
   const grid = "dim = (12, 12); value_domain = REAL;";
   const scene = (form) => `${macros(first)}${spread("m", first, grid)}
${form}\n#S { dim = (48, 48); value_domain = REAL; run = ^v; }\n${SEEN}`;
   for (const [label, form] of [
      ["surface, color", (m) => `~s { dim = (12, 12); color = ${m}; }`],
      ["surface, displace", (m) => `~s { dim = (12, 12); displace = (C.x, C.y, 0); color = add(0.5, mlt(0.5, ${m})); shade = SMOOTH; }`],
      ["instances, every property", (m) => `~s { dim = (12, 12); shape = CUBE; i_position = (C.x, C.y, mlt(0.1, ${m}.x)); i_scale = add(0.5, mlt(0.4, ${m})); i_rotation = mlt(${m}, 0.5); color = add(0.5, mlt(0.5, ${m})); }`],
      ["edges", (m) => `~s { dim = (12, 12); i_position = arr(C, add(C, mlt(0.3, ${m}))); i_scale = (0.2, 1, 1); color = add(0.5, mlt(0.5, ${m})); }`],
      ["LATT in a formation", (m) => `~s { dim = (12, 12); shape = QUAD; i_scale = 0.9; color = LATT[mlt(C, 3)]{ mlt(R, ${m}) }; }`],
   ]) {
      const pictures = [];
      for (const m of ["&m", "#m"]) {
         const { fields, rejected } = await runSketch(scene(form(m)), { ticks: LEVELS + 6, read: ["S"] });
         const refused = Object.values(rejected).flat()[0];
         if (refused) { check(false, label, `rejected: ${refused}`); break; }
         pictures.push(fields.S);
      }
      if (pictures.length < 2) continue;
      let off = 0, seen = new Set();
      for (let y = 0; y < 48; y++) for (let x = 0; x < 48; x++) {
         const [a, b] = pictures.map((f) => f.at(x, y));
         seen.add(a.map((v) => v.toFixed(2)).join());
         if (a.some((v, c) => Math.abs(v - b[c]) > 3 / 255)) off++;
      }
      // A surface reads #m by cell and works out &m by pixel, so only cells' own
      // properties can be compared closely.
      const loose = label === "surface, color" || label === "surface, displace";
      check(seen.size > 8 && (loose || off <= 12), `${label}: drawn`, `${off} pixels differ, ${seen.size} colours`);
   }
   {
      const constant = `&m0 = 0.7;\n${Array.from({ length: LEVELS }, (_, i) => `&m${i + 1} = ${up(`&m${i}`)};`).join("\n")}\n`;
      let want = 0.7;
      for (let i = 0; i < LEVELS; i++) want = want * 0.6 + Math.sin(want) * 0.4;
      const { fields, rejected } = await runSketch(`${constant}#S { dim = (4, 4); value_domain = REAL; run = ^v; }\n^v { background = add(&m${LEVELS}, 0); position = (0, 0, add(2, &m${LEVELS})); }`, { ticks: 5, read: ["S"] });
      const refused = Object.values(rejected).flat()[0];
      const got = refused ? null : fields.S.at(1, 1)[0];
      check(got !== null && Math.abs(got - want) < 2 / 255, "a viewport's background", refused ?? `got ${got}, want ${want}`);
   }
}
