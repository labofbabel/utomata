/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// test-json.mjs: a program and its JSON are the same program, and patch()
// changes what it is asked to and nothing else.

import assert from "node:assert/strict";
import { programToJSON, programFromJSON, patchProgram } from "../../src/index.js";
import { toJSON, fromJSON, patch } from "../../src/core/UtoJSON.js";
import { canonicalizeProgram, hashProgram } from "../../src/core/UtoBlobCodec.js";
import { SKETCHES } from "./fixtures/sketches.mjs";

assert.equal(programToJSON, toJSON);
assert.equal(programFromJSON, fromJSON);
assert.equal(patchProgram, patch);

// --- round trips ------------------------------------------------------------
for (const [name, source] of Object.entries(SKETCHES)) {
  const json = JSON.parse(JSON.stringify(toJSON(source)));
  assert.equal(await hashProgram(fromJSON(json)), await hashProgram(source), `${name}: same hash`);
  assert.deepEqual(toJSON(fromJSON(json)), json, `${name}: stable`);
  assert.deepEqual(toJSON(canonicalizeProgram(source)), json, `${name}: tight source reads the same`);
  assert.equal(patch(source, json.program), source, `${name}: patching in the same values changes nothing`);
}

// --- the shape, frozen --------------------------------------------------------
// Other tools store this. If it must change, raise PROGRAM_JSON_VERSION.
const SOURCE = `// Demo
&k = mlt(C, 2);
$rate = (0.5, 0, 0);

#A {
  dim = (64, 64, 1); // small; {odd} comment
  run = add(#A, &k);
}
~v { col = #A; }
^cam { eye = (0, 0, 2); }
@stop(step == 3) { stop(#A); emit(#A); }
`;
const JSON_V1 = {
  v: 1,
  program: {
    "&k": "mlt(C,2)",
    "$rate": "(0.5,0,0)",
    "#A": { dim: "(64,64,1)", run: "add(#A,&k)" },
    "~v": { col: "#A" },
    "^cam": { eye: "(0,0,2)" },
    "@stop": { when: "step==3", do: "stop(#A);emit(#A);" },
  },
};
assert.deepEqual(toJSON(SOURCE), JSON_V1);
assert.equal(JSON.stringify(toJSON(SOURCE)), JSON.stringify(JSON_V1), "names and properties keep their order");

// A name defined twice: the engine uses the last.
assert.deepEqual(toJSON("&a = 1;\n#B { run = 1; }\n&a = 2;").program, { "&a": "2", "#B": { run: "1" } });
assert.deepEqual(toJSON("&none = ;").program, { "&none": "" });
assert.deepEqual(toJSON("").program, {});

// --- what cannot be represented is reported, with its line ---------------------
for (const [source, message] of [
  ["&a = 1;\n#A { run = 1;", /line 2: .*missing '}'/],
  ["&a = 1;\nhello\n#A { run = 1; }", /line 2: "hello" is not part of a definition/],
  ["&cfg = 1;\n#A {\n  &cfg;\n}", /line 3: "&cfg;" is not part of a definition/],
  ["#A { run = 1 }", /line 1: "run = 1" is not part/],
  ["#A {\n  dim = (4, 4)\n  run = 1;\n}", /line 2: #A\.dim contains "=" \(is a ";" missing\?\)/],
  ["#A { run = add(1, 2; }", /missing a "\)"/],
  ["#A { run = ; }", /#A\.run is empty/],
]) assert.throws(() => toJSON(source), message, source);

const program = (p) => () => fromJSON({ v: 1, program: p });
assert.throws(() => fromJSON("{}"), /expected \{ v, program \}/);
assert.throws(() => fromJSON({ v: 2, program: {} }), /unsupported program JSON version 2/);
assert.throws(program({ A: { run: "1" } }), /"A" is not a name/);
assert.throws(program({ "#A": "1" }), /#A must be an object/);
assert.throws(program({ "&k": 3 }), /&k must be text/);
assert.throws(program({ "#A": { run: null } }), /#A\.run must be text/);
assert.throws(program({ "#A": { run: "1; set = 2" } }), /#A\.run contains/);
assert.throws(program({ "#A": { run: "1 } #B { run = 1" } }), /unmatched "}"/);
assert.throws(program({ "&k": "1; &j" }), /&k contains ";"/);
assert.throws(program({ "@s": { when: "step==1" } }), /needs "when" and "do"/);
assert.throws(program({ "@s": { when: "step==1", do: "", if: "1" } }), /only "when" and "do"/);

// --- patch: the edit, exactly ---------------------------------------------------
const TEXT = `// Demo
&k = 2;      // a macro

// the field
#A {
  dim = (8, 8); // small
  // noise
  set = rand(1);  // seeds
  run = add(#,
     &k);
}

~v { col = #A; }

@stop(step == 3) {
  stop(#A);
}
`;
const edits = [
  [{ "#A": { set: "rand( 2 )" } }, [["rand(1)", "rand( 2 )"]]],
  [{ "#A": { run: "add(#,mlt(C,2))" } }, [["add(#,\n     &k)", "add(#, mlt(C, 2))"]]],
  [{ "#A": { set: null } }, [["  set = rand(1);  // seeds\n", ""]]],
  [{ "#A": { bound: "WRAP" } }, [["     &k);\n", "     &k);\n  bound = WRAP;\n"]]],
  [{ "~v": { pos: "(0,0,1)" } }, [["col = #A; }", "col = #A; pos = (0, 0, 1); }"]]],
  [{ "~v": { col: null, pos: "0" } }, [["col = #A; }", "pos = 0;\n}"], ["~v { ", "~v {\n  "]]],
  [{ "&k": "3" }, [["&k = 2;", "&k = 3;"]]],
  [{ "&k": null }, [["&k = 2;      // a macro\n", ""]]],
  [{ "~v": null }, [["~v { col = #A; }\n\n", ""]]],
  [{ "&m": "1", "&n": "2" }, [["// a macro\n", "// a macro\n&m = 1;\n&n = 2;\n"]]],
  [{ "#B": { dim: "(4,4)" } }, [["&k);\n}\n", "&k);\n}\n\n#B {\n  dim = (4, 4);\n}\n"]]],
  [{ "@stop": { when: "step == 9" } }, [["step == 3", "step == 9"]]],
  [{ "@stop": { do: "stop(#A);emit(#A)" } }, [["  stop(#A);\n", "  stop(#A);\n  emit(#A);\n"]]],
  [{ "~none": null, "#A": { none: null } }, []],
];
for (const [changes, replacements] of edits) {
  const want = replacements.reduce((s, [from, to]) => {
    assert.ok(s.includes(from), from);
    return s.replace(from, () => to);
  }, TEXT);
  const label = JSON.stringify(changes);
  assert.equal(patch(TEXT, changes), want, label);
  assert.equal(patch(want, changes), want, `${label} twice`);
  const crlf = (s) => s.replace(/\n/g, "\r\n");
  assert.equal(patch(crlf(TEXT), changes), crlf(want), `${label} with CRLF`);
}

assert.equal(patch("", { "$u": "(1,2,3)" }), "$u = (1, 2, 3);\n");
assert.equal(patch("// notes", { "@go": { when: "step == 1", do: "run(#A)" } }),
  "// notes\n\n@go(step == 1) {\n   run(#A);\n}\n");
assert.equal(patch("&a = 1;\n&a = 2;\n#B { run = 1; }", { "&a": null }), "#B { run = 1; }", "every definition of a name goes");
assert.equal(patch("&a = 1;\n&a = 2;", { "&a": "3" }), "&a = 1;\n&a = 3;", "the definition in use is the one edited");

// --- full and short property names are one property ----------------------------
{
  const src = "~v { pos = C; }";
  assert.equal(patch(src, { "~v": { position: "D" } }), "~v { pos = D; }", "a change finds it by the full name");
  assert.equal(patch(src, { "~v": { position: null, color: "C" } }).includes("pos"), false, "and so does a removal");
  assert.equal(patch("~v { position = C; }", { "~v": { pos: "D" } }), "~v { position = D; }", "and by the short one");
  const both = "~v { pos = C; col = C; position = D; }";
  assert.deepEqual(toJSON(both).program["~v"], { position: "D", col: "C" }, "both in one block: the last");
  assert.equal(patch(both, { "~v": { pos: "R" } }), "~v { pos = C; col = C; position = R; }", "the one in use is edited");
  assert.deepEqual(toJSON(patch(both, { "~v": { pos: null } })).program["~v"], { col: "C" }, "both are removed");
  assert.throws(() => patch(src, { "~v": { pos: null, position: "D" } }), /"pos" and "position" are the same property/);
  assert.deepEqual(toJSON("~v { iPos = 1; i_pos = 2; }").program["~v"], { iPos: "1", i_pos: "2" }, "an unknown name is its own");
}

assert.throws(() => patch(TEXT, { program: {} }), /"program" is not a name/);
assert.throws(() => patch(TEXT, { "#A": { run: "add(1" } }), /missing a "\)"/);
assert.throws(() => patch(TEXT, { "@stop": { do: null } }), /cannot be removed/);
assert.throws(() => patch(TEXT, { "@new": { when: "step == 1" } }), /needs "when" and "do"/);

// --- many patches: each gives what merging the same change into the JSON gives --
let seed = 7;
const pick = (list) => list[(seed = (seed * 48271) % 2147483647) % list.length];
const merge = (into, changes) => {
  const out = structuredClone(into);
  for (const [key, value] of Object.entries(changes)) {
    if (value === null) delete out[key];
    else if (typeof value === "object") out[key] = merge(out[key] ?? {}, value);
    else out[key] = value;
  }
  return out;
};
for (const source of [SOURCE, TEXT, ...Object.values(SKETCHES)]) {
  const before = toJSON(source).program;
  for (let i = 0; i < 100; i++) {
    const changes = {};
    for (let n = 0; n < 3; n++) {
      const key = pick([...Object.keys(before), "&new", "#new"]);
      if (pick([0, 1, 2, 3]) === 0) changes[key] = null;
      else if ("&$".includes(key[0])) changes[key] = pick(["1", "mlt(C,3)"]);
      else if (key[0] === "@") changes[key] = { do: pick(["stop(#A);", "stop(#A);emit(#A);"]) };
      else changes[key] = { [pick([...Object.keys(before[key] ?? {}), "extra"])]: pick(["(1,2)", "LATT[C]{R}"]) };
    }
    assert.deepEqual(toJSON(patch(source, changes)).program, merge(before, changes), JSON.stringify(changes));
  }
}

console.log("Program JSON: round trips, shape and patches passed");
