/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { propAcceptedNames, resolvePropName } from "../../src/lang/lexiconQueries.js";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";
import { UtoSourceError } from "../../src/compiler/UtoSourceError.js";

function compile(source) {
  return new UtoCompiler().compileUtoProgram(source, null);
}

{
  const result = compile(`#A {
  dim = (2, 2, 1);
  run = add(1,);
}
`);
  const err = result.errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.entityKind, "field");
  assert.equal(err.name, "A");
  assert.equal(err.propName, "run");
  assert.equal(err.sourcePath, "field:A.run");
  assert.equal(err.blockId, "field:A_0");
  assert.equal(err.propertyId, "field:A_0:prop:run_0");
  assert.equal(typeof err.from, "number");
  assert.equal(typeof err.to, "number");
}

{
  const err = compile(`#A {
  dim = (x, 2, 1);
  run = vec(0);
}
`).errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.entityKind, "field");
  assert.equal(err.name, "A");
  assert.equal(err.propName, "dim");
  assert.equal(err.sourcePath, "field:A.dim");
  assert.equal(err.propertyId, "field:A_0:prop:dim_0");
}

{
  const err = compile(`#A {
  dim = (2, 2, 1);
  run = nope(1);
}
`).errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.stage, "function-check");
  assert.equal(err.code, "UNKNOWN_FUNCTION");
  assert.equal(err.name, "A");
  assert.equal(err.propName, "run");
  assert.equal(err.sourcePath, "field:A.run");
  assert.equal(err.extra.function, "nope");
  assert.equal(typeof err.from, "number");
  assert.equal(typeof err.to, "number");
}

{
  const err = compile(`$u = (x, 1, 2);
`).errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.entityKind, "uniform");
  assert.equal(err.name, "u");
  assert.equal(err.propName, "value");
  assert.equal(err.sourcePath, "uniform:u.value");
  assert.equal(err.blockId, "uniform:u_0");
  assert.equal(err.propertyId, "uniform:u_0:prop:value_0");
}

{
  const result = compile(`$u = (0, 1, 2);
`);
  assert.equal(result.errors.length, 0);
  assert.deepEqual(result.compiledProgram.uniforms.u.value, [0, 1, 2]);
}

{
  const result = compile(`$u = (7, 8);
`);
  assert.equal(result.errors.length, 0);
  assert.deepEqual(result.compiledProgram.uniforms.u.value, [7, 8, 8]);
}

{
  const err = compile(`$u = vec(0, 1, 2);
`).errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.entityKind, "uniform");
  assert.equal(err.name, "u");
  assert.equal(err.propName, "value");
}

{
  const err = compile(`#A {
  dim = (2, 2, 1);
  run = &missing;
}
`).errors[0];
  assert.ok(err instanceof UtoSourceError);
  assert.equal(err.stage, "resolve");
  assert.equal(err.code, "UNKNOWN_MACRO");
  assert.equal(err.propName, "run");
  assert.equal(err.sourcePath, "field:A.run");
  assert.equal(err.extra.macro, "missing");
}

// ---------------------------------------------------------------------------
// Strict lexicon gate: only declared DSL spellings are authorable. Internal
// names, wrong-entity props, and legacy aliases must be rejected at parse.
// ---------------------------------------------------------------------------
function errorCodes(source) {
  return (compile(source).errors || []).map((e) => e.code);
}
function compiles(source) {
  return (compile(source).errors || []).length === 0;
}

// Internal names rejected.
{
  const errs = compile(`~A { iPos = C; rotationUnit = TAU; primitive = CUBE; }`).errors || [];
  assert.equal(errs.length, 3, "all three internal names rejected");
  assert.ok(errs.every((e) => e.code === "UNKNOWN_PROPERTY"), "rejected as UNKNOWN_PROPERTY");
  assert.equal(errs[0].entityKind, "formation");
  assert.equal(errs[0].name, "A");
}

// Full and short names give the same program, and messages use the source's.
{
  const program = (source) => {
    const { compiledProgram, errors } = compile(source);
    assert.deepEqual(errors, [], source);
    return JSON.stringify(compiledProgram, (k, v) => (/^(source|start|end|from|to|range|loc)/.test(k) ? undefined : v));
  };
  const values = {
    "#": { value_domain: "SIGNED", coord_domain: "UNIT" },
    "~": {
      color: "C", position: "(1,1,0)", rotation: "0.1", scale: "2", displace: "C", rotation_unit: "UNIT", coord_domain: "UNIT",
      i_position: "C", i_rotation: "0.1", i_scale: "2", i_pivot: "C", i_texture: "<webcam>", i_geometry: "(1,0,-0.4)", i_resolution: "(0,2,0)",
    },
    "^": { position: "(0,0,1)", projection: "(0.1,10,0)", background: "(1,0,0)", light_direction: "(1,0,0)" },
  };
  const entity = { "#": "field", "~": "formation", "^": "viewport" };
  for (const [sigil, props] of Object.entries(values)) {
    for (const [name, value] of Object.entries(props)) {
      const short = propAcceptedNames(entity[sigil], resolvePropName(entity[sigil], name))[1];
      assert.equal(program(`${sigil}A { ${name} = ${value}; }`), program(`${sigil}A { ${short} = ${value}; }`), name);
      const twice = compile(`${sigil}A { ${name} = ${value}; ${short} = ${value}; }`).errors;
      assert.deepEqual(twice.map((e) => e.code), ["DUPLICATE_PROPERTY"], `${name} and ${short} together`);
      for (const written of [name, short]) {
        const [err] = compile(`${sigil}A { ${written} ${value}; }`).errors;
        assert.equal(err.propName, name);
        assert.match(err.message, new RegExp(`'${name}'`));
      }
    }
  }
  for (const written of ["pos", "position"]) {
    for (const bad of ["nope(1)", "nope", "&nope", "#nope"]) {
      const [err] = compile(`~A { ${written} = ${bad}; }`).errors;
      assert.equal(err.propName, "position", bad);
      assert.equal(err.propertyId, "formation:A_0:prop:position_0");
    }
  }
}

// DSL spellings compile.
assert.ok(compiles(`#A { run = 1; } ~A { col = #A; pos = (1,1,0); scl = 2; }`), "DSL spellings accepted");

// Unary minus applies to expressions, not just numeric literals.
assert.ok(compiles(`#A { run = -C.x; }`), "unary minus accepted before swizzled identifiers");
assert.ok(compiles(`#A { run = x(C); }`), "x() component selector accepted");
assert.ok(compiles(`#A { run = y(C); }`), "y() component selector accepted");
assert.ok(compiles(`#A { run = z(C); }`), "z() component selector accepted");
assert.ok(compiles(`#A { dim = (4, 4, 3); run = pick(idx(C).z, (1), (2), (3)); }`), "pick() by layer with idx() accepted");
assert.ok(compiles(`#A { run = xdi(idx(C)); }`), "xdi() accepted");
assert.ok(compiles(`~A { rot = -HALF_PI; }`), "unary minus accepted before math constants");
assert.deepEqual(errorCodes(`#A { run = -notAThing; }`), ["UNKNOWN_IDENTIFIER"]);

// The names of a reducer's or a lattice's body have no value outside of it.
for (const [expr, codes] of [
  ["V", ["MISPLACED_IDENTIFIER"]],
  ["add(P.x, 1)", ["MISPLACED_IDENTIFIER"]],
  ["(U, I, D)", Array(3).fill("MISPLACED_IDENTIFIER")],
  ["#A.SUM(-1, 1){ P }", ["MISPLACED_IDENTIFIER"]],
  ["LATT[V]{ R }", ["MISPLACED_IDENTIFIER"]],
  ["#A.SUM(-1, 1){ add(V, U, I) }", []],
  ["LATT[C]{ add(P, D, R) }", []],
  ["LATT[C]{ #A.SUM(-1, 1){ mlt(V, P) } }", []],
  ["#A.SUM(-1, 1){ LATT[U]{ mlt(V, P) } }", []],
]) {
  assert.deepEqual(errorCodes(`#A { run = ${expr}; }`), codes, expr);
}
assert.deepEqual(errorCodes(`~s { color = R; }`), ["MISPLACED_IDENTIFIER"]);
for (const [value, codes] of [["#A", []], ["#A.x", []], ["<webcam>", []], ["#", ["NOT_A_PICTURE"]], ["#A(1, 0)", ["NOT_A_PICTURE"]], ["mlt(#A, 2)", ["NOT_A_PICTURE"]]]) {
  assert.deepEqual(errorCodes(`#A { run = 1; } ~s { i_texture = ${value}; }`), codes, value);
}
for (const word of ["SUM", "CUBE", "SURFACE"]) assert.deepEqual(errorCodes(`#A { run = ${word}; }`), ["UNKNOWN_IDENTIFIER"], word);

// Wrong-entity prop rejected (coordDom is a field prop, not a viewport prop).
assert.deepEqual(errorCodes(`^V { coordDom = SIGNED; }`), ["UNKNOWN_PROPERTY"]);
assert.ok(compiles(`^V { pos = (0,0,1); }`), "valid viewport prop accepted");

// Legacy alias rejected (size → dim, bounds → bound).
assert.deepEqual(errorCodes(`#F { size = (4,4,1); }`), ["UNKNOWN_PROPERTY"]);
assert.ok(compiles(`#F { dim = (4,4,1); }`), "dim accepted");

// Formation enum/static props are not expression slots. Their values should not
// be AST-walked as identifiers.
assert.ok(compiles(`~A { rot_unit = SIGNED; }`), "SIGNED rot_unit accepted without identifier diagnostic");
assert.ok(compiles(`~A { rot_unit = UNIT; }`), "UNIT rot_unit accepted without identifier diagnostic");
assert.ok(compiles(`~A { rot_unit = TAU; }`), "TAU rot_unit accepted without identifier diagnostic");
assert.ok(compiles(`~A { shape = CUBE; i_geo = (1,0,-0.4); i_res = (0,2,0); }`), "formation static instance props are not expression-checked");

// Diagnostics name a property in full, whichever name the source has, and still
// resolve source-index ids.
{
  const err = compile(`~A { i_scl = nope(1); }`).errors[0];
  assert.equal(err.code, "UNKNOWN_FUNCTION");
  assert.equal(err.propName, "i_scale");
  assert.equal(err.sourcePath, "formation:A.i_scale");
  assert.equal(err.propertyId, "formation:A_0:prop:iScl_0");
  assert.match(err.message, / i_scale$/);
  for (const source of ["~A { pos (1); }", "~A { pos = 1 }", "^A { pos (1); }", "^A { pos = 1 }", "^A { pos = C; }",
    "~A { pos = 1; pos = 2; }", "~A { i_tex = 1; }", "~A { i_geo = #B; }", "~A { rot_unit = NOPE; }", "#A { val_dom = NOPE; }"]) {
    const [found, ...more] = compile(source).errors;
    assert.ok(found && !more.length, source);
    const full = { pos: "position", i_tex: "i_texture", i_geo: "i_geometry", rot_unit: "rotation_unit", val_dom: "value_domain" }[source.match(/\w+(?= [=(])/)[0]];
    assert.equal(found.propName, full, source);
    assert.match(found.message, new RegExp(`\\b${full}\\b`), source);
  }
}

{
  const err = compile(`~A { rot_unit SIGNED; }`).errors[0];
  assert.equal(err.propName, "rotation_unit");
  assert.equal(err.sourcePath, "formation:A.rotation_unit");
  assert.match(err.message, /'rotation_unit'/);
}

{
  const err = compile(`^cam { light_dir = (1,-1,0) }`).errors[0];
  assert.equal(err.propName, "light_direction");
  assert.equal(err.sourcePath, "viewport:cam.light_direction");
  assert.equal(err.propertyId, "viewport:cam_0:prop:lightDir_0");
  assert.match(err.message, /'light_direction'/);
}

// Problems inside a trigger's body are reported by compile(). The action is
// skipped; the trigger and its other actions stay.
for (const [body, message, actions] of [
  ["log(#A);", /^log\(\.\.\.\) in a trigger is now emit\(\.\.\.\)/, 0],
  ["log(#A[0,0], k); run(#A);", /is now emit/, 1],
  ["run(#A); bogus(#A);", /Unknown action verb "bogus"/, 1],
  ["run(#Z); run(#A);", /Unknown field "#Z"/, 1],
  ["emit(#A[0,0].q, k); run(#A);", /component must be/, 1],
  ["emit(#A k); run(#A);", /Expected an output-channel comma/, 1],
]) {
  const { errors, compiledProgram } = compile(`#A { run = 1; } @t(step == 3) { ${body} }`);
  const found = errors.find((e) => message.test(e.message));
  assert.ok(found, `${body} is reported, got ${JSON.stringify(errors.map((e) => e.message))}`);
  assert.equal(found.severity, "error");
  assert.equal(found.entityKind, "trigger");
  assert.equal(found.name, "t");
  assert.equal(compiledProgram.triggers.t.actions.length, actions, `${body}: the valid actions stay`);
}
// step() takes a number of passes after its fields.
for (const [body, want] of [
  ["step(#A);", { verb: "step", field: "#A" }],
  ["step(#A, 20);", { verb: "step", field: "#A", count: 20 }],
  ["step( #A , 3 );", { verb: "step", field: "#A", count: 3 }],
]) {
  const { compiledProgram, errors } = compile(`#A { run = 1; } #B { run = 1; } @t(step == 3) { ${body} }`);
  assert.deepEqual(errors, [], body);
  assert.deepEqual(compiledProgram.triggers.t.actions, [want], body);
}
for (const body of ["step(#A, 0);", "step(#A, 1.5);", "step(#A, -2);", "step(#A, 1001);", "step(#A, 2, #A);", "step(#A, n);", "step(#A, 1000000000);"]) {
  const { compiledProgram, errors } = compile(`#A { run = 1; } @t(step == 3) { ${body} run(#A); }`);
  assert.equal(errors.length, 1, `${body}: one error`);
  assert.match(errors[0].message, /whole number from 1 to 1000/, body);
  assert.deepEqual(compiledProgram.triggers.t.actions.map((x) => x.verb), ["run"], `${body}: only that action is skipped`);
}
// One field per action.
for (const [body, want] of [
  ["step(#A, #B);", "step() takes one field. Write step(#A); step(#B);"],
  ["set(#A, #B);", "set() takes one field. Write set(#A); set(#B);"],
  ["run(#A, 1, 2);", "run() takes a field and one rule, such as run(#A, &other)"],
  ["run(#A, );", "run(#A, ) needs a rule after the comma, such as run(#A, &other)"],
  ["stop(#A, #B, #A);", "stop() takes one field. Write stop(#A); stop(#B);"],
  ["step(#A, #B, 3);", "step() takes one field. Write step(#A); step(#B);"],
  ["set(#A, 2);", "set() takes one field and nothing else"],
  ["stop(#A,);", "stop() takes one field and nothing else"],
  ["stop();", 'Action "stop" requires a target field'],
  ["stop(#Z);", 'Unknown field "#Z" in action "stop" — action skipped'],
]) {
  const { compiledProgram, errors } = compile(`#A { run = 1; } #B { run = 1; } @t(step == 3) { ${body} run(#A); }`);
  assert.deepEqual(errors.map((e) => e.message), [want], body);
  assert.deepEqual(compiledProgram.triggers.t.actions, [{ verb: "run", field: "#A" }], `${body}: only that action is skipped`);
}

assert.deepEqual(errorCodes(`#A { run = log(C); } @t(step == 3) { emit(#A, k); run(#A); }`), [], "a valid trigger, and log as the logarithm");
{
  const { errors } = compile(`#A { run = 1; } @t(step == 3) { run(#A) }`);
  assert.deepEqual(errors.map((e) => e.severity), ["warning"], "a missing ; is a warning");
}

// run(#A, rule): the rule goes into field #A, as an expression of that field.
{
  const source = (body, extra = "") => `&other = mlt(#, (2, 1, 0.5));\n#A { run = 1; }\n#B { run = 1; }${extra}\n@t(step == 3) { ${body} }`;
  const { compiledProgram, errors } = compile(source("run(#A, &other); run(#A, #B.AVG((-1, -1), (1, 1)){ mlt(V, 2) }); run(#B);"));
  assert.deepEqual(errors, []);
  assert.deepEqual(compiledProgram.fields.A.rules.map(({ key, src }) => [key, src]),
    [["t:0", "mlt(#, (2, 1, 0.5))"], ["t:1", "#B.AVG((-1, -1), (1, 1)){ mlt(V, 2) }"]]);
  assert.equal(compiledProgram.fields.B.rules, undefined);
  assert.equal(compiledProgram.triggers.t.actions.length, 3);

  for (const [rule, code] of [["foo(1)", "UNKNOWN_FUNCTION"], ["&none", "UNKNOWN_MACRO"], ["$none", "UNKNOWN_UNIFORM"], ["add(1", null], ["V", null]]) {
    const text = source(`run(#A, ${rule}); stop(#B);`);
    const result = compile(text);
    const error = result.errors.find((e) => e.severity === "error");
    assert.ok(error, `${rule} is reported`);
    if (code) {
      assert.equal(error.code, code, rule);
      assert.equal(text.slice(error.from, error.to), rule.replace("(1)", ""), `${rule}: the place in the text`);
    }
    assert.equal(result.compiledProgram.triggers.t, undefined, `${rule}: a broken rule keeps the trigger out`);
  }
  assert.ok(compile(source("run(#A, #Z);")).errors.some((e) => e.code === "MISSING_FIELD_REFERENCE" && e.entityKind === "trigger"));
}

// Comments and empty statements in a trigger are neither run nor reported.
for (const body of [
  "// stop(#A); set(#A);\n run(#A);", "run(#A); // after\n", "run(#A // first\n );\r\n",
  "// log(#A);\r\n run(#A);", "run(#A);;", "; run(#A);",
]) {
  const { errors, compiledProgram } = compile(`#A { run = 1; } @t(step == 3) { ${body} }`);
  assert.deepEqual(errors, [], JSON.stringify(body));
  assert.deepEqual(compiledProgram.triggers.t.actions.map((a) => a.verb), ["run"], JSON.stringify(body));
}

// Properties read once take numbers only: anything else warns, and none of it is used.
{
  const codes = (source) => {
    const result = compile(source);
    assert.equal(result.failed, false, source);
    return result.errors.map((e) => `${e.kind} ${e.code} ${e.propName}`);
  };
  for (const eps of ["0.01", "(0.01)", "(0.1, 0.2)", "(0.1, 0.2, 1e-3)"]) {
    assert.deepEqual(codes(`#A { eps = ${eps}; run = 1; }`), [], eps);
  }
  for (const eps of ["$e", "mlt(0.1, 2)", "(0.1, $e, 0.2)", "(0.1, 0.1, 0.1, 0.1)", "((0.1))"]) {
    assert.deepEqual(codes(`#A { eps = ${eps}; run = 1; }`), ["warning INVALID_NUMBER_VALUE eps"], eps);
  }
  for (const props of ["limit = 0;", "limit = 100;", "limit = 100; loop = 1;", "limit = 100; loop = 0;", "loop = 0;"]) {
    assert.deepEqual(codes(`#A { ${props} run = 1; }`), [], props);
  }
  for (const [props, name] of [
    ["limit = -1;", "limit"], ["limit = 2.5;", "limit"], ["limit = add(1, 2);", "limit"], ["limit = $n;", "limit"],
    ["loop = 1;", "loop"], ["limit = 0; loop = 1;", "loop"], ["limit = 9; loop = 2;", "loop"],
  ]) {
    assert.deepEqual(codes(`#A { ${props} run = 1; }`), [`warning INVALID_NUMBER_VALUE ${name}`], props);
  }
  for (const prop of ["i_geometry", "i_resolution"]) {
    for (const value of ["(1, 0, -0.5)", "(1, 0)", "(3)", "3"]) {
      assert.deepEqual(codes(`~s { type = INSTANCE; ${prop} = ${value}; }`), [], `${prop} = ${value}`);
    }
    for (const value of ["#A[0, 0]", "(1, add(1, 1), 0)", "1, 0", "($a, 1, 1)"]) {
      assert.deepEqual(codes(`#A { run = 1; }\n~s { type = INSTANCE; ${prop} = ${value}; }`),
        [`warning INVALID_NUMBER_VALUE ${prop}`], `${prop} = ${value}`);
    }
  }
}

// Invalid enum/static values warn and fall back without blocking compilation.
{
  const result = compile(`#A { mode = F13; run = ^missingView; }
~B { shape = CUB; rot_unit = UNI; col = #somefieldthatdoesnotexist; }`);
  const diagnostics = result.errors || [];
  assert.equal(result.failed, false);
  assert.deepEqual(diagnostics.map((e) => e.code), [
    "INVALID_ENUM_VALUE",
    "MISSING_VIEWPORT_REFERENCE",
    "INVALID_ENUM_VALUE",
    "INVALID_ENUM_VALUE",
    "MISSING_FIELD_REFERENCE",
  ]);
  assert.ok(diagnostics.every((e) => e.kind === "warning"));
  assert.equal(diagnostics[0].propName, "mode");
  assert.equal(diagnostics[2].propName, "shape");
  assert.equal(diagnostics[3].propName, "rotation_unit");
  assert.match(diagnostics[3].message, /default "TAU"/);
  assert.equal(diagnostics[4].propName, "color");
}

{
  const result = compile(`#B { run = 1; }
~A { col = #B; shape = CUBE; rot_unit = UNIT; }`);
  assert.equal(result.errors.length, 0);
}

{
  // `//` line comments are stripped by the AST tokenizer too, so they are
  // legal *inside* a multi-line expression body — not only on their own line.
  const result = compile(`#B {
  run = add(
    mlt(#, 1),   // trailing comment mid-expression
    // standalone comment line inside the body
    mlt(#, 2)
  );
}`);
  assert.equal(result.errors.length, 0);
}

// ---------------------------------------------------------------------------
// `mode` fan-out: the unified authored numeric type splits into the internal
// (mode, store) pair at _buildRuntimeFieldConfig. Internals stay two-knob.
// ---------------------------------------------------------------------------
function fieldDef(source, name = "A") {
  const result = compile(source);
  const upd = result.updates.find((u) => u.kind === "field" && u.name === name);
  assert.ok(upd, `field ${name} produced a runtime config`);
  return { def: upd.def, result };
}

{
  // Each authored `mode` fans out into the right internal (mode, store) pair.
  const cases = [
    ["F32", "FLOAT", "F32"],
    ["I32", "INT", "F32"],
    ["F16", "FLOAT", "F16"],
    ["U8", "FLOAT", "U8"],
  ];
  for (const [authored, mode, store] of cases) {
    const { def } = fieldDef(`#A { dim = (2,2,1); mode = ${authored}; run = vec(0); }`);
    assert.equal(def.mode, mode, `mode ${authored} -> internal mode ${mode}`);
    assert.equal(def.store, store, `mode ${authored} -> store ${store}`);
    // The program IR carries the same pair (downstream is unchanged).
    assert.equal(def.program.mode, mode, `mode ${authored} -> program.mode ${mode}`);
    assert.equal(def.program.store, store, `mode ${authored} -> program.store ${store}`);
  }
}

{
  // No mode authored -> the default pair.
  const { def } = fieldDef(`#A { dim = (2,2,1); run = vec(0); }`);
  assert.equal(def.mode, "FLOAT", "default mode");
  assert.equal(def.store, "F32", "default store");
}

{
  // Invalid mode falls back to the default pair (and warns).
  const { def, result } = fieldDef(`#A { dim = (2,2,1); mode = F64; run = vec(0); }`);
  assert.equal(def.mode, "FLOAT", "invalid mode falls back to default arithmetic");
  assert.equal(def.store, "F32", "invalid mode falls back to default store");
  assert.ok(
    result.errors.some((e) => e.propName === "mode"),
    "invalid mode surfaces an authoring diagnostic"
  );
}

{
  // The legacy `store` property is no longer authorable.
  const result = compile(`#A { dim = (2,2,1); store = U8; run = vec(0); }`);
  assert.ok(
    result.errors.some((e) => e.code === "UNKNOWN_PROPERTY" && e.propName === "store"),
    "authored 'store' is rejected as an unknown property"
  );
}

// ---------------------------------------------------------------------------
// `eps` — per-channel comparison tolerance (vec3, no scalar type).
// ---------------------------------------------------------------------------
{
  const def = fieldDef(`#A { dim = (2,2,1); run = vec(0); }`).def;
  assert.deepEqual(def.eps, [0.0001, 0.0001, 0.0001], "eps defaults to 1e-4 per channel");
}
{
  const def = fieldDef(`#A { dim = (2,2,1); eps = (0.001); run = vec(0); }`).def;
  assert.deepEqual(def.eps, [0.001, 0.001, 0.001], "(0.001) splats to all channels");
}
{
  const def = fieldDef(`#A { dim = (2,2,1); eps = (0.001, 0.002, 0.1); run = vec(0); }`).def;
  assert.deepEqual(def.eps, [0.001, 0.002, 0.1], "per-channel eps");
}
{
  const def = fieldDef(`#A { dim = (2,2,1); eps = (-5); run = vec(0); }`).def;
  assert.deepEqual(def.eps, [0, 0, 0], "negative eps clamps to 0 (exact)");
}

// ---------------------------------------------------------------------------
// Reducer surface gate.
//
// POSITIVE list: every (shape, mode) the lexicon declares must compile clean.
// NEGATIVE list: forms that must NOT be accepted. The negative list is the
// load-bearing half — every entry here is something that WAS silently
// accepted at some point, and nothing but this test stops it coming back.
//
// Both crash classes this guards:
//   REDUCER_ARITY         — wrong argument count. Previously fell through the
//                           parser to a bare Error in the WGSL emitter (no
//                           source range) and surfaced to the user as a CRASH.
//                           Reachable from ordinary typos, not just old code.
//   LEGACY_REDUCER_SYNTAX — pre-lexicon '@' and ':' spellings, which parsed
//                           clean for years and even composed with modern
//                           shape keywords ('#A:SUM.BOX[...]').
// ---------------------------------------------------------------------------
{
  const field = (run) => `#A {\n  dim = (8, 8, 1);\n  run = ${run};\n}`;

  const VALID = [
    "#A.SUM.BOX((-1,-1),(1,1)){V}",
    "#A.SUM.BOX[(0,0),(0.5,0.5)]{V}",
    "#A.SUM.RAD(1.25){V}",
    "#A.SUM.RAD((2,3,0)){V}",
    "#A.SUM.RAD[(0.5,0.5),(0.1,0.1)]{V}",
    "#A.SUM((-1,-1),(1,1)){V}",          // shape defaults to BOX
    "#A.AVG.RAD(1.7){V}",
    "#A.MIN.BOX((-1,-1),(1,1)){V}",
    "#A.MAX.RAD(2.1){V}",
  ];
  for (const src of VALID) {
    assert.ok(compiles(field(src)), `reducer must compile: ${src}`);
  }

  const ARITY = [
    "#A.SUM.BOX[0,0,1,1]{V}",            // pre-lexicon 4-scalar rect shape
    "#A.SUM.BOX((-1),(1),(0)){V}",
    "#A.SUM.RAD(1,2){V}",
    "#A.SUM.RAD(){V}",
    "#A.SUM.RAD[(0,0)]{V}",
  ];
  for (const src of ARITY) {
    assert.ok(errorCodes(field(src)).includes("REDUCER_ARITY"),
      `wrong arity must be a diagnostic, never a crash: ${src}`);
  }

  const QUARANTINED = [
    "#A:SUM[(0,0),(1,1)]{V}",
    "#A:SUM.BOX[(0,0),(1,1)]{V}",
    "#A:SUM[0,0,1,1]{V}",
    "#A.SUM@[(0,0),(1,1)]{V}",
    "#A.AVG@[0,0,1,1]{V}",
  ];
  for (const src of QUARANTINED) {
    assert.ok(errorCodes(field(src)).includes("LEGACY_REDUCER_SYNTAX"),
      `quarantined legacy syntax must be rejected: ${src}`);
  }

  // Shape keywords take no modifier (reducer blends were deleted).
  for (const src of ["#A.SUM.RAD.QUINTIC(2){V}", "#A.SUM.BOX.LINEAR((-1,-1),(1,1)){V}"]) {
    assert.ok(errorCodes(field(src)).includes("UNEXPECTED_REDUCER_MODIFIER"),
      `reducer shapes take no modifier: ${src}`);
  }

  // The pre-BOX/RAD spellings are gone with no aliases.
  for (const src of ["#A.SUM.RECT((-1,-1),(1,1)){V}", "#A.SUM.CIRC(2){V}"]) {
    assert.ok(errorCodes(field(src)).includes("UNKNOWN_REDUCER_SHAPE"),
      `old shape name must not resolve: ${src}`);
  }

  console.log("ok  reducer surface: 9 valid, 5 arity, 5 quarantined, 4 removed-spelling");
}

// --- argument counts, dim and duplicates are reported by compile() ----------
{
  const codes = (src, host = null) =>
    new UtoCompiler().compileUtoProgram(src, host).errors.map((e) => e.code);
  const run = (expr) => codes(`#A { dim = (8, 8); run = ${expr}; }`);

  for (const expr of ["pow(1)", "sin(1, 2, 3)", "mix(1)", "add(1, pow(2))", "pick(1)"]) {
    assert.deepEqual(run(expr), ["WRONG_ARGUMENT_COUNT"], expr);
  }
  for (const expr of ["add(1, 2, 3, 4)", "min(C)", "clp(C, 1)", "atn(1)", "hsl(C)", "rand(1)", "idx(C)"]) {
    assert.deepEqual(run(expr), [], expr);
  }
  assert.deepEqual(codes("~s { dim = (2, 2); pos = pow(1); }"), ["WRONG_ARGUMENT_COUNT"]);

  // Half-typed viewport names and runaway nesting are errors, never exceptions.
  for (const expr of ["^", "add(^, 1)", "^.x"]) assert.ok(run(expr).includes("MISSING_VIEWPORT_NAME"), expr);
  const nest = (n) => "add(".repeat(n) + "C" + ", 1)".repeat(n);
  assert.deepEqual(run(nest(200)), []);
  for (const n of [300, 20000]) assert.deepEqual(run(nest(n)), ["NESTED_TOO_DEEPLY"], `${n} levels`);

  const dim = (d, host) => codes(`#A { dim = ${d}; run = 1; }`, host);
  for (const d of ["(-8, 8)", "(0, 8)", "(8, 0, 1)", "-4", "(8, 8, -1)"]) {
    assert.deepEqual(dim(d), ["INVALID_DIM"], d);
  }
  for (const d of ["(8, 8)", "(8, 8, 0)", "16", "(8, 8, 8)"]) assert.deepEqual(dim(d), [], d);
  const host = { deviceLimits: { maxTextureDimension2D: 8192, maxTextureDimension3D: 2048 } };
  assert.deepEqual(dim("(8192, 1)", host), []);
  assert.deepEqual(dim("(8193, 1)", host), ["DIM_TOO_LARGE"]);
  assert.deepEqual(dim("(4096, 4, 4)", host), ["DIM_TOO_LARGE"]);

  assert.deepEqual(codes("#A { run = 1; run = 2; }"), ["DUPLICATE_PROPERTY"]);
  assert.deepEqual(codes("#A { run = 1; }\n#A { run = 2; }"), ["DUPLICATE_DEFINITION"]);
  assert.deepEqual(codes("$a = (1, 1, 1);\n$a = (2, 2, 2);\n#A { run = $a; }"), ["DUPLICATE_DEFINITION"]);
  assert.deepEqual(codes("#default { run = 1; }\n#default { run = 2; }"), [], "#default may be overridden");
}

// LATT tags: any order, each optional, one from each group, one error per mistake.
{
  const latt = (head) => {
    const result = compile(`&tags = LINEAR.CUBE;\n#A { dim = (4, 4); run = ${head}[C]{ R }; }`);
    return result.errors.map((e) => e.code);
  };
  const { UtoAST } = await import("../../src/compiler/UtoAST.js");
  const { latticeTag, getLatticeTags } = await import("../../src/lang/lexiconQueries.js");

  for (const head of ["LATT", "LATT.CUBE", "LATT.LINEAR", "LATT.CUBE.LINEAR", "LATT.LINEAR.CUBE", "LATT.&tags", "LATT.LOCAL", "LATT.LOCAL.LINEAR.CUBE", "LATT.MIN", "LATT.CUBE.MAX.LOCAL", "LATT.SUM.RECT", "LATT.TRI", "LATT.MIN.LINE", "LATT.LOCAL.TRI.CUBIC"]) {
    assert.deepEqual(latt(head), [], head);
  }
  for (const head of ["LATT.RECT.CUBE", "LATT.RECT.RECT", "LATT.LINEAR.RECT.CUBIC", "LATT.&tags.RECT", "LATT.GLOBAL.LOCAL", "LATT.MIN.MAX", "LATT.MIN.LINEAR"]) {
    assert.deepEqual(latt(head), ["CONFLICTING_LATTICE_TAGS"], head);
  }
  for (const head of ["LATT.FOO", "LATT.rect", "LATT.CUBE.FOO", "LATT.toString", "LATT.geometry"]) {
    assert.deepEqual(latt(head), ["UNKNOWN_LATTICE_TAG"], head);
  }
  for (const head of ["LATT.", "LATT.RECT."]) assert.deepEqual(latt(head), ["EXPECTED_LATTICE_TAG"], head);

  const tagsOf = (head) => {
    const { geometry, blend, precision } = UtoAST.parse(`${head}[C]{ R }`);
    return `${geometry} ${blend} ${precision}`;
  };
  assert.equal(tagsOf("LATT"), "RECT QUINTIC GLOBAL");
  assert.equal(tagsOf("LATT.LINEAR"), "RECT LINEAR GLOBAL");
  assert.equal(tagsOf("LATT.CUBE"), "CUBE QUINTIC GLOBAL");
  assert.equal(tagsOf("LATT.LOCAL.LINEAR.CUBE"), "CUBE LINEAR LOCAL");

  // No word may belong to two groups: its place would have to say which.
  assert.equal(new Set(getLatticeTags()).size, getLatticeTags().length);
  for (const word of getLatticeTags()) assert.equal(latticeTag(word).word, word);
}

// Input streams: <name>. INPUT(name) was the spelling before.
{
  const codes = (expr) => new UtoCompiler().compileUtoProgram(`#A { dim = (8, 8); run = ${expr}; }`).errors.map((e) => e.code);
  for (const ok of ["<webcam>", "< webcam >", "<cam_2>.x", "add(<a>, <b>)", "lrg(<a>.x, 0.5)"]) assert.deepEqual(codes(ok), [], ok);
  for (const bad of ["<>", "<2>", "<a", "<a b>"]) assert.ok(codes(bad).includes("UNEXPECTED_CHAR"), bad);

  const { errors } = new UtoCompiler().compileUtoProgram("#A { dim = (8, 8); run = add(INPUT(webcam), 1); }");
  assert.deepEqual(errors.map((e) => e.message), ["INPUT(webcam) is now written <webcam>."]);

  // In a trigger, < and > compare.
  const { errors: none } = new UtoCompiler().compileUtoProgram("#A { dim = (8, 8); run = 0; } @a(#A[0, 0].x < 1) { stop(#A); } @b(#A[0, 0].x > 1) { stop(#A); }");
  assert.deepEqual(none, []);
}

// A uniform: one to three plain numbers, with brackets or, if there is one, without.
{
  const value = (text) => {
    const { compiledProgram, errors } = new UtoCompiler().compileUtoProgram(`$u = ${text}; #A { dim = 4; run = $u; }`);
    return compiledProgram?.uniforms?.u?.value ?? errors[0].message;
  };
  for (const text of ["0.5", "(0.5)", "(0.5, 0.5)", "(0.5, 0.5, 0.5)"]) assert.deepEqual(value(text), [0.5, 0.5, 0.5], text);
  assert.deepEqual(value("(-1, 2)"), [-1, 2, 2]);
  for (const text of ["1, 2", "sin(1)", "(1, 2, 3, 4)", "C"]) assert.match(String(value(text)), /takes one to three plain numbers/, text);
}

console.log("Compiler diagnostic metadata tests passed");
