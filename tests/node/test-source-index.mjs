/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import assert from "node:assert/strict";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";
import { UtoSourceIndex } from "../../src/compiler/UtoSourceIndex.js";

const simple = UtoSourceIndex.fromSource(`#A {
  run = vec(0);
}
`);
assert.equal(simple.getPath("field:A.run").id, "field:A_0:prop:run_0");
assert.equal(simple.getPath("A.run").id, "field:A_0:prop:run_0");

const source = `$time = 1;
&SIZE = (16,
  16,
  1);

#A {
  dim = &SIZE;
  run = add(
    cell,
    1
  );
  run = vec(0);
}

#A {
  set = vec(1);
}

~F {
  type = SURFACE;
  position = #A;
}

^main {
  camera = (0, 0, 5);
}

@tick(step % 2 == 0) {
  emit(#A);
}
`;

const index = UtoSourceIndex.fromSource(source);

assert.equal(index.blocks.length, 7);

const firstA = index.getBlock("field", "A_0");
const lastA = index.getBlock("field", "A");
assert.equal(firstA.id, "field:A_0");
assert.equal(lastA.id, "field:A_1");
assert.equal(index.getAllBlocks("field", "A").length, 2);

const dim = index.getPath("field:A_0.dim");
assert.equal(dim.propName, "dim");
assert.equal(source.slice(dim.from, dim.to), "&SIZE");
assert.equal(dim.startLine, 7);
assert.equal(dim.endLine, 7);

const run0 = index.getPath("field:A_0.run_0");
assert.equal(run0.key, "run_0");
assert.equal(run0.startLine, 8);
assert.equal(run0.endLine, 11);
assert.ok(source.slice(run0.from, run0.to).includes("cell"));

const run1 = index.getPath("field:A_0.run_1");
assert.equal(run1.key, "run_1");
assert.equal(source.slice(run1.from, run1.to), "vec(0)");

const defaultRunInFirstBlock = index.getPath("field:A_0.run");
assert.equal(defaultRunInFirstBlock.id, run1.id);

const uniform = index.getPath("uniform:time.value");
assert.equal(source.slice(uniform.from, uniform.to), "1");

const macro = index.getPath("macro:SIZE.value");
assert.equal(macro.startLine, 2);
assert.equal(macro.endLine, 4);

const triggerPredicate = index.getPath("trigger:tick.predicate");
assert.equal(source.slice(triggerPredicate.from, triggerPredicate.to), "step % 2 == 0");

const viewportCamera = index.getPath("viewport:main.camera");
assert.equal(source.slice(viewportCamera.from, viewportCamera.to), "(0, 0, 5)");

const lineRange = index.lineRangeForPath("field:A_0.run_0");
assert.deepEqual(lineRange, {
  startLine: run0.startLine,
  endLine: run0.endLine,
  lineFrom: run0.lineFrom,
  lineTo: run0.lineTo,
});

const compiler = new UtoCompiler();
const result = compiler.compileUtoProgram(source, null);
assert.ok(result.sourceIndex);
assert.equal(result.sourceIndex.getPath("field:A_0.dim").id, dim.id);

const multilineLookupSource = `#A{
  run = (
    #B(0,0)
  );
}
#B{ run = vec(1); }
`;
const multilineLookupIndex = UtoSourceIndex.fromSource(multilineLookupSource);
assert.deepEqual(multilineLookupIndex.blocks.map((block) => block.id), [
  "field:A_0",
  "field:B_0",
]);
assert.equal(multilineLookupIndex.getPath("field:A.run").startLine, 2);
assert.equal(multilineLookupIndex.getPath("field:A.run").endLine, 4);
assert.equal(multilineLookupIndex.getBlock("field", "A").structurallySound, true);

const multilineLookupCompile = new UtoCompiler().compileUtoProgram(multilineLookupSource, null);
assert.deepEqual(Object.keys(multilineLookupCompile.textModel.fields), ["A", "B"]);
assert.ok(!multilineLookupCompile.errors.some((error) =>
  String(error.message || "").includes("Expected '{' after #B")
));

const incompleteAssignmentSource = `&newmacro = typingsomethin...

#theRestof{
  dim = vec(10,10);
  run = vec(1);
}
`;
const incompleteAssignmentIndex = UtoSourceIndex.fromSource(incompleteAssignmentSource);
assert.deepEqual(incompleteAssignmentIndex.blocks.map((block) => block.id), [
  "macro:newmacro_0",
  "field:theRestof_0",
]);
assert.equal(incompleteAssignmentIndex.getBlock("macro", "newmacro").structuralStatus, "incomplete");
assert.equal(incompleteAssignmentIndex.getBlock("macro", "newmacro").structurallySound, false);
assert.equal(incompleteAssignmentIndex.getBlock("macro", "newmacro").structuralErrors[0].code, "missing-semicolon");
assert.equal(incompleteAssignmentIndex.getBlock("field", "theRestof").structurallySound, true);

const incompleteAssignmentCompile = new UtoCompiler().compileUtoProgram(incompleteAssignmentSource, null);
assert.deepEqual(Object.keys(incompleteAssignmentCompile.textModel.fields), ["theRestof"]);
assert.equal(incompleteAssignmentCompile.textModel.fields.theRestof.structurallySound, true);
assert.ok(incompleteAssignmentCompile.errors.some((error) =>
  error.kind === "macro" &&
  error.name === "newmacro" &&
  error.code === "missing-semicolon"
));
assert.ok(!incompleteAssignmentCompile.deletions.some((deletion) =>
  deletion.kind === "field" && deletion.name === "theRestof"
));

const incompleteBlockSource = `#A{
  run = vec(1);

#B{
  run = vec(2);
}
`;
const incompleteBlockIndex = UtoSourceIndex.fromSource(incompleteBlockSource);
assert.deepEqual(incompleteBlockIndex.blocks.map((block) => block.id), [
  "field:A_0",
  "field:B_0",
]);
assert.equal(incompleteBlockIndex.getBlock("field", "A").structuralStatus, "incomplete");
assert.equal(incompleteBlockIndex.getBlock("field", "A").structuralErrors[0].code, "missing-closing-brace");
assert.equal(incompleteBlockIndex.getBlock("field", "B").structuralStatus, "complete");

const incompleteBlockCompile = new UtoCompiler().compileUtoProgram(incompleteBlockSource, null);
assert.equal(incompleteBlockCompile.textModel.fields.A.structuralStatus, "incomplete");
assert.equal(incompleteBlockCompile.textModel.fields.A.structurallySound, false);
assert.equal(incompleteBlockCompile.textModel.fields.A.sourceBlockId, "field:A_0");
assert.equal(incompleteBlockCompile.textModel.fields.B.structuralStatus, "complete");
assert.equal(incompleteBlockCompile.compiledProgram.fields.A.structuralStatus, "incomplete");
assert.equal(incompleteBlockCompile.compiledProgram.fields.B.structuralStatus, "complete");
const incompleteAUpdate = incompleteBlockCompile.updates.find((update) =>
  update.kind === "field" && update.name === "A"
);
assert.equal(incompleteAUpdate.def.structuralStatus, "incomplete");
assert.equal(incompleteAUpdate.def.structurallySound, false);

// --- several definitions on one line ----------------------------------------
{
  const ids = (src) => UtoSourceIndex.fromSource(src).blocks.map((b) => b.id);
  assert.deepEqual(ids("&a = 1; &b = 2; $c = 3;"), ["macro:a_0", "macro:b_0", "uniform:c_0"]);
  assert.deepEqual(ids("#A { run = 1; } #B { run = #A; }\n&k = 2;"), ["field:A_0", "field:B_0", "macro:k_0"]);
  assert.deepEqual(ids("&a = 1; // &b = 2;"), ["macro:a_0"], "a comment defines nothing");
  assert.deepEqual(ids("&a = add(1, 2) &b = 3;"), ["macro:a_0"], "nothing starts inside an unfinished one");

  const oneLine = new UtoCompiler().compileUtoProgram("&a = 1; &b = 2; $s = (3, 3, 3); #A { run = add(&a, mlt(&b, $s)); }", null);
  assert.deepEqual(oneLine.errors, []);
}

console.log("UtoSourceIndex tests passed");
