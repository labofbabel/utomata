/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Typing in one block never changes, stops or deletes another, whatever state the
// text is in between two keystrokes. And once the text is whole again, the program is
// the one that the text says, with nothing left from before.

import assert from "node:assert/strict";
import { UtoCompiler } from "../../src/compiler/UtoCompiler.js";
import { UtoSourceIndex } from "../../src/compiler/UtoSourceIndex.js";

const LINES = `&speed = 0.5;   // a note
&rule = mlt(#cells, &speed);
$gain = (1, 2);
<!-- tab: cells -->
// the cells
#cells { dim = (8, 8); set = rand(1); run = add(#, 0.1); }
#big {
  dim = (16, 16);
  run = #cells.AVG((-1, -1), (1, 1)){ mlt(V, $gain) };
}
@change(step % 8 == 0) { run(#cells, &rule); }
~dots {
  shape = SPHERE;
  i_position = (C.x, C.y, #cells);
}
^main { position = (0, 0, 2); background = #cells[0, 0]; }
`;
const ONE_LINE = `&a = 2; &b = 3; $g = 1; $h = 2;
#x { dim = 4; run = add(&a, $g); } #y { dim = 4; run = mlt(&b, $h); } ~e { color = #y; }
@t(step == 3) { stop(#x); } @s(step == 4) { stop(#y); } ^v { background = 0.2; } ^w { fill = 1; }
`;
const KEYS = [..."; { } ( ) [ ] # & $ ~ ^ @ / * < = . , ' x 1".split(" "), " ", "\n", "//", "/*"];

const POSITIONS = new Set(["start", "end", "from", "to", "exprStart", "exprEnd", "bodyStart", "bodyEnd", "sourceBlockId", "range", "pos"]);
const plain = (def) => JSON.stringify(def, (key, value) => (POSITIONS.has(key) ? undefined : value));

/** What runs, after each compile. */
class Live {
   compiler = new UtoCompiler();
   blocks = new Map();
   order = [];

   type(text) {
      const result = this.compiler.compileUtoProgram(text, null);
      assert.equal(result.failed, false, text);
      for (const { kind, name } of result.deletions) this.blocks.delete(`${kind}:${name}`);
      for (const { kind, name } of result.updates) this.blocks.set(`${kind}:${name}`, plain(result.compiledProgram[`${kind}s`][name]));
      this.compiler.commitProgram(result.compiledProgram);
      this.order = Object.keys(result.textModel.fields);
      return result;
   }

   get all() { return JSON.stringify([[...this.blocks].sort(), this.order]); }
}

const cleanly = (text) => { const live = new Live(); live.type(text); return live; };

let states = 0;
for (const text of [LINES, ONE_LINE]) {
   const { blocks } = UtoSourceIndex.fromSource(text);
   const id = (b) => `${b.entityKind}:${b.name}`;
   const written = (b) => text.slice(b.from, b.to);
   const live = cleanly(text);
   const before = new Map(live.blocks);
   assert.equal(before.size, blocks.filter((b) => b.entityKind !== "macro").length);

   for (const X of blocks) {
      const own = written(X);
      const mentions = new RegExp(`[&$#~^]${X.name}\\b`);
      const free = blocks.filter((b) => b !== X && b.entityKind !== "macro");
      // A block that uses X, by name or through a macro or a rule, may follow it.
      const follows = (b) => mentions.test(written(b)) || (X.entityKind === "macro" && /&/.test(written(b)))
         || (b.entityKind === "field" && blocks.some((t) => t.entityKind === "trigger"
            && written(t).includes(`run(#${b.name},`) && (t === X || X.entityKind === "macro")));

      const edits = [];
      for (let i = 0; i <= own.length; i++) {
         edits.push(own.slice(0, i), own.slice(0, i) + own.slice(i + 1));
         edits.push(own.slice(0, i) + KEYS[(i * 7 + states) % KEYS.length] + own.slice(i));
         edits.push(own.slice(0, i) + KEYS[(i * 11 + 5 + states) % KEYS.length] + own.slice(i));
      }
      for (const edit of edits) {
         states++;
         const now = text.slice(0, X.from) + edit + text.slice(X.to);
         const comments = edit.endsWith("//") || /\/\/[^\n]*$/.test(edit);   // takes the rest of its line along
         live.type(now);
         for (const b of free) {
            assert.ok(comments || live.blocks.has(id(b)), `${id(b)} is gone while typing ${JSON.stringify(edit)}`);
            if (!follows(b) && !comments) assert.equal(live.blocks.get(id(b)), before.get(id(b)), `${id(b)} changed while typing ${JSON.stringify(edit)}`);
         }
         // Another block can be edited in the meantime.
         live.type(`${now}\n#probe { dim = 4; run = 0.25; }\n`);
         assert.ok(live.blocks.has("field:probe") || comments, `an edit is lost while typing ${JSON.stringify(edit)}`);
         live.type(text);
         assert.deepEqual([...live.blocks].sort(), [...before].sort(), `not as before after typing ${JSON.stringify(edit)}`);
      }
   }
}

// Long and messy: many edits in a row, all over the place, never repaired in between.
{
   let seed = 7;
   const random = (n) => { seed = (Math.imul(seed, 1103515245) + 12345) >>> 0; return (seed >>> 8) % n; };
   const whole = [LINES, ONE_LINE, LINES.replace("~dots", "~balls"), LINES.replace(/#big \{[\s\S]*?\n\}\n/, ""), "", "#cells { dim = 4; run = 1; }"];
   const fresh = whole.map((text) => cleanly(text).all);
   const live = new Live();
   for (let round = 0; round < 250; round++) {
      let text = whole[random(whole.length)];
      for (let i = random(14); i > 0; i--) {
         const at = random(text.length + 1);
         text = random(2) ? text.slice(0, at) + KEYS[random(KEYS.length)] + text.slice(at) : text.slice(0, at) + text.slice(at + 1 + random(random(6) ? 3 : 60));
         live.type(text);
         states++;
      }
      const k = random(whole.length);
      const result = live.type(whole[k]);
      assert.equal(result.errors.length, 0, result.errors[0]?.message);
      assert.equal(live.all, fresh[k], `round ${round}: something of an older version is left`);
   }
}

// What is said about it.
{
   const live = cleanly(LINES);
   const say = (from, to) => {
      const text = LINES.replace(from, to);
      assert.notEqual(text, LINES);
      const { errors } = live.type(text);
      live.type(LINES);
      return errors.map((e) => `${e.entityKind} ${e.name ?? ""} ${e.message} @${text.slice(e.from, e.from + 6)}`);
   };
   assert.deepEqual(say("run = add(#, 0.1);", "run = add(#, 0.1)"), ["field cells Missing ';' after 'run' in field cells @add(#,"]);
   assert.deepEqual(say("dim = (8, 8);", "dim = (8, 8)"), ["field cells Missing ';' after 'dim' in field cells @(8, 8)"]);
   assert.deepEqual(say("SPHERE;", "SPHERE"), ["formation dots Missing ';' after 'shape' in formation dots @SPHERE"]);
   assert.deepEqual(say("(1, 2);", "(1, 2)"), ["uniform gain Missing ';' after uniform gain @(1, 2)"]);
   assert.deepEqual(say("&speed = 0.5;", "&speed = 0.5"), ["macro speed Missing ';' after &speed @&speed"]);
   assert.deepEqual(say("&speed = 0.5;", "&speed = (0.5;"), ["macro speed Missing ';' after &speed @&speed"]);
   assert.deepEqual(say("&speed = 0.5;", "&speed = 0.5);"), ["macro speed Brackets do not match in &speed @&speed"]);
   assert.deepEqual(say("#big {", "#big "), ["program  This text is not part of a block @#big \n"]);
   // The mistake is the block's own. Another with the same name of another kind is not meant.
   assert.deepEqual(say("#cells[0, 0]; }", "#cells[0, 0] }"), ["viewport main Missing ';' after 'background' in viewport main @#cells"]);
}

// Block comments: nothing in them counts, and one that is not closed takes no other block along.
{
   const runs = (text) => {
      const { compiledProgram, errors } = new UtoCompiler().compileUtoProgram(text, null);
      return [...Object.entries(compiledProgram.fields).map(([name, f]) => `${name}=${f.run?.src}`), ...errors.map((e) => `${e.name}: ${e.message}`)].join("; ");
   };
   assert.equal(runs("#a { dim = 4; /* x */ run = 2; }"), "a=2");
   assert.equal(runs("#a { /* run = 3; } */ run = /* two */ 2; }"), "a=2");
   assert.equal(runs("&k = /* c */ 2; #a { run = &k; }\n/* #b { run = 1; }\n#c { run = 1; } */"), "a=2");
   assert.equal(runs("/*** title ***/\n#a { dim = 4; // see /* here\n run = 2; // and */\n}"), "a=2");
   assert.equal(runs("#a { dim = 4; /* run = 2; }\n#b { run = 1; /* ok */ dim = 3; }"), "b=1; a: Unexpected '/* run = 2;' in field a");
   assert.equal(runs("#a { dim = 4; 3 run = 2; }"), "a: Unexpected '3 run = 2;' in field a");
}

// What a block says is about the text it has now, not about the version that still runs.
{
   const said = (live, text) => live.type(text).errors.map((e) => `${e.name}@${e.from}: ${e.message}`);
   const field = (run) => `#a { dim = 4; run = 1; }\n#b { dim = 4; run = ${run}; }`;
   const deep = `${"add(1, ".repeat(300)}1${")".repeat(300)}`;
   const pairs = [
      ...["add(#, 1", "add(#, )", deep].flatMap((next) => ["foo(1)", "nope", "#nope", "#a; bound = 7"].map((run) => [field(run), field(next)])),
      ["~f { color = foo(1); }", "~f { color = add(1; }"],
      ["~f { color = 1; i_color = #nope; }", "~f { color = add(1; }"],
      ["^v { background = #nope[0, 0]; }", "^v { background = add(1; }"],
   ];
   for (const [before, after] of pairs) {
      const live = new Live();
      assert.ok(said(live, before).length, before);
      const now = said(live, after);
      assert.ok(now.length, after);
      assert.deepEqual(now, said(new Live(), after), `${before} -> ${after.slice(0, 80)}`);
      assert.deepEqual(said(live, before), said(new Live(), before), "and it says it again when it is back");
   }
   // What still runs still reads its stream.
   const live = new Live();
   live.type(field("<cam>"));
   assert.deepEqual(live.type(field("add(<cam>, 1")).compiledProgram.streams, ["cam"]);
}

// A block that brings the compiler down is left out, and the others are not.
{
   const compiler = new UtoCompiler();
   const parse = compiler._compileBlocksToAST;
   compiler._compileBlocksToAST = function (model, ...rest) {
      if (model.fields.bad) throw new Error("boom");
      return parse.call(this, model, ...rest);
   };
   const { errors, updates } = compiler.compileUtoProgram("#a { run = 1; }\n#bad { run = 2; }\n~f { color = #a; }", null);
   assert.deepEqual(updates.map((u) => u.name), ["a", "f"]);
   assert.deepEqual(errors.filter((e) => e.severity === "error").map((e) => [e.name, e.code]), [["bad", "COMPILER_FAILED"]]);
}
{
   const { errors } = cleanly("#a { run = 1; }").type("#a { run = 1; }\n@c(step % 8 == 0) { run(#a, mlt(#a, )); }");
   assert.ok(errors.length && errors.every((e) => e.name === "c"), "a rule that is half typed");
}

console.log(`ok  blocks are independent (${states} states of the text)`);
