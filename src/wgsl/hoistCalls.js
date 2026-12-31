/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */


// Puts the costly parts of an expression in front of it, each computed once.
//
// Macros are text, so one reducer can stand in an expression many times. Every
// distinct call of a helper (a reducer, a LATT) goes into a `let`.
//
// pick(i, a, b, …) computes a costly choice inside an `if`, so only for the cells
// that take it. A call goes where every place that needs it can see it: into the
// `if` when one choice alone uses it, in front of the pick when two do.

// A pick() on its way to becoming statements: _uto_pick_f(index, a, b, …).
const PICK_TYPES = { _uto_pick_f: "vec3<f32>", _uto_pick_i: "vec3<i32>" };

const CALL_RE = /\b(?:_reduce_\d+|_latt_[a-z0-9]+_\d+|_uto_pick_[fi])\(/g;

// A small table of numbers is read a little faster as a tree, but a tree of
// thousands takes many seconds to compile, and a switch does not.
const TREE_CHOICES = 256;
const TREE_LENGTH = 20000;

const isLong = (choices) => choices.length > TREE_CHOICES || choices.reduce((n, c) => n + c.length, 0) > TREE_LENGTH;

/**
 * WGSL for pick(). With `branches`, hoistCalls() makes statements of costly
 * choices and long tables. The rest is a tree of select()s, which
 * computes every choice. Not a chain: compilers stop at about 250 nested
 * brackets. Either way a NaN in another choice stays there.
 */
export function emitPick(index, choices, type, branches = false) {
   if (choices.length === 1) return choices[0];
   if (branches && (isLong(choices) || choices.some((c) => c.search(CALL_RE) >= 0))) return `_uto_pick_${type}(${[index, ...choices].join(", ")})`;
   const tree = (from, to) => {
      if (to - from === 1) return choices[from];
      const middle = (from + to) >> 1;
      return `select(${tree(from, middle)}, ${tree(middle, to)}, ${index} >= ${middle})`;
   };
   return tree(0, choices.length);
}

/** The index of the ")" that closes the "(" before `from`, and of the commas between its arguments. */
function readArguments(text, from) {
   const commas = [];
   let depth = 0;
   for (let i = from; i < text.length; i++) {
      const ch = text[i];
      if (ch === "(" || ch === "[") depth++;
      else if (ch === "]") depth--;
      else if (ch === ")" && depth-- === 0) return { end: i, commas };
      else if (ch === "," && depth === 0) commas.push(i);
   }
   throw new Error("[hoistCalls] Unbalanced helper call.");
}

/** @returns {{ decls: string, expr: string }} statements, and the expression that uses them */
export function hoistCalls(source) {
   const nodes = new Map();   // the text of a call -> its node, a call after those inside it

   /** An expression as a list of strings and nodes. */
   const parse = (text) => {
      const parts = [];
      const callRe = new RegExp(CALL_RE);
      let at = 0, match;
      while ((match = callRe.exec(text)) !== null) {
         const open = callRe.lastIndex;
         const { end, commas } = readArguments(text, open);
         const key = text.slice(match.index, end + 1);
         let node = nodes.get(key);
         if (!node) {
            const fn = match[0].slice(0, -1);
            const type = PICK_TYPES[fn];
            const args = type
               ? [open, ...commas.map((c) => c + 1)].map((start, i) => text.slice(start, commas[i] ?? end).trim())
               : [text.slice(open, end)];
            node = { fn: type ? "_pick" : fn, type, long: isLong(args), args: args.map(parse), scope: null };
            nodes.set(key, node);
         }
         parts.push(text.slice(at, match.index), node);
         at = callRe.lastIndex = end + 1;
      }
      parts.push(text.slice(at));
      return parts;
   };
   const root = { parent: null, depth: 0, nodes: [] };
   const expression = parse(source);

   // Where each call goes: the innermost block around all of its uses. Users come
   // before what they use, so a call's own place is known when it is reached.
   const use = (parts, scope) => {
      for (const node of parts) {
         if (typeof node === "string") continue;
         let a = node.scope ?? scope, b = scope;
         while (a !== b) {
            if (a.depth >= b.depth) a = a.parent;
            else b = b.parent;
         }
         node.scope = a;
      }
   };
   const ordered = [...nodes.values()];
   use(expression, root);
   for (const node of ordered.toReversed()) {
      const [first, ...choices] = node.args;
      use(first, node.scope);
      node.cases = choices.map((parts) => {
         const scope = { parent: node.scope, depth: node.scope.depth + 1, nodes: [] };
         use(parts, scope);
         return { parts, scope };
      });
   }

   const count = new Map();
   for (const node of ordered) {
      const n = count.get(node.fn) ?? 0;
      count.set(node.fn, n + 1);
      node.name = `${node.fn}_v${n || ""}`;
      node.scope.nodes.push(node);
   }

   const write = (parts) => parts.map((part) => (typeof part === "string" ? part : part.name)).join("");
   const block = (scope) => scope.nodes.map((node) => {
      if (!node.type) return `     let ${node.name} = ${node.fn}(${write(node.args[0])});\n`;
      const { name, type } = node;
      const index = write(node.args[0]);
      if (node.long) {
         const cases = node.cases.map(({ parts, scope: inner }, i) =>
            `     ${i === node.cases.length - 1 ? "default" : `case ${i}`}: {\n${block(inner)}     ${name} = ${write(parts)};\n     }\n`);
         return `     var ${name} : ${type};\n     switch (${index}) {\n${cases.join("")}     }\n`;
      }
      // An `if` for each and a select at the end: where neighbors choose
      // differently, this measured faster than a switch or else-ifs.
      let ifs = "";
      const values = node.cases.map(({ parts, scope: inner }, i) => {
         if (!inner.nodes.length) return write(parts);
         ifs += `     var ${name}_${i} : ${type};\n     if (${name}_i == ${i}) {\n${block(inner)}     ${name}_${i} = ${write(parts)};\n     }\n`;
         return `${name}_${i}`;
      });
      return `     let ${name}_i = ${index};\n${ifs}     let ${name} = ${emitPick(`${name}_i`, values, type)};\n`;
   }).join("");

   return { decls: block(root), expr: write(expression) };
}
