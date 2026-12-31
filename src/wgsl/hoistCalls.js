/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */


// Writes what an expression repeats once, in front of it.
//
// Macros are text, so one calculation can stand in an expression a thousand times.
// Every calculation that comes again goes into a `let`, and so does every call of
// a helper (a reducer, a LATT). The same text has the same value everywhere in an
// expression, because nothing in it can change anything.
//
// pick(i, a, b, …) computes a costly choice inside an `if`, so only for the cells
// that take it. A `let` goes where every place that needs it can see it: into the
// `if` when one choice alone uses it, in front of the pick when two do.

// A pick() on its way to becoming statements: _uto_pick_f(index, a, b, …).
const PICK_TYPES = { _uto_pick_f: "vec3<f32>", _uto_pick_i: "vec3<i32>" };

const HELPER_RE = /^(?:_reduce_\d+|_latt_[a-z0-9]+_\d+)$/;
const COSTLY_RE = /\b(?:_reduce_\d+|_latt_[a-z0-9]+_\d+|_uto_pick_[fi])\(/;

// A small table of numbers is read a little faster as a tree, but a tree of
// thousands takes many seconds to compile, and a switch does not.
const TREE_CHOICES = 256;
const TREE_LENGTH = 20000;

/** For the lengths of the choices of a pick. */
const isLong = (lengths) => lengths.length > TREE_CHOICES || lengths.reduce((n, l) => n + l, 0) > TREE_LENGTH;

/**
 * WGSL for pick(). With `branches`, hoistCalls() makes statements of costly
 * choices and long tables. The rest is a tree of select()s, which
 * computes every choice. Not a chain: compilers stop at about 250 nested
 * brackets. Either way a NaN in another choice stays there.
 */
export function emitPick(index, choices, type, branches = false) {
   if (choices.length === 1) return choices[0];
   if (branches && (isLong(choices.map((c) => c.length)) || choices.some((c) => COSTLY_RE.test(c)))) return `_uto_pick_${type}(${[index, ...choices].join(", ")})`;
   const tree = (from, to) => {
      if (to - from === 1) return choices[from];
      const middle = (from + to) >> 1;
      return `select(${tree(from, middle)}, ${tree(middle, to)}, ${index} >= ${middle})`;
   };
   return tree(0, choices.length);
}

// Shorter calculations are repeated: a name for them would save nothing.
const MIN_LENGTH = 64;

const TOKEN_RE = /(?:[A-Za-z_]\w*(?:<[^<>()]*>)?)?\(|[),[\]]/g;

/** Append text or a node to a list of parts, with neighboring texts as one. */
function append(parts, part) {
   if (typeof part === "string" && typeof parts.at(-1) === "string") parts[parts.length - 1] += part;
   else if (part !== "") parts.push(part);
}

function trimmed(parts) {
   const out = [...parts];
   if (typeof out[0] === "string") out[0] = out[0].trimStart();
   if (typeof out.at(-1) === "string") out[out.length - 1] = out.at(-1).trimEnd();
   return out;
}

/**
 * Read an expression into a list of strings and nodes. A node is a helper call, a
 * pick, or a calculation in parentheses that is long enough; the same text is the
 * same node. One pass, however deep it is nested.
 */
function readExpression(source) {
   const nodes = new Map();   // key -> node, each after those inside it
   const open = (fn, start) => ({ fn, start, args: [[]], starts: [start + fn.length + 1], brackets: 0 });
   const root = open("", -1);
   const stack = [root];
   let at = 0;

   for (const { 0: token, index } of source.matchAll(TOKEN_RE)) {
      const frame = stack.at(-1);
      append(frame.args.at(-1), source.slice(at, index));
      at = index + token.length;

      if (token.endsWith("(")) {
         stack.push(open(token.slice(0, -1), index));
      } else if (token === ")") {
         if (stack.length < 2) throw new Error("[hoistCalls] Unbalanced expression.");
         stack.pop();
         const parent = stack.at(-1).args.at(-1);
         const type = PICK_TYPES[frame.fn];
         const isHelper = HELPER_RE.test(frame.fn);
         if (!type && !isHelper && at - frame.start < MIN_LENGTH) {
            for (const part of [`${frame.fn}(`, ...frame.args[0], ")"]) append(parent, part);
            continue;
         }
         const args = type ? frame.args.map(trimmed) : frame.args;
         const key = `${frame.fn}(${args.map((parts) => parts.map((p) => (typeof p === "string" ? p : `\0${p.id}\0`)).join("")).join("\0,")})`;
         let node = nodes.get(key);
         if (!node) {
            const lengths = frame.starts.map((start, i) => (frame.starts[i + 1] ?? at) - start);
            node = {
               id: nodes.size, fn: type ? "_pick" : isHelper ? frame.fn : "_same", call: frame.fn,
               type, args, long: isLong(lengths), always: Boolean(type) || isHelper, uses: 0, scope: null,
            };
            nodes.set(key, node);
         }
         parent.push(node);
      } else {
         if (token === "[") frame.brackets++;
         else if (token === "]") frame.brackets--;
         if (token === "," && !frame.brackets && PICK_TYPES[frame.fn]) {
            frame.args.push([]);
            frame.starts.push(at);
         } else {
            append(frame.args.at(-1), token);
         }
      }
   }
   if (stack.length > 1) throw new Error("[hoistCalls] Unbalanced expression.");
   append(root.args[0], source.slice(at));
   return { expression: root.args[0], nodes: [...nodes.values()] };
}

/**
 * The same for several expressions of one function, which can share calculations.
 * @param {string[]} sources
 * @returns {{ decls: string, exprs: string[] }}
 */
export function hoistAll(sources) {
   const { decls, expr } = hoistCalls(sources.join(";"));
   return { decls, exprs: expr.split(";") };
}

/**
 * @param {string} source  a WGSL expression
 * @returns {{ decls: string, expr: string }} statements, and the expression that uses them
 */
export function hoistCalls(source) {
   const { expression, nodes: ordered } = readExpression(source);
   const root = { parent: null, depth: 0, nodes: [] };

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
         node.uses++;
      }
   };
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
      if (!node.always && node.uses < 2) continue;   // stays where it is
      const n = count.get(node.fn) ?? 0;
      count.set(node.fn, n + 1);
      node.name = `${node.fn}_v${n || ""}`;
      node.scope.nodes.push(node);
   }

   const call = (node) => `${node.call}(${write(node.args[0])})`;
   const write = (parts) => parts.map((part) => (typeof part === "string" ? part : part.name ?? call(part))).join("");
   const block = (scope) => scope.nodes.map((node) => {
      if (!node.type) return `     let ${node.name} = ${call(node)};\n`;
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
