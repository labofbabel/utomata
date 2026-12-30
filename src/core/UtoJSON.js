/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// core/UtoJSON.js
// ============================================================================
// A program as JSON, for tools that read and edit sketches. Pure functions, no
// GPU and no engine instance.
//
//   toJSON(source)          source → { v, program }
//   fromJSON(json)          { v, program } → readable source
//   patch(source, changes)  edit parts of a source in place
//
//   { "v": 1, "program": {
//       "&k":    "mlt(C,2)",
//       "#A":    { "dim": "(64,64,1)", "run": "add(#A,&k)" },
//       "@stop": { "when": "step==3", "do": "stop(#A);" } } }
//
// Keys are names as the language writes them, in source order. Expressions are
// text in the codec's tight form, so a program keeps its hash through JSON (apart
// from a name defined twice or a stray ";", which are not kept).
// Whether the program is valid is for compile() to say, not for this file.
// ============================================================================

import { UtoSourceIndex } from "../compiler/UtoSourceIndex.js";
import { propAcceptedNames, resolvePropName } from "../lang/lexiconQueries.js";
import { TAB_MARKER_RE, canonicalizeProgram, formatProgram } from "./UtoBlobCodec.js";

export const PROGRAM_JSON_VERSION = 1;

const KEY_RE = /^[$&#~^@][A-Za-z_][A-Za-z0-9_]*$/;
const PROP_RE = /^[A-Za-z_][A-Za-z0-9_]*$/;

const isValueKey = (key) => key[0] === "&" || key[0] === "$";
const ENTITY = { "#": "field", "~": "formation", "^": "viewport" };

/** One name for all spellings of a property: `pos` and `position` are the same. */
const propId = (key, name) => {
   const internal = resolvePropName(ENTITY[key[0]], name);
   return internal === null ? name : propAcceptedNames(ENTITY[key[0]], internal)[0];
};

const isObject = (x) => x !== null && typeof x === "object" && !Array.isArray(x);

// --- source → JSON -----------------------------------------------------------

/**
 * A program's source as JSON. Comments and layout are not kept. A name defined
 * twice appears once, with the definition the engine uses (the last). Property
 * names are spelled as in the source.
 * @param {string} source
 * @returns {{ v: 1, program: Record<string, string | Record<string, string>> }}
 * @throws if a definition is unfinished, or there is text that is not part of one
 */
export function toJSON(source) {
   const program = {};
   for (const def of readProgram(source).defs) {
      program[def.key] = def.value
         ? canonicalizeProgram(def.value.text)
         : Object.fromEntries(new Map(def.parts.map((p) => [
            propId(def.key, p.name), [p.name, canonicalizeProgram(p.text)],
         ])).values());
   }
   return { v: PROGRAM_JSON_VERSION, program };
}

/**
 * Every definition with the position of its parts. Comments and tab markers
 * are blanked out first, so positions are the same in `text` and `source`.
 */
function readProgram(source) {
   const src = String(source ?? "");
   const spaces = (m) => m.replace(/[^\r\n]/g, " ");
   const text = src.replace(TAB_MARKER_RE, spaces).replace(/\/\/[^\r\n]*/g, spaces);

   const fail = (at, message) => {
      const line = text.slice(0, at).split("\n").length;
      throw new Error(`line ${line}: ${message}`);
   };
   // Nothing may be lost, and leftover text can matter: `&cfg;` in a block can
   // expand to properties.
   const onlySpace = (from, to) => {
      const at = text.slice(from, to).search(/[^\s;]/);
      if (at === -1) return;
      const word = text.slice(from + at, to).split(/[\r\n]/)[0].trim().slice(0, 40);
      fail(from + at, `"${word}" is not part of a definition`);
   };
   const range = (name, from, to) => {
      while (from < to && /\s/.test(text[from])) from++;
      while (to > from && /\s/.test(text[to - 1])) to--;
      return { name, from, to, text: text.slice(from, to) };
   };
   const check = (key, part) => {
      const problem = valueProblem(key, part.name, part.text);
      if (problem) fail(part.from, problem);
      return part;
   };

   const defs = [];
   let at = 0;
   for (const block of UtoSourceIndex.fromSource(text).blocks) {
      onlySpace(at, block.from);
      at = block.to;
      if (block.structuralStatus !== "complete") {
         fail(block.from, block.structuralErrors[0]?.message ?? `${block.name} is unfinished`);
      }

      const key = text[block.from] + block.name;
      const def = { key, from: block.from, to: block.to };
      if (isValueKey(key)) {
         const [value] = block.properties;
         def.value = check(key, range(null, value.from, value.to));
      } else if (key[0] === "@") {
         const [when, body] = block.properties;
         def.parts = [check(key, range("when", when.from, when.to)), check(key, range("do", body.from, body.to))];
      } else {
         def.open = text.indexOf("{", block.from);
         def.close = block.to - 1;
         def.parts = [];
         const statement = /[\s;]*([A-Za-z_][A-Za-z0-9_]*)\s*=([^;]*);/y;
         let next = def.open + 1;
         for (;;) {
            statement.lastIndex = next;
            const m = statement.exec(text);
            if (!m || statement.lastIndex > def.close) break;
            const end = statement.lastIndex;
            const part = range(m[1], end - 1 - m[2].length, end - 1);
            part.start = m.index + m[0].indexOf(m[1]);
            part.end = end;
            def.parts.push(check(key, part));
            next = end;
         }
         onlySpace(next, def.close);
      }
      defs.push(def);
   }
   onlySpace(at, text.length);
   return { src, text, defs };
}

/** What stops `value` from standing where it is, or null. */
function valueProblem(key, prop, value) {
   const where = prop ? `${key}.${prop}` : key;
   if (typeof value !== "string") return `${where} must be text, for example "3"`;

   const tight = canonicalizeProgram(value);
   if (!tight && prop !== "do" && key[0] !== "&") return `${where} is empty`;

   const open = [];
   for (const c of tight.replace(/[=!<>]=/g, "")) {
      if ("([{".includes(c)) open.push(")]}"["([{".indexOf(c)]);
      else if (")]}".includes(c) && open.pop() !== c) return `${where} has an unmatched "${c}"`;
      else if (c === "=" && !open.length) return `${where} contains "=" (is a ";" missing?)`;
      // Only a macro may hold ";" inside brackets: anything else ends there.
      else if (c === ";" && !(prop === "do" && !open.length) && !(key[0] === "&" && open.length)) {
         return `${where} contains ";"`;
      }
   }
   return open.length ? `${where} is missing a "${open.pop()}"` : null;
}

// --- JSON → source -----------------------------------------------------------

/**
 * The readable source of a program's JSON.
 * @param {{ v: 1, program: object }} json
 * @returns {string}
 * @throws if the JSON does not have the shape toJSON() gives
 */
export function fromJSON(json) {
   if (!isObject(json) || !isObject(json.program)) {
      throw new Error("expected { v, program }, as toJSON() returns");
   }
   if (json.v !== PROGRAM_JSON_VERSION) {
      throw new Error(`unsupported program JSON version ${json.v} (this build reads v${PROGRAM_JSON_VERSION})`);
   }
   checkShape(json.program, false);
   return formatProgram(Object.entries(json.program).map(([key, def]) => {
      if (isValueKey(key)) return `${key}=${canonicalizeProgram(def)};`;
      if (key[0] === "@") return `${key}(${canonicalizeProgram(def.when)}){${statements(def.do).map((s) => `${s};`).join("")}}`;
      return `${key}{${Object.entries(def).map(([name, v]) => `${name}=${canonicalizeProgram(v)};`).join("")}}`;
   }).join(""));
}

/** Throws unless `program` has the right shape. In changes, null removes. */
function checkShape(program, isChange) {
   const fail = (message) => { throw new Error(message); };
   for (const [key, def] of Object.entries(program)) {
      if (!KEY_RE.test(key)) fail(`"${key}" is not a name: expected one of $ & # ~ ^ @ and an identifier, such as "#A"`);
      if (isChange && def === null) continue;
      if (isValueKey(key)) {
         const problem = valueProblem(key, null, def);
         if (problem) fail(problem);
         continue;
      }
      if (!isObject(def)) fail(`${key} must be an object, for example ${key[0] === "@" ? '{ "when": "step==3", "do": "stop(#A)" }' : '{ "dim": "(64,64)" }'}`);
      const seen = new Map();
      for (const [name, value] of Object.entries(def)) {
         const id = propId(key, name);
         if (seen.has(id)) fail(`${key}: "${seen.get(id)}" and "${name}" are the same property`);
         seen.set(id, name);
         if (!PROP_RE.test(name)) fail(`${key}: "${name}" is not a property name`);
         if (key[0] === "@" && name !== "when" && name !== "do") fail(`${key} has only "when" and "do", not "${name}"`);
         if (isChange && value === null) {
            if (key[0] === "@") fail(`${key}.${name} cannot be removed`);
            continue;
         }
         const problem = valueProblem(key, name, value);
         if (problem) fail(problem);
      }
      if (key[0] === "@" && !isChange && !("when" in def && "do" in def)) fail(`${key} needs "when" and "do"`);
   }
}

/** The statements of a trigger body, tight. No brackets hold a ";" in one. */
const statements = (body) => canonicalizeProgram(body).split(";").filter(Boolean);

// --- editing source in place -------------------------------------------------

/**
 * Change parts of a source and leave the rest as written, comments included.
 * `changes` is shaped like `toJSON(source).program` and holds only what
 * changes; null removes. A new definition goes after the last of its kind.
 *
 *   patch(source, { "#A": { run: "add(#A, 0.1)", set: null }, "&k": "3", "~old": null })
 *
 * @param {string} source
 * @param {object} changes
 * @returns {string}
 */
export function patch(source, changes) {
   if (!isObject(changes)) throw new Error('expected an object of changes, for example { "#A": { "run": "0" } }');
   checkShape(changes, true);

   const want = toJSON(source).program;
   let out = String(source ?? "");
   for (const [key, change] of Object.entries(changes)) {
      if (change === null) {
         delete want[key];
         out = removeAll(out, (defs) => defs.filter((d) => d.key === key).map((d) => [d.from, d.to]));
      } else if (!(key in want)) {
         const def = isObject(change)
            ? Object.fromEntries(Object.entries(change).filter(([, v]) => v !== null))
            : change;
         checkShape({ [key]: def }, false);
         want[key] = tighten(def);
         out = addDefinition(out, key, def);
      } else if (isValueKey(key)) {
         want[key] = tighten(change);
         out = setValue(out, key, null, change);
      } else {
         for (const [given, value] of Object.entries(change)) {
            const id = propId(key, given);
            const same = (n) => propId(key, n) === id;
            const name = Object.keys(want[key]).find(same) ?? given;   // the source keeps its spelling
            if (value === null) {
               delete want[key][name];
               out = removeAll(out, (defs) => lastDef(defs, key).parts.filter((p) => same(p.name)).map((p) => [p.start, p.end]));
            } else {
               const known = Object.hasOwn(want[key], name);
               want[key][name] = tighten(value, name);
               out = known ? setValue(out, key, name, value) : addProperty(out, key, name, value);
            }
         }
      }
   }

   if (sorted(toJSON(out).program) !== sorted(want)) {
      throw new Error("patch: the edited source does not match the changes; nothing was changed");
   }
   return out;
}

const lastDef = (defs, key) => defs.findLast((d) => d.key === key);

const tighten = (x, name) => (isObject(x)
   ? Object.fromEntries(Object.entries(x).map(([k, v]) => [k, tighten(v, k)]))
   : name === "do" ? doText(x) : canonicalizeProgram(x));

const doText = (body) => statements(body).map((s) => `${s};`).join("");

const sorted = (program) => JSON.stringify(Object.keys(program).sort().map((key) => [
   key, isObject(program[key]) ? Object.entries(program[key]).sort(([a], [b]) => (a < b ? -1 : 1)) : program[key],
]));

/** Replace a range, with the line endings the source uses. */
function splice(src, from, to, text) {
   const eol = src.includes("\r\n") ? "\r\n" : "\n";
   return src.slice(0, from) + text.replace(/\r?\n/g, eol) + src.slice(to);
}

/** The indent the source uses for properties. */
const indentOf = (text) => /\n([ \t]+)[A-Za-z_][A-Za-z0-9_]*\s*=/.exec(text)?.[1] ?? "   ";

/** A value as it goes into the source: as given, or spaced out if it was tight. */
function layout(value, inBlock = true) {
   if (/\s/.test(value.trim()) && !value.includes("//") && !value.includes("<!--")) return value.trim();
   const text = formatProgram(inBlock ? `#x{x=${canonicalizeProgram(value)};}` : `&x=${canonicalizeProgram(value)};`);
   return text.slice(text.indexOf("=") + 1, text.lastIndexOf(";")).trim();
}

function setValue(source, key, name, value) {
   const { src, defs } = readProgram(source);
   const def = lastDef(defs, key);
   const part = name === null ? def.value : def.parts.findLast((p) => p.name === name);
   if (tighten(value, name) === tighten(part.text, name)) return src;
   if (name !== "do") return splice(src, part.from, part.to, layout(value, name !== null));

   const lines = statements(value).map((s) => `${layout(s)};`);
   const before = src.slice(src.lastIndexOf("\n", part.from - 1) + 1, part.from);
   return splice(src, part.from, part.to, lines.join(/^\s*$/.test(before) ? `\n${before}` : " "));
}

function addProperty(source, key, name, value) {
   const { src, text, defs } = readProgram(source);
   const { parts, open, close } = lastDef(defs, key);
   const statement = `${name} = ${layout(value)};`;

   if (!parts.length) {
      const end = open + 1 + src.slice(open + 1, close).trimEnd().length;
      return splice(src, end, close, `\n${indentOf(text)}${statement}\n`);
   }
   const last = parts.at(-1);
   const before = src.slice(src.lastIndexOf("\n", last.start) + 1, last.start);
   if (!/^\s*$/.test(before)) return splice(src, last.end, last.end, ` ${statement}`);

   const at = afterLine(text, last.end, close);
   return splice(src, at, at, `\n${before}${statement}`);
}

function addDefinition(source, key, def) {
   const { src, text, defs } = readProgram(source);
   let body;
   if (isValueKey(key)) body = `${key} = ${layout(def, false)};`;
   else {
      const [head, lines] = key[0] === "@"
         ? [`${key}(${layout(def.when)})`, statements(def.do).map((s) => `${layout(s)};`)]
         : [key, Object.entries(def).map(([name, v]) => `${name} = ${layout(v)};`)];
      body = `${head} {\n${lines.map((l) => `${indentOf(text)}${l}\n`).join("")}}`;
   }

   const last = defs.findLast((d) => d.key[0] === key[0]);
   if (!last) {
      const end = src.trimEnd().length;
      return splice(src, end, src.length, `${end ? "\n\n" : ""}${body}\n`);
   }
   const at = afterLine(text, last.to, text.length);
   const more = at < text.length && !/[\r\n]/.test(text[at]);
   return splice(src, at, at, `${isValueKey(key) ? "\n" : "\n\n"}${body}${more ? "\n" : ""}`);
}

/** The end of the line `at` is on, if only a comment follows; otherwise `at`. */
function afterLine(text, at, limit) {
   const rest = /^[^\r\n]*/.exec(text.slice(at, limit))[0];
   return rest.trim() || at + rest.length === limit && limit < text.length ? at : at + rest.length;
}

/** Remove every range `find` gives, one at a time as positions shift. */
function removeAll(source, find) {
   let out = source;
   for (;;) {
      const { src, text, defs } = readProgram(out);
      const range = find(defs)[0];
      if (!range) return out;
      let [from, to] = range;

      const lineStart = text.lastIndexOf("\n", from - 1) + 1;
      const newline = text.indexOf("\n", to);
      const lineEnd = newline === -1 ? text.length : newline + 1;
      if (!src.slice(lineStart, from).trim() && !text.slice(to, lineEnd).trim()) {
         // Alone on its lines: they go, with a comment at the end of the last.
         [from, to] = [lineStart, lineEnd];
         const blankBefore = from === 0 || /\n[ \t\r]*\n$/.test(src.slice(0, from));
         if (blankBefore) to += /^(?:[ \t\r]*\n)?/.exec(src.slice(to))[0].length;
      } else {
         to += /^[ \t]*/.exec(text.slice(to))[0].length;
      }
      out = src.slice(0, from) + src.slice(to);
   }
}
