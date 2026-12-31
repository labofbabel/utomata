/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Keeps a mistake in one block away from the others.
//
// While someone types, a block is often not a block for a moment: a `;` or a `}` is
// missing, or its name. Before the program is compiled, such a block gets back the
// text it last worked with, or is left out if there is none. So the compiler sees
// only whole blocks, and the rest of the program is compiled as if nothing happened.
//
// A block that is no longer found at all is only taken as deleted when nothing of it
// can be left: see `vanished`.

import { UtoSourceIndex } from "./UtoSourceIndex.js";

const SIGIL = { uniform: "\\$", macro: "&", field: "#", formation: "~", viewport: "\\^", trigger: "@" };
const OPENS = { uniform: "=", macro: "=", field: "\\{", formation: "\\{", viewport: "\\{", trigger: "\\(" };
const PAIR = { ")": "(", "]": "[", "}": "{" };

export const blockId = (block) => `${block.entityKind}:${block.name}`;
/**
 * The text with its block comments blanked, each place where it was. One that is
 * not closed is no comment: while it is typed, it must not reach for the end of the
 * next one and take the blocks between them along.
 */
export const blankComments = (text) => (text.includes("/*")
   ? text.replace(/\/\/[^\n]*|\/\*(?:(?!\/\*)[\s\S])*?\*\//g, (found) => (found[1] === "/" ? found : found.replace(/[^\n]/g, " ")))
   : text);

export const withoutComments = (text) => text.replace(/\/\/[^\n]*/g, "");

/** Where a second `name =` begins in what should be one expression: a `;` is missing before it. */
export function secondStatement(expr) {
   const blank = expr.replace(/\/\/[^\n]*/g, (comment) => " ".repeat(comment.length));
   const found = /[$&]?[A-Za-z_]\w*\s*=(?!=)/.exec(blank);
   return found && !/[=<>!]$/.test(blank.slice(0, found.index).trimEnd()) ? found.index : -1;
}

function isBalanced(text) {
   const open = [];
   for (const ch of text) {
      if ("([{".includes(ch)) open.push(ch);
      else if (PAIR[ch] && open.pop() !== PAIR[ch]) return false;
   }
   return open.length === 0;
}

/** Why a macro cannot be pasted into other blocks, or null. Its text could break them. */
export function macroProblem(value) {
   const text = withoutComments(value);
   if (secondStatement(text) >= 0) return "Missing ';' after";
   if (!isBalanced(text)) return "Brackets do not match in";
   if (/\/\*|\/\s*$/.test(text)) return "Unexpected '/' in";
   return null;
}

/**
 * Text that belongs to no block: [{ from, to }]. Comments don't count, nor the
 * `<!-- tab: name -->` lines that editors put between parts of a program.
 */
export function strayText(source, blocks) {
   const out = [];
   let at = 0;
   for (const { from, to } of [...blocks, { from: source.length, to: source.length }]) {
      const gap = source.slice(at, Math.max(at, from))
         .replace(/<!--[\s\S]*?-->|\/\/[^\n]*/g, (comment) => " ".repeat(comment.length));
      const first = gap.search(/[^\s;]/);
      if (first >= 0) out.push({ from: at + first, to: at + first + /^[^\n]*/.exec(gap.slice(first))[0].trimEnd().length });
      at = Math.max(at, to);
   }
   return out;
}

export class SourceRepair {
   /**
    * @param {string} source
    * @param {UtoSourceIndex} index    of source
    * @param {Set<string>} broken      ids of blocks that are not whole
    * @param {{ texts: Map<string, string>, order: string[], stray: Set<string> }} good  what each
    *   block last worked with, and the text that was between blocks then
    */
   constructor(source, index, broken, good) {
      const { blocks } = index;
      const ids = new Set(blocks.map(blockId));
      const stray = strayText(source, blocks);
      const unsound = blocks.filter((b) => broken.has(blockId(b)) || !b.structurallySound);

      // Blocks that ran and are not found now. Deleted, unless there is new text that
      // no block has, or a broken block that can be what became of them.
      const remains = stray.some(({ from, to }) => !good.stray.has(source.slice(from, to)));
      const vanished = good.order.filter((id) => !ids.has(id) && good.texts.has(id)).filter((id) => {
         if (remains) return true;
         const [kind, name] = id.split(":");
         // A broken block nobody has seen before may be this one with a damaged name.
         if (unsound.some((b) => b.entityKind === kind && !good.order.includes(blockId(b)))) return true;
         const header = new RegExp(`${SIGIL[kind]}${name}\\s*${OPENS[kind]}`);
         return unsound.some((b) => header.test(source.slice(b.from, b.to)));
      });

      /** id -> { gone }: what does not follow the text now. */
      this.held = new Map();
      this.stray = stray;

      const edits = [];
      for (const block of unsound) {
         const id = blockId(block);
         const twin = blocks.some((b) => b !== block && blockId(b) === id && !unsound.includes(b));
         const first = !this.held.has(id);
         if (!twin) this.held.set(id, { gone: false });
         edits.push({ from: block.from, to: block.to, id, text: !twin && first ? good.texts.get(id) ?? "" : "" });
      }
      for (const id of vanished) {
         this.held.set(id, { gone: true });
         // After the one it followed, so that the order of the fields stays.
         const before = good.order.slice(0, good.order.indexOf(id)).reverse();
         const anchor = before.map((b) => blocks.findLast((x) => blockId(x) === b)).find(Boolean);
         const at = anchor ? anchor.to : 0;
         edits.push({ from: at, to: at, id, text: good.texts.get(id) });
      }
      // An insertion after a block that is replaced itself goes after the replacement.
      edits.sort((a, b) => a.from - b.from || a.to - b.to);

      this.pieces = [];   // { at, length, from, id? }: where the parts of the text come from
      let text = "", at = 0;
      const add = (part, from, id) => {
         if (part) this.pieces.push({ at: text.length, length: part.length, from, id });
         text += part;
      };
      for (const { from, to, id, text: replacement } of edits) {
         add(source.slice(at, from), at);
         add(`\n${replacement}\n`, from, id);
         at = Math.max(at, to);
      }
      add(source.slice(at), at);
      this.source = edits.length ? text : source;
      this.changed = edits.length > 0;
      this.index = edits.length ? UtoSourceIndex.fromSource(text) : index;
   }

   /** Where a place in the repaired text is in the author's, and whose old text it is in. */
   locate(position) {
      if (!this.changed) return { position, id: null };
      const piece = this.pieces.findLast((p) => p.at <= position);
      if (!piece) return { position: 0, id: null };
      if (piece.id) return { position: piece.from, id: piece.id };
      return { position: piece.from + Math.min(position - piece.at, piece.length), id: null };
   }
}
