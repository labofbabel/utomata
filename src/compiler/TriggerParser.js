/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// TriggerParser.js
//
// Parses one or more named trigger blocks:
//
// Predicate vocabulary (global-clock identifiers, comparison operators) is
// sourced from the canonical lexicon via lexiconQueries.js. Field/property/action
// whitelists remain injected by the caller (see set* methods).
//
//   @normalFlow(#A.step % 10 == 0) {
//     step(#A);
//   }
//
//   @analysisRegulator(#Analyzer.step == 50) {
//     stop(#Analyzer);
//     reset(#Probe);
//   }
//
// This parser is intentionally forgiving. Invalid references, predicates,
// actions, or targets are reported and dropped rather than thrown.
//
// Supported predicate forms:
//
//   #field.property == integer
//     -> comparison
//
//   #field.property % positiveInteger == integer
//     -> periodic
//
// Action grammar:
//
//   verb(#field);
//   step(#field, count);
//   run(#field, expression);
//
// Output shape:
//
//   {
//     triggers: [
//       {
//         kind: "trigger",
//         name: "normalFlow",
//         predicate: {
//           kind: "comparison" | "periodic",
//           source: "#A",
//           property: "step",
//           op: "==",
//           value: 10,
//           // periodic only:
//           every: 10,
//           phase: 0
//         },
//         actions: [
//           { verb: "step", field: "#A" }
//         ],
//         errors: [],
//         warnings: []
//       }
//     ],
//     errors: [],
//     warnings: []
//   }

import {
   getTriggerClockIdents,
   getTriggerPredicateOperators,
   getTriggerCellComponents,
   getTriggerCellOperators,
} from '../lang/lexiconQueries.js';

/** Steps of one step(#A, count): they all belong to one tick, and a slip of the finger must not freeze it. */
const MAX_STEP_COUNT = 1000;

class TriggerParser {
   constructor() {
      this.validFields = new Set();
      this.validProperties = new Set();
      this.validActions = new Set();
   }

   setValidFields(names) {
      this.validFields = new Set(names);
   }

   setValidProperties(names) {
      this.validProperties = new Set(names);
   }

   setValidActions(names) {
      this.validActions = new Set(names);
   }

   parse(source) {
      const triggers = [];
      const errors = [];
      const warnings = [];
      // Comments become spaces, so they can stand anywhere and never run.
      const c = new Cursor(String(source ?? '').replace(/\/\/[^\r\n]*/g, (m) => ' '.repeat(m.length)));

      c.skipWhitespace();

      while (!c.eof()) {
         const node = this.#parseTrigger(c, errors, warnings);
         if (node) triggers.push(node);

         c.skipWhitespace();

         // Guard against non-progress in malformed input.
         // In a well-formed compiler pipeline this should not be needed,
         // but it prevents live-coding stalls.
         if (!c.eof() && !c.peekIs('@')) {
            warnings.push(`Skipped unexpected content at position ${c.pos}`);
            c.resyncTo('@');
         }
      }

      return { triggers, errors, warnings };
   }

   // ---------------------------------------------------------------------
   // trigger block
   // ---------------------------------------------------------------------

   #parseTrigger(c, topErrors, topWarnings) {
      const start = c.pos;
      const blockErrors = [];
      const blockWarnings = [];

      if (!c.consume('@')) {
         topErrors.push(`Expected "@" sigil at position ${c.pos}`);
         c.resyncTo('@');
         return null;
      }

      // Explicitly reject ##... as a likely malformed field ref or accidental
      // double sigil. A trigger name cannot begin with "#".
      if (c.peekIs('#')) {
         topErrors.push(`Invalid trigger name at position ${c.pos}: found "##"`);
         c.resyncTo('@');
         if (c.pos === start) c.advance();
         return null;
      }

      const name = c.readIdent();
      if (!name) {
         topErrors.push(`Expected trigger name after "@" at position ${c.pos}`);
         c.resyncTo('@');
         return null;
      }

      if (!c.consume('(')) {
         topErrors.push(`Expected "(" after trigger name "${name}" at position ${c.pos}`);
         c.resyncTo('@');
         return null;
      }

      const predicate = this.#parsePredicate(c, blockErrors, blockWarnings);

      if (!c.consume(')')) {
         blockErrors.push(`Expected ")" closing predicate for trigger "${name}" at position ${c.pos}`);
         c.skipUntil('{');
      }

      if (!c.consume('{')) {
         topErrors.push(`Expected "{" opening action body for trigger "${name}" at position ${c.pos}`);
         c.resyncTo('@');
         return null;
      }

      const actions = this.#parseActions(c, blockErrors, blockWarnings);

      if (!c.consume('}')) {
         blockErrors.push(`Expected "}" closing action body for trigger "${name}" at position ${c.pos}`);
         c.resyncTo('@');
      }

      // A trigger without an unambiguous predicate is not useful to the scheduler.
      // Drop the whole block.
      if (!predicate) {
         topErrors.push(...blockErrors);
         topWarnings.push(...blockWarnings);
         return null;
      }

      return {
         kind: "trigger",
         name,
         predicate,
         actions,
         errors: blockErrors,
         warnings: blockWarnings
      };
   }

   // ---------------------------------------------------------------------
   // predicate
   // ---------------------------------------------------------------------

   #parsePredicate(c, errors, warnings) {
      // Two predicate shapes:
      //   #A.step % 10 == 0   — a field's step      (source = "#A")
      //   step % 10 == 0      — the global clock     (source = null)
      //   tick == 100         — the global clock
      let source = null;   // null => global scheduler clock
      let property = null;

      c.skipWhitespace();

      if (c.peekIs('#')) {
         const ref = this.#parseFieldRef(c);

         if (!ref) {
            errors.push(`Predicate must begin with #field.property or #field[x,y].c, e.g. #A.step or #A[0,0].x > 0.2`);
            c.skipUntil(')');
            return null;
         }
         if (!this.validFields.has(ref.field)) {
            errors.push(`Unknown field "${ref.field}" in predicate — trigger ignored`);
            c.skipUntil(')');
            return null;
         }

         // Single-cell field-value predicate: #A[x,y].component < | > value
         // Evaluated on the values the tick left (see Scheduler.settle).
         if (c.peekIs('[')) {
            const coords = this.#parseSampleCoords(c, errors);
            if (coords === undefined) {
               c.skipUntil(')');
               return null;
            }
            coords.y ??= coords.x;
            if (coords.z !== undefined) {
               errors.push(`Cell predicates take one or two coordinates, e.g. ${ref.field}[0.5, 0.5].x > 0.5`);
               c.skipUntil(')');
               return null;
            }
            if (!c.consume('.')) {
               errors.push(`Expected a component (.x/.y/.z) after ${ref.field}[...]`);
               c.skipUntil(')');
               return null;
            }
            const component = c.readIdent();
            if (!getTriggerCellComponents().includes(component)) {
               errors.push(`Cell predicate component must be one of ${getTriggerCellComponents().join(', ')}, got "${component || '?'}"`);
               c.skipUntil(')');
               return null;
            }
            const op = c.readOperator();
            if (!getTriggerCellOperators().includes(op)) {
               errors.push(`Cell predicate operator must be one of ${getTriggerCellOperators().join(', ')}, got "${op || '?'}"`);
               c.skipUntil(')');
               return null;
            }
            const value = c.readNumber();
            if (value === null) {
               errors.push(`Expected a number after "${op}" in cell predicate`);
               c.skipUntil(')');
               return null;
            }
            return {
               kind: "fieldCell",
               source: ref.field,
               coords,
               component,
               op,
               value,
            };
         }

         if (!ref.property) {
            errors.push(`Predicate must reference a field property (#A.step) or a cell (#A[0,0].x > v), got "${ref.field}"`);
            c.skipUntil(')');
            return null;
         }
         if (!this.validProperties.has(ref.property)) {
            errors.push(`Unknown property "${ref.property}" on ${ref.field} — trigger ignored`);
            c.skipUntil(')');
            return null;
         }

         source = ref.field;
         property = ref.property;
      } else {
         // Global-clock predicate: a bare "step" or "tick".
         const ident = c.readIdent();
         if (getTriggerClockIdents().includes(ident)) {
            source = null;
            property = ident;
         } else {
            errors.push(`Predicate must be a field property (#A.step) or the global clock (step / tick), got "${ident || '?'}"`);
            c.skipUntil(')');
            return null;
         }
      }

      let every = null;

      if (c.consume('%')) {
         every = c.readInteger();

         if (every === null) {
            errors.push(`Expected an integer after "%" in predicate`);
            c.skipUntil(')');
            return null;
         }

         if (every <= 0) {
            errors.push(`Modulo interval must be a positive integer, got ${every}`);
            c.skipUntil(')');
            return null;
         }
      }

      const op = c.readOperator();

      if (!getTriggerPredicateOperators().includes(op)) {
         errors.push(`Only "==" is supported in trigger predicates today, got "${op || '?'}"`);
         c.skipUntil(')');
         return null;
      }

      const value = c.readInteger();

      if (value === null) {
         errors.push(`Expected an integer value after "==" in predicate`);
         c.skipUntil(')');
         return null;
      }

      // If this is a modulo predicate, normalize the phase into the safe
      // remainder range. This lets "#A.step % 10 == 20" behave the same as
      // "#A.step % 10 == 0" rather than becoming impossible.
      if (every !== null) {
         if (value < 0 || value >= every) {
            errors.push(`Modulo phase must be between 0 and ${every - 1}, got ${value}`);
            c.skipUntil(')');
            return null;
         }

         return {
            kind: "periodic",
            source,
            property,
            op: "==",
            every,
            phase: value,
            value
         };
      }

      return {
         kind: "comparison",
         source,
         property,
         op: "==",
         value
      };
   }

   // ---------------------------------------------------------------------
   // actions
   // ---------------------------------------------------------------------

   #parseActions(c, errors, warnings) {
      const actions = [];

      c.skipWhitespace();

      while (!c.eof() && !c.peekIs('}')) {
         if (c.consume(';')) {   // an empty statement
            c.skipWhitespace();
            continue;
         }

         const verb = c.readIdent();

         if (!verb) {
            errors.push(`Expected an action verb, e.g. step, reset, stop`);
            c.skipUntilOneOf([';', '\n', '}']);
            c.consume(';');
            c.skipWhitespace();
            continue;
         }

         if (!c.consume('(')) {
            errors.push(`Expected "(" after action verb "${verb}"`);
            c.skipUntilOneOf([';', '\n', '}']);
            c.consume(';');
            c.skipWhitespace();
            continue;
         }

         // Lifecycle actions: flush() / end() / halt() take no arguments.
         if (verb === "flush" || verb === "end" || verb === "halt") {
            if (!c.consume(')')) {
               errors.push(`Expected ")" closing "${verb}()"`);
               c.skipUntilOneOf([';', '\n', '}']);
            }

            this.#consumeActionEnd(c, errors, warnings, verb);

            if (!this.validActions.has(verb)) {
               errors.push(`Unknown action verb "${verb}" — action skipped`);
               continue;
            }

            actions.push({ verb });
            continue;
         }

         // Input action: next() or next(key) — advance an input binding. The
         // key (if any) is an opaque identifier the host resolves; bare next()
         // means "advance the whole combination". The engine only relays it.
         if (verb === "next") {
            c.skipWhitespace();

            let key = null;
            if (!c.peekIs(')')) {
               key = c.readIdent();
               if (!key) {
                  errors.push(`next(...) expects a binding key or no args, e.g. next(dim) or next()`);
                  c.skipUntil(')');
               }
            }

            if (!c.consume(')')) {
               errors.push(`Expected ")" closing "next(...)"`);
               c.skipUntilOneOf([';', '\n', '}']);
            }

            this.#consumeActionEnd(c, errors, warnings, verb);

            if (!this.validActions.has(verb)) {
               errors.push(`Unknown action verb "next" — action skipped`);
               continue;
            }

            actions.push({ verb: "next", key: key || null });
            continue;
         }

         // Output action: emit(#field[, [x,y]], key).
         // Its old name, log, parses the same way to give one clear error.
         if (verb === "emit" || verb === "log") {
            let emitAction = this.#parseEmitArgs(c, errors);

            if (!c.consume(')')) {
               errors.push(`Expected ")" closing "emit(...)"`);
               emitAction = null;
               c.skipUntilOneOf([';', '\n', '}']);
            }

            this.#consumeActionEnd(c, errors, warnings, verb);

            if (!this.validActions.has(verb)) {
               errors.push(verb === "log"
                  ? `log(...) in a trigger is now emit(...) — action skipped`
                  : `Unknown action verb "emit" — action skipped`);
               continue;
            }

            if (emitAction) actions.push(emitAction);
            continue;
         }

         const target = this.#parseTarget(c, errors, verb);

         if (!c.consume(')')) {
            errors.push(`Expected ")" closing action "${verb}"`);
            c.skipUntilOneOf([';', '\n', '}']);
         }

         if (!c.consume(';')) {
            c.skipWhitespace();

            // Lenient semicolon recovery:
            // If the next token is clearly another action or the block end,
            // assume the semicolon was omitted.
            if (c.eof() || c.peekIs('}') || c.nextLooksLikeIdent()) {
               warnings.push(`Missing ";" after "${verb}(...)" — assumed end of statement`);
            } else {
               errors.push(`Expected ";" after action "${verb}"`);
               c.skipUntilOneOf(['\n', '}']);
            }
         }

         c.skipWhitespace();

         if (!this.validActions.has(verb)) {
            errors.push(`Unknown action verb "${verb}" — action skipped`);
            continue;
         }

         if (!target) continue;   // reported

         if (!this.validFields.has(target.field)) {
            errors.push(`Unknown field "${target.field}" in action "${verb}" — action skipped`);
            continue;
         }

         actions.push({ verb, ...target });
      }

      return actions;
   }

   /**
    * One field, and for step() how many: `#A` or `#A, 20`. For run() the rule to
    * go on with: `#A, &other`, whose macro is text by now. Null after an error.
    */
   #parseTarget(c, errors, verb) {
      const fail = (message) => {
         errors.push(message);
         c.skipUntilOneOf([')', ';', '}', '\n']);
         return null;
      };

      c.skipWhitespace();
      if (c.peekIs(')')) return fail(`Action "${verb}" requires a target field`);

      const ref = this.#parseFieldRef(c);
      if (!ref) return fail(`Expected a plain field reference, e.g. #A, as target of "${verb}"`);
      if (ref.property) {
         return fail(`Action targets must be plain field references, e.g. #A, got "${ref.field}.${ref.property}" — action skipped`);
      }

      const field = ref.field;
      if (!c.consume(',')) return { field };

      if (verb === "run") {
         const rule = this.#readRule(c);
         if (rule.commas === 0 && rule.src) return { field, rule: { src: rule.src, from: rule.from } };
         errors.push(rule.src
            ? `run() takes a field and one rule, such as run(${field}, &other)`
            : `run(${field}, ) needs a rule after the comma, such as run(${field}, &other)`);
         return null;
      }

      c.skipWhitespace();
      if (c.peekIs('#')) {
         const next = this.#parseFieldRef(c)?.field ?? '#B';
         return fail(`${verb}() takes one field. Write ${verb}(${field}); ${verb}(${next});`);
      }
      if (verb !== "step") return fail(`${verb}() takes one field and nothing else`);

      const start = c.pos;
      c.skipUntilOneOf([')', ';', '}', '\n']);
      const text = c.src.slice(start, c.pos).trim();
      const count = /^\d+$/.test(text) ? Number(text) : NaN;
      if (count >= 1 && count <= MAX_STEP_COUNT) return { field, count };
      return fail(`step(${field}, ${text}): the number of steps must be a whole number from 1 to ${MAX_STEP_COUNT}`);
   }

   /** The text up to the ")" that closes the action, and how many commas split it. */
   #readRule(c) {
      c.skipWhitespace();
      const from = c.pos;
      let depth = 0, commas = 0;
      while (!c.eof()) {
         const ch = c.peek();
         if (depth === 0 && ch === ')') break;
         if ("([{".includes(ch)) depth++;
         else if (")]}".includes(ch)) depth--;
         else if (ch === ',' && depth === 0) commas++;
         c.advance();
      }
      return { src: c.src.slice(from, c.pos).trim(), from, commas };
   }

   // Lenient statement terminator (shared by flush/end/emit branches). Mirrors
   // the inline ";" recovery used by the generic action path.
   #consumeActionEnd(c, errors, warnings, verb) {
      if (!c.consume(';')) {
         c.skipWhitespace();

         if (c.eof() || c.peekIs('}') || c.nextLooksLikeIdent()) {
            warnings.push(`Missing ";" after "${verb}(...)" — assumed end of statement`);
         } else {
            errors.push(`Expected ";" after action "${verb}"`);
            c.skipUntilOneOf(['\n', '}']);
         }
      }

      c.skipWhitespace();
   }

   // emit(#field[x,y][.x|.y|.z][, key]). Returns the action node
   // { verb:"emit", field, coords:{x,y?,z?}|null, channel:string|null, component? } or null.
   //
   // The channel key is OPTIONAL. With a key, the read is delivered to that
   // output channel (a host concern; the parser only checks the key is a
   // plain identifier). Without one, `channel` is null and the read goes to the
   // host as a `output.text` event: a keyless diagnostic print that needs no
   // channel registered, which is the only form usable in an embedded player
   // (capsules carry no output-channel bindings).
   #parseEmitArgs(c, errors) {
      const ref = this.#parseFieldRef(c);

      if (!ref) {
         errors.push(`emit(...) expects a field reference first, e.g. emit(#A, key)`);
         c.skipUntil(')');
         return null;
      }

      if (ref.property) {
         errors.push(`emit component sampling requires coordinates, e.g. emit(#A[0,0].x, key)`);
         c.skipUntil(')');
         return null;
      }

      if (!this.validFields.has(ref.field)) {
         errors.push(`Unknown field "${ref.field}" in emit(...) — action skipped`);
         c.skipUntil(')');
         return null;
      }

      // Optional sample coordinates: [x], [x, y] or [x, y, z] (may be negative
      // under SIGNED).
      let coords = null;

      c.skipWhitespace();
      if (c.peekIs('[')) {
         coords = this.#parseSampleCoords(c, errors);
         if (coords === undefined) {
            c.skipUntil(')');
            return null;
         }
      }

      // Only single-component cell sampling is supported, not general swizzles.
      let component;
      c.skipWhitespace();
      if (c.consume('.')) {
         component = c.readIdent();
         if (!coords || !['x', 'y', 'z'].includes(component)) {
            errors.push(`emit sample component must be .x, .y, or .z after the coordinates`);
            c.skipUntil(')');
            return null;
         }
      }
      const selection = component ? { component } : {};

      // No key → keyless diagnostic read (channel null). `emit(#A[0,0])`.
      c.skipWhitespace();
      if (!c.consume(',')) {
         if (!c.peekIs(')')) {
            errors.push(`Expected an output-channel comma or closing ")" after the emit target`);
            c.skipUntil(')');
            return null;
         }
         return { verb: "emit", field: ref.field, coords, channel: null, ...selection };
      }

      const channel = c.readIdent();

      if (!channel) {
         errors.push(`emit(...) output key must be an identifier, e.g. emit(#A, frames) — or omit it for plain text`);
         c.skipUntil(')');
         return null;
      }

      return { verb: "emit", field: ref.field, coords, channel, ...selection };
   }

   // [x], [x, y] or [x, y, z] sample coords (the compiler fits them to the
   // field's axes).
   // Returns { x, y?, z? } or undefined on parse error.
   #parseSampleCoords(c, errors) {
      if (!c.consume('[')) return undefined;

      const nums = [];
      for (;;) {
         c.skipWhitespace();
         const n = c.readNumber();
         if (n === null) {
            errors.push(`Expected a number in sample coords, e.g. [0, 0.5]`);
            return undefined;
         }
         nums.push(n);
         c.skipWhitespace();
         if (c.consume(']')) break;
         if (nums.length === 3 || !c.consume(',')) {
            errors.push(`Expected "," or "]" in sample coords — [x], [x, y] or [x, y, z]`);
            return undefined;
         }
      }

      const [x, y, z] = nums;
      const coords = { x };
      if (y !== undefined) coords.y = y;
      if (z !== undefined) coords.z = z;
      return coords;
   }

   #parseFieldRef(c) {
      c.skipWhitespace();

      const start = c.pos;

      if (!c.consumeRaw('#')) return null;

      // Guard against ##A. This is ambiguous and should not silently become #A.
      if (c.peekIs('#')) {
         c.pos = start;
         return null;
      }

      const name = c.readIdent();

      if (!name) {
         c.pos = start;
         return null;
      }

      let property = null;

      if (c.consumeRaw('.')) {
         property = c.readIdent();

         if (!property) {
            // "#A." is not a clean field ref. Restore so the caller can recover.
            c.pos = start;
            return null;
         }
      }

      return {
         field: `#${name}`,
         property
      };
   }
}

// -----------------------------------------------------------------------
// cursor
// -----------------------------------------------------------------------

class Cursor {
   constructor(src) {
      this.src = String(src ?? '');
      this.pos = 0;
   }

   eof() {
      return this.pos >= this.src.length;
   }

   peek() {
      return this.src[this.pos] ?? '';
   }

   peekIs(s) {
      return this.src.startsWith(s, this.pos);
   }

   advance() {
      return this.src[this.pos++] ?? '';
   }

   skipWhitespace() {
      while (!this.eof() && /\s/.test(this.peek())) {
         this.pos++;
      }
   }

   consume(s) {
      this.skipWhitespace();

      if (this.peekIs(s)) {
         this.pos += s.length;
         return true;
      }

      return false;
   }

   // Raw consume does not skip whitespace.
   // Useful inside compact tokens like #A.step.
   consumeRaw(s) {
      if (this.peekIs(s)) {
         this.pos += s.length;
         return true;
      }

      return false;
   }

   readIdent() {
      this.skipWhitespace();

      const start = this.pos;
      const first = this.peek();

      if (!/[A-Za-z_]/.test(first)) {
         return '';
      }

      this.pos++;

      while (!this.eof() && /[A-Za-z0-9_]/.test(this.peek())) {
         this.pos++;
      }

      return this.src.slice(start, this.pos);
   }

   readInteger() {
      this.skipWhitespace();

      const start = this.pos;

      if (this.peek() === '-') {
         this.pos++;
      }

      let sawDigit = false;

      while (!this.eof() && /[0-9]/.test(this.peek())) {
         this.pos++;
         sawDigit = true;
      }

      if (!sawDigit) {
         this.pos = start;
         return null;
      }

      // Reject decimal-looking fragments like "10.5" by refusing to read
      // a number if the immediate next char is a dot.
      if (this.peek() === '.') {
         this.pos = start;
         return null;
      }

      const raw = this.src.slice(start, this.pos);
      const n = Number(raw);

      if (!Number.isSafeInteger(n)) {
         this.pos = start;
         return null;
      }

      return n;
   }

   // Signed decimal number (e.g. 0, -1, 0.5, -0.25). Used for sample coords,
   // which may be negative under SIGNED coordDom. Returns null if none.
   readNumber() {
      this.skipWhitespace();

      const start = this.pos;

      if (this.peek() === '-' || this.peek() === '+') {
         this.pos++;
      }

      let sawDigit = false;

      while (!this.eof() && /[0-9]/.test(this.peek())) {
         this.pos++;
         sawDigit = true;
      }

      if (this.peek() === '.') {
         this.pos++;
         while (!this.eof() && /[0-9]/.test(this.peek())) {
            this.pos++;
            sawDigit = true;
         }
      }

      if (!sawDigit) {
         this.pos = start;
         return null;
      }

      const n = Number(this.src.slice(start, this.pos));

      if (!Number.isFinite(n)) {
         this.pos = start;
         return null;
      }

      return n;
   }

   readOperator() {
      this.skipWhitespace();

      const ops = ['==', '!=', '<=', '>=', '<', '>', '&&', '||'];

      for (const op of ops) {
         if (this.peekIs(op)) {
            this.pos += op.length;
            return op;
         }
      }

      return '';
   }

   nextLooksLikeIdent() {
      this.skipWhitespace();
      return /[A-Za-z_]/.test(this.peek());
   }

   skipUntil(s) {
      while (!this.eof() && !this.peekIs(s)) {
         this.pos++;
      }
   }

   skipUntilOneOf(tokens) {
      while (!this.eof() && !tokens.some(t => this.peekIs(t))) {
         this.pos++;
      }
   }

   resyncTo(token) {
      while (!this.eof() && !this.peekIs(token)) {
         this.pos++;
      }
   }
}

export { TriggerParser };