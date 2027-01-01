/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// feeder.js
// =============================================================================
// Feeder — the canonical, read-only export of the Utomata DSL surface.
//
// It packs the lexicon (UtoLexicon.js, the vocabulary) and the construct
// defaults (UtoDefaults.js) into ONE flat list of UNIFORM records describing
// every authored symbol. Every record has the SAME shape:
//
//     { internal, dsl, category, note, tags, meta }
//
//   internal  the stable JS/WGSL name (never changes on a DSL rename)
//   dsl       accepted authored spelling(s)            (string[])
//   category  what kind of symbol it is                (string)
//   note      one-line human description               (string, may be "")
//   tags      optional grouping tags                   (string[])
//   meta      category-specific extras                 (object)
//
// This is deliberately PROCEDURAL and BORING: it adds no vocabulary and makes no
// decisions — it only reshapes what the lexicon already declares. `note`/`tags`
// are authored in the lexicon; `category`/`meta` are filled here, uniformly.
// Downstream consumers each write their OWN thin adapter over this feed:
//   - syntax highlighting (CodeMirror) — group `dsl` by `category` into token sets,
//   - documentation / language-ref generation — render `note` + signatures,
//   - the in-lib error handler — index `dsl` -> record to explain / suggest.
//
// The Feeder is to the Utomata DSL what a JSDoc/typedef dump is to JS.
// =============================================================================

import { UTO } from "./UtoLexicon.js";
import { UTO_DEFAULTS } from "./UtoDefaults.js";

/**
 * @typedef {Object} SymbolRecord
 * @property {string}   internal  stable JS/WGSL name
 * @property {string[]} dsl       accepted authored spelling(s)
 * @property {string}   category  symbol kind (e.g. "operator", "property", "enumValue")
 * @property {string}   note      one-line human description (may be "")
 * @property {string[]} tags      optional grouping tags
 * @property {object}   meta      category-specific extras
 */

function deepFreeze(value) {
   if (value && typeof value === "object" && !Object.isFrozen(value)) {
      Object.freeze(value);
      for (const k of Object.keys(value)) deepFreeze(value[k]);
   }
   return value;
}

const str = (v) => (typeof v === "string" ? v : "");
const list = (v) => (Array.isArray(v) ? [...v] : []);

/** Build one uniform record. */
function rec(internal, dsl, category, note, tags, meta) {
   return {
      internal,
      dsl: list(dsl),
      category,
      note: str(note),
      tags: list(tags),
      meta: meta ? { ...meta } : {},
   };
}

// =============================================================================
// Per-category extractors → uniform records
// =============================================================================

function constructs() {
   // The lexicon's "sigils": each marks a top-level construct (field, formation,
   // viewport, uniform, macro, trigger, stream). internal = the construct;
   // dsl = the sigil char; meta.live = whether it is parsed today.
   return Object.entries(UTO.sigils).map(([sigil, s]) =>
      rec(s.entity, [sigil], "construct", s.note, s.tags, {
         sigil,
         live: !!s.live,
      })
   );
}

function enumValues() {
   const out = [];
   for (const [kind, e] of Object.entries(UTO.enums)) {
      // Internal-only enums (e.g. the arith/store pair that `mode` fans out
      // into) are not authored — keep them out of the feed / highlighter.
      if (e.internal) continue;
      for (const [internal, v] of Object.entries(e.values)) {
         out.push(
            rec(internal, v.dsl, "enumValue", v.note, v.tags, {
               enum: kind,
               isDefault: internal === e.default,
            })
         );
      }
   }
   return out;
}

function operators() {
   return Object.entries(UTO.operators).map(([name, o]) =>
      rec(name, o.dsl ?? [name, ...(o.aliases ?? [])], "operator", o.note, o.tags, {
         arity: list(o.arity),
         variadic: o.variadic ? { ...o.variadic } : null,
         group: str(o.category),
         legacy: !!o.legacy,
         // Internal / automatic operators — kept in the feed (still valid +
         // highlighted) but excluded from the public language reference.
         hidden: !!o.hidden,
      })
   );
}

function constants() {
   return Object.entries(UTO.constants).map(([name, c]) =>
      rec(name, c.dsl ?? [name], "constant", c.note, c.tags, { legacy: (c.tags ?? []).includes("legacy") })
   );
}

function streams() {
   return Object.entries(UTO.streams).map(([name, s]) => rec(name, [`<${name}>`], "stream", s.note, [], {}));
}

function builtins() {
   return Object.entries(UTO.builtins).map(([backend, b]) =>
      rec(backend, b.dsl, "builtin", b.note, b.tags, {
         role: b.role,
         scope: b.scope,
         // Availability (where the user may write it), independent of `scope`
         // (which backend symbol-map carries it). `step` is global.
         global: !!b.global,
      })
   );
}

function fieldReads() {
   // Read-side metadata on a field reference (#A.dim, #A.step). The accessor
   // spelling sits on `dsl`; `meta.kind` carries its value shape.
   return Object.entries(UTO.fieldReads).map(([internal, r]) =>
      rec(internal, r.dsl, "fieldRead", r.note, r.tags, { kind: r.kind })
   );
}

function viewportReads() {
   return Object.entries(UTO.viewportReads).map(([internal, r]) =>
      rec(internal, r.dsl, "viewportRead", r.note, r.tags, { kind: r.kind, map: Boolean(r.map) })
   );
}

function properties() {
   const out = [];
   for (const [entity, props] of Object.entries(UTO.schema)) {
      for (const [internal, p] of Object.entries(props)) {
         // For enum props the authored default is the enum's own default (the
         // canonical spelling the user would type) — an explicit schema-level
         // `default` still wins (e.g. formation `primitive` is null/lazy). For
         // non-enum props the runtime default in UTO_DEFAULTS is authoritative.
         // (The internal config default in UTO_DEFAULTS can differ from the
         // authored default when a knob fans out — e.g. `mode` authors F32 but
         // its internal arithmetic config default is FLOAT.)
         const def = p.kind === "enum" && p.enum
            ? ("default" in p ? p.default : (UTO.enums[p.enum]?.default ?? null))
            : (UTO_DEFAULTS[entity]?.[internal] ?? null);
         out.push(
            rec(internal, p.dsl, "property", p.note, p.tags, {
               entity,
               kind: p.kind,
               enum: p.enum ?? null,
               default: def,
               wired: p.wired !== false,
            })
         );
      }
   }
   return out;
}

function grammar() {
   // Reducer/lattice keywords are object-form in the lexicon (keyword -> {note}).
   // `meta.isDefault` carries the table's default shape/blend/geometry (mirrors
   // enumValue), so docs/ref mark the default without a second source.
   const r = UTO.grammar.reducers;
   const l = UTO.grammar.lattice;
   const out = [];
   for (const [op, m] of Object.entries(r.ops)) out.push(rec(op, [op], "reducerOp", m.note, [], {}));
   for (const [sh, m] of Object.entries(r.shapes)) out.push(rec(sh, [sh], "reducerShape", m.note, [], { isDefault: sh === r.defaultShape }));
   for (const [k, m] of Object.entries(l.kinds)) out.push(rec(k, [k], "latticeKind", m.note, [], {}));
   for (const t of Object.values(l.tags)) {
      for (const [w, m] of Object.entries(t.words)) out.push(rec(w, [w], t.category, m.note, [], { isDefault: w === t.default }));
   }
   return out;
}

function triggerActions() {
   return Object.entries(UTO.triggers.actions).map(([verb, a]) =>
      rec(verb, [verb], "triggerAction", str(a.note), list(a.tags), {
         phase: a.phase ?? null,
         target: a.target ?? null,
      })
   );
}

function triggerPredicates() {
   // The `@on(<predicate>)` condition vocabulary. Heterogeneous lists in the
   // lexicon (field props, global clock idents, comparison operators, single-
   // cell components/operators) flattened to uniform records tagged by role.
   // `step` is intentionally emitted twice (fieldProp and clockIdent) — both
   // are real, and uniform records carry one role each.
   const p = UTO.triggers.predicate;
   const out = [];
   const add = (tokens, role) => {
      for (const tok of tokens ?? []) out.push(rec(tok, [tok], "triggerPredicate", "", [], { role }));
   };
   add(p.fieldProps, "fieldProp");
   add(p.clockIdents, "clockIdent");
   add(p.operators, "operator");
   add(p.cellComponents, "cellComponent");
   add(p.cellOperators, "cellOperator");
   return out;
}

// =============================================================================
// Feeder — assembles the full canonical feed (memoized).
// =============================================================================

export class Feeder {
   /**
    * The complete canonical description of the Utomata DSL surface: a flat list
    * of uniform {@link SymbolRecord}s plus the construct defaults. Frozen and
    * JSON-serializable. Built once, then cached.
    * @returns {{ symbols: SymbolRecord[], defaults: object }}
    */
   static feed() {
      if (Feeder._cache) return Feeder._cache;
      const symbols = [
         ...constructs(),
         ...enumValues(),
         ...operators(),
         ...constants(),
         ...streams(),
         ...builtins(),
         ...properties(),
         ...fieldReads(),
         ...viewportReads(),
         ...grammar(),
         ...triggerActions(),
         ...triggerPredicates(),
      ];
      Feeder._cache = deepFreeze({
         symbols,
         defaults: UTO_DEFAULTS,
      });
      return Feeder._cache;
   }

   /** All records of a given category, e.g. Feeder.byCategory("operator"). */
   static byCategory(category) {
      return Feeder.feed().symbols.filter((s) => s.category === category);
   }
}

Feeder._cache = null;

/** Convenience function form of {@link Feeder.feed}. */
export function getSyntaxFeed() {
   return Feeder.feed();
}

export default Feeder;
