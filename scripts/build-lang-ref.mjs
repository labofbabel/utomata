/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// scripts/build-lang-ref.mjs
// =============================================================================
// Generate docs/LANGUAGE.md, the Utomata language reference, from feeder.json.
//
// The same generator builds the reference on utomata.net, there with site
// frontmatter added. Keep the two copies in step when the reference changes.
//
// PURE TRANSFORM: feed JSON -> markdown. Top-level sections (H2): Constructs,
// Fields, Formations, Viewports, Triggers, Operators, Constants, I/O. Operators
// marked `hidden` in the lexicon are omitted. Output uses plain Markdown only:
// headings, lists, inline code, ```uto fences, bold/italic, blockquotes and
// pipe tables.
//
// Usage:
//   node scripts/build-lang-ref.mjs            # write + report
//   node scripts/build-lang-ref.mjs --check    # exit 1 if out of date
// =============================================================================

import { existsSync, readFileSync, writeFileSync } from "node:fs";
import { dirname, resolve } from "node:path";
import { fileURLToPath } from "node:url";
import { createHash } from "node:crypto";

const HERE = dirname(fileURLToPath(import.meta.url));
const REPO = resolve(HERE, "..");
const OUT_PATH = resolve(REPO, "docs/LANGUAGE.md");

const FEED_PATH = resolve(REPO, "dist", "feeder.json");
const checkMode = process.argv.includes("--check");

const feedRaw = readFileSync(FEED_PATH, "utf8");
const feed = JSON.parse(feedRaw);
const feedSha = createHash("sha256").update(feedRaw).digest("hex").slice(0, 12);
const byCat = (c) => feed.symbols.filter((s) => s.category === c);

// ---- markdown helpers -------------------------------------------------------

const code = (s) => "`" + s + "`";
const lines = [];
const push = (...l) => lines.push(...l);
const blank = () => lines.push("");
const cell = (s) => String(s ?? "").replace(/\|/g, "\\|");

function table(headers, rows) {
   if (!rows.length) return;
   push(`| ${headers.map(cell).join(" | ")} |`);
   push(`| ${headers.map(() => "---").join(" | ")} |`);
   for (const row of rows) push(`| ${row.map(cell).join(" | ")} |`);
   blank();
}

// ---- derived lookups --------------------------------------------------------

const ENUM_VALUES = {};
const ENUM_SPELLING = {};
for (const s of byCat("enumValue")) {
   const kind = s.meta.enum;
   (ENUM_VALUES[kind] ??= []).push({ spelling: s.dsl[0] ?? s.internal, note: s.note, isDefault: !!s.meta.isDefault });
   (ENUM_SPELLING[kind] ??= {})[s.internal] = s.dsl[0] ?? s.internal;
}

const REFERENCED_ENUMS = new Set(byCat("property").filter((s) => s.meta.enum).map((s) => s.meta.enum));
const ORPHAN_ENUMS = Object.keys(ENUM_VALUES).filter((k) => !REFERENCED_ENUMS.has(k));

function nonEnumDefault(meta) {
   const v = meta.default;
   if (v === null || v === undefined) return "";
   if (Array.isArray(v)) return code(`(${v.join(", ")})`);
   return code(String(v));
}

function signature(name, arity, variadic) {
   const counts = arity?.length ? arity : [0];
   const max = Math.max(...counts);
   const args = "abcdefgh".split("").slice(0, max);
   return `${name}(${args.join(", ")}${variadic ? (args.length ? ", " : "") + "…" : ""})`;
}

// The one place a lexicon note is touched, and it only ever APPENDS a flag the
// lexicon itself set. Everything published inside a table cell comes through
// here or straight off the symbol; nothing in this file rewrites prose.
// Whitespace is collapsed because a table cell cannot show it anyway and a
// stray double space in the lexicon becomes an invisible diff here. That is
// formatting, not rewording: no word is added, removed or changed.
const note = (s) =>
   (String(s.note ?? "").replace(/\s+/g, " ").trim() + (s.meta.wired === false ? " *(not yet wired)*" : "")).trim();

// ---- property tables --------------------------------------------------------
// One table per KIND of property rather than one table with a Type column.
//
// The Type column held four values repeated across thirty-nine rows and said
// nothing a heading could not say once. Splitting on it also gives enums the
// room they always needed: the old shape expanded an enum into continuation
// rows with two blank leading cells — which reads as missing data, not as "same
// property" — and, worse, it printed the PROPERTY's description on the default
// VALUE's row. The default was therefore the one value in every enum whose own
// meaning never appeared anywhere: F32, SIGNED, SOURCE, WRAP, QUAD, TAU, FACE,
// NEAREST and AUTO were all undocumented in the published page.
//
// A viewport has only `vec` properties, so it emits one table and no empty
// headings — the shape collapses to fit whatever the lexicon actually has.
const propsOf = (entity, kinds) =>
   byCat("property").filter((s) => s.meta.entity === entity && kinds.includes(s.meta.kind));

// The short names, once for all properties.
const shortNames = new Map();
for (const s of byCat("property")) if (s.dsl.length > 1) shortNames.set(s.dsl[0], s.dsl.slice(1));

function valueTable(entity, kinds, heading, blurb) {
   const rows = propsOf(entity, kinds).map((s) => [code(s.dsl[0] ?? s.internal), nonEnumDefault(s.meta), note(s)]);
   if (!rows.length) return;
   push(`### ${heading}`);
   blank();
   push(blurb);
   blank();
   table(["Property", "Default", "Description"], rows);
}

// An H4 per enum: the property's name is the heading, its own description is
// the paragraph under it, and every accepted value gets a full-width row. Three
// pieces of information, three slots, one meaning each.
//
// H4 and no deeper on purpose: reachable by search, but out of the way of a
// table of contents that lists H2 and H3.
function modeTables(entity, heading, blurb) {
   const enums = propsOf(entity, ["enum"]);
   if (!enums.length) return;
   push(`### ${heading}`);
   blank();
   push(blurb);
   blank();
   for (const s of enums) {
      push(`#### ${code(s.dsl[0] ?? s.internal)}`);
      blank();
      push(note(s));
      blank();
      table(["Value", "Description"], (ENUM_VALUES[s.meta.enum] ?? []).map((v) =>
         [code(v.spelling) + (v.isDefault ? " *(default)*" : ""), v.note]));
   }
}

function propertySections(entity, label, declaredIn, expressions = "Evaluated for every element, on every step.") {
   valueTable(entity, ["vec", "int"], `${label} values`,
      `Fixed values, set once in the ${declaredIn} block. Not re-evaluated as the program runs.`);
   valueTable(entity, ["expr"], `${label} expressions`,
      expressions);
   modeTables(entity, `${label} modes`,
      "Each of these takes one of a fixed set of values. The default applies when the property is omitted.");
}

const builtinsScope = (scope) => byCat("builtin").filter((s) => s.meta.scope === scope);
const builtinRow = (s) => [code(s.dsl[0] ?? s.internal), s.meta.role ?? "", note(s)];

// ---- grammar groups ---------------------------------------------------------
// Reducers and lattices were one table each with a Role column that mixed two
// unrelated axes: what a token IS (`value`, `coord`) alongside which grammar
// slot it fills (`operator`, `region shape`, `blend mode`). Sorting by neither,
// so scannable by neither. Now the slot is a heading and the column is gone;
// what remains in a table is one axis at a time.
function grammarGroup(heading, cats, markDefault) {
   const rows = [];
   for (const cat of cats) {
      for (const s of byCat(cat)) {
         rows.push([code(s.internal) + (markDefault && s.meta.isDefault ? " *(default)*" : ""), note(s)]);
      }
   }
   if (!rows.length) return;
   push(`#### ${heading}`);
   blank();
   table(["Name", "Description"], rows);
}

// The body identifiers keep a second column, because there the distinction is
// real and per-row: `V` is a value and `U` is a coordinate, and that is the
// thing a reader most needs to know before using one.
function bodyIdentifiers(scope) {
   const rows = builtinsScope(scope).map(builtinRow);
   if (!rows.length) return;
   push("#### Body identifiers");
   blank();
   table(["Name", "Type", "Description"], rows);
}

const predicatesByRole = (role) => byCat("triggerPredicate").filter((s) => s.meta.role === role).map((s) => s.dsl[0]);

// =============================================================================
// document
// =============================================================================

push("# Utomata Language Reference");
blank();
push("> Generated from the Utomata lexicon, the same source the engine is built from, so it lists the language exactly as implemented. This is a dictionary rather than a tutorial: the manual at [utomata.net](https://utomata.net) explains the same vocabulary in prose.");
blank();
push("The complete formal vocabulary of Utomata, organised by the construct each symbol belongs to. Syntax and usage are covered in the prose guides.");
blank();

// ===== Constructs =====
push("A value is three numbers. A shorter one repeats its last: `a`, `(a)` and `(a, a)` are `(a, a, a)`, and `(a, b)` is `(a, b, b)`. This holds for every value and coordinate. `dim` is the exception: a missing axis is 1 cell.");
push("");
push("## Constructs");
blank();
push("Top-level named forms. Each is written as its marker followed by a name you choose — `#heat`, `~mesh`, `$speed`.");
blank();

// Two columns, not three. The old table split `&name` from **macro** across a
// Marker and a Construct column, which made the reader assemble the spelling
// from two cells that always agreed. The marker IS the construct, so `&macro`
// says both at once.
//
// The `<stream>` form is the one thing here that is not sigil + name: the
// construct is bracketed, so the closing `>` has to come from somewhere and the
// lexicon carries only the opening sigil.
//
// NOTE ON PROSE: every description below is the lexicon's `note`, verbatim.
// This file does not reword them — see "prose contract" at the foot of this
// script for what happens when a note is not fit to publish.
const CONSTRUCT_FORM = { stream: "<stream>" };
table(["Construct", "Description"], byCat("construct").map((s) => [
   code(CONSTRUCT_FORM[s.internal] ?? `${s.meta.sigil ?? s.dsl[0]}${s.internal}`),
   note(s),
]));

// ===== Fields =====
push("## Fields");
blank();
push("Declared inside a `#field { … }` block.");
blank();
propertySections("field", "Field", "`#field { … }`");

push("### Field built-ins");
blank();
push("Identifiers available inside a field's `set` / `run` expressions, and metadata read from any field reference.");
blank();
table(["Name", "Role", "Description"], [
   ...[...builtinsScope("cell"), ...byCat("builtin").filter((s) => s.meta.global)].map(builtinRow),
   ...byCat("fieldRead").map((s) => [code(`#field.${s.dsl[0] ?? s.internal}`), "read", s.note]),
]);

push("### Reducers");
blank();
push("Traverse a region of a field and accumulate an expression at each visited cell: `#field.OP(lo, hi){ … }`.");
blank();
grammarGroup("Operators", ["reducerOp"], false);
grammarGroup("Region shapes", ["reducerShape", "reducerBlend"], true);
bodyIdentifiers("reducer");

push("### Lattice");
blank();
push("Evaluate an expression at regular lattice points and blend the results: `LATT[coord]{ … }`.");
blank();
push("Tags change how it works: `LATT.CUBE[coord]{ … }`, `LATT.LINEAR.CUBE[coord]{ … }`. They go in any order, at most one from each group below; a group's default applies when none is given.");
blank();
grammarGroup("Families", ["latticeKind"], false);
grammarGroup("Geometries", ["latticeGeometry"], true);
grammarGroup("Blend modes", ["latticeBlend"], true);
push("`MIN`, `MAX` and `SUM` visit more points than a blend: 3 on `LINE`, 9 on `RECT`, 13 on `TRI`, 27 on `CUBE`. They return the combined value only. To use the nearest point itself, for its colour or position, visit the points again with `SUM` and count only the one whose distance equals the `MIN`.");
blank();
grammarGroup("Precision", ["latticePrecision"], true);
bodyIdentifiers("lattice");

// ===== Formations =====
push("## Formations");
blank();
push("Declared inside a `~formation { … }` block.");
blank();
propertySections("formation", "Formation", "`~formation { … }`");

push("### Formation built-ins");
blank();
push("Identifiers available inside a formation's expressions.");
blank();
table(["Name", "Role", "Description"], builtinsScope("formation").map(builtinRow));

// ===== Viewports =====
push("## Viewports");
blank();
push("Declared inside a `^viewport { … }` block. `projection` is `(near, far, fov)`; a fov of `0` selects orthographic projection, nonzero selects perspective.");
blank();
propertySections("viewport", "Viewport", "`^viewport { … }`",
   "One value for the whole viewport, evaluated each time it is drawn, e.g. `look = mlt(#A[0, 0], 0.02)`. There is no cell to compute for, so `C` is not available, a lookup names its cell in `[ ]`, and a reducer its region. A viewport cannot read another viewport.\n\nMoving the camera by hand takes over from `position`, `look` and `up` until the view is reset.");

push("### Reading a viewport");
blank();
push("A field reads a viewport as a picture of the field's own size.");
blank();
table(["Form", "Gives"], [
   [code("^cam"), "colour"],
   ...byCat("viewportRead").filter((s) => s.meta.map).map((s) => [code(`^cam.${s.dsl[0]}`), s.note]),
]);
blank();
push("Each takes coordinates like a field: `^cam.depth(1, 0)` is one cell to the right, `^cam.depth[0, 0]` a fixed place. The picture ends at its edge, whatever the field's `bound`. Depth has the same value in `x`, `y` and `z`. A field keeps values within its `value_domain`: store distances with `REAL` and normals with `SIGNED` or `REAL`.");
blank();
push("```uto");
push("#photo { run = mix(^cam, (0.8, 0.8, 0.9), clp(div(^cam.depth, 5), 0, 1)); }   // haze");
push("```");
blank();
push("Fields and formations also read where its camera is, one value for the whole viewport:");
blank();
table(["Form", "Gives"], byCat("viewportRead").filter((s) => !s.meta.map).map((s) => [code(`^cam.${s.dsl[0]}`), s.note]));
blank();
push("In a field it is the camera of the picture `^cam` has in the same step, so a field that moves the camera reads the place of the step before. In a formation it is the camera as the picture is drawn. A viewport cannot read another viewport.");
blank();
push("### Lights");
blank();
push("A viewport has up to four directional lights, which add up. List them with `arr`, one row for each: `light` takes the colours and `light_direction` the directions, in the same order. A single value in either one is used for all.");
blank();
push("```uto\n^main {\n  light = arr((1, 0.9, 0.7), (0.1, 0.2, 0.5));\n  light_direction = arr((1, -1, -0.5), (-1, 0, -1));\n}\n```");
blank();
push("Each row is an expression. `arr` can only be the whole value of these two properties, or of `i_position` in a formation, where `arr(a, b)` stretches an instance from one point to the other.");
blank();

// ===== Short names =====
push("## Short names");
blank();
push("These properties also have a short name, which works the same:");
blank();
table(["Property", "Short"], [...shortNames].map(([full, short]) => [code(full), short.map(code).join(", ")]));

// ===== Triggers =====
push("## Triggers");
blank();
push("### Conditions");
blank();
push("A `@on(…)` predicate compares runtime state. The accepted vocabulary:");
blank();
table(["Predicate", "Tokens", "Operators"],
   [
      ["Field step property", predicatesByRole("fieldProp"), predicatesByRole("operator")],
      ["Global clock identifiers", predicatesByRole("clockIdent"), predicatesByRole("operator")],
      ["Single cell, `#A[x, y].x > 0.5`", predicatesByRole("cellComponent"), predicatesByRole("cellOperator")],
   ].filter(([, t]) => t.length).map(([label, t, ops]) => [label, t.map(code).join(", "), ops.map(code).join(", ")]));

push("### Timing");
blank();
push("Conditions are tested once per step, after the step has finished and all of them on the same state. The actions then run in source order, before the next step begins. So the delay is always the same, whatever the condition, the speed or the kind of run: a condition that becomes true on step `N` has its effect on step `N + 1`. After `set(#A)`, step `N + 1` shows the seed, other fields read the seed on it too, and `run` starts from the step after it.");
blank();
push("- A condition on a cell or `step == N` fires once, when it becomes true, and again only after it has been false. `step % N == P` fires on every matching step.");
push("- A cell is compared as the 32-bit number it holds. A field with a coarser format rounds first: `0.5` in a `U8` field is `0.50196`, which is `> 0.5`. Put the threshold between two values the field can hold, as in `> 9.5` for a count that should reach 10.");
push("- Testing a cell makes the program wait for the GPU after each step. This costs time, never accuracy.");
blank();
push("### Actions");
blank();
push("Actions a trigger may dispatch when its condition is met.");
blank();
table(["Action", "Phase", "Description"], byCat("triggerAction").map((s) => [
   code(s.meta.target === "field" ? `${s.internal}(#field)` : `${s.internal}(…)`), s.meta.phase ?? "", s.note,
]));

// ===== Operators =====
const OP_GROUPS = [
   ["arith", "Arithmetic"], ["compare", "Comparison"], ["trig", "Trigonometry"],
   ["vector", "Vector"], ["domain", "Domain"], ["random", "Random"],
];
const visibleOps = byCat("operator").filter((s) => !s.meta.hidden);
const opRows = (ops) => ops.map((s) => {
   const name = s.dsl[0] ?? s.internal;
   let desc = s.note;
   const aliases = s.dsl.slice(1);
   if (aliases.length) desc += ` *(alias: ${aliases.map(code).join(", ")})*`;
   return [code(signature(name, s.meta.arity, s.meta.variadic)), desc];
});

push("## Operators");
blank();
push("All operators take and return three-channel values; mathematically scalar results are splatted to all channels. Short spellings are canonical.");
blank();
for (const [group, title] of OP_GROUPS) {
   const ops = visibleOps.filter((o) => o.meta.group === group);
   if (!ops.length) continue;
   push(`### ${title}`);
   blank();
   table(["Signature", "Description"], opRows(ops));
}

// ===== Constants =====
push("## Constants");
blank();
push("Reserved value identifiers, available as bare names in any expression.");
blank();
table(["Name", "Description"], byCat("constant").map((s) => [
   code(s.internal), s.note + ((s.tags ?? []).includes("legacy") ? " *(legacy)*" : ""),
]));

// ===== Input streams =====
blank();
push("## Input streams");
blank();
push("Read like a field: `<webcam>`, `<webcam>(1, 0)`, `<webcam>[0, 0]`, `<webcam>.AVG[-1, 1]`, `<webcam>.dim`. These are built in, and are 0 while they are off. A page can feed others under names of its own.");
blank();
table(["Name", "Description"], byCat("stream").map((s) => [code(s.dsl[0]), s.note]));

// =============================================================================
// write + report
// =============================================================================

// =============================================================================
// prose contract
// =============================================================================
// Every word this page publishes that is not a heading is a lexicon `note`,
// carried verbatim. That is deliberate — prose belongs in
// src/lang/UtoLexicon.js, and this script only decides where it
// goes — but it has one consequence worth guarding: a note written for an
// engineer is published, unedited, to a public reference.
//
// So rather than a rewrite map here (which would put a second, competing copy
// of the prose in this repo and let the two drift), the rule is enforced by
// REPORTING. A note that is unfit to publish is named, with its text, and the
// fix is made in the lexicon where every other consumer gets it too.
//
// Findings go to stderr and never fail the build.
const PROSE_RULES = [
   [/\S+\.md\b/, "points at a file path — a reader of the published page cannot follow it"],
   [/\(\s*see\s/i, "carries a parenthetical cross-reference meant for a maintainer"],
   [/\b(TODO|FIXME|XXX|HACK|WIP)\b/, "contains a code-comment marker"],
];

const proseFindings = [];
for (const s of feed.symbols) {
   const text = String(s.note ?? "");
   if (!text) continue;
   // First matching rule only. One bad note is one finding — reporting it twice
   // because two patterns both caught it makes the list look longer than the
   // work, which is how a warning list stops being read.
   const why = PROSE_RULES.find(([pattern]) => pattern.test(text))?.[1];
   if (why) proseFindings.push(`${s.category} \`${s.internal}\`: ${why}\n      "${text}"`);
}

// Drift between a note and the vocabulary it describes. An enum property's note
// often names its accepted values in prose; the lexicon stores each value under
// an INTERNAL key with a possibly different `dsl` spelling, and a note that
// quotes the internal key tells the reader to type a token the parser rejects.
// That is how `filter` came to document INTERPOLATE when the language only
// accepts INTERP — invisible to every test, wrong in the one place it matters.
for (const s of byCat("property").filter((s) => s.meta.enum)) {
   const spellings = ENUM_SPELLING[s.meta.enum] ?? {};
   for (const word of String(s.note ?? "").match(/\b[A-Z][A-Z0-9_]{1,}\b/g) ?? []) {
      const real = spellings[word];
      if (real && real !== word) {
         proseFindings.push(
            `property \`${s.dsl[0] ?? s.internal}\`: its note says ${word}, but the accepted spelling is ${real}\n` +
            `      "${s.note}"`);
      }
   }
}

if (proseFindings.length) {
   console.error(`\n${proseFindings.length} lexicon note(s) not fit to publish — fix in src/lang/UtoLexicon.js:`);
   for (const f of proseFindings) console.error(`  - ${f}`);
}

const output = lines.join("\n").replace(/\n{3,}/g, "\n\n").trimEnd() + "\n";

if (checkMode) {
   let current = "";
   try { current = readFileSync(OUT_PATH, "utf8"); } catch {}
   if (current !== output) {
      console.error("✗ language.md is OUT OF DATE — run `npm run build:lang`.");
      process.exit(1);
   }
   console.log("✓ language.md is up to date.");
   process.exit(0);
}

writeFileSync(OUT_PATH, output);
console.log(`reference → docs/LANGUAGE.md`);
console.log(`  from feed sha256:${feedSha} · ${feed.symbols.length} symbols`);

const hiddenOps = byCat("operator").filter((s) => s.meta.hidden).map((s) => s.dsl[0]);
if (hiddenOps.length) console.log(`\nhidden operators (excluded from ref): ${hiddenOps.join(", ")}`);
if (ORPHAN_ENUMS.length) console.log(`orphan enums (no DSL property references them — omitted): ${ORPHAN_ENUMS.join(", ")}`);

const empty = feed.symbols.filter((s) => !s.note);
console.log(`\ncoverage: ${feed.symbols.length - empty.length}/${feed.symbols.length} symbols have descriptions`);
if (empty.length) {
   const grouped = {};
   for (const s of empty) (grouped[s.category] ??= []).push(s.internal);
   console.log("noteless (self-describing tokens — predicate operators/components, no note needed):");
   for (const [cat, names] of Object.entries(grouped)) console.log(`  ${cat}: ${[...new Set(names)].join(", ")}`);
}
