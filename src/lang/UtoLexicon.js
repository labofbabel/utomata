/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtoLexicon.js
// =============================================================================
// The Utomata language lexicon — the single, canonical definition of the
// language's vocabulary.
//
// The compiler, the WGSL backends and the scheduler read their vocabulary from
// here (most through lexiconQueries.js), and scripts/export-feed.mjs publishes
// it as feeder.json. The data reflects the language exactly as it behaves.
//
// DESIGN PRINCIPLES
// -----------------------------------------------------------------------------
//   - Single source of truth. Derived views (e.g. the old identifier Set) are
//     COMPUTED from these tables, never hand-maintained in parallel.
//   - Canonical-vs-alias is modeled explicitly everywhere, even at zero aliases.
//   - Pure data + pure functions. No imports from compiler/backend/runtime,
//     so there are no cycles and the whole surface is trivially testable.
//   - Frozen and immutable (deep).
//   - One discoverable namespace (`UTO`) that reads like a spec.
// =============================================================================


// -----------------------------------------------------------------------------
// deepFreeze — recursively freeze plain objects/arrays so the lexicon is
// genuinely immutable. (Sets are frozen shallowly; their contents are strings.)
// -----------------------------------------------------------------------------
function deepFreeze(value) {
   if (value && typeof value === "object" && !Object.isFrozen(value)) {
      Object.freeze(value);
      for (const key of Object.keys(value)) {
         deepFreeze(value[key]);
      }
   }
   return value;
}


// =============================================================================
// 1. SIGILS  (category: lexical markers for top-level CONSTRUCTS)
// =============================================================================
// A sigil is the leading character that introduces a named top-level construct
// (a field, formation, viewport, uniform, macro, trigger, or input
// stream). `entity` is the construct it marks; `live` is whether it is parsed
// today. The feeder exposes this category as `constructs` (a clearer name than
// "sigils") with the sigil char carried as data.
// -----------------------------------------------------------------------------
export const UTO_SIGILS = deepFreeze({
   "&": { entity: "macro",     live: true, note: "reusable expression, expanded before compiling" },
   "#": { entity: "field",     live: true, note: "GPU-computed field" },
   "~": { entity: "formation", live: true, note: "renderable geometry formation" },
   "^": { entity: "viewport",  live: true, note: "named camera / scene viewport" },
   "$": { entity: "uniform",   live: true, note: "runtime-controlled uniform parameter" },
   "@": { entity: "trigger",   live: true, note: "trigger block (in an expression, a legacy absolute-lookup token)" },
   "<": { entity: "stream",    live: true, note: "input stream: pictures or signals from outside the program, read like a field" },
});


// =============================================================================
// 2. ENUMS  (category: closed value domains + accepted spellings)
// =============================================================================
// Each enum: { canonical: [...], default, aliases: { spelling -> canonical } }.
// `aliases` keys are matched case-insensitively by normalizeEnum().
//
// This table is the consolidation of THREE current copies of the same
// knowledge:
//   - UtoCompiler `_readFieldX` readers (with their accepted spellings)
//   - core/Field.js `_normalizeX` methods (duplicate spellings)
//   - wgsl/WGSLProfiles.js frozen FIELD_* enums (canonical sets)
//
// Defaults below mirror UTO_DEFAULTS (UtoCommon) / WGSLProfiles / the render
// engine's effective defaults as they stand today.
// -----------------------------------------------------------------------------
// Each enum is keyed by ITS INTERNAL VALUE (the string the JS/WGSL pipeline
// compares against). `dsl: [...]` lists the accepted authored spelling(s) for
// that value — case-insensitive. Renaming/aliasing DSL syntax = edit a `dsl`
// array; the internal value (`default`, `enumConstants`, all consumers) never
// moves. `default` is an internal value.
export const UTO_ENUMS = deepFreeze({
   // Field numeric type — the SINGLE authored knob for value representation.
   // Each value fans out, via `maps`, into the internal (arith, store) pair the
   // pipeline consumes separately: `arith` selects float vs fixed-point
   // arithmetic, `store` the at-rest texture format. The fan-out happens once,
   // at the compiler's field-config boundary (resolveFieldMode() below).
   // NOTE: the internal `arith`/`store` concepts stay distinct (profiles,
   // runtime, containment all branch on them independently) — `mode` is purely
   // the authored surface that unifies the two mutually-exclusive axes.
   mode: {
      default: "F32",
      values: {
         F32: { dsl: ["F32"], maps: { arith: "FLOAT", store: "F32" }, note: "32-bit float — full precision (default)" },
         I32: { dsl: ["I32"], maps: { arith: "INT",   store: "F32" }, note: "32-bit fixed-point int — cross-device deterministic" },
         F16: { dsl: ["F16"], maps: { arith: "FLOAT", store: "F16" }, note: "half-precision storage — half memory; float arithmetic" },
         U8:  { dsl: ["U8"],  maps: { arith: "FLOAT", store: "U8"  }, note: "unorm8 storage — quarter memory; UNIT domain only; 0 and 1 exact (binary CA)" },
      },
   },

   // INTERNAL arithmetic representation (NOT authored — `internal: true` keeps
   // it out of the feed/highlighter). Produced by `mode`'s fan-out and consumed
   // by the WGSL profiles/backend + Field. `default` is the INTERNAL value.
   arith: {
      internal: true,
      default: "FLOAT",
      values: {
         FLOAT: { note: "32-bit floating-point arithmetic" },
         INT:   { note: "fixed-point integer arithmetic" },
      },
   },

   // INTERNAL at-rest storage precision (NOT authored — see `arith`). Produced
   // by `mode`'s fan-out; only narrows the texture
   // format, compute is unaffected. Constraint: U8 requires UNIT stateDom.
   store: {
      internal: true,
      default: "F32",
      values: {
         F32: { note: "rgba32float — full precision (default)" },
         F16: { note: "rgba16float — half precision, half memory" },
         U8:  { note: "rgba8unorm — 1/255 steps, quarter memory; UNIT domain only; 0 and 1 are exact (binary CA)" },
      },
   },

   // How stored values are interpreted.
   stateDom: {
      default: "SIGNED",
      values: {
         UNIT:   { dsl: ["UNIT"], note: "values normalized to 0..1" },
         SIGNED: { dsl: ["SIGNED"], note: "values normalized to −1..1" },
         REAL:   { dsl: ["REAL"], note: "unbounded real values" },
      },
   },

   // How absolute coordinates map to texture address. (Same value set as
   // stateDom; REAL reserved/partly unimplemented.)
   coordDom: {
      default: "SIGNED",
      values: {
         UNIT:   { dsl: ["UNIT"], note: "coordinates mapped over 0..1" },
         SIGNED: { dsl: ["SIGNED"], note: "coordinates mapped over −1..1" },
      },
   },

   // Boundary addressing policy. Backend supports WRAP | CLAMP | ZERO; MIRROR is
   // intended but unimplemented, so it is intentionally absent. ZERO relies on
   // WebGPU's textureLoad returning 0 for out-of-bounds texels — the index is
   // passed through unwrapped/unclamped, so off-grid reads come back as zero.
   bound: {
      default: "WRAP",
      values: {
         WRAP:  { dsl: ["WRAP"], note: "wrap around to the opposite edge" },
         CLAMP: { dsl: ["CLAMP"], note: "clamp to the nearest edge" },
         ZERO:  { dsl: ["ZERO"], note: "out-of-bounds reads return 0 (absorbing/zero-padded edges)" },
      },
   },

   // Whose grid a lookup's offsets are measured in, when reading another field.
   sample: {
      default: "SOURCE",
      values: {
         SOURCE: { dsl: ["SOURCE"], note: "lookup offsets count cells of the field being read" },
         DEST:   { dsl: ["DEST"], note: "lookup offsets count cells of the field being computed" },
      },
   },

   // Formation topology.
   formationType: {
      default: "SURFACE",
      values: {
         SURFACE:  { dsl: ["SURFACE"], note: "connected quad-grid surface over the domain" },
         INSTANCE: { dsl: ["INSTANCE"], note: "one primitive per domain element" },
      },
   },

   // Surface normal shading (formation rendering only; surface formations).
   shade: {
      default: "FACE",
      values: {
         FACE:   { dsl: ["FACE"],   note: "faceted: per-face geometric normal (screen-space derivatives)" },
         SMOOTH: { dsl: ["SMOOTH"], note: "interpolated per-vertex normals from the displaced surface" },
      },
   },

   // How a formation samples the fields it reads (rendering only — does NOT
   // change how fields look each other up in kernels).
   sampleFilter: {
      default: "NEAREST",
      values: {
         NEAREST:     { dsl: ["NEAREST"],     note: "read the nearest texel (no filtering)" },
         INTERPOLATE: { dsl: ["INTERP"], note: "bilinear-filter the sampled field (smooth low-res rendering)" },
      },
   },

   // Backface culling for instance primitives (rendering only). AUTO derives
   // from the primitive: flat/open shapes (QUAD) and custom geometry render
   // both faces (NONE); closed solids (CUBE/CONE/ICO/SPHERE) cull back faces.
   // Explicit values override the AUTO derivation.
   cull: {
      default: "AUTO",
      values: {
         AUTO:  { dsl: ["AUTO"],  note: "derive from primitive: closed solids cull back, flat/custom render both sides" },
         NONE:  { dsl: ["NONE"],  note: "render both faces (no culling)" },
         BACK:  { dsl: ["BACK"],  note: "cull back faces" },
         FRONT: { dsl: ["FRONT"], note: "cull front faces" },
      },
   },

   // Instance primitive. Effective runtime default is QUAD (lazy downstream).
   shape: {
      default: "QUAD",
      values: {
         CUBE:      { dsl: ["CUBE"], note: "unit cube" },
         QUAD:      { dsl: ["QUAD"], note: "flat quad (default; tiles to the surface span)" },
         CONE:      { dsl: ["CONE"], note: "cone" },
         ICOSPHERE: { dsl: ["ICO"], note: "icosphere (subdivided sphere)" },
         SPHERE:    { dsl: ["SPHERE"], note: "sphere" },
      },
   },

   // Rotation interpretation for rotation / i_rotation.
   rotationUnit: {
      default: "TWO_PI",
      values: {
         TWO_PI: { dsl: ["TAU"],           note: "raw radians; TAU radians is one full turn" },
         SIGNED: { dsl: ["SIGNED"],        note: "normalized signed turn; -1.0..1.0 maps to -PI..PI radians" },
         UNIT:   { dsl: ["UNIT"],          note: "normalized turn; 0.0..1.0 maps to 0..TAU radians" },
      },
   },

   // Viewport projection (selected at runtime from the fov component).
   projection: {
      default: "PERSPECTIVE",
      values: {
         PERSPECTIVE: { dsl: ["PERSPECTIVE"], note: "perspective projection (nonzero fov)" },
         ORTHO:       { dsl: ["ORTHO"], note: "orthographic projection (fov 0)" },
      },
   },
});


// =============================================================================
// 3. OPERATORS  (category: function vocabulary)
// =============================================================================
// The canonical function set, with arities. This is the validity source of
// truth (UtoCompiler validates call targets against the float WGSL table
// today). Per-mode WGSL lowering stays in the WGSL registries — only the
// vocabulary lives here.
//
//   arity    : array of accepted argument counts
//   aliases  : accepted alternate call names. Alias lowerings must exist in
//              both WGSL registries until calls are canonicalized earlier.
//   category : informational grouping
//   legacy   : true for forms intended to be retired (kept accepted for now)
//
// Source: keys of WGSL_FUNCTIONS_FLOAT (wgsl/WGSLRegistry_f32.js).
// -----------------------------------------------------------------------------
// Operator vocabulary. `note` is the one-line description doc/error tooling
// reads. `category` groups operators; `arity` is the accepted argument count(s).
// All operators are per-channel (vec3-in, vec3-out); scalar results splat.
// `category` groups operators for docs/tooling (purely informational — only the
// feeder reads it). `hidden: true` marks operators the engine uses internally / applies
// automatically and that should NOT appear in the public language reference
// (they remain valid + highlighted). Bare parentheses `(a,b,c)` are the vector
// literal; `vec(...)` is still accepted but hidden.
export const UTO_OPERATORS = deepFreeze({
   // Arithmetic
   add: { arity: [1, 2], variadic: { min: 1 }, aliases: [], category: "arith", note: "sum of one or more values, per channel; one arg is identity" },
   sub: { arity: [1, 2], aliases: [], category: "arith", note: "a − b, per channel; one arg is identity" },
   mlt: { arity: [1, 2], variadic: { min: 1 }, aliases: [], category: "arith", note: "product of one or more values, per channel; one arg is identity" },
   div: { arity: [1, 2], aliases: [], category: "arith", note: "a ÷ b, per channel; one arg is identity" },
   pow: { arity: [2], aliases: [], category: "arith", note: "a raised to the power b" },
   sqt: { arity: [1], aliases: [], category: "arith", note: "square root" },
   log: { arity: [1], aliases: [], category: "arith", note: "natural logarithm" },
   mod: { arity: [2], aliases: [], category: "arith", note: "a modulo b" },
   frc: { arity: [1], aliases: [], category: "arith", note: "fractional part (a − floor(a))" },
   flr: { arity: [1], aliases: [], category: "arith", note: "floor (round down)" },
   cil: { arity: [1], aliases: [], category: "arith", note: "ceiling (round up)" },
   rnd: { arity: [1], aliases: [], category: "arith", note: "round to nearest integer" },
   abs: { arity: [1], aliases: [], category: "arith", note: "absolute value" },
   sgn: { arity: [1], aliases: [], category: "arith", note: "sign: −1, 0, or 1" },

   // Comparison (return 0/1 per channel; min/max select per-channel)
   eql: { arity: [2], aliases: [], category: "compare", note: "equal → 1, else 0 (per channel)" },
   lrg: { arity: [2], aliases: [], category: "compare", note: "a > b → 1, else 0 (per channel)" },
   sml: { arity: [2], aliases: [], category: "compare", note: "a < b → 1, else 0 (per channel)" },
   min: { arity: [1, 2], variadic: { min: 1 }, aliases: [], category: "compare", note: "one arg: minimum vector component splatted; multiple args: per-channel minimum" },
   max: { arity: [1, 2], variadic: { min: 1 }, aliases: [], category: "compare", note: "one arg: maximum vector component splatted; multiple args: per-channel maximum" },

   // Trigonometry (radians)
   sin: { arity: [1], aliases: [], category: "trig", note: "sine (radians)" },
   cos: { arity: [1], aliases: [], category: "trig", note: "cosine (radians)" },
   tan: { arity: [1], aliases: [], category: "trig", note: "tangent (radians)" },
   asn: { arity: [1], aliases: [], category: "trig", note: "arcsine (radians)" },
   acs: { arity: [1], aliases: [], category: "trig", note: "arccosine (radians)" },
   atn: { arity: [1, 2], aliases: [], category: "trig", note: "arctangent; atn(y, x) for two args" },

   // Vector
   dot: { arity: [2], aliases: [], category: "vector", note: "dot product (splat to all channels)" },
   dst: { arity: [2], aliases: [], category: "vector", note: "distance between a and b" },
   len: { arity: [1], aliases: [], category: "vector", note: "vector length" },
   nrm: { arity: [1], aliases: [], category: "vector", note: "normalize to unit length" },
   aim: { arity: [1], aliases: [], category: "vector", note: "rotation that aims along a direction" },
   x:   { arity: [1], aliases: [], category: "vector", note: "select the x component and splat it to all channels" },
   y:   { arity: [1], aliases: [], category: "vector", note: "select the y component and splat it to all channels" },
   z:   { arity: [1], aliases: [], category: "vector", note: "select the z component and splat it to all channels" },
   sum: { arity: [1], aliases: [], category: "vector", note: "sum vector components, splatted to all channels" },
   avg: { arity: [1, 2], variadic: { min: 1 }, aliases: [], category: "vector", note: "one arg: average vector components splatted; multiple args: per-channel average" },

   // Domain (periodic/range mapping, interpolation, colour space)
   dom_idx: { arity: [2], aliases: [], category: "domain", note: "domain partition index: floor(P ÷ span)" },
   dom_phs: { arity: [2], aliases: ["wrp"], category: "domain", note: "domain phase: positive offset of P inside span, in [0, span)" },
   dom_del: { arity: [3], aliases: [], category: "domain", note: "shortest signed displacement from A to B across periodic spans" },
   fof: { arity: [2], aliases: [], category: "domain", note: "linear falloff: 1 at distance 0, 0 at radius and beyond" },
   idx: { arity: [1, 2], aliases: [], category: "domain", note: "place → cell number: which cell of this field (or formation) a place falls in, per axis, in whole steps from 0; idx(C) is the current cell. idx(p, #A.dim) counts the cells of #A" },
   xdi: { arity: [1, 2], aliases: [], category: "domain", note: "cell number → place: the center of that cell, in this field's (or formation's) coord_domain; the inverse of idx. xdi(k, #A.dim) is the place of cell k of #A, as in #A[xdi(k, #A.dim)]" },
   pick: { arity: [2], variadic: { min: 2 }, aliases: [], category: "domain", note: "pick(i, e0, e1, …): the expression numbered round(i.x), clamped to the choices; pick(idx(C).z, …) chooses by layer. A field computes a costly choice only where it is chosen" },
   clp: { arity: [2, 3], aliases: [], category: "domain", note: "clamp into a range (lo,hi — or 0..hi)" },
   mix: { arity: [3], aliases: [], category: "domain", note: "linear interpolate a→b by t" },
   rmp: { arity: [3], variadic: { min: 3 }, aliases: [], category: "domain", note: "linear ramp: rmp(p, stop, stop, ...) samples evenly spaced stops by normalized p" },
   hsl: { arity: [1, 3], aliases: [], category: "domain", note: "convert RGB → HSL; accepts one RGB vector or r,g,b" },
   rgb: { arity: [1, 3], aliases: [], category: "domain", note: "convert HSL → RGB; accepts one HSL vector or h,s,l" },

   // Random
   rand: { arity: [1, 3], aliases: [], category: "random", note: "deterministic per-cell random from a seed, [0,1)" },
   srand: { arity: [1, 3], aliases: [], category: "random", note: "signed deterministic per-cell random from a seed, [−1,1)" },

   // A list of vectors, not a value: only the whole of `light`, `light_direction`
   // or `i_position` (UtoCompiler), taken apart by the code that builds those.
   arr: { arity: [1, 2, 3, 4], aliases: [], category: "list", note: "a list of vectors: up to 4 lights in light and light_direction, or the two points an instance reaches between in i_position. Only as their whole value" },

   // ---- hidden (internal / automatic — not user-facing in the reference) -----
   stp: { arity: [2], aliases: [], category: "domain", hidden: true, note: "step: 0 below edge, 1 at/above" },
   sin01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "sine over a 0..1 turn" },
   cos01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "cosine over a 0..1 turn" },
   tan01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "tangent over a 0..1 turn" },
   asn01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "arcsine, result in 0..1 turns" },
   acs01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "arccosine, result in 0..1 turns" },
   atn01: { arity: [1], aliases: [], category: "trig", hidden: true, note: "arctangent, result in 0..1 turns" },
   vec: { arity: [1, 2, 3], aliases: [], category: "vector", legacy: true, hidden: true, note: "legacy vector constructor; prefer (a, b, c)" },
});


// The input streams that are built in. Others are fed by the page, under a name
// of its own.
export const UTO_STREAMS = deepFreeze({
   webcam: { note: "the camera" },
   mic: { note: "the microphone, as a row of cells: `x`, how strong each frequency is (0 to 1, low to high); `y`, the waveform (−1 to 1); `z`, how loud it is as a whole (0 to 1)" },
});

// =============================================================================
// 4. CONSTANTS  (category: reserved value identifiers)
// =============================================================================
// Mathematical constants emitted by the WGSL preamble. TWO_PI is retained as a
// (current) synonym of TAU.
// -----------------------------------------------------------------------------
export const UTO_CONSTANTS = deepFreeze({
   PI:      { aliases: [], note: "π ≈ 3.14159" },
   TAU:     { aliases: [], note: "τ = 2π ≈ 6.28319 (one full turn)" },
   TWO_PI:  { aliases: [], note: "synonym of TAU", tags: ["legacy"] },
   HALF_PI: { aliases: [], note: "π/2 ≈ 1.5708" },
});


// =============================================================================
// 5. BUILTINS  (category: contextual identifiers + backend symbol bindings)
// =============================================================================
// Built-in identifiers available inside expressions (the DSL-facing key) and
// the full descriptive WGSL symbol each lowers to (`backend`). The emitter
// translates DSL -> WGSL solely through this table, so the kernel reads in
// self-documenting names and a future DSL rename touches only the key.
//
//   role    : "value" | "coord"
//   backend : the WGSL identifier emitted into the kernel
//   scope   : where the identifier is valid ("cell" | "reducer" | "lattice")
//
// The WGSL `backend` names are independent of the DSL spellings and stay
// stable when a DSL name changes.
// -----------------------------------------------------------------------------
// Keyed by the INTERNAL WGSL identifier the kernel emits. `dsl: [...]` is the
// authored spelling(s). Renaming the DSL symbol (e.g. N -> V) = edit `dsl`; the
// WGSL backend name never moves.
export const UTO_BUILTINS = deepFreeze({
   // Cell scope — available in any field expression.
   cell: { dsl: ["C"], role: "coord", scope: "cell",
           note: "current cell coordinate of the containing field" },

   // Reducer scope.
   sampleValue: { dsl: ["V"], role: "value", scope: "reducer",
                  note: "value currently visited in the reduced field (ref: V)" },
   sourceCoord: { dsl: ["U"], role: "coord", scope: "reducer",
                  note: "the visited cell, in the reduced field's coordinates (ref: U)" },
   destCoord:   { dsl: ["I"], role: "coord", scope: "reducer",
                  note: "the visited cell, in the computing field's coordinates (ref: I)" },

   // Lattice scope.
   latticePoint:  { dsl: ["P"], role: "coord", scope: "lattice",
                    note: "current lattice-point position" },
   latticeOffset: { dsl: ["D"], role: "coord", scope: "lattice",
                    note: "offset from the lattice point to the evaluated coordinate" },
   latticeRandom: { dsl: ["R"], role: "value", scope: "lattice",
                    note: "deterministic random value at the lattice point" },

   // Formation scope. `uv` lowers to a context-dependent WGSL expression (vec3
   // wrap of the stage UV source); the lowering is custom emit logic in the
   // formation backend, not a plain identifier substitution.
   uv: { dsl: ["C"], role: "coord", scope: "formation",
         note: "formation surface UV coordinate" },

   // Global simulation step counter (scheduler tick), as the bare identifier
   // `step`. Available in BOTH field and formation expressions (the field
   // emitter resolves it via the builtin() key, the formation emitter via the
   // formation-scope map). Distinct from #.step / #A.step, which is a field's
   // own per-field step.
   //
   // `scope` stays "formation" because it is load-bearing: builtinsForScope
   // ("formation") wires it into the formation symbol map. `global: true` is the
   // AVAILABILITY signal (where the user may write it) — orthogonal to `scope`
   // (which backend symbol-map carries it). Docs/ref read `global`; codegen
   // reads `scope`. A future cleanup can split these concerns properly.
   globalStep: { dsl: ["step"], role: "value", scope: "formation", global: true,
         note: "global simulation step counter (scheduler tick); available in any expression" },
});


// =============================================================================
// 6. GRAMMAR KEYWORDS  (category: reducer / lattice constructs)
// =============================================================================
// The keyword sets currently asserted in UtoAST guard methods
// (_isReducerKeyword / _isReducerShape / _isLattice*) and partially mirrored
// in UtoCommon.UTO_IDENTIFIERS.
//
// OBJECT FORM: each keyword set is an object keyed by the keyword, value
// carrying a `note` — mirroring the enum / operator tables so the keywords are
// documentable from the single source. `defaultShape` and a tag group's
// `default` and `aliases` are
// plain values. Membership tests use Object.hasOwn (see lexiconQueries.js).
// -----------------------------------------------------------------------------
export const UTO_GRAMMAR = deepFreeze({
   reducers: {
      ops: {
         SUM: { note: "sum of the visited values" },
         AVG: { note: "mean of the visited values" },
         MIN: { note: "per-channel minimum of the visited values" },
         MAX: { note: "per-channel maximum of the visited values" },
      },
      shapes: {
         BOX: { note: "axis-aligned region between two corners; an axis with zero extent is not iterated (1D/2D/3D)",
                args: { rel: 2, abs: 2 } },
         RAD: { note: "radial region from a per-axis radius — disc, sphere or ellipsoid; a zero axis is not iterated (1D/2D/3D)",
                args: { rel: 1, abs: 2 } },
      },
      defaultShape: "BOX",
   },

   lattice: {
      kinds: {
         LATT: { note: "evaluates its body at the lattice points around a coordinate and blends the results" },
      },
      // Tags: the words after the dots. They go in any order; each group gives
      // at most one, and its default applies when it gives none. A group's key
      // is the AST property that holds the choice. `category` is its feed name.
      tags: {
         geometry: {
            category: "latticeGeometry",
            default: "RECT",
            words: {
               LINE: { note: "1D lattice along x — linear over the 2 neighbouring points" },
               RECT: { note: "2D rectangular lattice — bilinear over the cell's 4 corners" },
               TRI:  { note: "2D lattice of equilateral triangles, points one unit apart — over the triangle's 3 corners; hexagonal cells with MIN" },
               CUBE: { note: "3D cubic lattice — trilinear over the cell's 8 corners" },
            },
         },
         blend: {
            category: "latticeBlend",
            default: "QUINTIC",
            words: {
               LINEAR:  { note: "linear interpolation between lattice points" },
               CUBIC:   { note: "cubic (smoothstep) interpolation" },
               QUINTIC: { note: "quintic interpolation (smoothest)" },
               MIN:     { note: "per-channel minimum over the nearest point and those around it, not interpolated (cellular noise)" },
               MAX:     { note: "per-channel maximum over the same points" },
               SUM:     { note: "sum over the same points; seamless when the body fades to 0 within 1.5 cells of the point" },
            },
            aliases: { SMOOTH: "QUINTIC" },
         },
         precision: {
            category: "latticePrecision",
            default: "GLOBAL",
            words: {
               GLOBAL: { note: "equally precise at any distance from the origin, up to two billion lattice cells" },
               LOCAL:  { note: "a little faster; precise within a few thousand lattice cells of the origin" },
            },
         },
      },
   },
});


// =============================================================================
// 7. SCHEMA  (category: per-entity property tables)
// =============================================================================
// The declared properties of each entity kind, as authored in the DSL today.
//
//   kind     : "expr" | "vec" | "int" | "enum" | "string"
//   enum     : (when kind==="enum") the UTO_ENUMS key
//   default  : effective default, mirroring UTO_DEFAULTS where applicable
//   wired    : false marks a property defined in the language's shape but NOT
//              currently consumed by any reader (documented, not active)
//
// Property NAMES here are the internal keys; `dsl` holds what the author writes.
// -----------------------------------------------------------------------------
// Keyed by the INTERNAL property name (the field-config / runtime key). `dsl`
// lists what an author may write. RULE: dsl[0] is the full name, the one that
// hints, docs, messages and examples show. The rest are aliases: they work the
// same, without a warning. This holds for every `dsl` list in this file.
// Renaming a property = edit its `dsl` array; the internal key (and every
// reader/builder that uses it) never moves. `enum` (for kind:"enum") names the UTO_ENUMS table for values.
export const UTO_SCHEMA = deepFreeze({
   field: {
      set:      { kind: "expr", dsl: ["set"], note: "initial value; evaluated once when the field is (re)seeded" },
      run:      { kind: "expr", dsl: ["run"], note: "per-step update expression" },
      dim:      { kind: "vec",  dsl: ["dim"], note: "grid dimensions (x, y, z)" },
      every:    { kind: "int",  dsl: ["every"], note: "advance the field once every N runtime ticks" },
      limit:    { kind: "int",  dsl: ["limit"], note: "steps the field takes by itself, then it holds; 0 = only through step(). Default: no limit" },
      loop:     { kind: "int",  dsl: ["loop"], note: "1 = start again from set after `limit` steps" },

      // The single authored numeric-type knob. Fans out into the internal
      // (arith, store) pair at the compiler boundary (resolveFieldMode).
      mode:     { kind: "enum", enum: "mode",     dsl: ["mode"], note: "field numeric type: F32 (default), I32 (deterministic fixed-point), F16 / U8 (narrower storage)" },

      stateDom: { kind: "enum", enum: "stateDom", dsl: ["value_domain", "val_dom"], note: "interpretation domain of stored values" },
      coordDom: { kind: "enum", enum: "coordDom", dsl: ["coord_domain", "coord_dom"], note: "interpretation domain of coordinates" },
      sample:   { kind: "enum", enum: "sample",   dsl: ["sample"], note: "coordinate frame used for cross-field lookups" },
      scale:    { kind: "int",  dsl: ["scale"], note: "fixed-point scale (int mode); harmless for float" },

      // Comparison tolerance for eql/lrg/sml, per channel. A vec3 (no scalar
      // type in the language): `eps = (0.001)` splats to all channels;
      // `eps = (0.001, 0.001, 0.1)` sets them independently. Baked into the
      // kernel as CMP_EPS; mode-independent (INT uses round(eps·Q)).
      eps:      { kind: "vec",  dsl: ["eps"], note: "per-channel comparison tolerance for eql/lrg/sml (default 0.0001); plain numbers only" },

      bound:    { kind: "enum", enum: "bound", dsl: ["bound"], note: "out-of-bounds addressing policy" },
   },

   formation: {
      type:         { kind: "enum", dsl: ["type"], enum: "formationType", note: "formation topology (surface vs instances)" },
      primitive:    { kind: "enum", dsl: ["shape"], enum: "shape", default: null, note: "instance primitive shape (lazy default QUAD downstream)" },
      dim:          { kind: "vec",  dsl: ["dim"], note: "formation-domain dimensions" },
      color:        { kind: "expr", dsl: ["color", "col"], note: "per-element colour expression" },
      displace:     { kind: "expr", dsl: ["displace", "disp"], note: "surface displacement expression", tags: ["surface"] },
      position:     { kind: "expr", dsl: ["position", "pos"], note: "whole-formation position offset", tags: ["transform"] },
      rotation:     { kind: "expr", dsl: ["rotation", "rot"], note: "whole-formation rotation", tags: ["transform"] },
      scale:        { kind: "expr", dsl: ["scale", "scl"], note: "whole-formation scale", tags: ["transform"] },
      iPos:         { kind: "expr", dsl: ["i_position", "i_pos"], note: "per-instance position expression; arr(a, b) stretches the instance from a to b", tags: ["instance"] },
      iRot:         { kind: "expr", dsl: ["i_rotation", "i_rot"], note: "per-instance rotation expression", tags: ["instance"] },
      iScl:         { kind: "expr", dsl: ["i_scale", "i_scl"], note: "per-instance scale expression", tags: ["instance"] },
      iPiv:         { kind: "expr", dsl: ["i_pivot", "i_piv"], note: "per-instance pivot point (rotation/scale centre, in primitive-local space)", tags: ["instance"] },
      iTex:         { kind: "expr", dsl: ["i_texture", "i_tex"], note: "a field or input stream shown on each instance as a picture, laid flat over it from the front and multiplied by color; its name only, e.g. #A", tags: ["instance"] },
      iGeo:         { kind: "vec", dsl: ["i_geometry", "i_geo"], note: "custom instance geometry form [profile, bias, silhouette], plain numbers only; overrides shape", tags: ["instance"] },
      iRes:         { kind: "vec", dsl: ["i_resolution", "i_res"], note: "custom instance geometry resolution [rings, segments, twist], plain numbers only; overrides shape", tags: ["instance"] },
      rotationUnit: { kind: "enum", dsl: ["rotation_unit", "rot_unit"], enum: "rotationUnit", note: "how rotation values are interpreted" },
      coordDom:     { kind: "enum", dsl: ["coord_domain", "coord_dom"], enum: "coordDom", note: "how the C/UV projection coordinate maps (UNIT 0..1 vs SIGNED −1..1)" },
      shade:        { kind: "enum", dsl: ["shade"], enum: "shade", note: "surface normal shading: FACE (faceted) or SMOOTH (interpolated)", tags: ["surface"] },
      sampleFilter: { kind: "enum", dsl: ["filter"], enum: "sampleFilter", note: "field-sampling filter for rendering: NEAREST or INTERP (bilinear)" },
      sample:       { kind: "enum", dsl: ["sample"], enum: "sample", note: "coordinate frame used for cross-field lookups" },
      cull:         { kind: "enum", dsl: ["cull"], enum: "cull", default: "AUTO", note: "backface culling for instance primitives: AUTO (closed solids cull back, QUAD/custom both sides), or force NONE/BACK/FRONT", tags: ["instance"] },
   },

   viewport: {
      position:     { kind: "expr", dsl: ["position", "pos"], note: "camera position", tags: ["camera"] },
      target:       { kind: "expr", dsl: ["look"], note: "camera look-at point", tags: ["camera"] },
      up:           { kind: "expr", dsl: ["up"], note: "camera up vector", tags: ["camera"] },
      projection:   { kind: "expr", dsl: ["projection", "proj"], note: "(near, far, fov); fov 0 = orthographic", tags: ["camera"] },
      background:   { kind: "expr", dsl: ["background", "bg"], note: "background colour", tags: ["shading"] },
      diffuseColor: { kind: "expr", dsl: ["light"], note: "key/diffuse light colour; several lights: arr(a, b, …)", tags: ["shading"] },
      ambientColor: { kind: "expr", dsl: ["fill"], note: "ambient/fill light colour", tags: ["shading"] },
      lightDir:     { kind: "expr", dsl: ["light_direction", "light_dir"], note: "directional light direction; one for each light: arr(a, b, …)", tags: ["shading"] },
   },
});


// =============================================================================
// 7b. FIELD READS  (category: read-side metadata on a field reference)
// =============================================================================
// Metadata queried from a field VALUE expression via a dotted suffix on a field
// reference: `#A.dim`, `#A.step` (and swizzles like `#A.dim.x`). These are NOT
// settable config — they read back from a field. `dim` mirrors the settable
// field.dim; `step` is the field's OWN advancement step (distinct from the
// global `step` builtin / scheduler tick).
//
// The compiler currently hardcodes this set as `(suffix === 'dim' || 'step')`
// in UtoAST/FieldParamNode; keep the two in step.
// -----------------------------------------------------------------------------
export const UTO_FIELD_READS = deepFreeze({
   dim:  { dsl: ["dim"],  kind: "vec", note: "the field's grid dimensions (x, y, z); swizzleable, e.g. #A.dim.x" },
   step: { dsl: ["step"], kind: "int", note: "the field's own advancement step (its run count), distinct from the global step; read in another field, the step #A is on at that moment, in whatever order the fields are written" },
});


// What an expression reads of a viewport besides its colour. `map`: one value for
// each pixel, as the colour is, and only for fields. The rest is one value for the
// whole viewport, for fields and formations, by the name of the property it reads.
export const UTO_VIEWPORT_READS = deepFreeze({
   depth:  { dsl: ["depth"],  kind: "vec", map: true, note: "distance from the camera along its view, in world units; the far plane where nothing is drawn" },
   normal: { dsl: ["normal"], kind: "vec", map: true, note: "direction the surface faces, in the world, on the side that is lit; 0 where nothing is drawn" },
   position:   { dsl: ["position", "pos"],    kind: "vec", note: "where the camera is, also after it was moved by hand" },
   target:     { dsl: ["look"],               kind: "vec", note: "the point the camera looks at, also after it was moved by hand" },
   up:         { dsl: ["up"],                 kind: "vec", note: "the camera's up direction, of length 1" },
   projection: { dsl: ["projection", "proj"], kind: "vec", note: "the camera's (near, far, fov)" },
});


// =============================================================================
// 8. TRIGGERS  (category: action verbs + predicate properties)
// =============================================================================
// Consolidates the trigger vocabulary currently split between the validation
// list (UtoCompiler `validTriggerActions` / `validTriggerProperties`) and the
// dispatch verbs hardcoded in core/Scheduler.js.
//
//   actions:
//     phase   : "immediate" — dispatched inline during trigger eval
//               "drain"     — deferred to the post-sync drain
//               null        — declared valid but no scheduler dispatch found
//     target  : "field" when the verb acts on a named field
//
//   predicate:
//     fieldProps : properties usable as `#A.<prop>` in a predicate (today: step)
//     clockIdents: bare idents meaning the global clock (today: step, tick)
// -----------------------------------------------------------------------------
export const UTO_TRIGGERS = deepFreeze({
   actions: {
      set:   { phase: "immediate", target: "field", note: "re-apply a field's set (seed) expression" },
      run:   { phase: "immediate", target: "field", note: "resume a stopped field (clears its pause; does not itself advance it). run(#A, &other) also puts another rule in place of its run, from the next step on" },
      stop:  { phase: "immediate", target: "field", note: "stop a field from advancing" },
      step:  { phase: "immediate", target: "field", note: "advance a field one step at once, even while stopped or off its rate beat; does not resume it. step(#A, 20) makes 20 steps, one after the other" },
      emit:  { phase: "drain", note: "emit a field read to an output channel: the whole field, or one cell at [x], [x,y] or [x,y,z]; with the key omitted (emit(#A[0,0])) emits a plain text output.text event instead" },
      flush: { phase: "drain", note: "commit pending output rows and await writes; continue the run" },
      end:   { phase: "drain", note: "await output finalization and finish the batch; later actions do not run" },
      next:  { phase: "drain", note: "advance the next host-defined input configuration; next(name) advances only that binding" },
      halt:  { phase: "drain", note: "stop the clock until an external resume()" },
   },

   predicate: {
      fieldProps: ["step"],
      clockIdents: ["step", "tick"],
      operators: ["=="],   // step/global predicates: equality only

      // Single-cell field-value predicates, e.g. `#A[0,0].x > 0.2`. The scheduler
      // copies the cell after each tick, so coords are literal numbers.
      cellComponents: ["x", "y", "z"],
      cellOperators: ["<", ">"],
   },
});


// =============================================================================
// RESOLVERS  (pure functions over the tables above)
// =============================================================================

// Precomputed reverse maps (built once at load): lowercased DSL spelling ->
// internal value, per enum. Keeps normalizeEnum an O(1) lookup.
const _ENUM_REVERSE = Object.freeze(
   Object.fromEntries(
      Object.entries(UTO_ENUMS).map(([kind, e]) => [
         kind,
         Object.freeze(
            Object.fromEntries(
               Object.entries(e.values).flatMap(([internal, v]) =>
                  // Internal-only enums (arith/store) declare no `dsl`; they are
                  // resolved by internal value, never by an authored spelling.
                  (v.dsl ?? []).map((sp) => [String(sp).toLowerCase(), internal])
               )
            )
         ),
      ])
   )
);

/**
 * Resolve an authored enum spelling to its internal value (case-insensitive).
 * @param {string} kind  a key of UTO_ENUMS (e.g. "mode", "stateDom")
 * @param {*} raw        the authored value (may be quoted/cased); null -> default
 * @returns {string|null} internal value, or null if unrecognized
 */
export function normalizeEnum(kind, raw) {
   const e = UTO_ENUMS[kind];
   if (!e) return null;
   if (raw == null) return e.default ?? null;
   const v = String(raw).trim().replace(/^["']|["']$/g, "").toLowerCase();
   return _ENUM_REVERSE[kind][v] ?? null;
}

/**
 * Resolve the authored `mode` knob (F32/I32/F16/U8) into the internal field
 * config pair { mode, store } — the single fan-out point for the unified
 * numeric-type surface. The returned `mode` is the internal ARITHMETIC value
 * (FLOAT/INT, the `arith` enum); `store` is the texture format. The internal
 * pipeline keeps these two as separate concepts; this is the only place the
 * authored union splits into them.
 * @param {*} raw  the authored spelling (F32/I32/F16/U8); null -> default
 * @returns {{ mode: string, store: string }|null} internal config pair, or null
 *          if the spelling is unrecognized (caller falls back / warns).
 */
export function resolveFieldMode(raw) {
   const canonical = normalizeEnum("mode", raw);
   if (!canonical) return null;
   const maps = UTO_ENUMS.mode.values[canonical]?.maps;
   return maps ? { mode: maps.arith, store: maps.store } : null;
}

const _OPERATOR_REVERSE = Object.freeze(
   Object.fromEntries(
      Object.entries(UTO_OPERATORS).flatMap(([canonical, spec]) => [
         [canonical, canonical],
         ...(spec.aliases ?? []).map((alias) => [alias, canonical]),
      ])
   )
);

/** @returns {boolean} whether `name` is a known operator spelling. */
export function isOperator(name) {
   return Object.prototype.hasOwnProperty.call(_OPERATOR_REVERSE, name);
}

/** @returns {number[]|null} accepted arities for `name`, or null if unknown. */
export function operatorArity(name) {
   const canonical = _OPERATOR_REVERSE[name];
   return canonical ? UTO_OPERATORS[canonical]?.arity ?? null : null;
}

/** @returns {boolean} whether operator `name` can be called with `count` arguments. */
export function acceptsArgCount(name, count) {
   const spec = UTO_OPERATORS[_OPERATOR_REVERSE[name]];
   if (!spec) return true;
   return spec.arity.includes(count) || (spec.variadic != null && count >= spec.variadic.min);
}

/** The argument counts operator `name` takes, in words: "1 or 3 arguments". */
export function argCountText(name) {
   const spec = UTO_OPERATORS[_OPERATOR_REVERSE[name]];
   if (!spec) return "any number of arguments";
   if (spec.variadic) return `at least ${spec.variadic.min} argument${spec.variadic.min === 1 ? "" : "s"}`;
   const last = spec.arity[spec.arity.length - 1];
   if (spec.arity.length > 3) return `${spec.arity[0]} to ${last} arguments`;
   return `${spec.arity.join(" or ")} argument${last === 1 ? "" : "s"}`;
}

// Reverse map: DSL builtin spelling -> internal (backend) key.
const _BUILTIN_REVERSE = Object.freeze(
   Object.fromEntries(
      Object.entries(UTO_BUILTINS).flatMap(([backend, b]) =>
         b.dsl.map((sp) => [sp, backend])
      )
   )
);

/**
 * Builtin record for an authored spelling, with `backend` (the internal key)
 * attached for convenience. Null if unknown. e.g. builtin("N").backend === "sampleValue"
 */
export function builtin(name) {
   const backend = _BUILTIN_REVERSE[name];
   return backend ? { ...UTO_BUILTINS[backend], backend } : null;
}

/** @returns {string|null} entity kind for a sigil, if live. */
export function sigilEntity(sigil) {
   const rec = UTO_SIGILS[sigil];
   return rec && rec.live ? rec.entity : null;
}


// =============================================================================
// DERIVED VIEWS  (computed — never hand-maintained)
// =============================================================================

/**
 * UTO_IDENTIFIERS — every reserved identifier (builtins + formation types +
 * shapes + constants + LATT + reducer ops). Built from the tables so it cannot drift.
 */
export const UTO_IDENTIFIERS = deepFreeze(
   new Set([
      // DSL spellings throughout — never internal keys — so authored aliases
      // (e.g. shape `ICO` for ICOSPHERE) resolve.
      ...Object.values(UTO_BUILTINS).flatMap((b) => b.dsl),
      ...Object.keys(UTO_CONSTANTS),
      ...Object.values(UTO_ENUMS.formationType.values).flatMap((v) => v.dsl),
      ...Object.values(UTO_ENUMS.shape.values).flatMap((v) => v.dsl),
      ...Object.keys(UTO_GRAMMAR.lattice.kinds),
      ...Object.keys(UTO_GRAMMAR.reducers.ops),
   ])
);


// =============================================================================
// RESERVED INTERNAL NAMES  (the always-present, non-user-listable defaults)
// =============================================================================

/**
 * The default field and default viewport are infrastructure: always present,
 * never shown in user-facing lists, and not user-deletable. They are the
 * fallback targets for unresolved #field / ^viewport references. Both use the
 * name "default" in their separate registries; the DSL sigils (#default /
 * ^default) keep them distinct. Import these instead of hardcoding the strings.
 */
export const DEFAULT_FIELD_NAME = "default";
export const DEFAULT_VIEWPORT_NAME = "default";
// Internal 256x256x1 field reserved for export thumbnails: never stepped by
// the scheduler, always allocated, captured on demand (see
// UtomataOrchestrator.captureThumbnail).
export const THUMBNAIL_FIELD_NAME = "thumbnail";

// =============================================================================
// NAMESPACE  (the single discoverable surface)
// =============================================================================
export const UTO = deepFreeze({
   defaults: { field: DEFAULT_FIELD_NAME, viewport: DEFAULT_VIEWPORT_NAME },
   sigils: UTO_SIGILS,
   enums: UTO_ENUMS,
   operators: UTO_OPERATORS,
   constants: UTO_CONSTANTS,
   streams: UTO_STREAMS,
   builtins: UTO_BUILTINS,
   grammar: UTO_GRAMMAR,
   schema: UTO_SCHEMA,
   fieldReads: UTO_FIELD_READS,
   viewportReads: UTO_VIEWPORT_READS,
   triggers: UTO_TRIGGERS,

   // resolvers
   normalizeEnum,
   resolveFieldMode,
   isOperator,
   operatorArity,
   builtin,
   sigilEntity,

   // derived
   identifiers: UTO_IDENTIFIERS,
});

export default UTO;
