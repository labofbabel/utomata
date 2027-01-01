/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtoDefaults.js
// =============================================================================
// The single home for construct DEFAULT VALUES (field, formation, viewport).
//
// Relationship to the lexicon:
//   - UtoLexicon.js owns the language VOCABULARY (names, enums, operators, …).
//   - UtoDefaults.js owns the concrete default VALUES, and consults the lexicon
//     directly for anything the lexicon is authoritative about (enum defaults).
//
// The lexicon stays pure vocabulary; this is its config sibling. Everything in
// the codebase that needs a default (the compiler readers/builders, VUport,
// the formation/geometry code) should read it from here so defaults live in
// exactly one place.
//
// PURITY: this module imports only the lexicon. It must not import compiler,
// backend, or render code (no cycles). Vector defaults are stored as plain
// arrays; consumers that need them normalised (e.g. lightDir) normalise at the
// point of use.
// =============================================================================

import { UTO } from "./UtoLexicon.js";

const enumDefault = (kind) => UTO.enums[kind].default;

function deepFreeze(value) {
   if (value && typeof value === "object" && !Object.isFrozen(value)) {
      Object.freeze(value);
      for (const key of Object.keys(value)) deepFreeze(value[key]);
   }
   return value;
}


// =============================================================================
// Field defaults
// -----------------------------------------------------------------------------
// Enum-typed defaults are sourced from the lexicon; the rest are concrete config.
// =============================================================================

const FIELD_DIM_DEFAULT = [256, 256, 1];

const field = {
   dim: [...FIELD_DIM_DEFAULT],

   // Authored numeric type is the single `mode` knob (F32/I32/F16/U8); it fans
   // out into the internal config pair below. These two are the INTERNAL
   // defaults (arithmetic + storage) that Field/runtime fall back to.
   mode: enumDefault("arith"),
   store: enumDefault("store"),
   scale: 65536,

   // Per-channel comparison tolerance for eql/lrg/sml (vec3). Tight by
   // default; widen per field for region/value selection.
   eps: [0.0001, 0.0001, 0.0001],

   every: 1,
   limit: null,                           // null = no limit
   loop: 0,

   state: 0,                              // read by buildFieldProgram (0 if unset)

   set: "(0.0, 0.0, 0.0)",
   run: null,

   sample: enumDefault("sample"),
   coordDom: enumDefault("coordDom"),
   stateDom: enumDefault("stateDom"),
   bound: enumDefault("bound"),
};


// =============================================================================
// Formation defaults
// =============================================================================

const FORMATION_DIM_DEFAULT = [1, 1, 1];

// Expression-slot defaults, authored as DSL strings and compiled through the
// same AST path as user-authored expressions (mirrors field's `set`). The
// backend carries NO default values for these — UtoDefaults is the only source.
const FORMATION_EXPR_DEFAULTS = {
   position: "(0.0, 0.0, 0.0)",
   rotation: "(0.0, 0.0, 0.0)",
   scale:    "(1.0, 1.0, 1.0)",
   color:    "(1.0, 1.0, 1.0)",
   // Absolute placement: `displace` IS the vertex position, 1:1 in domain coords
   // on all three axes (SIGNED box [-1,1], UNIT box [0,1]) — identical to
   // `iPos`. Default `C` is the flat plane spanning the domain.
   displace: "C",

   iPos:     "C",                        // instance grid; lowers via cellUV
   iRot:     "(0.0, 0.0, 0.0)",
   iScl:     "(1.0, 1.0, 1.0)",
   iPiv:     "(0.0, 0.0, 0.0)",
   iTex:     null,                       // no picture
};

// Which formation keys are expression slots (vs plain config). Consumed by
// FormationProgramBuilder to parse the default above when none is authored.
export const FORMATION_EXPR_SLOTS = Object.keys(FORMATION_EXPR_DEFAULTS);

const formation = {
   type: enumDefault("formationType"),
   dim: [...FORMATION_DIM_DEFAULT],
   primitive: enumDefault("shape"),       // QUAD (lexicon enum default)
   rotationUnit: enumDefault("rotationUnit"),
   // C/UV projection mapping. Default SIGNED (−1..1) matches the historical
   // formation behavior (the `* 2 - 1` remap), so it is byte-identical.
   coordDom: enumDefault("coordDom"),

   // Surface normal shading. FACE (default) keeps the historical faceted
   // screen-derivative normal; SMOOTH interpolates per-vertex normals.
   shade: enumDefault("shade"),

   // Field-sampling filter for rendering. NEAREST (default) keeps the historical
   // nearest-texel read; INTERPOLATE bilinear-filters sampled fields.
   sampleFilter: enumDefault("sampleFilter"),

   // Coordinate frame for relative field lookups — same enum, same meaning as
   // the field prop: SOURCE (default) offsets in the sampled field's texels;
   // DEST offsets in this formation's own lattice cells.
   sample: enumDefault("sample"),

   // Backface culling. AUTO (default) derives from the primitive downstream:
   // closed solids cull back faces; QUAD and custom geometry render both sides.
   cull: enumDefault("cull"),

   // Custom-geometry vectors (static, CPU-side). Used only when authored; the
   // default mirrors the playtoh QUAD preset so authoring one vector keeps a
   // sensible counterpart. form = [profile, bias, silhouette];
   // resolution = [rings, segments, twist].
   iGeo: [1.0, 0.0, -0.4615385],
   iRes: [0.0, 2.0, 0.0],

   ...FORMATION_EXPR_DEFAULTS,
};


// =============================================================================
// Viewport defaults
// -----------------------------------------------------------------------------
// Values are the ones VUport has historically used (its _makeDefaultSpec).
//
// Lighting is a non-physical, multiplicative model with NO separate intensity
// scalars: intensity lives in the colour magnitudes. `ambientColor` (DSL `fill`)
// and `diffuseColor` (DSL `light`) are the entire shading control alongside
// `lightDir` (DSL `light_direction`). The 0.5 magnitudes below bake in the historical
// ambient/diffuse strengths so the default look is unchanged.
//
// `lightDir` is stored RAW (un-normalised); consumers normalise at use.
// =============================================================================

const viewport = {
   position: [0, 0, 2.4142],
   target: [0, 0, 0],
   up: [0, 1, 0],

   // [near, far, projection]; projection ~0 => orthographic.
   projection: [0.1, 100.0, 0.5],

   // INTERNAL VUport config — NOT DSL-authorable (no lexicon entry).
   projectionMode: enumDefault("projection"),   // derived: applied when projection.z == 0 (ORTHO)
   baseFovY: (45 * Math.PI) / 180,              // internal; never a DSL prop

   background: [0.05, 0.05, 0.15],
   lightDir: [1.0, -1.0, -0.5],                 // raw; normalise at use
   ambientColor: [1, 1, 1],               // fill  (magnitude == intensity)
   diffuseColor: [0, 0, 0],               // light (magnitude == intensity)

   // Lights 2 to 4 of arr(): off unless listed.
   lightDir2: [1.0, -1.0, -0.5],
   lightDir3: [1.0, -1.0, -0.5],
   lightDir4: [1.0, -1.0, -0.5],
   diffuseColor2: [0, 0, 0],
   diffuseColor3: [0, 0, 0],
   diffuseColor4: [0, 0, 0],

   doubleSided: true,                     // INTERNAL; default-on, may become a DSL prop later
};


export const UTO_DEFAULTS = deepFreeze({
   field,
   formation,
   viewport,
});

export default UTO_DEFAULTS;
