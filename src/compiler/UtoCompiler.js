/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtoCompiler.js
//
// Centralized compiler for a full Utomata program.
//
// Responsibilities:
//  1. Take the full program text.
//  2. Split into:
//       - $uniform = vec(...);
//       - &macro   = expr;
//       - #Field{ size = ..., set = ..., run = ...; ... }
//       - ~Forma{ type = ..., size = ..., ... }
//  3. Compare against last "good" compiled program,
//     ignoring whitespace in expressions where appropriate.
//  4. For changed blocks:
//       - parse expressions with UtoAST into ASTs,
//       - collect AST errors with text ranges,
//       - keep only the blocks that fully compile.
//  5. For good blocks:
//       - update the internal "good" program representation.
//  6. Return to Utomata:
//       a. `errors`      – diagnostics with text coordinates & metadata
//       b. `updates`     – compiled defs that should be (re)applied
//       c. `deletions`   – blocks that should be deleted
//
// NOTE: This class is backend-agnostic and runtime-agnostic. It knows
//       nothing about WebGPU, Fields, or Formations. It just returns
//       structured data + ASTs.


import { buildFieldProgram } from "./FieldProgramBuilder.js";
import { buildFormationProgram } from "./FormationProgramBuilder.js";
import { buildViewportProgram } from "./ViewportProgramBuilder.js";

import { UtoMacroPreprocessor } from "./UtoMacroPreprocessor.js";

import { WGSL_FUNCTIONS } from '../wgsl/WGSLRegistry.js';
import { UtoAST } from './UtoAST.js';
import { UtoSourceIndex } from './UtoSourceIndex.js';
import { UtoSourceError } from './UtoSourceError.js';
import { TriggerParser } from './TriggerParser.js';
import { sizeDims, sizeIs3D } from '../core/fieldDims.js';

// UTO_DEFAULTS is the config/default surface (viewport camera, default
// expressions, etc.), itself derived from the lexicon. Language vocabulary
// (identifiers, enum spellings, trigger verbs) comes straight from the
// lexicon / lexiconQueries so the compiler carries none of it.
import { UTO_DEFAULTS, FORMATION_EXPR_SLOTS } from '../lang/UtoDefaults.js'
import { UTO_BUILTINS, UTO_CONSTANTS, DEFAULT_FIELD_NAME, DEFAULT_VIEWPORT_NAME, THUMBNAIL_FIELD_NAME, acceptsArgCount, argCountText } from '../lang/UtoLexicon.js'
import { lift } from '../lang/lift.js'
import { sourceLabel, streamNameOf } from '../lang/streams.js'
import { lightRows } from '../render/viewportValues.js'
import { SourceRepair, blankComments, blockId, macroProblem, secondStatement } from './SourceRepair.js'
import {
   builtinsForScope,
   normalizeEnum,
   resolveFieldMode,
   enumDefault,
   enumAcceptedNames,
   enumDisplayName,
   getTriggerActionNames,
   isBuiltinStream,
   getTriggerPredicateProps,
   propAcceptedNames,
   resolvePropName,
} from '../lang/lexiconQueries.js'


/** `(1, 2, 3)` with one to three plain numbers, or one without brackets; else null. */
function staticNumbers(src) {
   const text = src.trim();
   const inside = text.match(/^\(([^()]*)\)$/)?.[1] ?? (text.includes(",") ? "" : text);
   const parts = inside.split(",").map((s) => (s.trim() ? Number(s) : NaN));
   return parts.length <= 3 && parts.every(Number.isFinite) ? parts : null;
}

const LIGHT_PROPS = ["diffuseColor", "lightDir"];

// Characters of a block, macros pasted in, from which compiling takes noticeably long.
const LARGE_BLOCK = 1e6;

// DSL / WGSL built-in functions that the backend actually implements.
// Single source of truth: all valid DSL functions = keys of WGSL_FUNCTIONS
const UTO_KNOWN_FUNCTIONS = new Set(Object.keys(WGSL_FUNCTIONS));


// Names that stand for the cell or loop an expression runs in.
const BODY_LOCALS = {
   reducer: builtinsForScope("reducer").map((b) => b.dsl),
   lattice: builtinsForScope("lattice").map((b) => b.dsl),
};
const VIEWPORT_CELL_BUILTINS = new Set([
   "field",
   ...builtinsForScope("cell").flatMap((b) => [b.dsl, b.backend]),
   ...BODY_LOCALS.reducer,
   ...BODY_LOCALS.lattice,
]);

// The bare names an expression can use as a value.
const VALUE_NAMES = new Set([...Object.values(UTO_BUILTINS).flatMap((b) => b.dsl), ...Object.keys(UTO_CONSTANTS)]);

// Where each of BODY_LOCALS has a value, for the message when it is used elsewhere.
const LOCAL_HOMES = new Map([
   ...BODY_LOCALS.reducer.map((name) => [name, `a reducer, as in #A.SUM(-1, 1){ ${name} }`]),
   ...BODY_LOCALS.lattice.map((name) => [name, `a lattice, as in LATT[C]{ ${name} }`]),
]);

/** Call `fn(node, locals)` for every node; `locals` are the BODY_LOCALS in reach there. */
function walkWithLocals(node, fn, locals = new Set()) {
   if (!node || typeof node !== "object") return;
   if (Array.isArray(node)) { for (const n of node) walkWithLocals(n, fn, locals); return; }
   if (typeof node.type === "string") fn(node, locals);
   for (const [key, child] of Object.entries(node)) {
      const inBody = key === "body" && (node.type === "reducer" || node.type === "lattice");
      walkWithLocals(child, fn, inBody ? new Set([...locals, ...BODY_LOCALS[node.type]]) : locals);
   }
}

// These run with any number of arguments (missing ones get a default).
const LOOSE_ARITY = new Set(["rand", "srand"]);

const DEFAULT_FIELD_EXPR = "vec(0)";



/** Give an emit() action's coordinates one number for each axis of its field. */
function liftEmitCoords(action, fields) {
   if (action?.verb !== "emit" || !action.coords) return;
   const size = fields?.[String(action.field).replace(/^#/, "")]?.size?.value;
   if (!size) return;

   const { x, y, z } = action.coords;
   const at = lift([x, y, z].filter((n) => n !== undefined));
   // The reader takes one coordinate per axis the field has.
   action.coords = Object.fromEntries(["x", "y", "z"].slice(0, sizeDims(size)).map((axis, i) => [axis, at[i]]));
}

export class UtoCompiler {
   constructor() {
      /** @type {CompiledProgram} */
      this._goodProgram = UtoCompiler._makeEmptyCompiledProgram('');
      /**
       * Candidate program from the most recent compile, awaiting an explicit
       * `commitProgram()` from the orchestrator once it has been applied.
       * @type {CompiledProgram|null}
       */
      this._pendingProgram = null;

      // The text each block last worked with, and their order. See SourceRepair.
      this._goodSource = { texts: new Map(), order: [], stray: new Set() };
      this._pendingSource = null;
   }

   /**
    * Main entrypoint.
    *
    * @param {string} sourceText
    * @returns {CompileResult}
    *
    * Semantics:
    *   - Problems are in `errors[]`. Blocks with errors do not enter the
    *     new "good" compiled program.
    *   - `failed` only when the compiler itself broke down.
    */

   compileUtoProgram(sourceText, utomata) {
      const rawSource = blankComments(sourceText || "");
      const sourceIndex = UtoSourceIndex.fromSource(rawSource);

      // --- Phase -1: a mistake stays in its block ------------------------------
      const { repair, macroResult, problems } = this._repair(rawSource, sourceIndex);
      const { held } = repair;
      this._sourceIndex = repair.index;

      // --- Phase 0: macro expansion (pure text) --------------------------------
      const source = macroResult.expandedSource;
      const indexMap = macroResult.indexMap;
      const macroErrors = macroResult.errors || [];

      const prevGood =
         this._goodProgram || UtoCompiler._makeEmptyCompiledProgram("");

      /** @type {CompilerError[]} */
      const errors = [];

      // Record macro-expansion level errors too:
      for (const macroError of macroErrors) {
         const detail = typeof macroError === "string"
            ? { entityKind: "program", message: macroError }
            : macroError;
         errors.push(UtoSourceError.macro({
            entityKind: detail.entityKind || "program",
            name: detail.name,
            code: detail.code,
            message: detail.message || String(macroError),
            from: detail.from,
            to: detail.to,
            blockId: detail.blockId,
            extra: detail.extra,
         }));
      }

      const refused = new Set(errors.filter((e) => e.entityKind === "macro").map((e) => e.name));
      this._refusedMacros = refused;
      const sizes = macroResult.sizes
         .map((size) => ({ ...size, ...repair.locate(size.from) }))
         .filter(({ id }) => !id)
         .map(({ id, position, ...size }) => ({ ...size, from: position }));
      for (const { entityKind, name, from, pasted } of sizes) {
         if (pasted < LARGE_BLOCK) continue;
         errors.push(UtoSourceError.note({
            stage: "macro",
            entityKind,
            name,
            code: "LARGE_BLOCK",
            message: `${entityKind} ${name} is ${(pasted / 1e6).toFixed(1)} million characters long with its macros pasted in, which makes compiling slow. A macro that holds others several times grows fast`,
            from,
            to: from + 1 + String(name).length,
            extra: { rawSourceCoords: true, pasted },
         }));
      }

      // --- Phase 1: parse text → textModel (using expanded `source`) -----------
      let textModel;
      try {
         textModel = this._parseProgramTextModel(source);

      } catch (err) {
         const msg = String(err);
         errors.push(UtoSourceError.internal({
            stage: "parse",
            entityKind: "program",
            message: msg,
         }));

         const result = {
            failed: true,
            // the host should always see the *raw* text
            source: rawSource,
            sourceIndex,
            sizes,
            textModel: UtoCompiler._makeEmptyTextModel(source),
            compiledProgram: prevGood,
            compiledNames: new Set(),
            held,
            errors,
            updates: [],
            deletions: [],
            indexMap,
         };

         // map parser error positions back through macro indexMap
         this._remapErrorsInPlace(errors, indexMap);
         this._placeErrors(errors, repair, problems);
         UtoSourceError.attachSourceIndex(errors, sourceIndex);

         return result;
      }

      if (!textModel) {
         textModel = UtoCompiler._makeEmptyTextModel(source);
      }

      if (Array.isArray(textModel.errors) && textModel.errors.length) {
         errors.push(...textModel.errors);
      }

      errors.push(...this._checkDuplicateDefinitions(repair.index));

      // --- Phase 2: compile changed blocks → ASTs, numeric checks --------------
      const { compiledBlocks, errors: astErrors } =
         this._compileBlocks(textModel, prevGood, utomata?.deviceLimits ?? null);


      if (astErrors && astErrors.length) {
         errors.push(...astErrors);
      }

      // --- Phase 3: merge into nextProgram + diff ------------------------------
      const { nextProgram, updates, deletions } =
         this._buildDiff(prevGood, textModel, compiledBlocks, UtoCompiler._brokenAfterPasting(textModel));

      // NOTE: the diff baseline (`_goodProgram`) is NOT advanced here. The
      // orchestrator decides whether this compile is safe to apply to runtime
      // (e.g. it blocks when the source has transient parse errors). If we
      // committed the baseline unconditionally, a block whose change was never
      // applied would still be folded into the baseline, so the next compile's
      // diff would see "no change" and the edit would be silently lost until
      // the source changed again. Instead we stage the candidate and let the
      // orchestrator commit it via `commitProgram()` only once it has applied.
      this._pendingProgram = nextProgram;
      this._pendingSource = this._workingSource(rawSource, sourceIndex, repair, compiledBlocks, refused);

      // --- Phase 3b: semantic check for unknown functions ----------------------
      // A block that could not be read runs on in its last version, and what was
      // wrong with that one is no longer in the text.
      const isRead = (e) => Boolean(compiledBlocks[`${e.entityKind}s`]?.[e.name]);
      errors.push(
         ...this._checkUnknownFunctions(nextProgram, textModel).filter(isRead),
         ...this._checkAuthoringWarnings(nextProgram, textModel, utomata?.getStreamNames?.()).filter(isRead),
      );

      // --- Phase 4: upgrade field / formation defs to runtime configs ----------
      // `utomata` is optional: config building tolerates a null runtime (it
      // only reads it for a few live defaults), so compileUtoProgram(source,
      // null) is a complete, runtime-free validator — e.g. for server-side
      // validation of blob programs. (Blob encode/decode itself lives in
      // src/core/UtoBlobCodec.js, a peer of the compiler, not here.)
      const runtimeUpdates = updates.map((upd) => {
         const { kind, name, def } = upd;

         switch (kind) {
            case "field":
               return {
                  kind,
                  name,
                  def: this._withStructuralMeta(this._buildRuntimeFieldConfig(utomata, name, def), def),
               };

            case "formation":
               return {
                  kind,
                  name,
                  def: this._withStructuralMeta(this._buildRuntimeFormationConfig(utomata, name, def), def),
               };

            case "viewport":

               return {
                  kind,
                  name,
                  def: this._withStructuralMeta(this._buildRuntimeViewportConfig(utomata, name, def), def),
               };

            case "trigger":
               return {
                  kind,
                  name,
                  def: this._withStructuralMeta(def, def),
               };

            // uniforms/macros are already “runtime ready”
            default:
               return upd;
         }
      });

      // --- Phase 5: remap error positions expanded → raw -----------------------
      this._remapErrorsInPlace(errors, indexMap);
      this._placeErrors(errors, repair, problems);
      UtoSourceError.attachSourceIndex(errors, sourceIndex);

      // Lenient: only internal or fatal errors stop the compile; other bad
      // blocks are omitted from it.
      const hasFatal = errors.some(
         (e) => e.kind === "internal" || e.severity === "fatal"
      );


      return {
         failed: hasFatal,
         source: rawSource,           // raw text (what the author wrote)
         sourceIndex,                 // authored-source block/property index
         sizes,                       // per block: characters written, and with macros pasted in
         textModel,                   // still in expanded coordinates
         compiledProgram: nextProgram,
         compiledNames: new Set(["uniform", "field", "formation", "viewport", "trigger"]
            .flatMap((kind) => Object.keys(compiledBlocks[`${kind}s`] ?? {}).map((name) => `${kind}:${name}`))
            .filter((id) => !held.has(id))),
         held,                        // id -> { gone }: blocks that keep the text they last worked with
         errors,
         updates: runtimeUpdates,
         deletions,
         indexMap,
      };
   }

   _withStructuralMeta(target, source) {
      if (!target || !source) return target;

      target.sourceBlockId = source.sourceBlockId || null;
      target.structurallySound = source.structurallySound !== false;
      target.structuralStatus = source.structuralStatus || "complete";
      target.structuralErrors = Array.isArray(source.structuralErrors)
         ? source.structuralErrors
         : [];

      return target;
   }


   getLastGoodProgram() {
      return this._goodProgram;
   }

   /**
    * Commit the program staged by the most recent `compileUtoProgram` as the
    * new diff baseline. Called by the orchestrator only after it has actually
    * applied the compile to runtime, so the baseline stays in lockstep with
    * live state. `program` must be the `compiledProgram` returned from that
    * compile; passing it explicitly guards against committing a baseline from
    * a different (e.g. interleaved) compile.
    */
   commitProgram(program) {
      if (program && program === this._pendingProgram) {
         this._goodProgram = program;
         this._goodSource = this._pendingSource ?? this._goodSource;
         this._pendingProgram = null;
         this._pendingSource = null;
      }
   }

   reset() {
      this._goodProgram = UtoCompiler._makeEmptyCompiledProgram('');
      this._pendingProgram = null;
      this._goodSource = { texts: new Map(), order: [], stray: new Set() };
      this._pendingSource = null;
   }


   // ---------------------------------------------------------------------------
   // A mistake stays in its block (see SourceRepair.js)
   // ---------------------------------------------------------------------------

   /** Find the blocks that are not whole, and compile with the text they last worked with. */
   _repair(source, index) {
      const problems = this._parseProgramTextModel(source).errors
         .filter((e) => e.kind === "syntax" && e.stage === "parse");

      const macros = index.blocks.filter((b) => b.entityKind === "macro");
      const valueOf = (macro) => source.slice(macro.properties[0].from, macro.properties[0].to);
      const macroError = (macro, message) => UtoSourceError.macro({
         entityKind: "macro", name: macro.name, message,
         code: message.startsWith("Missing") ? "missing-semicolon" : "BROKEN_MACRO", from: macro.from, to: macro.to,
      });
      for (const macro of macros) {
         const problem = macro.structurallySound ? macroProblem(valueOf(macro)) : "Missing ';' after";
         if (problem) problems.push(macroError(macro, `${problem} &${macro.name}`));
      }

      const attempt = () => {
         const broken = new Set(problems.map((e) => `${e.entityKind}:${e.name}`));
         const repair = new SourceRepair(source, index, broken, this._goodSource);
         return { repair, problems, macroResult: UtoMacroPreprocessor.expand(repair.source, repair.index) };
      };

      let result = attempt();
      // Pasting must not move the borders of blocks. If it does, a macro that is new
      // is the reason.
      if (!UtoCompiler._sameBlocks(result.repair.index, result.macroResult.expandedSource)) {
         const known = new Set(problems.map((e) => e.name));
         for (const macro of macros) {
            if (known.has(macro.name) || this._goodSource.texts.get(blockId(macro)) === source.slice(macro.from, macro.to)) continue;
            problems.push(macroError(macro, `&${macro.name} cannot be pasted into other blocks`));
         }
         result = attempt();
      }

      for (const { from, to } of result.repair.stray) {
         problems.push(UtoSourceError.warning({
            stage: "parse", entityKind: "program", code: "STRAY_TEXT",
            message: "This text is not part of a block", from, to,
         }));
      }
      return result;
   }

   static _sameBlocks(index, expanded) {
      const list = (blocks) => blocks.filter((b) => b.entityKind !== "macro")
         .map((b) => `${blockId(b)}${b.structurallySound ? "" : "!"}`).join();
      return list(index.blocks) === list(UtoSourceIndex.fromSource(expanded).blocks);
   }

   /** Blocks whose text broke when macros were pasted in: they stay as they are. */
   static _brokenAfterPasting(textModel) {
      return new Set((textModel.errors ?? [])
         .filter((e) => e.kind === "syntax" && e.stage === "parse" && e.name != null)
         .map((e) => `${e.entityKind}:${e.name}`));
   }

   /** From places in the repaired text to places in the author's. */
   _placeErrors(errors, repair, problems) {
      const kept = errors.filter((e) => {
         if (!Number.isFinite(e.from)) return true;
         const from = repair.locate(e.from);
         if (from.id && from.id === `${e.entityKind}:${e.name}`) return false;   // about its old text
         const length = (e.to ?? e.from) - e.from;
         e.from = from.position;
         e.to = from.id ? from.position : repair.locate(e.from + length).position;
         if (!from.id) e.to = from.position + length;
         return true;
      });
      errors.splice(0, errors.length, ...problems, ...kept);
   }

   /** The text each block works with, once this compile is applied. */
   _workingSource(source, index, repair, compiledBlocks, refused) {
      const texts = new Map();
      for (const block of index.blocks) {
         const id = blockId(block);
         const works = !repair.held.has(id) && (block.entityKind === "macro"
            ? !refused.has(block.name)
            : Boolean(compiledBlocks[`${block.entityKind}s`]?.[block.name]));
         if (works) texts.set(id, source.slice(block.from, block.to));
         else if (this._goodSource.texts.has(id)) texts.set(id, this._goodSource.texts.get(id));
      }
      for (const id of repair.held.keys()) {
         if (this._goodSource.texts.has(id)) texts.set(id, this._goodSource.texts.get(id));
      }
      // While a block is missing, the text left of it stays news.
      const gone = [...repair.held.values()].some((h) => h.gone);
      const stray = gone ? this._goodSource.stray : new Set(repair.stray.map(({ from, to }) => source.slice(from, to)));
      return { texts, order: [...new Set(repair.index.blocks.map(blockId))], stray };
   }

   /**
    * Compile the blocks. Should one of them bring the compiler down, it is left out
    * and reported, and the others are compiled without it.
    */
   _compileBlocks(textModel, prevGood, deviceLimits) {
      try {
         return this._compileBlocksToAST(textModel, prevGood, deviceLimits);
      } catch (failure) {
         const sections = ["uniforms", "fields", "formations", "viewports", "triggers"];
         const model = { ...textModel, ...Object.fromEntries(sections.map((s) => [s, { ...textModel[s] }])) };
         const errors = [];
         for (const section of sections) {
            for (const [name, def] of Object.entries(textModel[section] ?? {})) {
               const alone = { ...textModel, ...Object.fromEntries(sections.map((s) => [s, {}])), uniforms: textModel.uniforms };
               if (section === "triggers") alone.fields = model.fields;
               alone[section] = { ...(section === "uniforms" ? {} : alone[section]), [name]: def };
               try { this._compileBlocksToAST(alone, prevGood, deviceLimits); } catch (err) {
                  delete model[section][name];
                  errors.push(UtoSourceError.semantic({
                     stage: "compile", entityKind: section.slice(0, -1), name, code: "COMPILER_FAILED",
                     message: `The compiler could not read this block (${err?.message ?? err})`, from: def.start, to: def.end,
                  }));
               }
            }
         }
         if (!errors.length) throw failure;
         const result = this._compileBlocksToAST(model, prevGood, deviceLimits);
         return { ...result, errors: [...errors, ...result.errors] };
      }
   }


   // ---------------------------------------------------------------------------
   // Runtime config builders
   // ---------------------------------------------------------------------------

   /**
    * Turn a compiled field def (from text model) into a runtime config
    * that Field can consume directly via Utomata.setField(name, config).
    */
   _buildRuntimeFieldConfig(utomata, name, def) {
      const D = UTO_DEFAULTS.field;

      const dim = this._readDim(def, {
         fallback: D.dim,
         label: `field ${name}`,
      });

      const [sx, sy, sz] = dim;

      const setSrc = def.set?.src ?? D.set;
      const hasRun = !!def.run;
      const runSrc = hasRun ? def.run.src : D.run;

      // Unified numeric type: the authored `mode` knob (F32/I32/F16/U8) fans
      // out into the internal (mode, store) pair. Everything downstream stays
      // two-knob — only the authored surface is unified.
      const { mode, store } = this._readFieldNumericType(def);
      const scale = this._readFieldScale(def);
      const eps = this._readFieldEps(def);

      const sample = this._readFieldSample(def);
      const coordDom = this._readFieldCoordDom(def);
      const stateDom = this._readFieldStateDom(def);
      const bound = this._readFieldBound(def);

      const every = this._readFieldEvery(def);
      const limit = this._readFieldCount(def, "limit") ?? UTO_DEFAULTS.field.limit;
      const loop = this._readFieldCount(def, "loop") === 1;

      const program = buildFieldProgram({
         utomata,
         fieldName: name,
         size: [sx, sy, sz],
         state: D.state,
         setSource: setSrc,
         runSource: runSrc,
         setAST: def.set?.ast ?? null,
         runAST: hasRun ? def.run?.ast ?? null : null,
         rules: def.rules ?? [],
         mode,
         store,
         sample,
         coordDom,
         stateDom,
         bound,
         scale,
      });

      program.__source = "compiler";

      return {
         name,

         dim: [sx, sy, sz],
         size: [sx, sy, sz],

         mode,
         store,
         scale,
         eps,
         sample,
         coordDom,
         stateDom,
         bound,

         every,
         rate: every,
         limit,
         loop,

         state: D.state,

         program,

         setSrc,
         runSrc,
         hasRun,
         setAST: def.set?.ast ?? null,
         runAST: hasRun ? def.run?.ast ?? null : null,

         __compiledDef: def,
      };
   }

   /**
    * Turn a compiled formation def (from text model) into a complete runtime config
    * that Formation can consume directly via Utomata.setFormation(name, config).
    *
    * Important:
    * - The compiler emits a full normalized config, not a sparse patch.
    * - Removed source properties become explicit defaults/nulls.
    * - dim is the preferred language name; size is kept as runtime compatibility.
    */
   _buildRuntimeFormationConfig(utomata, name, def) {
      const props = def.props || {};
      const D = UTO_DEFAULTS.formation;

      const dim = this._readDim(def, {
         fallback: D.dim,
         label: `formation ${name}`,
      });

      const [sx, sy, sz] = dim;

      const type = this._readFormationType(def);

      const rotationUnit = this._readFormationRotationUnit(def);
      const coordDom = this._readFormationCoordDom(def);
      const shade = this._readFormationShade(def);
      const sampleFilter = this._readFormationSampleFilter(def);
      const sample = this._readFormationSample(def);
      const cull = this._readFormationCull(def);

      // Custom instance geometry. When either i_geometry or i_resolution is authored, the
      // instance uses playtoh fromVectors(form, lattice) instead of the `shape`
      // preset; an unauthored counterpart falls back to its default.
      const customGeometry = !!(props.iGeo || props.iRes);
      const iGeo = this._readVec3Prop(props.iGeo, D.iGeo);
      const iRes = this._readVec3Prop(props.iRes, D.iRes);

      const slotsFromCompiler = this._makeSlotsFromDefaults("formation", props);

      if (props.primitive?.src && !normalizeEnum("shape", props.primitive.src)) {
         slotsFromCompiler.primitive = null;
      }

      // dim is the language name; size is the older internal one.
      // If either exists, expose both slots to the builder.
      const dimSlot = props.dim ?? props.size ?? null;
      slotsFromCompiler.dim = dimSlot;
      slotsFromCompiler.size = dimSlot;

      const program = buildFormationProgram({
         utomata,
         formationName: name,
         type,
         slotsFromCompiler,
         rotationUnit,
         coordDom,
         shade,
         sampleFilter,
         sample,
      });

      program.__source = "compiler";

      return {
         name,
         type,
         dim: [sx, sy, sz],
         size: [sx, sy, sz],

         rotationUnit,
         coordDom,
         shade,
         sampleFilter,
         sample,
         cull,

         customGeometry,
         iGeo,
         iRes,

         program,

         __compiledDef: def,
      };
   }

   /**
    * Turn a compiled viewport def (from text model) into a complete runtime config
    * that the engine / VUport can consume via Utomata.setViewport(name, config).
    *
    * Important:
    * - The compiler emits a full normalized config, not a sparse patch.
    * - Removed source properties become explicit defaults/nulls.
    */
   _buildRuntimeViewportConfig(utomata, name, def) {
      const props = def.props || {};

      const slotsFromCompiler = this._makeSlotsFromDefaults("viewport", props);

      const program = buildViewportProgram({
         utomata,
         viewportName: name,
         def: {
            ...def,
            props,
            slotsFromCompiler,
         },
      });

      program.__source = "compiler";

      return {
         name,
         program: program.spec,
         __compiledDef: def,
      };
   }

   // =====================================================================
   // Phase 1: text parsing (blocks + defs, NO ASTs)
   // =====================================================================
   /**
    * Parse full source text into a *text model*:
    *   - uniforms / fields / formations / viewports
    *   - each block contains raw slices for all properties
    *   - includes syntax-level errors only (missing braces, ';', etc.)
    *
    * Phase 1: text-level only, no ASTs.
    *
    * IMPORTANT:
    *   Before parsing block bodies, we ask UtoSourceIndex to assert top-level
    *   block ranges. This keeps block detection in one structural scanner
    *   instead of duplicating newline/sigil heuristics here.
    *
    * @param {string} src
    * @returns {ProgramTextModel}
    */
   _parseProgramTextModel(src) {

      /** @type {ProgramTextModel} */
      const model = {
         source: src,
         uniforms: {},
         fields: {},
         formations: {},
         viewports: {},
         triggers: {},
         errors: []
      };


      const errors = model.errors;
      const len = src.length;

      // Phase 0.5: use the source-index scanner as the authoritative source
      // of top-level block ranges for this expanded compiler source.
      const ranges = this._topLevelRangesFromSourceIndex(src);

      for (const range of ranges) {
         const { start, end } = range;
         if (start >= end || start < 0 || end > len) continue;

         const declStart = start;   // we start at the sigil
         const localLen = end;      // upper bound for this def
         let i = start;
         const ch = src[i];

         if (ch === "$") {
            this._parseUniformDecl(src, localLen, i, declStart, model, errors, range);
            continue;
         }


         if (ch === "^") {
            this._parseViewportDecl(src, localLen, i, declStart, model, errors, range);
            continue;
         }

         if (ch === "#" || ch === "~") {
            this._parseFieldOrFormationDecl(src, localLen, i, declStart, ch, model, errors, range);
            continue;
         }

         if (ch === "@") {
            this._parseTriggerDecl(src, localLen, i, declStart, model, errors, range);
            continue;
         }

         // If a range somehow starts with something else, we ignore it.
      }

      return model;
   }

   /**
    * Phase 0.5: extract compiler parser ranges from the same source-index
    * block scanner used by tooling. The compiler still owns body/property
    * parsing, but top-level block assertion is centralized here.
    *
    * @param {string} src
    * @returns {{start:number, end:number}[]}
    */
   _topLevelRangesFromSourceIndex(src) {
      const index = UtoSourceIndex.fromSource(src);
      return (index.blocks || []).map((block) => ({
         start: block.from,
         end: block.to,
         sourceBlockId: block.id,
         structurallySound: block.structurallySound !== false,
         structuralStatus: block.structuralStatus || "complete",
         structuralErrors: Array.isArray(block.structuralErrors)
            ? block.structuralErrors
            : [],
      }));
   }

   _attachStructuralMeta(target, range) {
      if (!target || !range) return target;
      target.sourceBlockId = range.sourceBlockId || null;
      target.structurallySound = range.structurallySound !== false;
      target.structuralStatus = range.structuralStatus || "complete";
      target.structuralErrors = Array.isArray(range.structuralErrors)
         ? range.structuralErrors
         : [];
      return target;
   }

   /* ===================================================================== */
   /* Helpers: character classes, skipping, scanning                        */
   /* ===================================================================== */

   _isIdentStart(c) {
      return /[A-Za-z_]/.test(c);
   }

   _isIdentChar(c) {
      return /[A-Za-z0-9_]/.test(c);
   }

   _skipWhitespace(src, len, idx) {
      while (idx < len && /\s/.test(src[idx])) idx++;
      return idx;
   }

   _skipWhitespaceAndComments(src, len, idx) {
      for (; ;) {
         idx = this._skipWhitespace(src, len, idx);
         if (idx >= len) break;

         // // comment → skip to end of line
         if (src[idx] === "/" && src[idx + 1] === "/") {
            while (idx < len && src[idx] !== "\n") idx++;
            continue;
         }
         break;
      }
      return idx;
   }

   _scanIdent(src, len, idx) {
      if (idx >= len || !this._isIdentStart(src[idx])) return null;
      const start = idx;
      idx++;
      while (idx < len && this._isIdentChar(src[idx])) idx++;
      return { name: src.slice(start, idx), end: idx };
   }

   _scanUntilSemicolon(src, startIdx, limit) {
      const end = src.indexOf(";", startIdx);
      if (end === -1 || end > limit) {
         return { end: limit, hasSemicolon: false };
      }
      return { end, hasSemicolon: true };
   }

   _findMatchingBrace(src, len, openIndex) {
      let depth = 0;
      for (let j = openIndex; j < len; j++) {
         const ch = src[j];
         if (ch === "{") depth++;
         else if (ch === "}") {
            depth--;
            if (depth === 0) return j;
         }
      }
      return -1;
   }

   _findMatchingDelim(src, len, openIndex, openChar, closeChar) {
      let depth = 0;

      for (let i = openIndex; i < len; i++) {
         const ch = src[i];

         if (ch === openChar) {
            depth++;
         } else if (ch === closeChar) {
            depth--;
            if (depth === 0) return i;
         }
      }

      return -1;
   }

   _findMatchingParen(src, len, openIndex) {
      return this._findMatchingDelim(src, len, openIndex, "(", ")");
   }


   /* ===================================================================== */
   /* $uniformName = expr;                                                  */
   /* ===================================================================== */

   _parseUniformDecl(src, len, i, declStart, model, errors, range = null) {
      // NOTE: i points at '$' on entry
      i++; // skip '$'
      const id = this._scanIdent(src, len, i);
      if (!id) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind: "uniform",
            message: "Expected uniform name after '$'",
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }
      const name = id.name;
      i = id.end;

      i = this._skipWhitespaceAndComments(src, len, i);
      if (src[i] !== "=") {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind: "uniform",
            name,
            propName: "value",
            message: `Expected '=' after $${name}`,
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      i++; // skip '='
      i = this._skipWhitespaceAndComments(src, len, i);
      const exprStart = i;

      let { end: exprEndRaw, hasSemicolon } = this._scanUntilSemicolon(src, i, len);
      if (secondStatement(src.slice(exprStart, exprEndRaw)) >= 0) hasSemicolon = false;
      const exprEnd = exprEndRaw;
      const expr = src.slice(exprStart, exprEnd).trim();
      const defEnd = hasSemicolon ? exprEnd + 1 : exprEnd;

      if (!hasSemicolon) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind: "uniform",
            name,
            propName: "value",
            message: `Missing ';' after uniform ${name}`,
            from: exprStart,
            to: exprEnd,
         }));
      }

      model.uniforms[name] = this._attachStructuralMeta({
         kind: "uniform",
         name,
         src: expr,
         start: declStart,
         end: defEnd,
         exprStart,
         exprEnd,
      }, range);

      return defEnd;
   }

   /* ===================================================================== */
   /* @triggerName(...) { ... }                                              */
   /* ===================================================================== */

   _parseTriggerDecl(src, len, i, declStart, model, errors, range = null) {

      const entityKind = "trigger";

      // NOTE: i points at '@'
      i++; // skip '@'

      const id = this._scanIdent(src, len, i);
      if (!id) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            message: `Expected trigger name after '@'`,
            from: declStart,
            to: i + 1,
         }));

         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const blockName = id.name;
      i = id.end;

      i = this._skipWhitespaceAndComments(src, len, i);

      if (src[i] !== "(") {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Expected '(' after @${blockName}`,
            from: declStart,
            to: i + 1,
         }));

         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const parenOpen = i;
      const parenClose = this._findMatchingParen
         ? this._findMatchingParen(src, len, parenOpen)
         : this._findMatchingDelim(src, len, parenOpen, "(", ")");

      if (parenClose === -1) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Unmatched '(' for @${blockName}`,
            from: declStart,
            to: len,
         }));

         return len;
      }

      i = parenClose + 1;
      i = this._skipWhitespaceAndComments(src, len, i);

      if (src[i] !== "{") {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Expected '{' after @${blockName}(...)`,
            from: declStart,
            to: i + 1,
         }));

         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const braceOpen = i;
      const braceClose = this._findMatchingBrace(src, len, braceOpen);

      if (braceClose === -1) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Unmatched '{' for @${blockName}`,
            from: declStart,
            to: len,
         }));

         return len;
      }

      const fullStart = declStart;
      const fullEnd = braceClose + 1;

      const predicateStart = parenOpen + 1;
      const predicateEnd = parenClose;
      const bodyStart = braceOpen + 1;
      const bodyEnd = braceClose;

      const fullSrc = src.slice(fullStart, fullEnd);
      const predicateSrc = src.slice(predicateStart, predicateEnd);
      const bodySrc = src.slice(bodyStart, bodyEnd);

      model.triggers[blockName] = this._attachStructuralMeta({
         kind: "trigger",
         name: blockName,

         // Full block, suitable for TriggerParser.
         src: fullSrc,

         start: fullStart,
         end: fullEnd,

         predicate: {
            src: predicateSrc,
            start: predicateStart,
            end: predicateEnd,
         },

         body: {
            src: bodySrc,
            start: bodyStart,
            end: bodyEnd,
         },
      }, range);

      return fullEnd;
   }


   /* ===================================================================== */
   /* ^viewportName { ... }                                                 */
   /* ===================================================================== */

   _parseViewportDecl(src, len, i, declStart, model, errors, range = null) {
      const entityKind = "viewport";

      // NOTE: i points at '^'
      i++; // skip '^'
      const id = this._scanIdent(src, len, i);
      if (!id) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            message: "Expected viewport name after '^'",
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const blockName = id.name;
      i = id.end;

      i = this._skipWhitespaceAndComments(src, len, i);
      if (src[i] !== "{") {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Expected '{' after ^${blockName}`,
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const braceOpen = i;
      const braceClose = this._findMatchingBrace(src, len, braceOpen);
      const hasClosingBrace = braceClose !== -1;
      if (!hasClosingBrace) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Unmatched '{' for ^${blockName}`,
            from: declStart,
            to: len,
         }));
      }

      const fullStart = declStart;
      const fullEnd = hasClosingBrace ? braceClose + 1 : len;
      const bodyStart = braceOpen + 1;
      const bodyEnd = hasClosingBrace ? braceClose : len;
      const bodySrc = src.slice(bodyStart, bodyEnd);

      /** @type {ViewportTextDef} */
      const info = {
         kind: entityKind,
         name: blockName,
         src: bodySrc,
         start: fullStart,
         end: fullEnd,
         bodyStart,
         bodyEnd,
         props: {}, // propName -> { src, start, end }
      };

      // Parse "name = expr;" statements inside viewport block
      let j = bodyStart;

      while (j < bodyEnd) {
         j = this._skipWhitespaceAndComments(src, len, j);
         if (j >= bodyEnd) break;

         const c2 = src[j];
         if (!this._isIdentStart(c2)) {
            // No property begins here: skip to end of line / ';'
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            if (c2 !== ";") {
               const text = src.slice(j, skipTo).trimEnd();
               errors.push(UtoSourceError.syntax({
                  stage: "parse",
                  entityKind,
                  name: blockName,
                  message: `Unexpected '${text.length > 30 ? `${text.slice(0, 30)}…` : text}' in ${entityKind} ${blockName}`,
                  from: j,
                  to: j + text.length,
               }));
            }
            j = skipTo;
            continue;
         }

         const propStart = j;
         const propId = this._scanIdent(src, len, j);
         if (!propId) break;
         const propName = propId.name;
         j = propId.end;

         // Strict lexicon gate: only declared DSL spellings are authorable.
         // Internal names and wrong-entity props (e.g. coordDom on a viewport)
         // resolve to null and are rejected here.
         const canonicalProp = resolvePropName("viewport", propName);
         const shownProp = this._shownPropName(entityKind, canonicalProp);
         if (canonicalProp == null) {
            errors.push(UtoSourceError.semantic({
               stage: "parse",
               entityKind,
               name: blockName,
               propName,
               code: "UNKNOWN_PROPERTY",
               message: `Unknown property '${propName}' in viewport '${blockName}'`,
               from: propStart,
               to: propId.end,
            }));
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            j = skipTo;
            continue;
         }

         j = this._skipWhitespaceAndComments(src, len, j);
         if (src[j] !== "=") {
            errors.push(UtoSourceError.syntax({
               stage: "parse",
               entityKind,
               name: blockName,
               propName: shownProp,
               message: `Expected '=' after '${shownProp}' in viewport ${blockName}`,
               from: j,
               to: j + 1,
            }));
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            j = skipTo;
            continue;
         }

         j++; // skip '='
         j = this._skipWhitespaceAndComments(src, len, j);
         const exprStart = j;

         let { end: exprEndRaw, hasSemicolon } =
            this._scanUntilSemicolon(src, j, bodyEnd);
         const second = secondStatement(src.slice(exprStart, exprEndRaw));
         if (second >= 0) {   // the ; before the next property is missing
            hasSemicolon = false;
            exprEndRaw = exprStart + second;
         }
         const exprEnd = exprEndRaw;
         const expr = src.slice(exprStart, exprEnd).trim();
         const stmtEnd = hasSemicolon ? exprEnd + 1 : exprEnd;

         if (!hasSemicolon) {
            errors.push(UtoSourceError.syntax({
               stage: "parse",
               entityKind,
               name: blockName,
               propName: shownProp,
               message: `Missing ';' after '${shownProp}' in viewport ${blockName}`,
               from: exprStart,
               to: exprEnd,
            }));
         }

         const propInfo = {
            src: expr,
            start: exprStart,
            end: exprEnd,
         };

         // Parse boundary: store under the internal name (DSL spelling -> key).
         info.props[canonicalProp] = propInfo;

         j = stmtEnd;
      }

      model.viewports[blockName] = this._attachStructuralMeta(info, range);

      return fullEnd;
   }

   /* ===================================================================== */
   /* #fieldName { ... } / ~formationName { ... }                           */
   /* ===================================================================== */

   _parseFieldOrFormationDecl(src, len, i, declStart, sigil, model, errors, range = null) {
      const entityKind = sigil === "#" ? "field" : "formation";

      // NOTE: i points at '#' or '~'
      i++; // skip sigil
      const id = this._scanIdent(src, len, i);
      if (!id) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            message: `Expected ${entityKind} name after '${sigil}'`,
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const blockName = id.name;
      i = id.end;

      i = this._skipWhitespaceAndComments(src, len, i);
      if (src[i] !== "{") {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Expected '{' after ${sigil}${blockName}`,
            from: declStart,
            to: i + 1,
         }));
         const nl = src.indexOf("\n", i);
         return nl === -1 ? len : nl + 1;
      }

      const braceOpen = i;
      const braceClose = this._findMatchingBrace(src, len, braceOpen);
      const hasClosingBrace = braceClose !== -1;
      if (!hasClosingBrace) {
         errors.push(UtoSourceError.syntax({
            stage: "parse",
            entityKind,
            name: blockName,
            message: `Unmatched '{' for ${sigil}${blockName}`,
            from: declStart,
            to: len,
         }));
      }

      const fullStart = declStart;
      const fullEnd = hasClosingBrace ? braceClose + 1 : len;
      const bodyStart = braceOpen + 1;
      const bodyEnd = hasClosingBrace ? braceClose : len;
      const bodySrc = src.slice(bodyStart, bodyEnd);

      /** @type {FieldTextDef|FormationTextDef} */
      const info = {
         kind: entityKind,
         name: blockName,
         src: bodySrc,
         start: fullStart,
         end: fullEnd,
         bodyStart,
         bodyEnd,
         // per-property slices:
         size: null,
         dim: null,
         set: null,
         run: null,
         type: null,   // for formations (INSTANCE / SURFACE / etc.)
         props: {},    // any other property: { propName: { src, start, end } }
      };

      // Parse "name = expr;" statements inside block
      let j = bodyStart;

      while (j < bodyEnd) {
         j = this._skipWhitespaceAndComments(src, len, j);
         if (j >= bodyEnd) break;

         const c2 = src[j];
         if (!this._isIdentStart(c2)) {
            // No property begins here: skip to end of line / ';'
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            if (c2 !== ";") {
               const text = src.slice(j, skipTo).trimEnd();
               errors.push(UtoSourceError.syntax({
                  stage: "parse",
                  entityKind,
                  name: blockName,
                  message: `Unexpected '${text.length > 30 ? `${text.slice(0, 30)}…` : text}' in ${entityKind} ${blockName}`,
                  from: j,
                  to: j + text.length,
               }));
            }
            j = skipTo;
            continue;
         }

         const propStart = j;
         const propId = this._scanIdent(src, len, j);
         if (!propId) break;
         const propName = propId.name;
         j = propId.end;

         // Strict lexicon gate: only declared DSL spellings are authorable.
         // Internal names (iPos, coordDom) and unknown props
         // resolve to null and are rejected here.
         const canonicalProp = resolvePropName(entityKind, propName);
         const shownProp = this._shownPropName(entityKind, canonicalProp);
         if (canonicalProp == null) {
            errors.push(UtoSourceError.semantic({
               stage: "parse",
               entityKind,
               name: blockName,
               propName,
               code: "UNKNOWN_PROPERTY",
               message: `Unknown property '${propName}' in ${entityKind} '${blockName}'`,
               from: propStart,
               to: propId.end,
            }));
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            j = skipTo;
            continue;
         }

         j = this._skipWhitespaceAndComments(src, len, j);
         if (src[j] !== "=") {
            errors.push(UtoSourceError.syntax({
               stage: "parse",
               entityKind,
               name: blockName,
               propName: shownProp,
               message: `Expected '=' after '${shownProp}' in ${entityKind} ${blockName}`,
               from: j,
               to: j + 1,
            }));
            const nl = src.indexOf("\n", j);
            const semi = src.indexOf(";", j);
            let skipTo = bodyEnd;
            if (nl !== -1 && nl < skipTo) skipTo = nl + 1;
            if (semi !== -1 && semi < skipTo) skipTo = semi + 1;
            j = skipTo;
            continue;
         }

         j++; // skip '='
         j = this._skipWhitespaceAndComments(src, len, j);
         const exprStart = j;

         let { end: exprEndRaw, hasSemicolon } =
            this._scanUntilSemicolon(src, j, bodyEnd);
         const second = secondStatement(src.slice(exprStart, exprEndRaw));
         if (second >= 0) {   // the ; before the next property is missing
            hasSemicolon = false;
            exprEndRaw = exprStart + second;
         }
         const exprEnd = exprEndRaw;
         const expr = src.slice(exprStart, exprEnd).trim();
         const stmtEnd = hasSemicolon ? exprEnd + 1 : exprEnd;

         if (!hasSemicolon) {
            errors.push(UtoSourceError.syntax({
               stage: "parse",
               entityKind,
               name: blockName,
               propName: shownProp,
               message: `Missing ';' after '${shownProp}' in ${entityKind} ${blockName}`,
               from: exprStart,
               to: exprEnd,
            }));
         }

         const propInfo = {
            src: expr,
            start: exprStart,
            end: exprEnd,
         };

         // Resolve the authored property name to its canonical form using the
         // lexicon (e.g. authored `size` -> canonical `dim`).

         if (canonicalProp === "dim") {
            const incomingIsCanonical = propName === canonicalProp;

            const nextSizeInfo = {
               ...propInfo,
               sourceName: propName,
               aliasOf: incomingIsCanonical ? "size" : null,
            };

            const storedSource = info.size?.sourceName ?? null;
            const storedIsCanonical = storedSource === canonicalProp;

            // The canonical name (dim) wins over an alias (size) if both appear.
            if (!incomingIsCanonical && storedIsCanonical) {
               const displayCanonical = propAcceptedNames(entityKind, canonicalProp)[0];
               errors.push(UtoSourceError.warning({
                  stage: "parse",
                  entityKind,
                  name: blockName,
                  propName: displayCanonical,
                  message: `${entityKind} ${blockName}: both ${displayCanonical} and ${propName} are defined; ${displayCanonical} wins`,
                  from: exprStart,
                  to: exprEnd,
               }));
            } else {
               if (incomingIsCanonical && storedSource && !storedIsCanonical) {
                  const displayCanonical = propAcceptedNames(entityKind, canonicalProp)[0];
                  errors.push(UtoSourceError.warning({
                     stage: "parse",
                     entityKind,
                     name: blockName,
                     propName: displayCanonical,
                     message: `${entityKind} ${blockName}: both ${storedSource} and ${displayCanonical} are defined; ${displayCanonical} wins`,
                     from: exprStart,
                     to: exprEnd,
                  }));
               }

               // Canonical internal property (+ mirror for transition).
               info.size = nextSizeInfo;
               info.dim = nextSizeInfo;
            }
         } else if (canonicalProp === "set") {
            info.set = propInfo;
         } else if (canonicalProp === "run") {
            info.run = propInfo;
         } else if (canonicalProp === "type") {
            info.type = propInfo;
         } else {
            // Parse boundary: store under the internal name so every reader
            // (which keys off internal names) sees the property regardless of
            // its authored DSL spelling.
            info.props[canonicalProp] = propInfo;
         }

         j = stmtEnd;
      }

      if (entityKind === "field") {
         model.fields[blockName] = this._attachStructuralMeta(info, range);
      } else {
         model.formations[blockName] = this._attachStructuralMeta(info, range);
      }

      return fullEnd;
   }

   // =====================================================================
   // Phase 2: AST compilation for changed blocks
   // =====================================================================


   /**
 * Walk a single AST and produce semantic errors for unknown functions.
 *
 * @param {any} ast          - AST root
 * @param {object} ctx       - context
 *   - entityKind: "field" | "formation"
 *   - entityName: string
 *   - blockKind: "set" | "run" | slotName (e.g. "position")
 *   - blockStart: number    // global char index where this block's src starts
 *
 * @returns {CompilerError[]}
 */

   /**
    * Semantic pass over the compiledProgram: validate that all call targets are
    * known DSL/WGSL functions and that bare identifiers resolve. The valid set
    * is keyed off WGSL_FUNCTIONS / UTO_BUILTINS — the same registry the
    * backend emits from — so the compiler and backend agree on what's valid.
    *
    * This emits non-blocking `semantic` diagnostics by design. Utomata is
    * live-coded: a bad symbol surfaces an error but never blocks
    * the rest of the program. The offending block still applies and degrades
    * gracefully at the backend (last-good kernel / emit-zero / #default),
    * so detection and graceful degradation are deliberately separate concerns.
    * Hard per-block gating (rejecting the block before it reaches the backend)
    * is intentionally not done here — it would conflict with that model and is
    * only worth revisiting as part of a full compiler error-pipeline overhaul.
    *
    * @param {any} compiledProgram
    * @param {any} textModel
    * @returns {CompilerError[]}
    */
   _checkUnknownFunctions(compiledProgram, textModel) {
      const errs = [];

      const fields = compiledProgram.fields || {};
      const formations = compiledProgram.formations || {};

      // ---- Fields: set + run -------------------------------------
      for (const [name, fieldDef] of Object.entries(fields)) {
         const tmField = textModel.fields?.[name] || {};
         const tmSet = tmField.set || {};
         const tmRun = tmField.run || {};

         if (fieldDef.set?.ast) {
            errs.push(
               ...this._checkUnknownFunctionsInAST(fieldDef.set.ast, {
                  entityKind: "field",
                  entityName: name,
                  blockKind: "set",
                  blockStart: tmSet.start ?? 0,
               })
            );
         }

         if (fieldDef.run?.ast) {
            errs.push(
               ...this._checkUnknownFunctionsInAST(fieldDef.run.ast, {
                  entityKind: "field",
                  entityName: name,
                  blockKind: "run",
                  blockStart: tmRun.start ?? 0,
               })
            );
         }
      }

      // ---- Formations: each slot prop (position, rotation, ...) ----------
      for (const [name, formDef] of Object.entries(formations)) {
         const tmForm = textModel.formations?.[name] || {};
         const tmProps = tmForm.props || {};
         const props = formDef.props || {};

         for (const [slotName, slotDef] of Object.entries(props)) {
            if (!slotDef?.ast) continue;

            const tmSlot = tmProps[slotName] || {};
            errs.push(
               ...this._checkUnknownFunctionsInAST(slotDef.ast, {
                  entityKind: "formation",
                  entityName: name,
                  blockKind: slotName,
                  blockStart: tmSlot.start ?? 0,
               })
            );
         }
      }

      return errs;
   }

   /** A property as messages name it: in full, whichever name the source has. */
   _shownPropName(entityKind, propName) {
      if (propName == null) return propName;
      return propAcceptedNames(entityKind, propName)[0];
   }

   /**
    * A name defined twice, or a property set twice in one block: the last one
    * is used. Legal, but almost always a mistake, so say it. The system's own
    * fields are meant to be overridden.
    */
   _checkDuplicateDefinitions(sourceIndex) {
      const warnings = [];

      const warn = (block, rec, code, what, propName) => {
         warnings.push(UtoSourceError.warning({
            stage: "authoring",
            entityKind: block.entityKind,
            name: block.name,
            propName,
            blockId: block.id,
            code,
            message: `${what} is defined more than once; the last one is used.`,
            from: rec.from,
            to: rec.to,
            extra: { rawSourceCoords: true },
         }));
      };

      for (const block of sourceIndex?.blocks ?? []) {
         const system = block.entityKind === "field" &&
            (block.name === DEFAULT_FIELD_NAME || block.name === THUMBNAIL_FIELD_NAME);
         if (block.occurrence > 0 && !system) {
            warn(block, block, "DUPLICATE_DEFINITION", `${block.entityKind} ${block.name}`);
         }
         for (const prop of block.properties ?? []) {
            if (prop.occurrence > 0) {
               const shown = this._shownPropName(block.entityKind, resolvePropName(block.entityKind, prop.sourceName) ?? prop.sourceName);
               warn(block, prop, "DUPLICATE_PROPERTY", `${block.entityKind} ${block.name}: ${shown}`, shown);
            }
         }
      }

      return warnings;
   }

   _checkAuthoringWarnings(compiledProgram, textModel, fedStreams = null) {
      const warnings = [];
      const fields = new Set(Object.keys(textModel.fields || {}));
      const viewports = new Set(Object.keys(textModel.viewports || {}));

      const warnInvalidEnum = ({
         entityKind,
         entityName,
         propName,
         enumKind,
         rec,
         fallback,
      }) => {
         if (!rec?.src) return;
         if (normalizeEnum(enumKind, rec.src)) return;

         const displayProp = this._shownPropName(entityKind, propName);
         const accepted = enumAcceptedNames(enumKind);
         const acceptedText = accepted.length ? ` Expected: ${accepted.join(", ")}.` : "";
         const displayFallback = enumDisplayName(enumKind, fallback);
         warnings.push(UtoSourceError.warning({
            stage: "authoring",
            entityKind,
            name: entityName,
            propName: displayProp,
            code: "INVALID_ENUM_VALUE",
            message: `${entityKind} ${entityName}: invalid ${displayProp} value "${rec.src}", using default "${displayFallback}".${acceptedText}`,
            from: rec.start,
            to: rec.end,
            extra: {
               enum: enumKind,
               value: rec.src,
               fallback,
               displayFallback,
               accepted,
            },
         }));
      };

      const streams = new Set();
      const warnMissingRefs = ({ entityKind, entityName, propName, rec }) => {
         if (!rec?.ast) return;

         const displayProp = this._shownPropName(entityKind, propName);
         const seenFields = new Set();
         const seenStreams = new Set();
         const seenViewports = new Set();

         UtoAST.walk(rec.ast, (node) => {
            if (node.type === "lookup" || node.type === "fieldParam" || node.type === "reducer") {
               const fieldName = node.fieldName;
               const stream = streamNameOf(fieldName);
               if (stream !== null) {
                  streams.add(stream);
                  // The page says itself when it has no camera or microphone.
                  if (fedStreams && !isBuiltinStream(stream) && !fedStreams.includes(stream)) seenStreams.add(stream);
               }
               else if (fieldName != null && !fields.has(fieldName)) seenFields.add(fieldName);
            } else if (node.type === "viewportLookup" || node.type === "viewportValue") {
               const viewportName = node.viewportName;
               // ^default is infrastructure: always present at runtime but
               // never declared in source (unlike #default, which IS injected
               // as a declaration), so it must not trip the missing-reference
               // warning.
               if (
                  viewportName != null &&
                  viewportName !== DEFAULT_VIEWPORT_NAME &&
                  !viewports.has(viewportName)
               ) seenViewports.add(viewportName);
            }
         });

         for (const fieldName of seenFields) {
            warnings.push(UtoSourceError.warning({
               stage: "authoring",
               entityKind,
               name: entityName,
               propName: displayProp,
               code: "MISSING_FIELD_REFERENCE",
               message: `${entityKind} ${entityName}.${displayProp}: field #${fieldName} is not defined; using #${DEFAULT_FIELD_NAME} at runtime.`,
               from: rec.start,
               to: rec.end,
               extra: { field: fieldName },
            }));
         }

         for (const stream of seenStreams) {
            warnings.push(UtoSourceError.warning({
               stage: "authoring",
               entityKind,
               name: entityName,
               propName: displayProp,
               code: "MISSING_STREAM",
               message: `${entityKind} ${entityName}.${displayProp}: nothing feeds <${stream}>, so it reads 0.`,
               from: rec.start,
               to: rec.end,
               extra: { stream },
            }));
         }

         for (const viewportName of seenViewports) {
            warnings.push(UtoSourceError.warning({
               stage: "authoring",
               entityKind,
               name: entityName,
               propName: displayProp,
               code: "MISSING_VIEWPORT_REFERENCE",
               message: `${entityKind} ${entityName}.${displayProp}: viewport ^${viewportName} is not defined; using ^${DEFAULT_VIEWPORT_NAME} at runtime.`,
               from: rec.start,
               to: rec.end,
               extra: { viewport: viewportName },
            }));
         }
      };

      // Numeric props: same loud-on-the-bus policy as enums. The
      // _readField* readers still console.warn as a backstop, but the
      // authoring warning is the one that reaches the diagnostics surface
      // with a source range.
      const warnInvalidInt = ({ entityKind, entityName, propName, rec, min, fallback }) => {
         if (!rec?.src) return;
         const n = parseInt(rec.src, 10);
         if (Number.isFinite(n) && n >= min) return;

         const displayProp = this._shownPropName(entityKind, propName);
         warnings.push(UtoSourceError.warning({
            stage: "authoring",
            entityKind,
            name: entityName,
            propName: displayProp,
            code: "INVALID_NUMBER_VALUE",
            message: `${entityKind} ${entityName}: invalid ${displayProp} value "${rec.src}", using default ${fallback ?? "(none)"}. Expected an integer >= ${min}.`,
            from: rec.start,
            to: rec.end,
            extra: { value: rec.src, fallback, min },
         }));
      };

      // Read once, when the block is compiled: these take no expression.
      const warnNotNumbers = ({ entityKind, entityName, propName, rec, fallback }) => {
         const example = `(${fallback.map((n) => +n.toFixed(4)).join(", ")})`;
         if (!rec?.src?.trim() || staticNumbers(rec.src)) return;
         const displayProp = this._shownPropName(entityKind, propName);
         warnings.push(UtoSourceError.warning({
            stage: "authoring",
            entityKind,
            name: entityName,
            propName: displayProp,
            code: "INVALID_NUMBER_VALUE",
            message: `${entityKind} ${entityName}: ${displayProp} takes plain numbers, such as ${example}; "${rec.src.trim()}" is ignored and the default is used.`,
            from: rec.start,
            to: rec.end,
            extra: { value: rec.src, fallback },
         }));
      };

      for (const [name, def] of Object.entries(compiledProgram.fields || {})) {
         const props = def.props || {};
         warnNotNumbers({ entityKind: "field", entityName: name, propName: "eps", rec: props.eps, fallback: UTO_DEFAULTS.field.eps });

         // Scale is project-locked:
         // surface the coercion at AUTHORING time with a source range, not
         // only as the runtime diagnostic Field._normalizeScale emits.
         if (props.scale?.src != null && Number(props.scale.src) !== UTO_DEFAULTS.field.scale) {
            warnings.push(UtoSourceError.warning({
               stage: "authoring",
               entityKind: "field",
               name,
               propName: "scale",
               code: "SCALE_LOCKED",
               message: `field ${name}: scale is locked to ${UTO_DEFAULTS.field.scale} in this version; "${props.scale.src}" is ignored.`,
               from: props.scale.start,
               to: props.scale.end,
               extra: { value: props.scale.src, locked: UTO_DEFAULTS.field.scale },
            }));
         }

         warnInvalidInt({ entityKind: "field", entityName: name, propName: "every", rec: props.every, min: 1, fallback: UTO_DEFAULTS.field.every });

         const limit = this._readFieldCount(def, "limit");
         const loop = this._readFieldCount(def, "loop");
         const warnProp = (propName, message) => warnings.push(UtoSourceError.warning({
            stage: "authoring",
            entityKind: "field",
            name,
            propName,
            code: "INVALID_NUMBER_VALUE",
            message: `field ${name}: ${message}`,
            from: props[propName].start,
            to: props[propName].end,
            extra: { value: props[propName].src },
         }));
         if (props.limit && limit === null) warnProp("limit", `limit takes a whole number, such as 100; "${props.limit.src?.trim()}" is ignored and the field has no limit.`);
         if (props.loop && loop !== 0 && loop !== 1) warnProp("loop", `loop takes 0 or 1; "${props.loop.src?.trim()}" is ignored.`);
         else if (loop === 1 && !limit) warnProp("loop", "loop needs a limit of 1 or more: the number of steps after which the field starts again.");

         warnInvalidEnum({ entityKind: "field", entityName: name, propName: "mode", enumKind: "mode", rec: props.mode, fallback: enumDefault("mode") });
         warnInvalidEnum({ entityKind: "field", entityName: name, propName: "coordDom", enumKind: "coordDom", rec: props.coordDom, fallback: UTO_DEFAULTS.field.coordDom });
         warnInvalidEnum({ entityKind: "field", entityName: name, propName: "stateDom", enumKind: "stateDom", rec: props.stateDom, fallback: UTO_DEFAULTS.field.stateDom });
         warnInvalidEnum({ entityKind: "field", entityName: name, propName: "sample", enumKind: "sample", rec: props.sample, fallback: UTO_DEFAULTS.field.sample });
         warnInvalidEnum({ entityKind: "field", entityName: name, propName: "bound", enumKind: "bound", rec: props.bound, fallback: UTO_DEFAULTS.field.bound });
         warnMissingRefs({ entityKind: "field", entityName: name, propName: "set", rec: def.set });
         warnMissingRefs({ entityKind: "field", entityName: name, propName: "run", rec: def.run });
      }

      for (const [name, def] of Object.entries(compiledProgram.triggers || {})) {
         for (const { rule } of def.actions ?? []) warnMissingRefs({ entityKind: "trigger", entityName: name, propName: "run", rec: rule });
      }

      for (const [name, def] of Object.entries(compiledProgram.formations || {})) {
         const props = def.props || {};
         for (const propName of ["iGeo", "iRes"]) {
            warnNotNumbers({ entityKind: "formation", entityName: name, propName, rec: props[propName], fallback: UTO_DEFAULTS.formation[propName] });
         }
         warnInvalidEnum({ entityKind: "formation", entityName: name, propName: "type", enumKind: "formationType", rec: textModel.formations?.[name]?.type, fallback: UTO_DEFAULTS.formation.type });
         warnInvalidEnum({ entityKind: "formation", entityName: name, propName: "primitive", enumKind: "shape", rec: props.primitive, fallback: UTO_DEFAULTS.formation.primitive });
         warnInvalidEnum({ entityKind: "formation", entityName: name, propName: "rotationUnit", enumKind: "rotationUnit", rec: props.rotationUnit, fallback: UTO_DEFAULTS.formation.rotationUnit });

         for (const [propName, rec] of Object.entries(props)) {
            warnMissingRefs({ entityKind: "formation", entityName: name, propName, rec });
         }
      }

      for (const [name, def] of Object.entries(compiledProgram.viewports || {})) {
         for (const [propName, rec] of Object.entries(def.props || {})) {
            warnMissingRefs({ entityKind: "viewport", entityName: name, propName, rec });
         }
      }

      compiledProgram.streams = [...streams];
      return warnings;
   }

   /**
    * A viewport property is one value, not one per cell: what a field reads
    * "at its own cell" has no meaning there.
    */
   _checkViewportExpression(ast, { name, propName, prop }) {
      const displayProp = this._shownPropName("viewport", propName);
      const problems = new Set();

      walkWithLocals(ast, (node, locals) => {
         const field = sourceLabel(node.fieldName);
         if (node.type === "identifier") {
            const cell = VIEWPORT_CELL_BUILTINS.has(node.name) ? !locals.has(node.name) : false;
            if (cell) problems.add(`${node.name} belongs to a cell or a loop, and a viewport has neither`);
         } else if (node.type === "viewportLookup" || node.type === "viewportValue") {
            problems.add("a viewport cannot read a viewport");
         } else if (["lookup", "reducer", "fieldParam"].includes(node.type) && !node.fieldName) {
            problems.add("a viewport has no cells of its own; name a field, e.g. #A[0, 0]");
         } else if (node.type === "lookup" && node.mode !== "abs") {
            problems.add(`give ${field} the cell to read, e.g. ${field}[0, 0]`);
         } else if (node.type === "reducer" && node.mode !== "abs") {
            problems.add(`give ${field} an absolute region in [ ], since a viewport has no cell to measure from`);
         } else if (node.type === "call" && (node.name === "idx" || node.name === "xdi") && node.args?.length !== 2) {
            problems.add(`${node.name}() counts the cells of the field it runs in, and a viewport has none; name a size, e.g. ${node.name}(…, #A.dim)`);
         }
      });

      return [...problems].map((message) => UtoSourceError.semantic({
         stage: "resolve",
         entityKind: "viewport",
         name,
         propName: displayProp,
         code: "NOT_IN_VIEWPORT",
         message: `viewport ${name}.${displayProp}: ${message}.`,
         from: prop.start,
         to: prop.end,
      }));
   }

   _checkUnknownFunctionsInAST(ast, ctx) {
      const out = [];
      if (!ast) return out;
      const displayProp = this._shownPropName(ctx.entityKind, ctx.blockKind);

      UtoAST.walk(ast, (node) => {
         // -------------------------------------------------
         // 1) Function calls: same as before
         // -------------------------------------------------
         if (node.type === "call" && node.name) {
            const fn = node.name;
            const isWhole = node === ast && !node.swizzle;
            const isLights = isWhole && ctx.entityKind === "viewport" && LIGHT_PROPS.includes(ctx.blockKind);
            const isEdge = isWhole && ctx.entityKind === "formation" && ctx.blockKind === "iPos";
            const count = node.args?.length ?? 0;
            if (fn === "arr" && !isLights && !isEdge) {
               out.push(UtoSourceError.semantic({
                  stage: "function-check",
                  entityKind: ctx.entityKind,
                  name: ctx.entityName,
                  propName: displayProp,
                  code: "MISPLACED_ARR",
                  message: `arr() is a list, not a value: it can only be the whole of light or light_direction in a viewport, or of i_position in a formation, in ${ctx.entityKind} '${ctx.entityName}' ${displayProp}`,
                  from: ctx.blockStart + (node.range?.from ?? 0),
                  to: ctx.blockStart + (node.range?.to ?? fn.length),
                  extra: { function: fn },
               }));
            } else if (fn !== "arr" && !UTO_KNOWN_FUNCTIONS.has(fn)) {
               const range = node.range || node.loc || {};
               const localStart = range.from ?? range.start ?? null;
               const localEnd = range.to ?? range.end ?? null;

               const start = localStart != null
                  ? ctx.blockStart + localStart
                  : ctx.blockStart;

               const end = localEnd != null
                  ? ctx.blockStart + localEnd
                  : start + fn.length;

               out.push(UtoSourceError.semantic({
                  stage: "function-check",
                  entityKind: ctx.entityKind,
                  name: ctx.entityName,
                  propName: displayProp,
                  code: "UNKNOWN_FUNCTION",
                  message: `Unknown function '${fn}' in ${ctx.entityKind} '${ctx.entityName}' ${displayProp}`,
                  from: start,
                  to: end,
                  extra: { function: fn },
               }));
            } else if (!LOOSE_ARITY.has(fn) && (fn === "arr" && isEdge ? count !== 2 : !acceptsArgCount(fn, count))) {
               const range = node.range || node.loc || {};
               const from = ctx.blockStart + (range.from ?? range.start ?? 0);
               const takes = isEdge && fn === "arr" ? "the two points an instance reaches between" : argCountText(fn);
               out.push(UtoSourceError.semantic({
                  stage: "function-check",
                  entityKind: ctx.entityKind,
                  name: ctx.entityName,
                  propName: displayProp,
                  code: "WRONG_ARGUMENT_COUNT",
                  message: `${fn}() takes ${takes}, got ${count}, in ${ctx.entityKind} '${ctx.entityName}' ${displayProp}`,
                  from,
                  to: ctx.blockStart + (range.to ?? range.end ?? (range.from ?? 0) + fn.length),
                  extra: { function: fn, given: count },
               }));
            }
            return; // done with this node
         }

         // -------------------------------------------------
         // 2) Free identifiers: unknown variables
         // -------------------------------------------------
         if (node.type === "identifier" && typeof node.name === "string") {
            const name = node.name;

            // Skip uniform syntax ($time, etc.) – handled elsewhere
            if (name.startsWith("$")) return;

            // Skip macro-style names (&A, etc.). At this stage, they shouldn't
            // really appear, but if they do we don't treat them as variables.
            if (name.startsWith("&")) return;

            if (VALUE_NAMES.has(name)) return;

            // If you later add real local variables / parameters,
            // you can extend this with a context-specific "allowedNames" set.

            // Otherwise: this is an unknown variable
            const range = node.range || node.loc || {};
            const localStart = range.from ?? range.start ?? null;
            const localEnd = range.to ?? range.end ?? null;

            const start = localStart != null
               ? ctx.blockStart + localStart
               : ctx.blockStart;

            const end = localEnd != null
               ? ctx.blockStart + localEnd
               : start + name.length;

            out.push(UtoSourceError.semantic({
               stage: "identifier-check",
               entityKind: ctx.entityKind,
               name: ctx.entityName,
               propName: displayProp,
               code: "UNKNOWN_IDENTIFIER",
               message: `Unknown identifier '${name}' in ${ctx.entityKind} '${ctx.entityName}' ${displayProp}`,
               from: start,
               to: end,
               extra: { identifier: name },
            }));
         }
      });

      // A viewport says it in its own words, see _checkViewportExpression.
      if (ctx.entityKind !== "viewport") walkWithLocals(ast, (node, locals) => {
         const home = node.type === "identifier" && !locals.has(node.name) && LOCAL_HOMES.get(node.name);
         if (!home) return;
         const from = ctx.blockStart + (node.range?.from ?? 0);
         out.push(UtoSourceError.semantic({
            stage: "identifier-check",
            entityKind: ctx.entityKind,
            name: ctx.entityName,
            propName: displayProp,
            code: "MISPLACED_IDENTIFIER",
            message: `${node.name} only has a value inside ${home}: ${ctx.entityKind} '${ctx.entityName}' ${displayProp}`,
            from,
            to: ctx.blockStart + (node.range?.to ?? node.name.length),
            extra: { identifier: node.name },
         }));
      });

      return out;
   }
   /**
    * Given a textModel and previous compiled program, compile only the
    * blocks whose *text* changed (ignoring trivial whitespace in exprs).
    *
    * @param {ProgramTextModel} textModel
    * @param {CompiledProgram} prevGood
    * @returns {{
    *   compiledBlocks: Partial<CompiledProgram>,
    *   errors: CompilerError[]
    * }}
    */

   /**
    * Given a textModel and previous compiled program, compile only the
    * blocks whose *text* changed (ignoring trivial whitespace in exprs).
    *
    * @param {ProgramTextModel} textModel
    * @param {CompiledProgram} prevGood
    * @returns {{
    *   compiledBlocks: Partial<CompiledProgram>,
    *   errors: CompilerError[]
    * }}
    */
   _compileBlocksToAST(textModel, prevGood, deviceLimits = null) {

      // All AST / numeric / symbol errors for this compile step
      const errors = [];

      /** @type {CompiledProgram} */
      const compiledBlocks = UtoCompiler._makeEmptyCompiledProgram(textModel.source);

      // What the text defines. One whose value has a mistake keeps its last good one.
      const knownUniforms = new Set(Object.keys(prevGood.uniforms || {}).filter((name) => textModel.uniforms[name]));

      const structuralMeta = (def) => ({
         sourceBlockId: def?.sourceBlockId || null,
         structurallySound: def?.structurallySound !== false,
         structuralStatus: def?.structuralStatus || "complete",
         structuralErrors: Array.isArray(def?.structuralErrors)
            ? def.structuralErrors
            : [],
      });

      // Small helper to normalize AST errors into our error shape
      const pushAstErrors = (ast, {
         entityKind,
         blockName,
         propName,
         baseStart
      }) => {
         if (!ast || !Array.isArray(ast.errors) || !ast.errors.length) return;
         const displayProp = this._shownPropName(entityKind, propName);

         for (const e of ast.errors) {
            const r = e.range || {};
            const localFrom = typeof r.from === "number" ? r.from : 0;
            const localTo = typeof r.to === "number" ? r.to : 0;

            errors.push(new UtoSourceError({
               kind: e.kind || "semantic",
               stage: e.stage || "ast",
               entityKind,
               name: blockName,
               propName: displayProp,
               code: e.code,
               message: e.message,
               severity: e.severity || "error",
               extra: e.extra,
               from: baseStart + localFrom,
               to: baseStart + localTo
            }));
         }
      };

      /**
       * Reports the &macro and $uniform references an expression can't resolve.
       * Defined macros are already expanded, so any `&` left is unknown.
       */
      const scanSymbolRefs = (expr, {
         entityKind,
         blockName,
         propName,
         baseStart
      }) => {
         if (!expr || typeof expr !== "string") return false;

         let hasError = false;
         const displayProp = this._shownPropName(entityKind, propName);

         for (const m of expr.matchAll(/&([A-Za-z_][A-Za-z0-9_]*)?/g)) {
            const macro = m[1];
            const report = macro ? UtoSourceError.semantic : UtoSourceError.syntax;
            errors.push(report.call(UtoSourceError, {
               stage: "resolve",
               entityKind,
               name: blockName,
               propName: displayProp,
               code: macro ? "UNKNOWN_MACRO" : "MALFORMED_MACRO",
               message: this._refusedMacros?.has(macro) ? `&${macro} has a mistake` : macro ? `Unknown macro &${macro}` : "Incomplete macro reference '&' (expected &name)",
               ...(macro ? { extra: { macro } } : {}),
               from: baseStart + m.index,
               to: baseStart + m.index + m[0].length
            }));
            hasError = true;
         }

         // ----------------------------------------------------
         // Uniform references: $name
         // ----------------------------------------------------
         const uniRe = /\$([A-Za-z_][A-Za-z0-9_]*)/g;
         let m;
         while ((m = uniRe.exec(expr)) !== null) {
            const uniName = m[1];
            if (!knownUniforms.has(uniName)) {
               const localFrom = m.index;
               const localTo = m.index + m[0].length;

               errors.push(UtoSourceError.semantic({
                  stage: "resolve",
                  entityKind,
                  name: blockName,
                  propName: displayProp,
                  code: "UNKNOWN_UNIFORM",
                  message: `Unknown uniform $${uniName}`,
                  extra: { uniform: uniName },
                  from: baseStart + localFrom,
                  to: baseStart + localTo
               }));

               hasError = true;
            }
         }

         return hasError;
      };

      // -------------------------------------------------------
      // Uniforms: numeric validation only (no AST)
      // -------------------------------------------------------
      for (const [name, u] of Object.entries(textModel.uniforms)) {
         const value = UtoCompiler._parseUniformLiteral(u.src, {
            entityKind: "uniform",
            name,
            propName: "value",
            from: u.exprStart,
            to: u.exprEnd,
            errors
         });

         if (!value) {
            // Invalid uniform literal → error already recorded; keep last-good
            continue;
         }

         compiledBlocks.uniforms[name] = {
            kind: "uniform",
            name,
            src: u.src,
            start: u.start,
            end: u.end,
            value,
            ...structuralMeta(u),
         };

         // NEW: this uniform is now a known symbol for later expressions
         knownUniforms.add(name);
      }


      // -------------------------------------------------------
      // Fields: size + set/run AST + raw props
      // -------------------------------------------------------
      for (const [name, f] of Object.entries(textModel.fields)) {
         // 1) size: numeric only
         let sizeValue = null;
         if (f.size) {
            sizeValue = UtoCompiler._parseSizeLiteral(f.size.src, {
               entityKind: "field",
               name,
               propName: "dim",
               from: f.size.start,
               to: f.size.end,
               errors
            });
            sizeValue = UtoCompiler._checkFieldSize(sizeValue, {
               name,
               from: f.size.start,
               to: f.size.end,
               errors,
               deviceLimits,
            });

            if (!sizeValue) {
               // size syntax error → we already have an error entry; skip this field
               continue;
            }
         } else {
            // Default size if not specified
            sizeValue = [1, 1, 1];
         }

         // 2) set / run ASTs
         const setInfo = f.set || null;
         const runInfo = f.run || null;

         let setCompiled = null;
         let runCompiled = null;
         let fieldHasError = false;

         if (setInfo) {
            const expr = setInfo.src || DEFAULT_FIELD_EXPR;
            const ast = UtoAST.parse(expr || DEFAULT_FIELD_EXPR);

            if (ast.errors && ast.errors.length) {
               fieldHasError = true;
               pushAstErrors(ast, {
                  entityKind: "field",
                  blockName: name,
                  propName: "set",
                  baseStart: setInfo.start
               });
            } else {
               const badRefs = scanSymbolRefs(expr, {
                  entityKind: "field",
                  blockName: name,
                  propName: "set",
                  baseStart: setInfo.start
               });

               if (badRefs) {
                  fieldHasError = true;
               } else {
                  setCompiled = { src: expr, ast, start: setInfo.start, end: setInfo.end };
               }
            }
         }

         if (runInfo) {
            const expr = runInfo.src || DEFAULT_FIELD_EXPR;
            const ast = UtoAST.parse(expr || DEFAULT_FIELD_EXPR);

            if (ast.errors && ast.errors.length) {
               fieldHasError = true;
               pushAstErrors(ast, {
                  entityKind: "field",
                  blockName: name,
                  propName: "run",
                  baseStart: runInfo.start
               });
            } else {
               const badRefs = scanSymbolRefs(expr, {
                  entityKind: "field",
                  blockName: name,
                  propName: "run",
                  baseStart: runInfo.start
               });

               if (badRefs) {
                  fieldHasError = true;
               } else {
                  runCompiled = { src: expr, ast, start: runInfo.start, end: runInfo.end };
               }
            }
         }

         if (fieldHasError) {
            // Any AST or symbol error in set/run → skip this field, keep last-good
            continue;
         }

         compiledBlocks.fields[name] = {
            kind: "field",
            name,
            start: f.start,
            end: f.end,
            ...structuralMeta(f),
            size: {
               value: sizeValue,
               src: f.size ? f.size.src : null,
               start: f.size ? f.size.start : f.start,
               end: f.size ? f.size.end : f.start
            },
            set: setCompiled,
            run: runCompiled,
            // Raw props (rate, etc.). They’re scalar/strings, not AST-parsed here.
            props: f.props || {}
         };
      }

      // -------------------------------------------------------
      // Formations: size + type + props (selected props get AST)
      // -------------------------------------------------------
      for (const [name, fm] of Object.entries(textModel.formations)) {
         // 1) size
         let sizeValue = null;
         if (fm.size) {
            sizeValue = UtoCompiler._parseSizeLiteral(fm.size.src, {
               entityKind: "formation",
               name,
               propName: "dim",
               from: fm.size.start,
               to: fm.size.end,
               errors
            });

            if (!sizeValue) {
               // size syntax error → already recorded; skip this formation
               continue;
            }
         } else {
            sizeValue = [1, 1, 1];
         }

         // 2) type (INSTANCE, SURFACE, etc.) – pure string for now
         const typeSrc = fm.type ? fm.type.src.trim() : null;

         // 3) props: some are expressions → AST, others left as strings
         const expressionProps = new Set(FORMATION_EXPR_SLOTS);

         const compiledProps = {};
         let formationHasError = false;

         for (const [propName, p] of Object.entries(fm.props || {})) {
            const expr = p.src || "";

            if (!expr.trim()) {
               compiledProps[propName] = {
                  src: expr,
                  ast: null,
                  start: p.start,
                  end: p.end
               };
               continue;
            }

            if (!expressionProps.has(propName)) {
               // Non-expression props stay as raw strings
               compiledProps[propName] = {
                  src: expr,
                  ast: null,
                  start: p.start,
                  end: p.end
               };
               continue;
            }

            const ast = UtoAST.parse(expr || DEFAULT_FIELD_EXPR);
            if (ast.errors && ast.errors.length) {
               formationHasError = true;
               pushAstErrors(ast, {
                  entityKind: "formation",
                  blockName: name,
                  propName,
                  baseStart: p.start
               });
            } else if (propName === "iTex" && !(ast.type === "lookup" && ast.fieldName && !ast.coords)) {
               formationHasError = true;
               const displayProp = this._shownPropName("formation", propName);
               errors.push(UtoSourceError.semantic({
                  stage: "resolve",
                  entityKind: "formation",
                  name,
                  propName: displayProp,
                  code: "NOT_A_PICTURE",
                  message: `formation ${name}: ${displayProp} takes the name of a field or stream, such as #A or <webcam>. To change the picture, change the field.`,
                  from: p.start,
                  to: p.end,
               }));
            } else {
               const badRefs = scanSymbolRefs(expr, {
                  entityKind: "formation",
                  blockName: name,
                  propName,
                  baseStart: p.start
               });

               if (badRefs) {
                  formationHasError = true;
               } else {
                  compiledProps[propName] = {
                     src: expr,
                     ast,
                     start: p.start,
                     end: p.end
                  };
               }
            }
         }

         if (formationHasError) {
            // Any AST or symbol error in these props → skip this formation
            continue;
         }

         compiledBlocks.formations[name] = {
            kind: "formation",
            name,
            start: fm.start,
            end: fm.end,
            ...structuralMeta(fm),
            size: {
               value: sizeValue,
               src: fm.size ? fm.size.src : null,
               start: fm.size ? fm.size.start : fm.start,
               end: fm.size ? fm.size.end : fm.start
            },
            type: typeSrc,
            props: compiledProps
         };
      }

      // -------------------------------------------------------
      // Viewports: props (all props are expression ASTs)
      // -------------------------------------------------------
      if (textModel.viewports) {
         for (const [name, vp] of Object.entries(textModel.viewports)) {
            const compiledProps = {};
            let viewportHasError = false;

            for (const [propName, p] of Object.entries(vp.props || {})) {
               const expr = p.src || "";

               // Allow empty expressions (treat as "not set")
               if (!expr.trim()) {
                  compiledProps[propName] = {
                     src: expr,
                     ast: null,
                     start: p.start,
                     end: p.end,
                  };
                  continue;
               }

               const ast = UtoAST.parse(expr || DEFAULT_FIELD_EXPR);

               if (ast.errors && ast.errors.length) {
                  viewportHasError = true;
                  pushAstErrors(ast, {
                     entityKind: "viewport",
                     blockName: name,
                     propName,
                     baseStart: p.start,
                  });
                  continue;
               }

               const badRefs = scanSymbolRefs(expr, {
                  entityKind: "viewport",
                  blockName: name,
                  propName,
                  baseStart: p.start,
               });

               const exprErrors = [
                  ...this._checkUnknownFunctionsInAST(ast, {
                     entityKind: "viewport", entityName: name, blockKind: propName, blockStart: p.start,
                  }),
                  ...this._checkViewportExpression(ast, { name, propName, prop: p }),
               ];
               errors.push(...exprErrors);

               if (badRefs || exprErrors.length) {
                  viewportHasError = true;
                  continue;
               }

               compiledProps[propName] = {
                  src: expr,
                  ast,
                  start: p.start,
                  end: p.end,
               };
            }

            const rows = LIGHT_PROPS.map((p) => lightRows(compiledProps[p]?.ast).length);
            if (!viewportHasError && Math.min(...rows) > 1 && rows[0] !== rows[1]) {
               const p = compiledProps.lightDir;
               viewportHasError = true;
               errors.push(UtoSourceError.semantic({
                  stage: "resolve",
                  entityKind: "viewport",
                  name,
                  propName: this._shownPropName("viewport", "lightDir"),
                  code: "LIGHT_COUNT",
                  message: `viewport ${name}: ${rows[0]} lights and ${rows[1]} directions. Give as many of each, or one for all.`,
                  from: p.start,
                  to: p.end,
               }));
            }

            if (viewportHasError) {
               // Any AST or symbol error in these props → skip this viewport
               continue;
            }

            compiledBlocks.viewports[name] = {
               kind: "viewport",
               name,
               start: vp.start,
               end: vp.end,
               ...structuralMeta(vp),
               props: compiledProps,
            };
         }
      }

      // -------------------------------------------------------
      // Triggers: named scheduler predicates + actions
      // -------------------------------------------------------
      if (textModel.triggers) {
         const validFields = Object.keys(textModel.fields || {});

         // Trigger predicate properties and action verbs are sourced from the
         // canonical lexicon (UTO.triggers) via lexiconQueries.js.
         const validTriggerProperties = getTriggerPredicateProps();
         const validTriggerActions = getTriggerActionNames();

         const triggerParser = new TriggerParser();
         triggerParser.setValidFields(validFields.map(name => `#${name}`));
         triggerParser.setValidProperties(validTriggerProperties);
         triggerParser.setValidActions(validTriggerActions);

         for (const [name, tr] of Object.entries(textModel.triggers)) {
            const result = triggerParser.parse(tr.src || "");

            const report = (e, level) => {
               const o = e && typeof e === "object" ? e : { message: String(e) };
               errors.push(new UtoSourceError({
                  kind: o.kind || (level === "warning" ? "warning" : "syntax"),
                  stage: o.stage || "trigger",
                  entityKind: "trigger",
                  name,
                  propName: o.propName ?? null,
                  code: o.code,
                  message: o.message,
                  severity: o.severity || level,
                  extra: o.extra,
                  // The whole trigger, until TriggerParser gives precise ranges.
                  from: tr.start,
                  to: tr.end
               }));
            };

            // The parser's own list means the trigger is unusable. A trigger's
            // list is about its actions: those are skipped, the rest still run.
            for (const part of [result, ...(result.triggers || [])]) {
               for (const e of part.errors || []) report(e, "error");
               for (const w of part.warnings || []) report(w, "warning");
            }

            if (result.errors?.length) {
               // Broken trigger block does not enter last-good compiled program.
               continue;
            }

            if (!result.triggers || result.triggers.length !== 1) {
               errors.push(UtoSourceError.syntax({
                  stage: "trigger",
                  entityKind: "trigger",
                  name,
                  code: "INVALID_TRIGGER_BLOCK",
                  message: `Trigger @${name} did not produce exactly one trigger node`,
                  from: tr.start,
                  to: tr.end
               }));

               continue;
            }

            const node = result.triggers[0];

            // Defensive consistency check. Since _parseTriggerDecl already names this
            // block, do not allow the internal parser to disagree.
            if (node.name !== name) {
               errors.push(UtoSourceError.semantic({
                  stage: "trigger",
                  entityKind: "trigger",
                  name,
                  code: "TRIGGER_NAME_MISMATCH",
                  message: `Trigger parser returned name "${node.name}" for block @${name}`,
                  from: tr.start,
                  to: tr.end
               }));

               continue;
            }

            for (const action of node.actions || []) liftEmitCoords(action, compiledBlocks.fields);

            // A rule in run(#A, …) is an expression of field #A.
            let ruleHasError = false;
            node.actions.forEach((action, i) => {
               if (!action.rule) return;
               const { src, from } = action.rule;
               const start = tr.start + from;
               const place = { entityKind: "trigger", blockName: name, propName: "run", baseStart: start };
               const ast = UtoAST.parse(src);
               pushAstErrors(ast, place);
               if (ast.errors?.length) { ruleHasError = true; return; }
               const badRefs = scanSymbolRefs(src, place);
               const unknown = this._checkUnknownFunctionsInAST(ast, {
                  entityKind: "trigger", entityName: name, blockKind: "run", blockStart: start,
               });
               errors.push(...unknown);
               if (badRefs || unknown.length) ruleHasError = true;
               action.rule = { key: `${name}:${i}`, src: UtoCompiler._normSrc(src), ast, start, end: start + src.length };
            });
            if (ruleHasError) continue;   // keep last-good, as a field with an error in run does

            compiledBlocks.triggers[name] = {
               ...node,
               start: tr.start,
               end: tr.end,
               src: tr.src,
               ...structuralMeta(tr),
            };
         }
      }

      return {
         compiledBlocks,
         errors
      };
   }

   // =====================================================================
   // Phase 3: merge & diff
   // =====================================================================

   /**
 * Merge prevGood + newly compiled blocks, and produce:
 *  - nextProgram: new compiled program (last-good)
 *  - updates: blocks that Utomata should (re)apply
 *  - deletions: blocks that Utomata should delete
 *
 * For now we simply overwrite per name; later you can add structural
 * comparison that ignores whitespace & shallow-equal checks.
 *
 * @param {CompiledProgram} prevGood
 * @param {ProgramTextModel} textModel
 * @param {CompiledProgram} compiledBlocks
 */
   _buildDiff(prevGood, textModel, compiledBlocks, broken = new Set()) {
      for (const id of broken) {
         const [kind, name] = id.split(":");
         delete compiledBlocks[`${kind}s`]?.[name];
      }

      // Every rule that a trigger may give a field is compiled into that field.
      const triggerNames = Object.keys(textModel.triggers || {});
      for (const id of broken) if (id.startsWith("trigger:") && !triggerNames.includes(id.slice(8))) triggerNames.push(id.slice(8));
      for (const name of triggerNames) {
         const trigger = compiledBlocks.triggers[name] ?? prevGood.triggers?.[name];
         for (const { field, rule } of trigger?.actions ?? []) {
            const def = rule && compiledBlocks.fields[field.slice(1)];
            if (def) (def.rules ??= []).push(rule);
         }
      }

      /** @type {CompiledProgram} */
      const nextProgram = {
         source: textModel.source,
         uniforms: { ...(prevGood.uniforms || {}) },
         fields: { ...(prevGood.fields || {}) },
         formations: { ...(prevGood.formations || {}) },
         viewports: { ...(prevGood.viewports || {}) },
         triggers: { ...(prevGood.triggers || {}) },
         errors: [] // not used here
      };

      /** @type {CompilerUpdate[]} */
      const updates = [];

      /** @type {CompilerDeletion[]} */
      const deletions = [];

      // Map kind -> key on nextProgram
      const sectionKey = (kind) => {
         switch (kind) {
            case "uniform": return "uniforms";
            case "field": return "fields";
            case "formation": return "formations";
            case "viewport": return "viewports";
            case "trigger": return "triggers";

            default:
               throw new Error(`UtoCompiler._buildDiff: unknown kind '${kind}'`);
         }
      };

      // Helper to update one section.
      const diffSection = (kind, prevMap, compiledMap, textMap) => {
         const prev = prevMap || {};
         const compiled = compiledMap || {};
         const text = textMap || {};

         const key = sectionKey(kind);

         if (!nextProgram[key]) {
            nextProgram[key] = {};
         }

         const prevNames = new Set(Object.keys(prev));
         const newNames = new Set(Object.keys(text)); // what is present in TEXT

         // 1) Deletions: existed in prev, no longer present in TEXT
         for (const name of prevNames) {
            if (!newNames.has(name) && !broken.has(`${kind}:${name}`)) {
               delete nextProgram[key][name];
               deletions.push({ kind, name });
            }
         }

         // 2) Additions / changes:
         // compiled only contains blocks that parsed + compiled cleanly.
         // If a block is in text but missing in compiled, we keep last-good.
         for (const [name, compiledDef] of Object.entries(compiled)) {
            const prevDef = prev[name];

            const changed =
               !prevDef || !UtoCompiler._defsEqual(kind, prevDef, compiledDef);

            if (changed) {
               nextProgram[key][name] = compiledDef;
               updates.push({ kind, name, def: compiledDef });
            }
         }
      };

      diffSection("uniform", prevGood.uniforms, compiledBlocks.uniforms, textModel.uniforms);
      diffSection("field", prevGood.fields, compiledBlocks.fields, textModel.fields);
      diffSection("formation", prevGood.formations, compiledBlocks.formations, textModel.formations);
      diffSection("viewport", prevGood.viewports, compiledBlocks.viewports, textModel.viewports);
      diffSection("trigger", prevGood.triggers, compiledBlocks.triggers, textModel.triggers);

      return { nextProgram, updates, deletions };
   }

   // =====================================================================
   // Helpers
   // =====================================================================

   static _makeEmptyTextModel(source = '') {
      return {
         source,
         uniforms: {},
         fields: {},
         formations: {},
         viewports: {},
         triggers: {},
         errors: []
      };
   }

   static _makeEmptyCompiledProgram(source = '') {
      return {
         source,
         uniforms: {},
         fields: {},
         formations: {},
         viewports: {},
         triggers: {},
         errors: []
      };
   }

   /**
    * Parse uniform literal:
    *   - (x,y,z) → [x,y,z]
    *   - x, (x)  → [x,x,x]
    *   - (x,y)   → [x,y,y]
    */
   static _parseUniformLiteral(expr, ctx) {
      const { entityKind, name, propName, from, to, errors } = ctx;
      const trimmed = String(expr ?? "").trim();

      const fail = (message) => {
         errors.push(UtoSourceError.syntax({
            stage: "literal",
            entityKind,
            name,
            propName,
            message,
            from,
            to,
         }));
         return null;
      };

      const parts = staticNumbers(trimmed);
      return parts ? lift(parts) : fail(`${entityKind} ${name} takes one to three plain numbers, such as 0.5 or (1, 0, 0)`);
   }

   /**
 * Parse dimension literal:
 *   - vec(x,y,z) → pad to 3; missing components default to 1
 *   - (x,y,z)    → short for vec(x,y,z)
 *   - scalar N   → [N,1,1]
 *
 * Internally this still returns the old "size" value shape.
 */
   static _parseSizeLiteral(expr, ctx) {
      const { entityKind, name, propName, from, to, errors } = ctx;
      const trimmed = String(expr ?? "").trim();

      const fail = (message) => {
         errors.push(UtoSourceError.syntax({
            stage: "literal",
            entityKind,
            name,
            propName,
            message,
            from,
            to,
         }));
         return null;
      };

      const parseParts = (inner) => {
         const parts = inner
            .split(",")
            .map(s => s.trim())
            .filter(Boolean);

         if (parts.length < 1 || parts.length > 3) {
            return {
               ok: false,
               message: `${entityKind} ${name}: size/dim vector must have 1, 2, or 3 components`,
            };
         }

         const nums = parts.map(p => Number(p));

         if (nums.some(n => Number.isNaN(n))) {
            return {
               ok: false,
               message: `${entityKind} ${name}: size/dim vector must contain only numbers`,
            };
         }

         return {
            ok: true,
            value: [
               nums[0] ?? 1,
               nums[1] ?? 1,
               nums[2] ?? 1,
            ],
         };
      };

      // vec(...)
      const vecMatch = trimmed.match(/^vec\s*\(([^)]*)\)\s*$/);
      if (vecMatch) {
         const parsed = parseParts(vecMatch[1]);
         return parsed.ok
            ? parsed.value
            : fail(parsed.message);
      }

      // (...)
      const parenMatch = trimmed.match(/^\(([^)]*)\)\s*$/);
      if (parenMatch) {
         const parsed = parseParts(parenMatch[1]);
         return parsed.ok
            ? parsed.value
            : fail(parsed.message);
      }

      // scalar
      if (/^[+-]?\d+(\.\d+)?$/.test(trimmed)) {
         const n = Number(trimmed);
         return [n, 1, 1];
      }

      return fail(
         `${entityKind} ${name}: size/dim must be vec(...), (...), or a number literal`
      );
   }

   /**
    * A field's dim must be allocatable: whole cells from 1 up on x and y, and
    * within this GPU's texture limit when the device is known. z = 0 reads as
    * a flat field. Returns the size, or null after reporting an error.
    */
   static _checkFieldSize(size, { name, from, to, errors, deviceLimits }) {
      if (!size) return null;

      const fail = (code, message) => {
         errors.push(UtoSourceError.semantic({
            stage: "literal",
            entityKind: "field",
            name,
            propName: "dim",
            code,
            message,
            from,
            to,
            extra: { dim: size },
         }));
         return null;
      };

      const [x, y, z] = size;
      if (!size.every(Number.isFinite) || x < 1 || y < 1 || z < 0) {
         return fail("INVALID_DIM", `field ${name}: dim (${size.join(", ")}) needs at least 1 cell on every axis`);
      }

      const volume = sizeIs3D(size);
      const limit = volume ? deviceLimits?.maxTextureDimension3D : deviceLimits?.maxTextureDimension2D;
      if (limit && Math.max(x, y, z) > limit) {
         return fail("DIM_TOO_LARGE",
            `field ${name}: dim (${size.join(", ")}) is larger than this GPU allows (${limit} cells per axis for a ${volume ? "3D" : "2D"} field)`);
      }
      return size;
   }

   // Collapse whitespace + trim
   static _normSrc(s) {
      return (s || "")
         .replace(/\s+/g, " ")   // collapse all whitespace to single spaces
         .trim();
   }

   // For numeric triples we already have value, but sometimes we want text
   static _normSizeSrc(size) {
      if (!size) return "";
      if (size.src != null) {
         return UtoCompiler._normSrc(size.src);
      }
      if (Array.isArray(size.value)) {
         const [x, y, z] = size.value;
         return `vec(${x ?? 1},${y ?? 1},${z ?? 1})`;
      }
      return "";
   }

   static _fieldSignature(def) {
      if (!def) return "";

      const sizeSig = UtoCompiler._normSizeSrc(def.size);

      const setSrc = def.set ? UtoCompiler._normSrc(def.set.src) : "";
      const runSrc = def.run ? UtoCompiler._normSrc(def.run.src) : "";

      const props = def.props || {};
      const propKeys = Object.keys(props).sort();
      const propsSig = propKeys
         .map(k => `${k}=${UtoCompiler._normSrc(props[k]?.src)}`)
         .join("|");

      return [
         "field",
         def.name || "",
         `size:${sizeSig}`,
         `set:${setSrc}`,
         `run:${runSrc}`,
         `rules:${(def.rules ?? []).map(({ key, src }) => `${key}=${src}`).join("|")}`,
         `props:${propsSig}`
      ].join(";");
   }

   static _formationSignature(def) {
      if (!def) return "";

      const sizeSig = UtoCompiler._normSizeSrc(def.size);
      const typeSig = UtoCompiler._normSrc(def.type || "");

      const props = def.props || {};
      const propKeys = Object.keys(props).sort();
      const propsSig = propKeys
         .map(k => `${k}=${UtoCompiler._normSrc(props[k]?.src)}`)
         .join("|");

      return [
         "formation",
         def.name || "",
         `size:${sizeSig}`,
         `type:${typeSig}`,
         `props:${propsSig}`
      ].join(";");
   }

   static _viewportSignature(def) {
      if (!def) return "";

      const props = def.props || {};
      const propKeys = Object.keys(props).sort();

      const propsSig = propKeys
         .map(k => `${k}=${UtoCompiler._normSrc(props[k]?.src)}`)
         .join("|");

      return [
         "viewport",
         def.name || "",
         `props:${propsSig}`
      ].join(";");
   }

   static _uniformSignature(def) {
      if (!def) return "";
      const v = def.value || [];
      // numeric-only; no need to normalize text
      const x = Number(v[0] ?? 0);
      const y = Number(v[1] ?? 0);
      const z = Number(v[2] ?? 0);
      return `uniform;${def.name || ""};${x},${y},${z}`;
   }

   // Where it stands in the text doesn't count. A trigger that is set again forgets that
   // its condition was true already, and would fire once more.
   static _triggerSignature({ predicate, actions }) {
      const places = new Set(["start", "end", "from", "to", "pos"]);
      return JSON.stringify([predicate, (actions ?? []).map(({ rule, ...action }) => ({ ...action, rule: rule && [rule.key, rule.src] }))],
         (key, value) => (places.has(key) ? undefined : value));
   }

   static _defsEqual(kind, a, b) {
      if (a === b) return true;
      if (!a || !b) return false;

      switch (kind) {
         case "field":
            return UtoCompiler._fieldSignature(a) === UtoCompiler._fieldSignature(b);

         case "formation":
            return UtoCompiler._formationSignature(a) === UtoCompiler._formationSignature(b);

         case "viewport":
            return UtoCompiler._viewportSignature(a) === UtoCompiler._viewportSignature(b);

         case "uniform":
            return UtoCompiler._uniformSignature(a) === UtoCompiler._uniformSignature(b);

         case "trigger":
            return UtoCompiler._triggerSignature(a) === UtoCompiler._triggerSignature(b);

         default:
            return false;
      }
   }

   // Helper: map a single index from expanded → raw source
   static _remapIndex(indexMap, idx) {
      if (!Array.isArray(indexMap) || indexMap.length === 0) return idx;
      if (typeof idx !== "number" || !Number.isFinite(idx)) return idx;

      let i = idx;
      if (i < 0) i = 0;
      if (i >= indexMap.length) i = indexMap.length - 1;

      const mapped = indexMap[i];
      return typeof mapped === "number" ? mapped : idx;
   }

   // Helper: map a {from,to} or {start,end} object
   static _remapRange(indexMap, range) {
      if (!range) return range;

      const hasFromTo = ("from" in range) || ("to" in range);
      const hasStartEnd = ("start" in range) || ("end" in range);

      const fromIn = hasFromTo ? range.from : range.start;
      const toIn = hasFromTo ? range.to : range.end;

      const from = UtoCompiler._remapIndex(indexMap, fromIn ?? 0);
      const to = UtoCompiler._remapIndex(indexMap, toIn ?? from);

      const out = { ...range };

      if (hasFromTo) {
         out.from = from;
         out.to = to;
      }
      if (hasStartEnd) {
         out.start = from;
         out.end = to;
      }

      return out;
   }

   /**
    * Mutate error objects so their positional info (pos, start/end, from/to, range)
    * is expressed in *raw* source indices instead of expanded indices.
    */
   _remapErrorsInPlace(errors, indexMap) {
      if (!Array.isArray(errors) || !Array.isArray(indexMap) || indexMap.length === 0) {
         return;
      }

      for (const err of errors) {
         if (!err || typeof err !== "object") continue;
         if (err.extra?.rawSourceCoords) continue;

         // Single index fields
         if (typeof err.pos === "number") {
            err.pos = UtoCompiler._remapIndex(indexMap, err.pos);
         }
         if (typeof err.index === "number") {
            err.index = UtoCompiler._remapIndex(indexMap, err.index);
         }

         // start/end
         if (typeof err.start === "number" || typeof err.end === "number") {
            const mapped = UtoCompiler._remapRange(indexMap, {
               start: err.start,
               end: err.end,
            });
            err.start = mapped.start;
            err.end = mapped.end;
         }

         // from/to
         if (typeof err.from === "number" || typeof err.to === "number") {
            const mapped = UtoCompiler._remapRange(indexMap, {
               from: err.from,
               to: err.to,
            });
            err.from = mapped.from;
            err.to = mapped.to;
         }

         // nested err.range
         if (err.range && typeof err.range === "object") {
            err.range = UtoCompiler._remapRange(indexMap, err.range);
         }
      }
   }


   /**
    * Resolve the authored `mode` knob (F32/I32/F16/U8) into the internal field
    * config pair { mode, store } — the single fan-out point. An authored-but-
    * invalid spelling falls back to the default pair (the invalid spelling is
    * surfaced separately by the authoring-time validator).
    */
   _readFieldNumericType(def) {
      const raw = def.props?.mode?.src ?? null;
      return resolveFieldMode(raw) ?? resolveFieldMode(null);
   }

   _readFieldScale(def) {
      const raw = def.props?.scale?.src ?? null;
      const fallback = UTO_DEFAULTS.field.scale;

      if (raw == null) return fallback;

      const n = Number(String(raw).trim().replace(/^["']|["']$/g, ""));

      if (Number.isFinite(n) && Number.isInteger(n) && n > 0) return n;

      console.warn(`[UtoCompiler] Invalid field scale "${raw}", falling back to ${fallback}.`);
      return fallback;
   }

   /**
    * Per-channel comparison tolerance for eql/lrg/sml. A vec3 (no scalar type):
    *   eps = (0.001)             -> splat (0.001, 0.001, 0.001)
    *   eps = (0.001, 0.001, 0.1) -> per channel
    * Channels are clamped to >= 0.
    */
   _readFieldEps(def) {
      const fallback = UTO_DEFAULTS.field.eps;
      const src = (typeof def.props?.eps?.src === "string") ? def.props.eps.src.trim() : "";
      if (!src) return [...fallback];

      const parts = staticNumbers(src);
      return parts ? lift(parts).map((n) => Math.max(0, n)) : [...fallback];
   }

   _readFieldCoordDom(def) {
      const raw = def.props?.coordDom?.src ?? null;
      const fallback = UTO_DEFAULTS.field.coordDom;

      if (raw == null) return fallback;

      const v = normalizeEnum("coordDom", raw);
      if (v) return v;

      return fallback;
   }

   _readFieldStateDom(def) {
      const raw = def.props?.stateDom?.src ?? null;
      const fallback = UTO_DEFAULTS.field.stateDom;

      if (raw == null) return fallback;

      const v = normalizeEnum("stateDom", raw);
      if (v) return v;

      return fallback;
   }

   _readFieldSample(def) {
      const raw = def.props?.sample?.src ?? null;
      const fallback = UTO_DEFAULTS.field.sample;

      if (raw == null) return fallback;

      const v = normalizeEnum("sample", raw);
      if (v) return v;

      return fallback;
   }

   _readFieldBound(def) {
      const raw = def.props?.bound?.src ?? null;
      const fallback = UTO_DEFAULTS.field.bound;

      if (raw == null) return fallback;

      const v = normalizeEnum("bound", raw);
      if (v) return v;

      return fallback;
   }


   _readFieldEvery(def) {
      // props are canonicalized to internal names at the scan boundary.
      const raw = def.props?.every?.src ?? null;
      const fallback = UTO_DEFAULTS.field.every;

      if (raw == null) return fallback;

      const n = parseInt(raw, 10);

      if (Number.isFinite(n) && n >= 1) return n;

      console.warn(`[UtoCompiler] Invalid every/rate "${raw}", falling back to ${fallback}.`);
      return fallback;
   }


   /** A whole number written out, or null. */
   _readFieldCount(def, propName) {
      const text = def.props?.[propName]?.src?.trim() ?? "";
      return /^\d+$/.test(text) ? Number(text) : null;
   }

   // Instance-only formation props (internal names). Authoring any of these —
   // or `shape` (-> primitive) — implies an instance formation.
   static _INSTANCE_PROPS = ["iPos", "iRot", "iScl", "iPiv", "iTex", "iGeo", "iRes", "primitive"];

   _readFormationType(def) {
      const raw = def.props?.type?.src ?? def.type ?? null;
      const fallback = UTO_DEFAULTS.formation.type;

      // Explicit `type` always wins.
      if (raw != null) {
         const v = normalizeEnum("formationType", raw);
         if (v) return v;
         return fallback;
      }

      // Implicit: any instance-only prop ⇒ INSTANCE (default quad grid);
      // otherwise SURFACE.
      const props = def.props || {};
      if (UtoCompiler._INSTANCE_PROPS.some((p) => props[p] != null)) {
         return "INSTANCE";
      }

      return fallback;
   }

   _readDim(def, {
      fallback = [1, 1, 1],
      label = "construct",
   } = {}) {
      const hasDim = !!(def.dim ?? def.props?.dim);
      const hasSize = !!(def.size ?? def.props?.size);

      const dimDef =
         def.dim ??
         def.props?.dim ??
         def.size ??
         def.props?.size ??
         null;

      if (hasDim && hasSize) {
         console.warn(`[UtoCompiler] ${label} defines both dim and size; dim wins.`);
      }

      if (dimDef && Array.isArray(dimDef.value)) {
         return [
            dimDef.value[0] ?? fallback[0],
            dimDef.value[1] ?? fallback[1],
            dimDef.value[2] ?? fallback[2],
         ];
      }

      return [...fallback];
   }


   // Read a static numeric vec3 from a formation prop's AST (a literal vector of
   // scalars), falling back per-channel. Non-constant expressions fall back to
   // the default — i_geometry/i_resolution are static geometry params.
   _readVec3Prop(prop, fallback = [0, 0, 0]) {
      // Raw block props carry a `.src` string (e.g. "(1, 0.5, 0.2)"), not a
      // pre-parsed AST. iGeo/iRes are static numeric tuples, so parse the
      // literal directly. (Reading `.ast` here was the i_geometry/i_resolution regression:
      // it never matched, so custom geometry silently fell back to the default
      // — which mirrors the QUAD preset, hence "reverts to default quad".)
      const src = (typeof prop?.src === "string") ? prop.src.trim() : "";
      const parts = staticNumbers(src);
      if (parts) return lift(parts);

      // Back-compat: honour a pre-parsed AST vector if one is ever supplied.
      const node = prop?.ast;
      if (node && node.type === "vector" && Array.isArray(node.elements)) {
         const out = [];
         for (let i = 0; i < 3; i++) {
            const el = node.elements[i];
            const v = el && el.type === "scalar" ? parseFloat(el.value) : NaN;
            out.push(Number.isFinite(v) ? v : (fallback[i] ?? 0));
         }
         return out;
      }

      return [...fallback];
   }

   _readStringProp(prop, fallback = null) {
      const raw = prop?.src ?? prop?.value ?? null;

      if (raw == null) return fallback;

      return String(raw)
         .trim()
         .replace(/^["']|["']$/g, "");
   }

   _readFormationRotationUnit(def) {
      // props are canonicalized to internal names at the scan boundary.
      const raw = def.props?.rotationUnit?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.rotationUnit;

      const v = normalizeEnum("rotationUnit", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.rotationUnit;
   }

   _readFormationCoordDom(def) {
      const raw = def.props?.coordDom?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.coordDom;

      const v = normalizeEnum("coordDom", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.coordDom;
   }

   _readFormationShade(def) {
      const raw = def.props?.shade?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.shade;

      const v = normalizeEnum("shade", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.shade;
   }

   _readFormationCull(def) {
      const raw = def.props?.cull?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.cull;

      const v = normalizeEnum("cull", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.cull;
   }

   _readFormationSampleFilter(def) {
      const raw = def.props?.sampleFilter?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.sampleFilter;

      const v = normalizeEnum("sampleFilter", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.sampleFilter;
   }

   _readFormationSample(def) {
      const raw = def.props?.sample?.src ?? null;

      if (raw == null) return UTO_DEFAULTS.formation.sample;

      const v = normalizeEnum("sample", raw);
      if (v) return v;

      return UTO_DEFAULTS.formation.sample;
   }

   _makeSlotsFromDefaults(kind, props = {}) {
      const defaults = UTO_DEFAULTS[kind] || {};

      return Object.fromEntries(
         Object.keys(defaults).map((key) => [
            key,
            props[key] ?? null,
         ])
      );
   }

}// end class

/**
 * Types (JSDoc)
 */

/**
 * @typedef {Object} ProgramTextModel
 * @property {string} source
 * @property {Record<string, UniformTextDef>} uniforms
 * @property {Record<string, FieldTextDef>} fields
 * @property {Record<string, FormationTextDef>} formations
 * @property {UtoSourceError[]} errors
 */

/**
 * @typedef {Object} UniformTextDef
 * @property {'uniform'} kind
 * @property {string} name
 * @property {string} src         // expression string inside "=" ... ";"
 * @property {number} start       // declaration start (at "$")
 * @property {number} end         // semicolon (or end-of-text) + 1
 * @property {number} exprStart   // expression slice start
 * @property {number} exprEnd     // expression slice end
 */

/**
 * @typedef {Object} FieldTextDef
 * @property {'field'} kind
 * @property {string} name
 * @property {string} src           // body text only
 * @property {number} start         // start of "#N1"
 * @property {number} end           // "}" + 1
 * @property {number} bodyStart
 * @property {number} bodyEnd
 * @property {{src:string,start:number,end:number}|null} size
 * @property {{src:string,start:number,end:number}|null} set
 * @property {{src:string,start:number,end:number}|null} run
 * @property {{[propName:string]: {src:string,start:number,end:number}}} props
 */

/**
 * @typedef {Object} FormationTextDef
 * @property {'formation'} kind
 * @property {string} name
 * @property {string} src
 * @property {number} start
 * @property {number} end
 * @property {number} bodyStart
 * @property {number} bodyEnd
 * @property {{src:string,start:number,end:number}|null} size
 * @property {{src:string,start:number,end:number}|null} set
 * @property {{src:string,start:number,end:number}|null} run
 * @property {{src:string,start:number,end:number}|null} type
 * @property {{[propName:string]: {src:string,start:number,end:number}}} props
 */

/**
 * @typedef {Object} CompiledProgram
 * @property {string} source
 * @property {Record<string, CompiledUniformDef>} uniforms
 * @property {Record<string, CompiledFieldDef>} fields
 * @property {Record<string, CompiledFormationDef>} formations
 * @property {UtoSourceError[]} errors
 */

/**
 * @typedef {Object} CompiledUniformDef
 * @property {'uniform'} kind
 * @property {string} name
 * @property {string} src
 * @property {number} start
 * @property {number} end
 * @property {number[]} value   // vec3
 */

/**
 * @typedef {Object} CompiledFieldDef
 * @property {'field'} kind
 * @property {string} name
 * @property {number} start
 * @property {number} end
 * @property {{value:number[],src:string|null,start:number,end:number}} size
 * @property {{src:string,ast:any,start:number,end:number}|null} set
 * @property {{src:string,ast:any,start:number,end:number}|null} run
 * @property {{[propName:string]: {src:string,ast:any|null,start:number,end:number}}} props
 */

/**
 * @typedef {Object} CompiledFormationDef
 * @property {'formation'} kind
 * @property {string} name
 * @property {number} start
 * @property {number} end
 * @property {{value:number[],src:string|null,start:number,end:number}} size
 * @property {string|null} type
 * @property {{[propName:string]: {src:string,ast:any|null,start:number,end:number}}} props
 */

/**
 * @typedef {UtoSourceError} CompilerError
 *
 * @typedef {Object} CompilerErrorShape
 * @property {'syntax'|'semantic'|'internal'|'macro'|'warning'} kind
 * @property {string} [stage]
 * @property {'uniform'|'field'|'formation'|'viewport'|'trigger'|'macro'|'program'} [entityKind]
 * @property {string} [name]
 * @property {string} [propName]
 * @property {string} [blockId]
 * @property {string} [propertyId]
 * @property {string} [sourcePath]
 * @property {string} message
 * @property {number} [from]
 * @property {number} [to]
 * @property {string} [code]
 * @property {'error'|'warning'} [severity]
 * @property {any} [extra]
 */

/**
 * @typedef {Object} CompilerUpdate
 * @property {'uniform'|'field'|'formation'} kind
 * @property {string} name
 * @property {CompiledUniformDef|CompiledFieldDef|CompiledFormationDef} def
 */

/**
 * @typedef {Object} CompilerDeletion
 * @property {'uniform'|'field'|'formation'} kind
 * @property {string} name
 */

/**
 * @typedef {Object} CompileResult
 * @property {boolean} ok
 * @property {string|null} error
 * @property {string} source
 * @property {import('./UtoSourceIndex.js').UtoSourceIndex} sourceIndex
 * @property {ProgramTextModel} textModel
 * @property {CompiledProgram} compiledProgram
 * @property {CompilerError[]} errors
 * @property {CompilerUpdate[]} updates
 * @property {CompilerDeletion[]} deletions
 */
