/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// How the blocks of the program are doing.
//
// A program does not run or fail as a whole. Each block has a state, which says
// what version of it runs, and messages, which say what there is to know. The two
// are apart: a block with an error in one property can run the rest of its latest
// version, and one without any can wait for another block to be fixed.
//
// What runs is read from the live objects each time, not remembered.

import { UTO_SIGILS } from "../lang/UtoLexicon.js";

const SIGIL = Object.fromEntries(Object.entries(UTO_SIGILS).map(([sigil, rec]) => [rec.entity, sigil]));
const SECTION = { uniform: "uniforms", field: "fields", formation: "formations", viewport: "viewports", trigger: "triggers" };
const MESSAGE_LENGTH = 300;

const idOf = (kind, name) => `${SIGIL[kind] ?? ""}${name}`;

/** The text of a definition without comments and layout. */
const essence = (text) => text.replace(/\/\*[\s\S]*?\*\/|\/\/[^\n]*/g, " ").replace(/\s+/g, " ").trim();

/** What the GPU, or the part that writes shaders, said about a build. */
function buildMessage({ kind, severity, message = "" }) {
   if (severity !== "error" && severity !== "warning") return null;
   if (/lowering|config|normalization/.test(kind)) {   // our own words
      return { severity, code: severity === "error" ? "REFUSED" : "CHANGED", message: message.replace(/^(?:Error: )?(?:\[\w+\]\s*)+/, "") };
   }
   if (severity === "warning") return null;   // about the shader, not about the program
   const text = message.replace(/\s+/g, " ").trim();
   const plain = /nesting level/.test(text)
      ? "an expression is too long or too deeply nested for the GPU"
      : `the GPU did not accept it: ${text.length > MESSAGE_LENGTH ? `${text.slice(0, MESSAGE_LENGTH)}…` : text}`;
   return { severity, code: "GPU_REFUSED", message: plain, detail: message };
}

export class ProgramState {
   constructor(core) {
      this.core = core;
      this.version = 0;         // counts calls of compile()
      this.blocks = new Map();  // id -> what the text says of a block
      this.running = new Map(); // id -> the definition that was given to the engine
      this.removed = [];
      this.messages = [];       // about no block
      this._last = null;
      this._queued = false;
   }

   /**
    * Take in the result of the compiler.
    * @param {object} result
    * @param {{ offset: number, applied: boolean }} how  offset: where the author's text begins
    */
   take(result, { offset, applied, refused = new Map() }) {
      const { source, sourceIndex, textModel, compiledNames, held, sizes = [], errors = [] } = result;
      const before = this.blocks;
      const text = source.slice(offset);
      const lineStarts = [0];
      for (let i = text.indexOf("\n"); i >= 0; i = text.indexOf("\n", i + 1)) lineStarts.push(i + 1);

      const place = (from, to) => {
         if (!Number.isFinite(from) || from < offset || from > source.length) return null;
         const at = from - offset;
         const line = lineStarts.findLastIndex((start) => start <= at);
         return { from: at, to: Math.max(at, Math.min((to ?? from) - offset, text.length)), line: line + 1, column: at - lineStarts[line] + 1 };
      };

      this.version++;
      this.blocks = new Map();
      this.messages = [];

      for (const { entityKind: kind, name, from, to } of sourceIndex.blocks) {
         if (from < offset || !name) continue;
         const id = idOf(kind, name);
         const key = `${kind}:${name}`;
         const wrong = errors.some((e) => e.entityKind === kind && e.name === name && e.severity === "error");
         const model = textModel[SECTION[kind]]?.[name];
         const whole = kind === "macro" || held.has(key) ? source.slice(from, to) : model ? textModel.source.slice(model.start, model.end) : null;
         const size = sizes.find((s) => s.from === from);
         this.blocks.set(id, {   // of two with one name, the last counts
            id, kind, name, ...place(from, to),
            definition: whole === null ? null : essence(whole),
            compiled: !refused.has(key) && (kind === "macro" ? !wrong && !held.has(key) : compiledNames.has(key)),
            ...(size && { size: { written: size.written, pasted: size.pasted } }),
            messages: [],
         });
      }

      for (const e of errors) {
         const id = e.name != null ? idOf(e.entityKind, e.name) : null;
         const block = this.blocks.get(id);
         const message = {
            severity: e.severity === "fatal" ? "error" : e.severity,
            ...(e.code && { code: e.code }),
            message: e.message,
            block: block ? id : null,
            ...(e.propName && { property: e.propName }),
            ...(place(e.from, e.to) ?? (block && { from: block.from, to: block.to, line: block.line, column: block.column })),
         };
         const list = block?.messages ?? this.messages;
         if (list.some((m) => m.message === message.message && m.from === message.from)) continue;
         list.push(message);
      }

      for (const [id, block] of this.blocks) {
         const old = before.get(id);
         block.change = !old ? "added" : old.definition !== block.definition ? "changed" : null;
         if (applied && block.compiled) this.running.set(id, block.definition);
         block.latest = this.running.has(id) && this.running.get(id) === block.definition;
         const why = refused.get(`${block.kind}:${block.name}`);
         if (why) block.messages.push({ severity: "error", code: "REFUSED", message: why, block: id, from: block.from, to: block.to, line: block.line, column: block.column });
      }

      // Not found in the text, but something of it may be left: it runs on.
      for (const [key, { gone }] of held) {
         if (!gone) continue;
         const [kind, name] = key.split(":");
         const id = idOf(kind, name);
         if (!this.running.has(id)) continue;
         this.blocks.set(id, {
            id, kind, name, change: "removed", latest: false, compiled: false, definition: null,
            messages: [{ severity: "note", code: "UNFINISHED", block: id, message: "still runs, until the text around it is a block again or gone" }],
         });
      }

      this.removed = [...before.keys()].filter((id) => !this.blocks.has(id));
      if (applied) for (const id of this.running.keys()) if (!this.blocks.has(id)) this.running.delete(id);
   }

   /** What the engine does with a block now: { state, builds: diagnostics }. */
   _live(kind, name) {
      const { core } = this;
      if (kind === "field") {
         const field = core.fields.get(name);
         if (!field) return { state: "none" };
         const { _compilePromise: promise, _kernelDirty: dirty, _lastRejectedKernelKey: refused, pipeline } = field._kernel;
         const extra = Object.values(field.configWarnings ?? {}).filter(Boolean)
            .map((message) => ({ kind: "utomata-config", severity: "warning", message }));
         if (promise || dirty) return { state: "compiling", builds: extra };
         return { state: !refused ? "current" : pipeline ? "previous" : "none", builds: [...extra, ...field.lastDiagnostics ?? []] };
      }
      if (kind === "formation") {
         const formation = core.formations.get(name)?.impl;
         if (!formation) return { state: "none" };
         const { _pipelinePromise: promise, _lastRejectedPipelineKey: refused, lastDiagnostics } = formation._stager;
         if (promise || (!refused && (formation._pipelineDirty || !formation.pipeline))) return { state: "compiling" };
         return { state: !refused ? "current" : formation.pipeline ? "previous" : "none", builds: lastDiagnostics };
      }
      if (kind === "viewport") {
         const viewport = core.viewports.get(name);
         if (!viewport) return { state: "none" };
         return viewport.program?.state() ?? { state: "current" };
      }
      return { state: "current" };
   }

   /** The report: plain data, a new object each time. */
   read() {
      const blocks = [...this.blocks.values()].map((block) => {
         const { id, kind, name, change, latest, from, to, line, column, size } = block;
         const live = this.running.has(id) ? this._live(kind, name) : { state: "none" };
         const messages = block.messages.map((m) => ({ ...m }));
         let state = live.state;
         if (!latest) {
            // What runs is an older text, so what its build said is not about this one.
            if (state !== "none") state = "previous";
         } else {
            for (const said of live.builds ?? []) {
               const m = buildMessage(said);
               // The GPU repeats what the text already showed.
               if (!m || (m.severity === "error" && messages.some((o) => o.severity === "error"))) continue;
               if (messages.some((o) => o.message === m.message)) continue;
               messages.push({ severity: m.severity, code: m.code, message: m.message, block: id, from, to, line, column, ...(m.detail && { detail: m.detail }) });
            }
         }
         return { id, kind, name, state, change, messages, ...(line && { from, to, line, column }), ...(size && { size: { ...size } }) };
      });
      return {
         version: this.version,
         settled: !blocks.some((b) => b.state === "compiling"),
         blocks,
         removed: [...this.removed],
         messages: this.messages.map((m) => ({ ...m })),
      };
   }

   /** Tell the host, if anything is different from the last time. */
   emit() {
      const report = this.read();
      const key = JSON.stringify(report);
      if (key === this._last) return report;
      this._last = key;
      this.core._emitSystemEvent("program.state", report);
      return report;
   }

   /** A build ended. Those that end together are one event. */
   buildEnded() {
      if (this._queued || this.version === 0) return;
      this._queued = true;
      queueMicrotask(() => {
         this._queued = false;
         if (!this.core._destroyed) this.emit();
      });
   }
}
