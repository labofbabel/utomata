/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// core/UtoBlobCodec.js
// ============================================================================
// The blob codec — a first-class Utomata member (peer of logger/profiler),
// surfaced on the facade as utomata.encodeBlob() / utomata.decodeBlob().
//
// This file is the SINGLE home of the sketch codec: the pure format/hash/
// encode/decode functions AND the stateful member that wraps them. There is no
// separate "capsule" module anymore — everything a blob needs lives here, and
// nothing outside the engine touches it directly (hosts use the facade).
//
// A blob is a whole sketch = the PROGRAM (canonical source) + SETTINGS
// (camera/seed/uniforms/…). Those settings are "latest available" runtime/app
// state, NOT part of compilation — which is why the codec is a peer of the
// compiler, not inside it. Decode is orthogonal to compile; to run a blob:
//   utomata.decodeBlob(str).then(s => utomata.compile(s.source, { set: true }))
//
// FROZEN OUTER FORMAT (v1, forever): blob bytes = [version_byte] +
// deflate-raw(JSON of { v, settings, source }); blob string = base64url(bytes)
// = one URL-safe path segment. `source` is stored TIGHT (canonical/hash
// identity) and returned READABLE on decode. `settings` is opaque. The version
// byte lives outside the compressed payload so a future v2 never breaks old
// decoders. Guarded by tests/node/test-capsule.mjs + test-blobcodec.mjs.
// ============================================================================

export const CAPSULE_VERSION = 1;

// --- program forms (tight = identity/hash, readable = display) ---------------

// Tab markers ("<!-- tab: name -->") are editor-only segment boundaries; no program semantics, so they are removed and segments joined.
export const TAB_MARKER_RE = /^[ \t]*<!--\s*tab:\s*.+?\s*-->[ \t]*\r?\n?/gm;

// The DSL has NO string literals and no block comments, so `//` to end-of-line
// is an exact lexical comment and the token grammar below is unambiguous.
function stripComments(text) {
   const out = [];
   for (const line of String(text).split("\n")) {
      const i = line.indexOf("//");
      out.push(i === -1 ? line : line.slice(0, i));
   }
   return out.join("\n");
}

// Word tokens are runs of identifier/number chars; known compound operators
// stay whole; everything else is a single symbol char. Whitespace is dropped.
// (No strings exist to protect.)
const WORD_CH = /[A-Za-z0-9_.]/;
const COMPOUND_TOKENS = ["==", "!=", "<=", ">=", "&&", "||"];
function tokenize(text) {
   const src = stripComments(String(text).replace(TAB_MARKER_RE, ""));
   const toks = [];
   let i = 0;
   while (i < src.length) {
      const c = src[i];
      if (/\s/.test(c)) { i++; continue; }
      if (WORD_CH.test(c)) {
         let j = i + 1;
         while (j < src.length && WORD_CH.test(src[j])) j++;
         toks.push(src.slice(i, j));
         i = j;
      } else {
         const op = COMPOUND_TOKENS.find((tok) => src.startsWith(tok, i));
         if (op) {
            toks.push(op);
            i += op.length;
            continue;
         }
         toks.push(c);
         i++;
      }
   }
   return toks;
}

const isWord = (t) => t != null && WORD_CH.test(t[0]);

/**
 * TIGHT canonical form: tokens joined with no whitespace, except a single
 * space between two adjacent word tokens (which would otherwise merge). This
 * is the program's identity — deterministic, idempotent, minimal. `dim=(...)`
 * and `dim = (...)` collapse to the same bytes, so equal programs hash equal.
 */
export function canonicalizeProgram(source) {
   const toks = tokenize(source);
   let out = "";
   for (let k = 0; k < toks.length; k++) {
      if (k > 0 && isWord(toks[k - 1]) && isWord(toks[k])) out += " ";
      out += toks[k];
   }
   return out;
}

/**
 * READABLE form: one statement per `;`, `name{` blocks with 3-space-indented
 * properties, a blank line between top-level blocks, a space after commas.
 *
 * Only the OUTERMOST `{}` are blocks. Once inside a block, a property is kept
 * on a SINGLE line until its `;` — nested braces there (e.g. a LATT body
 * `LATT[...]{ ... }`) are expression syntax, not blocks, so they stay inline.
 * Deterministic; a view only, so its exact spacing is tunable.
 */
export function formatProgram(source) {
   const toks = tokenize(source);
   const INDENT = "   "; // three spaces (the canonical indent unit)
   let out = "";
   let inBlock = false;    // inside a top-level block body?
   let exprBrace = 0;      // depth of expression braces (LATT etc.) in a property
   let lineHasContent = false;

   const nl = () => { out = out.replace(/[ ]+$/, "") + "\n"; lineHasContent = false; };
   const pad = () => {
      if (!lineHasContent) { out += inBlock ? INDENT : ""; lineHasContent = true; }
   };
   const emitInline = (t) => {
      pad();
      const prev = toks[k - 1];
      if ((isWord(prev) && isWord(t)) || t === "=" || prev === "=") {
         if (!/[ ]$/.test(out) && !/\n$/.test(out)) out += " ";
      }
      out += t;
   };

   let k = 0;
   for (; k < toks.length; k++) {
      const t = toks[k];
      if (t === "{" && !inBlock && exprBrace === 0) {
         // top-level block open: `name{`
         pad();
         out = out.replace(/[ ]+$/, "") + "{";
         nl();
         inBlock = true;
      } else if (t === "}" && inBlock && exprBrace === 0) {
         // block close
         if (lineHasContent) nl();
         out += "}";
         nl();
         out += "\n"; // blank line between top-level blocks
         inBlock = false;
      } else if (t === "{") {
         // expression brace (LATT body etc.) — inline, stays on the line
         emitInline(t);
         exprBrace++;
      } else if (t === "}") {
         if (exprBrace > 0) exprBrace--;
         emitInline(t);
      } else if (t === ";") {
         out = out.replace(/[ ]+$/, "") + ";";
         nl();
      } else if (t === ",") {
         out = out.replace(/[ ]+$/, "") + ", ";
      } else {
         emitInline(t);
      }
   }
   return out.replace(/\n{3,}/g, "\n\n").replace(/^\n+/, "").replace(/\n+$/, "\n");
}

/** SHA-256 hex of the TIGHT program — the content identity. */
export async function hashProgram(source) {
   const canonical = canonicalizeProgram(source);
   const digest = await crypto.subtle.digest("SHA-256", new TextEncoder().encode(canonical));
   return [...new Uint8Array(digest)].map((b) => b.toString(16).padStart(2, "0")).join("");
}

// --- transport (encode a whole sketch to one string / bytes, and back) -------

async function deflateRaw(bytes) {
   const s = new Blob([bytes]).stream().pipeThrough(new CompressionStream("deflate-raw"));
   return new Uint8Array(await new Response(s).arrayBuffer());
}
async function inflateRaw(bytes) {
   const s = new Blob([bytes]).stream().pipeThrough(new DecompressionStream("deflate-raw"));
   return new Uint8Array(await new Response(s).arrayBuffer());
}
function toBase64url(bytes) {
   let bin = "";
   for (const b of bytes) bin += String.fromCharCode(b);
   return btoa(bin).replace(/\+/g, "-").replace(/\//g, "_").replace(/=+$/, "");
}
function fromBase64url(str) {
   let b64 = String(str).replace(/-/g, "+").replace(/_/g, "/");
   while (b64.length % 4) b64 += "=";
   return Uint8Array.from(atob(b64), (c) => c.charCodeAt(0));
}

/** Encode a sketch → capsule bytes: [version] + deflate-raw(JSON). */
export async function encodeBytes({ source = "", settings = {} } = {}) {
   const payload = { v: CAPSULE_VERSION, settings, source: canonicalizeProgram(source) };
   const json = new TextEncoder().encode(JSON.stringify(payload));
   const compressed = await deflateRaw(json);
   const out = new Uint8Array(1 + compressed.length);
   out[0] = CAPSULE_VERSION;
   out.set(compressed, 1);
   return out;
}

/** Decode capsule bytes → { v, settings, source } (source pretty-printed). */
export async function decodeBytes(bytes) {
   const arr = bytes instanceof Uint8Array ? bytes : new Uint8Array(bytes);
   const version = arr[0];
   if (version !== 1) {
      throw new Error(`unsupported capsule version ${version} (this build reads v1)`);
   }
   const payload = JSON.parse(new TextDecoder().decode(await inflateRaw(arr.subarray(1))));
   return {
      v: payload.v ?? version,
      settings: payload.settings ?? {},
      source: formatProgram(payload.source ?? ""),
   };
}

/** Encode a sketch → a single base64url string. */
export async function encode(sketch) {
   return toBase64url(await encodeBytes(sketch));
}

/** Decode a base64url blob string → { v, settings, source }. */
export async function decode(str) {
   return decodeBytes(fromBase64url(str));
}

// --- the stateful facade member ----------------------------------------------

export class UtoBlobCodec {
   /** @param {import("./UtomataOrchestrator.js").UtomataOrchestrator} core */
   constructor(core) {
      this._core = core;
      // The last source that compiled without errors. null until the first
      // clean compile — encodeBlob() has nothing to export before then.
      this._lastValidSource = null;
   }

   /**
    * Record the source of a clean (error-free) compile. Called by the
    * orchestrator's compile() on success; not part of the public API.
    */
   noteValidSource(source) {
      this._lastValidSource = String(source ?? "");
   }

   /** True once a program has compiled clean at least once. */
   hasValidProgram() {
      return this._lastValidSource != null;
   }

   /**
    * True when the live (last-submitted) program is NOT the last valid one —
    * i.e. the current program has errors, so an export falls back to it.
    */
   _isStale() {
      return (
         this.hasValidProgram() &&
         this._core?._lastUserSource != null &&
         this._core._lastUserSource !== this._lastValidSource
      );
   }

   _warnStale() {
      this._core?._emitSystemEvent?.(
         "blob.staleExport",
         { message: "current program has errors — exporting last valid program" },
         { severity: "warning" }
      );
   }

   _warnNoProgram() {
      this._core?._emitSystemEvent?.(
         "blob.noProgram",
         { message: "no valid program to export yet" },
         { severity: "warning" }
      );
   }

   /**
    * Encode the latest VALID sketch to a capsule blob string. `settings` is
    * folded in opaquely. Returns null (with a warning) if no program has ever
    * compiled clean; warns if falling back past a currently-erroring program.
    * @param {object} [settings]
    * @returns {Promise<string|null>}
    */
   async encodeBlob(settings = {}) {
      if (!this.hasValidProgram()) { this._warnNoProgram(); return null; }
      if (this._isStale()) this._warnStale();
      return encode({ source: this._lastValidSource, settings });
   }

   /** As encodeBlob, but raw capsule bytes (for the PNG LSB carrier). */
   async encodeBlobBytes(settings = {}) {
      if (!this.hasValidProgram()) { this._warnNoProgram(); return null; }
      if (this._isStale()) this._warnStale();
      return encodeBytes({ source: this._lastValidSource, settings });
   }

   /**
    * Decode a capsule blob (string or bytes) → { v, settings, source } with
    * readable source. Pure inverse of encodeBlob; orthogonal to compilation.
    * @param {string|Uint8Array} blob
    */
   async decodeBlob(blob) {
      return blob instanceof Uint8Array ? decodeBytes(blob) : decode(blob);
   }

   /** SHA-256 hex of the last valid program's canonical form (content id). */
   async programHash() {
      return this.hasValidProgram() ? hashProgram(this._lastValidSource) : null;
   }

   /** Canonical (tight) form of the last valid program. */
   canonicalProgram() {
      return this.hasValidProgram() ? canonicalizeProgram(this._lastValidSource) : null;
   }
}
