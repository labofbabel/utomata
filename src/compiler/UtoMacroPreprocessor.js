/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// -----------------------------------------------------------------------------
// Macro preprocessor
// Syntax:
//   &NAME = <expression>;
// Usage:
//   scale = &NAME;
//
// Pure text pre-pass:
//   1. Collect all &NAME = body; definitions.
//   2. Recursively expand macros *inside* macro bodies.
//   3. Remove the definitions from the source.
//   4. Replace all &NAME usages in the remaining text with the
//      fully expanded body text (no &NAME survive).
// -----------------------------------------------------------------------------

import { withoutComments } from "./SourceRepair.js";

const MACRO_DEF_RE = /&([A-Za-z_][A-Za-z0-9_]*)\s*=\s*([^;]*);/g;

// Characters a program may have once its macros are pasted in. More would take
// the compiler many seconds.
const MAX_LENGTH = 10e6;

export class UtoMacroPreprocessor {
  /**
   * @param {string} rawSource
   * @param {import("./UtoSourceIndex.js").UtoSourceIndex} [sourceIndex]
   * @returns {{
   *   expandedSource: string,
   *   indexMap: number[],            // indexMap[newIndex] = oldIndex
   *   macros: Record<string,string>, // name -> original body
   *   errors: Array<string|object>,
   *   sizes: object[],               // per block: { entityKind, name, from, written, pasted }
   * }}
   */
  static expand(rawSource, sourceIndex = null) {
    const src = rawSource || "";
    const len = src.length;

    // CHANGED: split bodies and def-start positions
    const macroBodies = Object.create(null);      // name -> raw body
    const macroDefStart = Object.create(null);    // name -> def start index
    const defRanges = [];                         // array of { start, end }

    const errors = [];

    // ----------------------------------------------------------
    // Pass 1: collect macro definitions (raw bodies)
    // ----------------------------------------------------------
    if (sourceIndex?.blocks) {
      for (const block of sourceIndex.blocks) {
        if (block?.entityKind !== "macro") continue;

        defRanges.push({ start: block.from, end: block.to });

        if (block.structuralStatus !== "complete" || !block.structurallySound) {
          const structuralError = block.structuralErrors?.[0];
          errors.push({
            entityKind: "macro",
            name: block.name,
            blockId: block.id,
            code: structuralError?.code || "incomplete-macro",
            message: structuralError?.message || `macro ${block.name} is incomplete`,
            from: structuralError?.from ?? block.from,
            to: structuralError?.to ?? block.to,
            extra: { rawSourceCoords: true },
         });
          continue;
        }

        const value = block.properties?.find((prop) => prop.propName === "value");
        macroBodies[block.name] = withoutComments(src.slice(value?.from ?? block.from, value?.to ?? block.to)).trim();
        macroDefStart[block.name] = block.from;
      }
    } else {
      MACRO_DEF_RE.lastIndex = 0;
      let m;
      while ((m = MACRO_DEF_RE.exec(src)) !== null) {
        const name = m[1];
        const body = (m[2] || "").trim();

        macroBodies[name] = body;
        macroDefStart[name] = m.index;     // <-- definition location for errors

        defRanges.push({
          start: m.index,
          end: MACRO_DEF_RE.lastIndex,
        });
      }
    }

    defRanges.sort((a, b) => a.start - b.start);

    // A macro that would grow past MAX_LENGTH is left as written, and reported.
    const tooLarge = new Set();
    const refuse = (name) => {
      if (!tooLarge.has(name)) {
        tooLarge.add(name);
        const at = macroDefStart[name] ?? 0;
        errors.push({
          entityKind: "macro",
          name,
          code: "MACRO_TOO_LARGE",
          message: `&${name} is too large: with all macros pasted in, the program would pass ${MAX_LENGTH / 1e6} million characters`,
          from: at,
          to: at + name.length + 1,
          extra: { rawSourceCoords: true },
        });
      }
      return `&${name}`;
    };

    // ----------------------------------------------------------
    // Pass 2: recursively expand macro bodies
    // ----------------------------------------------------------
    const expandedBodies = Object.create(null); // name -> fully expanded body

    const expandBody = (name, stack = new Set()) => {
      if (expandedBodies[name] != null) {
        return expandedBodies[name];
      }
      const rawBody = macroBodies[name] ?? "";

      if (stack.has(name)) {
        // Simple recursion protection
        errors.push(`Recursive macro expansion detected for &${name}`);
        expandedBodies[name] = rawBody; // fall back to raw
        return rawBody;
      }

      stack.add(name);

      let out = "";
      const body = rawBody;
      const bodyLen = body.length;
      let i = 0;

      while (i < bodyLen) {
        const ch = body[i];

        if (ch === "&") {
          // parse &SubName
          let j = i + 1;
          while (j < bodyLen) {
            const cj = body[j];
            if (
              (cj >= "a" && cj <= "z") ||
              (cj >= "A" && cj <= "Z") ||
              (cj >= "0" && cj <= "9") ||
              cj === "_"
            ) {
              j++;
            } else {
              break;
            }
          }

          const subName = body.slice(i + 1, j);
          if (macroBodies[subName] != null) {
            const subExpanded = expandBody(subName, stack);
            out += subExpanded;
            if (out.length > MAX_LENGTH) return (expandedBodies[name] = refuse(name));
            i = j;
            continue;
          }

          // unknown macro in body: keep literal
          out += "&" + subName;
          i = j;
          continue;
        }

        out += ch;
        i++;
      }

      stack.delete(name);
      expandedBodies[name] = out;
      return out;
    };

    // Ensure every macro body is fully expanded
    for (const name of Object.keys(macroBodies)) {
      expandBody(name);
    }

    // ----------------------------------------------------------
    // Pass 3: build expandedSource + indexMap for main source
    // ----------------------------------------------------------
    const indexMap = [];
    let out = "";

    const pasted = [];   // { at, extra }: characters a macro adds at a place of the source

    let i = 0;
    let defIdx = 0;
    let currentDef = defRanges[defIdx] || null;

    while (i < len) {
      // Skip macro definition ranges entirely
      if (currentDef && i === currentDef.start) {
        out += "\n";   // what follows on the same line stays the start of a block
        indexMap.push(i);
        i = currentDef.end;
        defIdx++;
        currentDef = defRanges[defIdx] || null;
        continue;
      }
      if (currentDef && i > currentDef.start && i < currentDef.end) {
        i++;
        continue;
      }

      const ch = src[i];

      // Macro usage: &NAME
      if (ch === "&") {
        let j = i + 1;
        while (j < len) {
          const cj = src[j];
          if (
            (cj >= "a" && cj <= "z") ||
            (cj >= "A" && cj <= "Z") ||
            (cj >= "0" && cj <= "9") ||
            cj === "_"
          ) {
            j++;
          } else {
            break;
          }
        }

        const name = src.slice(i + 1, j);
        let body = expandedBodies[name];

        if (body != null) {
          if (out.length + body.length > MAX_LENGTH) body = refuse(name);
          pasted.push({ at: i, extra: body.length - (j - i) });
          // Insert fully expanded body
          // CHANGED: map chars back to the *macro definition* start index
          const defStart = macroDefStart[name] ?? i; // fallback to callsite
          for (let k = 0; k < body.length; k++) {
            out += body[k];
            indexMap.push(defStart);
          }
          i = j;
          continue;
        }

        // unknown macro in main text: keep literal &NAME (the compiler reports it)
        out += ch;
        indexMap.push(i);
        i++;
        continue;
      }

      // Default: copy one char
      out += ch;
      indexMap.push(i);
      i++;
    }

    // For API compatibility, return original bodies as `macros`
    const macros = macroBodies;

    // How long each block is, as written and with its macros pasted in.
    const sizes = (sourceIndex?.blocks ?? [])
      .filter((block) => block && block.entityKind !== "macro")
      .map(({ entityKind, name, from, to }) => ({
        entityKind, name, from, written: to - from,
        pasted: pasted.reduce((n, p) => (p.at >= from && p.at < to ? n + p.extra : n), to - from),
      }));

    return {
      expandedSource: out,
      sizes,
      indexMap,
      macros, // raw macro bodies (might be useful for tooling)
      errors,
    };
  }
}
