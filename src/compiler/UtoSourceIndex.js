/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import { canonicalPropName } from "../lang/lexiconQueries.js";
import { blankComments } from "./SourceRepair.js";

const TOP_LEVEL_SIGILS = new Set(["$", "&", "#", "~", "^", "@"]);

const SIGIL_ENTITY_KIND = {
  "$": "uniform",
  "&": "macro",
  "#": "field",
  "~": "formation",
  "^": "viewport",
  "@": "trigger",
};

const DEFAULT_ENTITY_ORDER = [
  "field",
  "formation",
  "viewport",
  "trigger",
  "uniform",
  "macro",
];

/**
 * Lightweight authored-source index for Utomata programs.
 *
 * This is deliberately not an AST. It records top-level definitions and their
 * named properties so UI/tooling can jump to source locations without knowing
 * compiler internals.
 */
export class UtoSourceIndex {
  constructor(source, blocks = []) {
    this.version = 1;
    this.source = source || "";
    this.blocks = blocks;
  }

  static fromSource(source) {
    return new UtoSourceIndex(source, new UtoSourceIndexBuilder(blankComments(source || "")).build());
  }

  getBlock(entityKind, nameOrKey) {
    const matches = this.getAllBlocks(entityKind, nameOrKey);
    return matches[matches.length - 1] || null;
  }

  getAllBlocks(entityKind, name) {
    if (!entityKind || !name) return [];
    return this.blocks.filter((block) =>
      block.entityKind === entityKind &&
      (block.name === name || block.key === name)
    );
  }

  getProperty(entityKind, blockNameOrKey, propNameOrKey) {
    const block = this.getBlock(entityKind, blockNameOrKey);
    if (!block) return null;
    const matches = this._propertiesMatching(block, propNameOrKey);
    return matches[matches.length - 1] || null;
  }

  getAllProperties(entityKind, blockNameOrKey, propName) {
    const blocks = this.getAllBlocks(entityKind, blockNameOrKey);
    const out = [];
    for (const block of blocks) {
      out.push(...this._propertiesMatching(block, propName));
    }
    return out;
  }

  getPath(path) {
    const parsed = parsePath(path);
    if (!parsed) return null;

    const entityKinds = parsed.entityKind
      ? [parsed.entityKind]
      : DEFAULT_ENTITY_ORDER;

    for (const entityKind of entityKinds) {
      const block = this.getBlock(entityKind, parsed.blockName);
      if (!block) continue;
      if (!parsed.propName) return block;

      const props = this._propertiesMatching(block, parsed.propName);
      if (props.length) return props[props.length - 1];
    }

    return null;
  }

  lineRangeForPath(path) {
    const node = this.getPath(path);
    if (!node) return null;
    return {
      startLine: node.startLine,
      endLine: node.endLine,
      lineFrom: node.lineFrom,
      lineTo: node.lineTo,
    };
  }

  _propertiesMatching(block, propNameOrKey) {
    if (!block || !propNameOrKey) return [];
    const propName = canonicalPropName(block.entityKind, propNameOrKey);   // any spelling finds it
    return (block.properties || []).filter((prop) =>
      prop.propName === propName ||
      prop.sourceName === propNameOrKey ||
      prop.key === propNameOrKey
    );
  }
}

class UtoSourceIndexBuilder {
  constructor(source) {
    this.source = source || "";
    this.len = this.source.length;
    this.lineStarts = buildLineStarts(this.source);
    this.blockCounts = new Map();
  }

  build() {
    const blocks = [];
    for (const range of this._scanTopLevelBlockRanges()) {
      const block = this._parseTopLevelRange(range);
      if (block) blocks.push(block);
    }
    return blocks;
  }

  _parseTopLevelRange(range) {
    const { start, end } = range;
    const sigil = this.source[start];
    const entityKind = SIGIL_ENTITY_KIND[sigil];
    if (!entityKind) return null;

    switch (entityKind) {
      case "uniform":
      case "macro":
        return this._parseAssignmentBlock({ entityKind, sigil, start, end, range });
      case "field":
      case "formation":
      case "viewport":
        return this._parseBraceBlock({ entityKind, sigil, start, end, range });
      case "trigger":
        return this._parseTriggerBlock({ entityKind, sigil, start, end, range });
      default:
        return null;
    }
  }

  _parseAssignmentBlock({ entityKind, sigil, start, end, range }) {
    const nameInfo = this._scanIdent(start + 1, end);
    const name = nameInfo?.name || "unnamed";

    let eq = nameInfo ? this._skipWhitespaceAndComments(nameInfo.end, end) : start + 1;
    const hasEquals = this.source[eq] === "=";
    const valueStart = hasEquals
      ? this._skipWhitespaceAndComments(eq + 1, end)
      : Math.min(eq, end);
    const blockEnd = end;
    const valueEnd = range?.structuralStatus === "complete" && this.source[blockEnd - 1] === ";"
      ? blockEnd - 1
      : blockEnd;

    const block = this._makeBlock({
      entityKind,
      name,
      from: start,
      to: blockEnd,
      structuralStatus: range?.structuralStatus,
      structuralErrors: range?.structuralErrors,
    });

    block.properties.push(this._makeProperty(block, {
      propName: "value",
      sourceName: "value",
      from: valueStart,
      to: valueEnd,
    }));

    return block;
  }

  _parseBraceBlock({ entityKind, start, end, range }) {
    const nameInfo = this._scanIdent(start + 1, end);
    const name = nameInfo?.name || "unnamed";

    const searchFrom = nameInfo ? nameInfo.end : start + 1;
    const open = this.source.indexOf("{", searchFrom);
    const close = open !== -1 && open < end
      ? this._findMatchingBrace(open, end)
      : -1;

    const blockTo = close !== -1 ? close + 1 : end;
    const block = this._makeBlock({
      entityKind,
      name,
      from: start,
      to: blockTo,
      structuralStatus: range?.structuralStatus,
      structuralErrors: range?.structuralErrors,
    });

    if (open !== -1 && close !== -1) {
      this._scanBraceBlockProperties(block, open + 1, close);
    }

    return block;
  }

  _parseTriggerBlock({ entityKind, start, end, range }) {
    const nameInfo = this._scanIdent(start + 1, end);
    const name = nameInfo?.name || "unnamed";

    let i = nameInfo ? this._skipWhitespaceAndComments(nameInfo.end, end) : start + 1;
    const parenOpen = this.source[i] === "(" ? i : -1;
    const parenClose = parenOpen !== -1 ? this._findMatchingDelim(parenOpen, end, "(", ")") : -1;
    i = parenClose !== -1 ? this._skipWhitespaceAndComments(parenClose + 1, end) : i;
    const braceOpen = this.source[i] === "{" ? i : -1;
    const braceClose = braceOpen !== -1 ? this._findMatchingBrace(braceOpen, end) : -1;
    const blockTo = braceClose !== -1 ? braceClose + 1 : end;

    const block = this._makeBlock({
      entityKind,
      name,
      from: start,
      to: blockTo,
      structuralStatus: range?.structuralStatus,
      structuralErrors: range?.structuralErrors,
    });

    if (parenOpen !== -1 && parenClose !== -1) {
      block.properties.push(this._makeProperty(block, {
        propName: "predicate",
        sourceName: "predicate",
        from: parenOpen + 1,
        to: parenClose,
      }));
    }

    if (braceOpen !== -1 && braceClose !== -1) {
      block.properties.push(this._makeProperty(block, {
        propName: "body",
        sourceName: "body",
        from: braceOpen + 1,
        to: braceClose,
      }));
    }

    return block;
  }

  _scanBraceBlockProperties(block, bodyStart, bodyEnd) {
    let i = bodyStart;
    while (i < bodyEnd) {
      i = this._skipWhitespaceAndComments(i, bodyEnd);
      if (i >= bodyEnd) break;

      if (!isIdentStart(this.source[i])) {
        i = this._skipJunk(i, bodyEnd);
        continue;
      }

      const propId = this._scanIdent(i, bodyEnd);
      if (!propId) break;

      const sourceName = propId.name;
      let j = this._skipWhitespaceAndComments(propId.end, bodyEnd);
      if (this.source[j] !== "=") {
        i = this._skipJunk(j, bodyEnd);
        continue;
      }

      j = this._skipWhitespaceAndComments(j + 1, bodyEnd);
      const exprStart = j;
      const semi = this.source.indexOf(";", j);
      const exprEnd = semi !== -1 && semi < bodyEnd ? semi : bodyEnd;
      const stmtEnd = semi !== -1 && semi < bodyEnd ? semi + 1 : exprEnd;
      const propName = canonicalPropName(block.entityKind, sourceName);

      block.properties.push(this._makeProperty(block, {
        propName,
        sourceName,
        from: exprStart,
        to: exprEnd,
      }));

      i = stmtEnd;
    }
  }

  _makeBlock({ entityKind, name, from, to, structuralStatus = "complete", structuralErrors = [] }) {
    const occurrence = this._nextOccurrence(`${entityKind}:${name}`);
    const key = `${name}_${occurrence}`;
    const id = `${entityKind}:${key}`;
    const lines = this._lineInfoForRange(from, to);
    const cleanErrors = Array.isArray(structuralErrors) ? structuralErrors : [];

    return {
      id,
      entityKind,
      name,
      key,
      occurrence,
      from,
      to,
      startLine: lines.startLine,
      endLine: lines.endLine,
      lineFrom: lines.lineFrom,
      lineTo: lines.lineTo,
      properties: [],
      linkedIds: [],
      structurallySound: structuralStatus === "complete" && cleanErrors.length === 0,
      structuralStatus,
      structuralErrors: cleanErrors,
    };
  }

  _makeProperty(block, { propName, sourceName, from, to }) {
    const occurrence = (block.properties || []).filter((prop) =>
      prop.propName === propName
    ).length;
    const key = `${propName}_${occurrence}`;
    const id = `${block.id}:prop:${key}`;
    const lines = this._lineInfoForRange(from, to);

    return {
      id,
      propName,
      sourceName,
      key,
      occurrence,
      from,
      to,
      startLine: lines.startLine,
      endLine: lines.endLine,
      lineFrom: lines.lineFrom,
      lineTo: lines.lineTo,
      linkedIds: [],
    };
  }

  _nextOccurrence(key) {
    const n = this.blockCounts.get(key) || 0;
    this.blockCounts.set(key, n + 1);
    return n;
  }

  _scanTopLevelBlockRanges() {
    const candidates = this._scanTopLevelCandidates();
    const ranges = [];

    for (let i = 0; i < candidates.length; i++) {
      const candidate = candidates[i];
      const next = candidates[i + 1] || null;
      ranges.push(this._rangeForTopLevelCandidate(candidate, next));
    }

    return ranges;
  }

  _scanTopLevelCandidates() {
    const candidates = [];
    let lineStart = 0;

    while (lineStart < this.len) {
      let lineEnd = this.source.indexOf("\n", lineStart);
      if (lineEnd === -1) lineEnd = this.len;

      let i = lineStart;
      while (i < lineEnd) {
        const ch = this.source[i];
        if (ch !== " " && ch !== "\t" && ch !== "\r" && ch !== ";") break;
        i++;
      }

      const ch = i < this.len ? this.source[i] : undefined;
      if (TOP_LEVEL_SIGILS.has(ch)) {
        const candidate = this._readTopLevelCandidate(i);
        if (candidate) candidates.push(candidate);
      }

      lineStart = lineEnd + 1;
    }

    return this._addSameLineCandidates(candidates);
  }

  // A definition can also start right after another one ends on the same line:
  // `&a = 1; &b = 2;`. Only a complete definition is followed this way, so an
  // unfinished block still cannot swallow or invent its neighbours.
  _addSameLineCandidates(lineCandidates) {
    const all = [];

    for (let i = 0; i < lineCandidates.length; i++) {
      const next = lineCandidates[i + 1] || null;
      let candidate = lineCandidates[i];

      while (candidate) {
        all.push(candidate);

        const range = this._rangeForTopLevelCandidate(candidate, next);
        if (range.structuralStatus !== "complete") break;

        let at = range.end;
        while (/[ \t\r;]/.test(this.source[at] ?? "")) at++;
        if (next && at >= next.start) break;

        candidate = TOP_LEVEL_SIGILS.has(this.source[at])
          ? this._readTopLevelCandidate(at)
          : null;
      }
    }

    return all;
  }

  _readTopLevelCandidate(start) {
    const sigil = this.source[start];
    const entityKind = SIGIL_ENTITY_KIND[sigil];
    if (!entityKind) return null;

    const nameInfo = this._scanIdent(start + 1, this.len);
    if (!nameInfo) return null;

    let i = this._skipWhitespaceAndComments(nameInfo.end, this.len);

    if (entityKind === "macro" || entityKind === "uniform") {
      if (this.source[i] !== "=") return null;
      return { start, entityKind, sigil, name: nameInfo.name, headerEnd: i + 1, valueStart: i + 1 };
    }

    if (entityKind === "trigger") {
      if (this.source[i] !== "(") return null;
      return { start, entityKind, sigil, name: nameInfo.name, headerEnd: i + 1, parenOpen: i };
    }

    // Field / formation / viewport definitions require a brace header.
    // This deliberately rejects expression lookups such as `#A(0, 0)`,
    // even when they appear at the start of a continuation line.
    if (this.source[i] !== "{") return null;
    return { start, entityKind, sigil, name: nameInfo.name, headerEnd: i + 1, braceOpen: i };
  }

  _rangeForTopLevelCandidate(candidate, nextCandidate) {
    const nextStart = nextCandidate ? nextCandidate.start : this.len;
    const endLimit = nextStart;

    if (candidate.entityKind === "macro" || candidate.entityKind === "uniform") {
      const semi = this._findStatementSemicolon(candidate.valueStart, endLimit);
      const complete = semi !== -1;
      return {
        ...candidate,
        end: complete ? semi + 1 : endLimit,
        structuralStatus: complete ? "complete" : "incomplete",
        structuralErrors: complete
          ? []
          : [{
            code: "missing-semicolon",
            message: `${candidate.entityKind} ${candidate.name} is missing ';'`,
            from: candidate.start,
            to: endLimit,
          }],
      };
    }

    if (candidate.entityKind === "trigger") {
      const parenClose = this._findMatchingDelim(candidate.parenOpen, endLimit, "(", ")");
      const braceSearchFrom = parenClose !== -1
        ? this._skipWhitespaceAndComments(parenClose + 1, endLimit)
        : -1;
      const braceOpen = braceSearchFrom !== -1 && this.source[braceSearchFrom] === "{"
        ? braceSearchFrom
        : -1;
      const braceClose = braceOpen !== -1
        ? this._findMatchingBrace(braceOpen, endLimit)
        : -1;
      const complete = parenClose !== -1 && braceOpen !== -1 && braceClose !== -1;
      return {
        ...candidate,
        end: complete ? braceClose + 1 : endLimit,
        structuralStatus: complete ? "complete" : "incomplete",
        structuralErrors: complete
          ? []
          : [this._makeIncompleteBlockError(candidate, endLimit)],
      };
    }

    const braceClose = this._findMatchingBrace(candidate.braceOpen, endLimit);
    const complete = braceClose !== -1;
    return {
      ...candidate,
      end: complete ? braceClose + 1 : endLimit,
      structuralStatus: complete ? "complete" : "incomplete",
      structuralErrors: complete
        ? []
        : [this._makeIncompleteBlockError(candidate, endLimit)],
    };
  }

  _makeIncompleteBlockError(candidate, to) {
    return {
      code: "missing-closing-brace",
      message: `${candidate.entityKind} ${candidate.name} is missing '}'`,
      from: candidate.start,
      to,
    };
  }

  _findStatementSemicolon(start, limit) {
    let paren = 0;
    let bracket = 0;
    let brace = 0;

    for (let i = start; i < limit; i++) {
      const ch = this.source[i];
      if (ch === "/" && this.source[i + 1] === "/") {
        while (i < limit && this.source[i] !== "\n") i++;
        continue;
      }

      if (ch === "(") paren++;
      else if (ch === ")" && paren > 0) paren--;
      else if (ch === "[") bracket++;
      else if (ch === "]" && bracket > 0) bracket--;
      else if (ch === "{") brace++;
      else if (ch === "}" && brace > 0) brace--;
      else if (ch === ";" && paren === 0 && bracket === 0 && brace === 0) return i;
    }

    return -1;
  }

  _lineInfoForRange(from, to) {
    const len = this.len;
    const safeFrom = clamp(from, 0, len);
    const safeTo = clamp(to, 0, len);
    const probe = safeTo > safeFrom ? safeTo - 1 : safeFrom;
    const endProbe = clamp(probe, 0, Math.max(0, len - 1));

    const startLineIndex = lineIndexAt(this.lineStarts, safeFrom);
    const endLineIndex = lineIndexAt(this.lineStarts, endProbe);
    const lineFrom = this.lineStarts[startLineIndex] ?? 0;
    const lineTo = lineEndOffset(this.source, this.lineStarts, endLineIndex);

    return {
      startLine: startLineIndex + 1,
      endLine: endLineIndex + 1,
      lineFrom,
      lineTo,
    };
  }

  _scanIdent(idx, limit) {
    if (idx >= limit || !isIdentStart(this.source[idx])) return null;
    const start = idx;
    idx++;
    while (idx < limit && isIdentChar(this.source[idx])) idx++;
    return { name: this.source.slice(start, idx), end: idx };
  }

  _skipWhitespace(idx, limit) {
    while (idx < limit && /\s/.test(this.source[idx])) idx++;
    return idx;
  }

  _skipWhitespaceAndComments(idx, limit) {
    for (;;) {
      idx = this._skipWhitespace(idx, limit);
      if (idx >= limit) return idx;
      if (this.source[idx] === "/" && this.source[idx + 1] === "/") {
        while (idx < limit && this.source[idx] !== "\n") idx++;
        continue;
      }
      return idx;
    }
  }

  _skipJunk(idx, limit) {
    const nl = this.source.indexOf("\n", idx);
    const semi = this.source.indexOf(";", idx);
    let out = limit;
    if (nl !== -1 && nl < out) out = nl + 1;
    if (semi !== -1 && semi < out) out = semi + 1;
    return out;
  }

  _findMatchingBrace(openIndex, limit) {
    return this._findMatchingDelim(openIndex, limit, "{", "}");
  }

  _findMatchingDelim(openIndex, limit, openChar, closeChar) {
    let depth = 0;
    for (let i = openIndex; i < limit; i++) {
      const ch = this.source[i];
      if (ch === openChar) depth++;
      else if (ch === closeChar) {
        depth--;
        if (depth === 0) return i;
      }
    }
    return -1;
  }
}

function parsePath(path) {
  const raw = String(path ?? "").trim();
  if (!raw) return null;

  const dot = raw.lastIndexOf(".");
  const ownerPart = dot === -1 ? raw : raw.slice(0, dot);
  const propName = dot === -1 ? null : raw.slice(dot + 1);
  const colon = ownerPart.indexOf(":");

  if (colon !== -1) {
    return {
      entityKind: ownerPart.slice(0, colon),
      blockName: ownerPart.slice(colon + 1),
      propName,
    };
  }

  return {
    entityKind: null,
    blockName: ownerPart,
    propName,
  };
}

function buildLineStarts(source) {
  const starts = [0];
  for (let i = 0; i < source.length; i++) {
    if (source[i] === "\n") starts.push(i + 1);
  }
  return starts;
}

function lineIndexAt(lineStarts, offset) {
  let lo = 0;
  let hi = lineStarts.length - 1;
  while (lo <= hi) {
    const mid = (lo + hi) >> 1;
    if (lineStarts[mid] <= offset) lo = mid + 1;
    else hi = mid - 1;
  }
  return Math.max(0, hi);
}

function lineEndOffset(source, lineStarts, lineIndex) {
  const nextStart = lineStarts[lineIndex + 1];
  let end = nextStart == null ? source.length : nextStart - 1;
  if (end > 0 && source[end - 1] === "\r") end--;
  return end;
}

function isIdentStart(ch) {
  return typeof ch === "string" && /[A-Za-z_]/.test(ch);
}

function isIdentChar(ch) {
  return typeof ch === "string" && /[A-Za-z0-9_]/.test(ch);
}

function clamp(value, min, max) {
  return Math.max(min, Math.min(value, max));
}
