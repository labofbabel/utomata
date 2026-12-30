/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

import { sourceLabel, streamKey, streamNameOf } from "../lang/streams.js";
import {
  viewportReadOf,
  isReducerOp,
  isReducerShape,
  reducerArity,
  reducerDefaultShape,
  isLatticeKind,
  latticeTag,
  getLatticeTags,
  latticeTagDefaults,
} from '../lang/lexiconQueries.js';

// <name>, an input stream. Spaces are allowed inside.
const STREAM_RE = /<\s*([A-Za-z_][A-Za-z0-9_]*)\s*>/y;


export class ScalarNode {
  constructor(value) { this.type = 'scalar'; this.value = value; this.swizzle = null; }
}

export class IdentifierNode {
  constructor(name) { this.type = 'identifier'; this.name = name; this.swizzle = null; }
}

export class CallNode {
  constructor(name, args) { this.type = 'call'; this.name = name; this.args = args; this.swizzle = null; }
}

export class VectorNode {
  constructor(elements) { this.type = 'vector'; this.elements = elements; this.swizzle = null; }
}

export class UnaryNode {
  constructor(op, operand) {
    this.type = 'unary';
    this.op = op;
    this.operand = operand;
    this.swizzle = null;
  }
}

export class FieldLookupNode {
  constructor(fieldName, mode, coords) {
    this.type = 'lookup';
    this.fieldName = fieldName; // null for self
    this.mode = mode;           // "self", "rel", "abs"
    this.coords = coords;       // [dx, dy] or [u, v] or null
    this.swizzle = null;
  }
}

export class ViewportLookupNode {
  constructor(viewportName, mode, coords, map = null) {
    this.type = 'viewportLookup';
    this.viewportName = viewportName; // e.g. "default"
    this.map = map;                   // null (colour) | "depth" | "normal"
    this.mode = mode;                 // "rel" | "abs"
    this.coords = coords;             // [dx, dy] or [u, v] or null
    this.swizzle = null;              // filled later by swizzle parser
  }
}

/** One value of a viewport's camera: ^cam.position */
export class ViewportValueNode {
  constructor(viewportName, prop) {
    this.type = 'viewportValue';
    this.viewportName = viewportName;
    this.prop = prop;                 // 'position' | 'target' | 'up' | 'projection'
    this.swizzle = null;
  }
}

export class ReducerNode {
  constructor(fieldName, reducerName, args = [], body = null, options = {}) {
    this.type = "reducer";

    this.fieldName = fieldName ?? null;
    this.reducerName = reducerName;

    this.shape = options.shape || reducerDefaultShape();
    this.mode = options.mode || "rel";

    // New contract
    this.args = args;
    this.body = body;
    this.swizzle = null;

    this.errors = [];
  }
}



export class LatticeNode {
  constructor(kind, coord, body) {
    this.type = "lattice";
    this.kind = kind;       // "LATT"; the parser adds one property per tag
                            // group (geometry, blend, precision)
    this.coord = coord;     // AST expression inside [...]
    this.body = body;       // AST expression inside {...}

    this.swizzle = null;
    this.errors = [];
  }
}

export class FieldParamNode {
  constructor(fieldName, prop) {
    this.type = 'fieldParam';
    this.fieldName = fieldName; // null for self (#.dim / #.step)
    this.prop = prop;           // 'dim' | 'step'
    this.swizzle = null;
  }
}

// ------------------------------------------------------------
// UtoAST parser
// ------------------------------------------------------------

// GPU compilers stop at about 256 nested brackets.
const MAX_NESTING = 256;

export class UtoAST {

  // ================================
  // Public API
  // ================================
  /**
   * Simple API: returns just the root AST node.
   * Errors are attached as `node.errors`.
   */
  static parse(source) {

    const parser = new UtoAST(source);
    const node = parser._parseExpr();
    parser._expectEOF();


    // expose errors on the node so callers can reach them
    node.errors = parser.errors;

    return node;
  }

  /**
   * If you later want an explicit API:
   *
   * static parseWithErrors(source) {
   *   const parser = new UtoAST(source);
   *   const node = parser._parseExpr();
   *   parser._expectEOF();
   *   return { node, errors: parser.errors };
   * }
   */

  constructor(source) {
    this.source = source || '';

    // errors must exist before _tokenize if tokenizer wants to record them
    this.errors = [];

    this.tokens = this._tokenize(this.source);
    this.i = 0; // cursor
  }

  // ================================
  // Tokenizer (encapsulated)
  // ================================
  _tokenize(input) {
    const tokens = [];
    let i = 0;

    const isDigit = c => /[0-9]/.test(c);
    const isNumChar = c => /[0-9.eE]/.test(c);   // allowed inside numbers
    const isSpace = c => /\s/.test(c);
    const isAlpha = c => /[A-Za-z_]/.test(c);

    while (i < input.length) {
      const c = input[i];

      if (isSpace(c)) { i++; continue; }

      // --- line comments: `//` to end of line ---
      // Matches the structural skipper (UtoCompiler._skipWhitespaceAndComments).
      // Property and macro bodies are captured verbatim up to `;`, so a comment
      // *inside* a multi-line expression reaches the tokenizer here; without
      // this it would surface as a stray `/` token mid-expression.
      if (c === '/' && input[i + 1] === '/') {
        i += 2;
        while (i < input.length && input[i] !== '\n') i++;
        continue;
      }

      const start = i;

      // --- numbers ---
      // Start of a number if:
      //   - digit: 1, 0, 9 ...
      //   - or '.' followed by a digit: .5, .123
      const next = input[i + 1];
      const startsNumber =
        isDigit(c) ||
        (c === '.' && next != null && isDigit(next));

      if (startsNumber) {
        let j = i + 1;
        while (j < input.length && isNumChar(input[j])) j++;
        tokens.push({
          type: 'NUMBER',
          value: input.slice(i, j),
          from: start,
          to: j
        });
        i = j;
        continue;
      }

      // punctuation / structural (NO dot here – dot is swizzle)
      if ("(),{}[]+-*/@".includes(c)) {
        tokens.push({
          type: c,
          value: c,
          from: start,
          to: start + 1
        });
        i++;
        continue;
      }

      // field lookup '#'
      if (c === '#') {
        tokens.push({
          type: 'HASH',
          value: '#',
          from: start,
          to: start + 1
        });
        i++;
        continue;
      }

      // field lookup '#'
      if (c === '^') {
        tokens.push({
          type: 'CARET',
          value: '^',
          from: start,
          to: start + 1
        });
        i++;
        continue;
      }

      // <stream>
      if (c === '<') {
        STREAM_RE.lastIndex = i;
        const m = STREAM_RE.exec(input);
        if (m) {
          i = STREAM_RE.lastIndex;
          tokens.push({ type: 'STREAM', value: m[1], from: start, to: i });
          continue;
        }
      }

      // $uniform
      if (c === '$') {
        let j = i + 1;
        while (j < input.length && /[A-Za-z0-9_]/.test(input[j])) j++;
        tokens.push({
          type: 'UNIFORM',
          value: input.slice(i + 1, j),
          from: start,
          to: j
        });
        i = j;
        continue;
      }

      // &macro: one that is defined is expanded before parsing
      if (c === '&') {
        let j = i + 1;
        while (j < input.length && /[A-Za-z0-9_]/.test(input[j])) j++;
        tokens.push({
          type: 'MACRO',
          value: input.slice(i + 1, j),
          from: start,
          to: j
        });
        i = j;
        continue;
      }

      // reducer colon ':'
      if (c === ':') {
        tokens.push({
          type: 'COLON',
          value: ':',
          from: start,
          to: start + 1
        });
        i++;
        continue;
      }

      // identifier or keyword (NOIZ, SUM, add, vel)
      if (isAlpha(c)) {
        let j = i + 1;
        while (j < input.length && /[A-Za-z0-9_]/.test(input[j])) j++;
        tokens.push({
          type: 'IDENT',
          value: input.slice(i, j),
          from: start,
          to: j
        });
        i = j;
        continue;
      }

      // bare dot used for swizzles: ".r", ".rgb", ".zyx"
      if (c === '.') {
        tokens.push({
          type: '.',
          value: '.',
          from: start,
          to: start + 1
        });
        i++;
        continue;
      }

      // Unexpected character: record as an error with a 1-char range
      this._addError({
        code: "UNEXPECTED_CHAR",
        message: `Unexpected character '${c}'`,
        from: start,
        to: start + 1,
        severity: "error",
        extra: { char: c }
      });

      // Skip it so we don't loop forever
      i++;
    }

    return tokens;
  }


  // ================================
  // Collect Errors
  // ================================
  _addError({ code, message, node, from, to, severity = "error", extra = {} }) {
    if (this._abandoned) return;

    const range =
      node && node.range
        ? { from: node.range.from, to: node.range.to }
        : (from != null && to != null ? { from, to } : null);

    this.errors.push({
      kind: "semantic",       // or later: "syntax"/"internal" if you distinguish
      stage: "ast",           // we'll keep "ast" here for UtoAST
      code,                   // stable short code for the UI
      message,
      range,                  // { from, to } in source text, or null
      severity,               // "error" | "warning"
      extra
    });
  }


  // ================================
  // Token helpers
  // ================================
  _peek(offset = 0) {
    return this.tokens[this.i + offset] || null;
  }

  _next() {
    return this.tokens[this.i++] || null;
  }

  _match(type) {
    const t = this._peek();
    if (t && t.type === type) {
      this.i++;
      return true;
    }
    return false;
  }

  _expect(type) {
    const tok = this._peek();

    if (tok && tok.type === type) {
      this.i++;
      return tok;
    }

    // If we got here, we expected a specific token but found something else.
    const fallback = tok || {
      type: "EOF",
      from: this.source.length,
      to: this.source.length
    };

    this._addError({
      code: "EXPECTED_TOKEN",
      message: `Expected '${type}' but got '${fallback.type}'`,
      from: fallback.from,
      to: fallback.to,
      severity: "error",
      extra: { expected: type, found: fallback.type }
    });

    // Do NOT advance if there was no token; if there was one, we can choose to
    // either consume it or not. Here I'll consume to avoid infinite loops:
    if (tok) this.i++;

    // Return something so callers don't explode; many callers just need .type/.value
    return fallback;
  }

  _expectEOF() {
    if (this.i !== this.tokens.length) {
      const firstExtra = this.tokens[this.i];
      const lastExtra = this.tokens[this.tokens.length - 1];

      this._addError({
        code: "UNEXPECTED_TRAILING",
        message: "Unexpected trailing tokens at end of expression",
        from: firstExtra.from,
        to: lastExtra.to,
        severity: "error"
      });
    }
  }



  // ================================
  // Grammar (current slice)
  //
  // Expr := Reducer | LATT | Lookup | Call | Vector | Scalar | Identifier
  // ================================

  // ================================
  // Error node helper
  // ================================
  _makeErrorNode(rangeOrNode, reasonCode = "GENERIC_PARSE_ERROR") {
    let range = null;

    if (rangeOrNode) {
      if (rangeOrNode.range) {
        range = { from: rangeOrNode.range.from, to: rangeOrNode.range.to };
      } else if (
        typeof rangeOrNode.from === "number" &&
        typeof rangeOrNode.to === "number"
      ) {
        range = { from: rangeOrNode.from, to: rangeOrNode.to };
      }
    }

    const node = new VectorNode(new ScalarNode("0.0"));  // neutral fallback
    node.range = range || { from: 0, to: 0 };
    node.isError = true;
    node.errorReason = reasonCode;

    return node;
  }


  // ================================
  // Expr := Reducer | LATT | Lookup | Call | Vector | Scalar | Identifier
  // ================================
  _parsePrimary() {
    const tok = this._peek();

    if (!tok) {
      // Unexpected EOF: no token where an expression was expected
      this._addError({
        code: "UNEXPECTED_EOF_PRIMARY",
        message: "Unexpected end of expression while parsing primary",
        from: this.source.length,
        to: this.source.length
      });
      return this._makeErrorNode(null, "UNEXPECTED_EOF_PRIMARY");
    }

    // --- unary minus ---
    // Keep negative numeric literals as scalar nodes for static numeric slots,
    // but allow '-' before any expression for live-coded value negation.
    if (tok.type === '-') {
      const minusTok = this._next(); // consume '-'
      const numTok = this._peek();

      if (numTok && numTok.type === 'NUMBER') {
        this._next(); // consume NUMBER
        const node = new ScalarNode('-' + numTok.value);
        node.range = {
          from: minusTok.from,
          to: numTok.to
        };
        return node;
      }

      if (!numTok) {
        this._addError({
          code: "MISSING_UNARY_OPERAND",
          message: "Expected an expression after '-'",
          from: minusTok.from,
          to: minusTok.to
        });
        return this._makeErrorNode(minusTok, "MISSING_UNARY_OPERAND");
      }

      const operand = this._parseExpr();
      const node = new UnaryNode('-', operand);
      node.range = {
        from: minusTok.from,
        to: operand?.range?.to ?? minusTok.to
      };
      return node;
    }

    // '#...'   → lookup or reducer
    if (tok.type === 'HASH') {
      return this._parseHashThing();   // assumed to set .range
    }

    // <name> → input stream, sampled like a read-only field
    if (tok.type === 'STREAM') {
      return this._parseStreamThing();
    }
    if (tok.type === 'IDENT' && tok.value === 'INPUT' && this._peek(1)?.type === '(') {
      return this._parseRemovedInput();
    }

    // NEW: viewport lookup start
    if (tok.type === 'CARET' || tok.type === '^') {
      return this._parseCaretThing();
    }


    // LATT[coord]{ body }
    if (
      tok.type === 'IDENT' &&
      this._isLatticeKeyword(tok.value)
    ) {
      return this._parseLattice();
    }




    // (...) vector literal, short for vec(...)
    // Because Utomata has no infix expression grouping, bare parentheses are
    // available as vector shorthand.
    if (tok.type === '(') {
      return this._parseVector({ leadingVecIdent: false });
    }




    // vec(...) literal
    if (tok.type === 'IDENT' && tok.value === 'vec' && this._peek(1)?.type === '(') {
      return this._parseVector();      // assumed to set .range
    }



    // generic call: add(...), pow(...), rand(...)
    if (tok.type === 'IDENT' && this._peek(1)?.type === '(') {
      return this._parseCall();        // assumed to set .range
    }

    // scalar literal
    if (tok.type === 'NUMBER') {
      const numTok = this._next();
      const node = new ScalarNode(numTok.value);
      node.range = {
        from: numTok.from,
        to: numTok.to
      };
      return node;
    }

    // uniform ref: $time → IdentifierNode("$time")
    if (tok.type === 'UNIFORM') {
      const t = this._next();
      const node = new IdentifierNode('$' + t.value);
      node.range = {
        from: t.from,
        to: t.to
      };
      return node;
    }

    // unknown macro: &V4 → IdentifierNode("&V4")
    if (tok.type === 'MACRO') {
      const t = this._next();
      const node = new IdentifierNode('&' + t.value);
      node.range = {
        from: t.from,
        to: t.to
      };
      return node;
    }

    // bare identifier: vel, pos, N, etc.
    if (tok.type === 'IDENT') {
      return this._parseIdentifier();  // assumed to set .range
    }

    // Anything else is unexpected here
    this._addError({
      code: "UNEXPECTED_TOKEN_PRIMARY",
      message: `Unexpected token '${tok.type}' in primary expression`,
      from: tok.from,
      to: tok.to
    });

    return this._makeErrorNode(tok, "UNEXPECTED_TOKEN_PRIMARY");
  }


  // ================================
  // Attach dot refinements that behave as swizzles / param queries:
  //   C.xyz
  //   N.r
  //   #A.step
  //
  // Higher-level dot constructs such as:
  //   #A.SUM[...] {}
  //   LATT.RECT[...] {}
  // are parsed earlier by their primary parsers.
  // ================================
  _parseSwizzle(parseBase) {
    let node = parseBase();

    // If base already failed, just propagate an error node
    if (!node) {
      return this._makeErrorNode(null, "MISSING_BASE_FOR_SWIZZLE");
    }

    while (this._match('.')) {
      const dotTok = this.tokens[this.i - 1]; // the '.' we just consumed
      const identTok = this._expect('IDENT');
      const suffix = identTok.value;  // "r", "rgb", "dim", "step", etc.

      const swizzleRange = {
        from: dotTok.from,
        to: identTok.to
      };

      // Special case: field parameter queries on bare '#', '#A'
      // Only allowed when:
      //   - base is a lookup
      //   - no coords (not '#A[1,0].width')
      //   - suffix is one of dim/step
      if (
        node &&
        node.type === 'lookup' &&
        node.coords == null &&
        (suffix === 'dim' || suffix === 'step')
      ) {
        const fieldName = node.fieldName; // null for '#'
        if (suffix === 'step' && streamNameOf(fieldName) !== null) {
          this._addError({
            code: "STREAM_STEP",
            message: `${sourceLabel(fieldName)} has no step: it changes with its source, not with the clock.`,
            from: node.range?.from ?? swizzleRange.from,
            to: swizzleRange.to,
          });
          return this._makeErrorNode(identTok, "STREAM_STEP");
        }
        const paramNode = new FieldParamNode(fieldName, suffix);
        paramNode.range = {
          from: node.range?.from ?? swizzleRange.from,
          to: swizzleRange.to
        };
        node = paramNode;
        continue;
      }

      // Normal swizzles: r / rg / rgb / xyz ...
      if (node && node.type === 'scalar') {
        this._addError({
          code: "SCALAR_SWIZZLE",
          message: `Swizzles are not allowed on scalar literals: '.${suffix}'`,
          from: swizzleRange.from,
          to: swizzleRange.to,
          extra: { suffix }
        });
        // Node remains a scalar; backend can still emit something neutral.
        node.isError = true;
        node.errorReason = "SCALAR_SWIZZLE";
      }

      if (node.type === 'viewportLookup') this._checkViewportSuffix(node, suffix, swizzleRange);

      // Attach swizzle suffix to the node.
      node.swizzle = suffix;

      // Widen node.range to include the swizzle suffix
      if (node.range) {
        node.range = {
          from: node.range.from,
          to: Math.max(node.range.to, swizzleRange.to)
        };
      } else {
        node.range = swizzleRange;
      }
    }

    return node;
  }

  _checkViewportSuffix(node, suffix, range) {
    if (/^([xyz]{1,3}|[rgb]{1,3})$/.test(suffix)) return;
    const name = `^${node.viewportName}`;
    this._addError({
      code: "BAD_VIEWPORT_SUFFIX",
      message:
        !node.map && /^([xyzw]*w[xyzw]*|[rgba]*a[rgba]*)$/.test(suffix)
          ? `${name}.${suffix}: depth is ${name}.depth, the distance from the camera itself instead of a part of near to far.`
          : viewportReadOf(suffix) && node.coords
            ? viewportReadOf(suffix).map
              ? `${name}: write ${name}.${suffix}(…), the coordinates last.`
              : `${name}.${suffix} is one value for the whole viewport: write it without coordinates.`
            : `${name} has no .${suffix}. Use .depth, .normal, .position, .look, .up, .projection or up to three of x, y, z or r, g, b.`,
      from: range.from,
      to: range.to,
    });
  }

  _parseExpr() {
    if (this._depth >= MAX_NESTING) {
      this._addError({
        code: "NESTED_TOO_DEEPLY",
        message: `This expression is nested more than ${MAX_NESTING} levels deep. Split it over several fields.`,
        from: this._peek()?.from ?? 0,
        to: this._peek()?.to ?? 0,
      });
      // Skip the rest: unwinding would report every missing bracket.
      this.i = this.tokens.length;
      this._abandoned = true;
      return this._makeErrorNode(null, "NESTED_TOO_DEEPLY");
    }

    this._depth = (this._depth ?? 0) + 1;
    // attach swizzles / param queries on top of primary
    const node = this._parseSwizzle(() => this._parsePrimary());
    this._depth--;
    return node;
  }

  // ================================
  // Simple leaves
  // ================================
  _parseScalar() {
    const tok = this._expect('NUMBER');
    return new ScalarNode(tok.value);
  }

  _parseIdentifier() {
    const tok = this._expect('IDENT');
    return new IdentifierNode(tok.value);
  }

  // ================================
  // Function call: name '(' args ')'
  // ================================
  _parseCall() {
    const name = this._expect('IDENT').value;
    this._expect('(');

    const args = [];
    if (this._peek() && this._peek().type !== ')') {
      while (true) {
        args.push(this._parseExpr());
        if (!this._match(',')) break;
      }
    }

    this._expect(')');
    return new CallNode(name, args);
  }


  // ================================
  // Vector literal:
  //   vec(a,b,c)
  //   (a,b,c)       // short for vec(a,b,c)
  // ================================
  _parseVector({ leadingVecIdent = true } = {}) {
    const startTok = this._peek();

    if (leadingVecIdent) {
      const identTok = this._expect('IDENT'); // "vec"

      if (identTok?.value !== 'vec') {
        this._addError({
          code: "BAD_VECTOR_IDENT",
          message: `Expected 'vec' before vector literal, got '${identTok?.value ?? "?"}'`,
          from: identTok?.from ?? startTok?.from ?? 0,
          to: identTok?.to ?? startTok?.to ?? 0,
        });
      }
    }

    this._expect('(');

    const elems = [];

    if (this._peek() && this._peek().type !== ')') {
      while (true) {
        elems.push(this._parseExpr());
        if (!this._match(',')) break;
      }
    }

    const endTok = this._expect(')');

    if (elems.length < 1 || elems.length > 3) {
      this._addError({
        code: "BAD_VECTOR_ARITY",
        message: `Vector literal expected 1, 2, or 3 elements, got ${elems.length}`,
        from: startTok?.from ?? 0,
        to: endTok?.to ?? startTok?.to ?? 0,
      });
    }

    const node = new VectorNode(elems);

    node.range = {
      from: startTok?.from ?? 0,
      to: endTok?.to ?? elems[elems.length - 1]?.range?.to ?? startTok?.to ?? 0,
    };

    return node;
  }

  // ================================
  // Hash-based constructs:
  //   #
  //   #A
  //   #A[dx,dy]
  //
  // Reducers:
  //   #A.SUM[-1,-1,1,1]{ body }
  //   #A.SUM@[0,0,1,1]{ body }
  //
  // Legacy:
  //   #A:SUM[-1,-1,1,1]{ body }
  // ================================
  _parseHashThing() {
    const hashTok = this._expect('HASH');

    let fieldName = null;
    const next = this._peek();

    if (next && next.type === 'IDENT') {
      fieldName = next.value;
      this._next();
    }

    return this._parseSource(fieldName, hashTok);
  }

  // What follows '#', '#A' or '<name>': a reducer, coordinates or nothing.
  _parseSource(fieldName, hashTok) {
    const tok = this._peek();

    // New reducer syntax: #A.SUM[...]{} / #A.SUM@[...]{}.
    // Must happen here before generic _parseSwizzle sees ".SUM".
    if (
      tok &&
      tok.type === '.' &&
      this._peek(1)?.type === 'IDENT' &&
      this._isReducerKeyword(this._peek(1).value)
    ) {
      this._next(); // consume '.'
      return this._parseReducer(fieldName, {
        from: hashTok.from,
        syntax: "dot"
      });
    }

    // =====================================================================
    // QUARANTINED SYNTAX — #A:SUM[...]{ }        (rejected, do not revive)
    // =====================================================================
    // The colon reducer predates the lexicon. It was still being accepted as
    // late as the BOX/RAD rename, and it composed with modern spellings
    // (`#A:SUM.BOX[...]` parsed clean), producing a syntax nobody designed.
    //
    // It is rejected here rather than deleted from the lexer so that old
    // sketches get a NAMED error instead of a confusing cascade — COLON has
    // no other consumer in the grammar, so this branch is the token's only
    // reason to exist.
    //
    // DO NOT re-enable without adding the form to the negative list of the
    // language conformance test. It survived this long precisely because
    // nothing enumerates what the parser accepts.
    // =====================================================================
    if (tok && tok.type === 'COLON') {
      const colonTok = this._next(); // consume ':' so recovery can continue

      this._addError({
        code: "LEGACY_REDUCER_SYNTAX",
        message: `Legacy reducer syntax '#${fieldName ?? ""}:${this._peek()?.value ?? "OP"}' is no longer supported; use '#${fieldName ?? ""}.${this._peek()?.value ?? "OP"}.BOX(...)' or '.RAD(...)'`,
        from: hashTok.from,
        to: colonTok?.to ?? hashTok.to
      });

      return this._makeErrorNode(colonTok ?? hashTok, "LEGACY_REDUCER_SYNTAX");
    }

    return this._parseLookup(fieldName);
  }

  // <name>, an input stream, is read like a field.
  _parseStreamThing() {
    const tok = this._expect('STREAM');
    const node = this._parseSource(streamKey(tok.value), tok);
    node.range ??= { from: tok.from, to: this._peek(-1)?.to ?? tok.to };
    return node;
  }

  // INPUT(name) was the spelling of a stream before <name>.
  _parseRemovedInput() {
    const nameTok = this._expect('IDENT');
    this._expect('(');
    const id = this._peek()?.type === 'IDENT' ? this._peek().value : "name";
    while (this._peek() && this._peek().type !== ')') this._next();
    const end = this._match(')');
    this._addError({
      code: "INPUT_REMOVED",
      message: `INPUT(${id}) is now written <${id}>.`,
      from: nameTok.from,
      to: end?.to ?? nameTok.to,
    });
    return this._makeErrorNode(nameTok, "INPUT_REMOVED");
  }

  // Lookup:
  //   '#', '#name'              -> bare / same-coordinate lookup
  //   '#name[x]' | '#name[x,y]' | '#name[x,y,z]'
  //                              -> absolute/domain coordinate lookup
  //   '#name(dx)' | '#name(dx,dy)' | '#name(dx,dy,dz)'
  //                              -> relative offset lookup
  _parseLookup(fieldName) {
    const tok = this._peek();

    // --- Absolute coords: [coord] / [x,y] / [x,y,z] ---
    if (tok && tok.type === '[') {
      const coords = this._parseLookupCoordList('[', ']');
      return new FieldLookupNode(fieldName, "abs", coords);
    }

    // --- Relative coords: (coord) / (dx,dy) / (dx,dy,dz) ---
    if (tok && tok.type === '(') {
      const coords = this._parseLookupCoordList('(', ')');
      return new FieldLookupNode(fieldName, "rel", coords);
    }

    // --- Bare lookups (no coords) ---
    // '#'      → current field at current coordinate
    // '#A'     → field A at corresponding current coordinate
    return new FieldLookupNode(fieldName, "rel", null);
  }

  _parseLookupCoordList(openType, closeType) {
    const startTok = this._expect(openType);
    const coords = [];

    if (this._peek() && this._peek().type !== closeType) {
      while (true) {
        coords.push(this._parseExpr());
        if (!this._match(',')) break;
      }
    }

    const endTok = this._expect(closeType);

    if (coords.length < 1 || coords.length > 3) {
      this._addError({
        code: "BAD_LOOKUP_COORD_ARITY",
        message: `Lookup coordinate list expected 1, 2, or 3 expressions, got ${coords.length}`,
        from: startTok?.from ?? 0,
        to: endTok?.to ?? startTok?.to ?? 0,
      });
    }

    return coords;
  }


  // ================================
  // Caret-based constructs: viewport lookup
  // ^view
  // ================================
  _parseCaretThing() {
    // Consume '^'
    // Use 'CARET' or '^' depending on your tokeniser
    this._expect('CARET'); // or this._expect('^');

    // Mandatory viewport name: ^main, ^view, ^top, ...
    const caretTok = this._peek(-1);
    const next = this._peek();
    if (!next || next.type !== 'IDENT') {
      this._addError({
        code: "MISSING_VIEWPORT_NAME",
        message: "Expected a viewport name after '^'.",
        from: caretTok?.from ?? 0,
        to: caretTok?.to ?? 0,
      });
      return this._makeErrorNode(caretTok, "MISSING_VIEWPORT_NAME");
    }

    const viewportName = next.value;
    this._next(); // consume IDENT

    return this._parseViewportLookup(viewportName);
  }

  // Viewport lookup: the picture, or what is behind it, at the current cell.
  //   ^view  ^view(dx, dy)  ^view[x, y]        colour
  //   ^view.depth, ^view.normal                likewise
  //   ^view.position, .look, .up, .projection  one value of its camera
  // A viewport is drawn at the size of the field that reads it, so an offset
  // counts that field's cells.
  _parseViewportLookup(viewportName) {
    let map = null;
    const read = this._peek()?.type === '.' ? viewportReadOf(this._peek(1)?.value) : null;
    if (read) {
      this._next();
      const word = this._next();
      if (!read.map) {
        const open = this._peek()?.type;
        if (open === '(' || open === '[') {
          this._parseLookupCoordList(open, open === '(' ? ')' : ']');
          this._addError({
            code: "VIEWPORT_VALUE_COORDS",
            message: `^${viewportName}.${word.value} is one value for the whole viewport: write it without coordinates.`,
            from: word.from,
            to: this._peek(-1)?.to ?? word.to,
          });
        }
        return new ViewportValueNode(viewportName, read.prop);
      }
      map = read.prop;
    }

    const open = this._peek()?.type;
    if (open !== '(' && open !== '[') return new ViewportLookupNode(viewportName, "rel", null, map);

    const startTok = this._peek();
    const coords = this._parseLookupCoordList(open, open === '(' ? ')' : ']');
    if (coords.length > 2) {
      this._addError({
        code: "BAD_LOOKUP_COORD_ARITY",
        message: `^${viewportName} is a flat picture and takes at most two coordinates, got ${coords.length}.`,
        from: startTok.from,
        to: this._peek(-1)?.to ?? startTok.to,
      });
    }
    return new ViewportLookupNode(viewportName, open === '(' ? "rel" : "abs", coords, map);
  }


  // ================================
  // Reducer:
  //
  // New:
  //   #A.SUM.BOX( a, b ){ body }      -> relative BOX reducer
  //   #A.SUM.BOX[ a, b ]{ body }      -> absolute BOX reducer
  //   #A.SUM.RAD( r ){ body }         -> relative radial reducer
  //   #A.SUM.RAD[ c, r ]{ body }      -> absolute radial reducer
  //
  // Shape defaults to BOX:
  //   #A.SUM( a, b ){ body }
  //
  // Every bound and radius is read PER AXIS, so the shape keyword carries no
  // dimensionality — the argument does. An axis with zero extent is not
  // iterated, and a scalar splats to all three axes:
  //   #A.SUM.BOX( (-3,0,0), (3,0,0) ){ body }   -> a 1D horizontal run
  //   #A.SUM.RAD( (2,3,0) ){ body }             -> a flat ellipse
  //   #A.SUM.RAD( 1.25 ){ body }                -> isotropic, any field depth
  //
  // Shapes take NO modifier. Distance weighting belongs in the body, where
  // V, U and I are in scope:
  //   #A.SUM.RAD( r ){ mlt(V, fof(dst(U, I), r)) }
  //
  // QUARANTINED (rejected with LEGACY_REDUCER_SYNTAX — see the banners below):
  //   #A.SUM@[...]{ body }
  //   #A:SUM[...] { body }
  // ================================
  _parseReducer(fieldName, meta = {}) {
    const reducerTok = this._expect('IDENT');
    const reducerName = reducerTok.value;

    if (!this._isReducerKeyword(reducerName)) {
      this._addError({
        code: "UNKNOWN_REDUCER",
        message: `Unknown reducer '${reducerName}'`,
        from: reducerTok.from,
        to: reducerTok.to
      });

      return this._makeErrorNode(reducerTok, "UNKNOWN_REDUCER");
    }

    let shape = reducerDefaultShape();

    // Optional reducer shape:
    //   #A.SUM.BOX(...)
    //   #A.SUM.RAD(...)
    if (this._match('.')) {
      const shapeTok = this._expect('IDENT');
      shape = shapeTok.value;

      if (!this._isReducerShape(shape)) {
        this._addError({
          code: "UNKNOWN_REDUCER_SHAPE",
          message: `Unknown reducer shape '${shape}'`,
          from: shapeTok.from,
          to: shapeTok.to
        });

        return this._makeErrorNode(shapeTok, "UNKNOWN_REDUCER_SHAPE");
      }

      // Reducer shapes take no modifier. Distance weighting is authored in
      // the BODY instead: V, U and I are all in scope there, so a falloff is
      // ordinary arithmetic (e.g. `mlt(V, fof(dst(U, I), 3))`). LATT needs a
      // blend keyword because its body runs per lattice point and cannot see
      // its siblings; a reducer body has no such blind spot.
      if (this._match('.')) {
        const modTok = this._expect('IDENT');

        this._addError({
          code: "UNEXPECTED_REDUCER_MODIFIER",
          message: `Reducer shape '${shape}' takes no modifier '${modTok.value}'; weight inside the body instead`,
          from: modTok.from,
          to: modTok.to
        });

        return this._makeErrorNode(modTok, "UNEXPECTED_REDUCER_MODIFIER");
      }
    }

    let mode = "rel";
    let closeType = null;

    const rangeTok = this._peek();

    // Relative reducer:
    //   #A.SUM.BOX(...)
    if (rangeTok && rangeTok.type === '(') {
      this._next(); // consume '('
      mode = "rel";
      closeType = ')';
    }

    // Absolute reducer:
    //   #A.SUM.BOX[...]
    else if (rangeTok && rangeTok.type === '[') {
      this._next(); // consume '['
      mode = "abs";
      closeType = ']';
    }

    // =====================================================================
    // QUARANTINED SYNTAX — #A.SUM@[...]{ }       (rejected, do not revive)
    // =====================================================================
    // The '@' absolute reducer predates the lexicon and was silently accepted
    // alongside the modern '[...]' form, which does the same job. Rejected
    // rather than dropped so an old sketch names the problem instead of
    // failing at EXPECTED_REDUCER_RANGE with no explanation.
    //
    // DO NOT re-enable without adding it to the conformance test's negative
    // list. See the matching quarantine on '#A:SUM' above.
    // =====================================================================
    else if (rangeTok && rangeTok.type === '@') {
      const atTok = this._next(); // consume '@' so recovery can continue

      this._addError({
        code: "LEGACY_REDUCER_SYNTAX",
        message: `Legacy reducer syntax '${reducerName}@[...]' is no longer supported; use '${reducerName}.BOX[...]' or '${reducerName}.RAD[...]'`,
        from: reducerTok.from,
        to: atTok?.to ?? reducerTok.to
      });

      return this._makeErrorNode(atTok ?? reducerTok, "LEGACY_REDUCER_SYNTAX");
    }

    else {
      this._addError({
        code: "EXPECTED_REDUCER_RANGE",
        message: `Expected '(' for relative reducer or '[' for absolute reducer after '${reducerName}'`,
        from: rangeTok?.from ?? reducerTok.to,
        to: rangeTok?.to ?? reducerTok.to
      });

      return this._makeErrorNode(rangeTok ?? reducerTok, "EXPECTED_REDUCER_RANGE");
    }

    const args = this._parseReducerArgList(closeType);

    // ---------------------------------------------------------------------
    // ARITY GATE. Lexicon-owned (UTO.grammar.reducers.shapes.<S>.args), so
    // the parser and the WGSL emitter cannot disagree.
    //
    // This exists because the emitter's own arity guard throws a bare Error
    // with no source range: reaching it means an UNCAUGHT EXCEPTION rather
    // than a compile diagnostic — i.e. a crash. Every wrong count landed
    // there, including ordinary typos like RAD(1,2), RAD() or BOX[0,0,1,1]
    // (the last being the shape of the pre-lexicon 4-scalar rect form).
    // Catch it here, where there are still tokens to point at.
    // ---------------------------------------------------------------------
    const wantArgs = reducerArity(shape, mode);

    if (wantArgs !== null && args.length !== wantArgs) {
      this._addError({
        code: "REDUCER_ARITY",
        message: `${shape}${mode === "abs" ? "[...]" : "(...)"} expects ${wantArgs} argument${wantArgs === 1 ? "" : "s"}, got ${args.length}`,
        from: reducerTok.from,
        to: this._peek()?.from ?? reducerTok.to
      });

      return this._makeErrorNode(reducerTok, "REDUCER_ARITY");
    }

    let body = null;
    let closeTok = null;

    if (this._match('{')) {
      body = this._parseExpr();
      closeTok = this._expect('}');
    }

    const node = new ReducerNode(fieldName, reducerName, args, body, {
      shape,
      mode
    });

    node.range = {
      from: meta.from ?? reducerTok.from,
      to: closeTok?.to ?? body?.range?.to ?? reducerTok.to
    };

    return node;
  }


  // ================================
  // LATT[coord]{ body }, with tags:
  //
  //   LATT.CUBE[…]{…}   LATT.LINEAR[…]{…}   LATT.LINEAR.CUBE[…]{…}
  //
  // Tags go in any order, at most one from each group (see the lexicon's
  // grammar.lattice.tags). A bad tag is reported and skipped, so the rest of
  // the LATT is still checked.
  // ================================
  _parseLattice() {
    const headTok = this._expect('IDENT');
    const chosen = {};   // group -> the tag as written

    const tags = latticeTagDefaults();
    while (this._match('.')) {
      if (this._peek()?.type !== 'IDENT') {
        const at = this._peek();
        this._addError({
          code: "EXPECTED_LATTICE_TAG",
          message: `Expected a LATT tag after '.': ${getLatticeTags().join(", ")}`,
          from: at?.from ?? this.source.length,
          to: at?.to ?? this.source.length
        });
        break;
      }

      const tok = this._next();
      const tag = latticeTag(tok.value);
      if (!tag) {
        this._addError({
          code: "UNKNOWN_LATTICE_TAG",
          message: `Unknown LATT tag '${tok.value}'. Use ${getLatticeTags().join(", ")}`,
          from: tok.from,
          to: tok.to
        });
      } else if (chosen[tag.group]) {
        this._addError({
          code: "CONFLICTING_LATTICE_TAGS",
          message: chosen[tag.group] === tok.value
            ? `LATT has the tag ${tok.value} twice`
            : `LATT takes one ${tag.group}: ${chosen[tag.group]} or ${tok.value}, not both`,
          from: tok.from,
          to: tok.to
        });
      } else {
        chosen[tag.group] = tok.value;
        tags[tag.group] = tag.word;
      }
    }

    this._expect('[');
    const coordExpr = this._parseExpr();
    this._expect(']');

    this._expect('{');
    const bodyExpr = this._parseExpr();
    const closeTok = this._expect('}');

    const node = new LatticeNode(headTok.value, coordExpr, bodyExpr);
    Object.assign(node, tags);

    node.range = {
      from: headTok.from,
      to: closeTok?.to ?? bodyExpr?.range?.to ?? headTok.to
    };

    return node;
  }

  _parseReducerArgList(closeType) {
    const args = [];

    // Empty reducer arg list. Parser accepts it for recovery;
    // backend/validator can reject it semantically.
    if (this._peek()?.type === closeType) {
      this._expect(closeType);
      return args;
    }

    while (true) {
      const tok = this._peek();

      if (!tok) {
        this._addError({
          code: "EXPECTED_REDUCER_ARG_OR_CLOSE",
          message: `Expected reducer argument or '${closeType}' before end of input`,
          from: this.source.length,
          to: this.source.length
        });
        break;
      }

      args.push(this._parseExpr());

      const next = this._peek();

      if (next?.type === closeType) {
        this._expect(closeType);
        break;
      }

      if (next?.type === ',') {
        this._next();

        // tolerate trailing comma before close
        if (this._peek()?.type === closeType) {
          this._expect(closeType);
          break;
        }

        continue;
      }

      this._addError({
        code: "EXPECTED_REDUCER_ARG_SEPARATOR",
        message: `Expected ',' or '${closeType}' after reducer argument`,
        from: next?.from ?? this.source.length,
        to: next?.to ?? this.source.length
      });

      // Recovery: consume expected close if present later is too much for now.
      // Break to avoid cascading nonsense.
      break;
    }

    return args;
  }

  // Language-vocabulary checks are sourced from the canonical lexicon via
  // lexiconQueries.js.
  _isReducerShape(value) {
    return isReducerShape(value);
  }

  _isLatticeKeyword(value) {
    return isLatticeKind(value);
  }


  _isReducerKeyword(value) {
    return isReducerOp(value);
  }


  static walk(node, fn) {
    if (!node) return;
    fn(node);

    switch (node.type) {
      case 'scalar':
      case 'identifier':
      case 'fieldParam':
      case 'viewportValue':
        return;

      case 'unary':
        if (node.operand) {
          UtoAST.walk(node.operand, fn);
        }
        return;

      case 'call':
        for (const arg of node.args || []) {
          UtoAST.walk(arg, fn);
        }
        return;

      case 'vector':
        for (const el of node.elements || []) {
          UtoAST.walk(el, fn);
        }
        return;

      case 'lookup':
        if (Array.isArray(node.coords)) {
          for (const c of node.coords) {
            UtoAST.walk(c, fn);
          }
        }
        return;

      case 'viewportLookup':
        if (Array.isArray(node.coords)) {
          for (const c of node.coords) {
            UtoAST.walk(c, fn);
          }
        }
        return;

      case 'reducer':
        if (Array.isArray(node.args)) {
          for (const arg of node.args) {
            UtoAST.walk(arg, fn);
          }
        }

        if (node.body) {
          UtoAST.walk(node.body, fn);
        }
        return;

      case 'lattice':
        if (node.coord) {
          UtoAST.walk(node.coord, fn);
        }
        if (node.body) {
          UtoAST.walk(node.body, fn);
        }
        return;

      default:
        return;
    }
  }

}
