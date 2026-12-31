/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

/**
 * Canonical compiler diagnostic packet for authored Utomata source.
 *
 * These instances are intentionally plain-data friendly: JSON.stringify and
 * object spreading see the public properties directly.
 */
export class UtoSourceError {
  constructor({
    kind = "semantic",
    stage = null,
    entityKind = "program",
    name = null,
    propName = null,
    blockId = null,
    propertyId = null,
    code = null,
    message = "",
    severity = null,
    from = null,
    to = null,
    sourcePath = null,
    extra = null,
  } = {}) {
    this.kind = kind;
    if (stage) this.stage = stage;
    if (entityKind) this.entityKind = entityKind;
    if (name != null) this.name = name;
    if (propName != null) this.propName = propName;
    if (blockId != null) this.blockId = blockId;
    if (propertyId != null) this.propertyId = propertyId;
    if (code != null) this.code = code;
    this.message = String(message ?? "");
    this.severity = severity || (kind === "warning" ? "warning" : "error");
    if (Number.isFinite(from)) this.from = from;
    if (Number.isFinite(to)) this.to = to;
    const path = sourcePath ?? UtoSourceError.makeSourcePath({ entityKind, name, propName });
    if (path) this.sourcePath = path;
    if (extra != null) this.extra = extra;
  }

  static syntax(opts = {}) {
    return new UtoSourceError({ ...opts, kind: "syntax", severity: opts.severity || "error" });
  }

  static semantic(opts = {}) {
    return new UtoSourceError({ ...opts, kind: "semantic", severity: opts.severity || "error" });
  }

  static warning(opts = {}) {
    return new UtoSourceError({ ...opts, kind: "warning", severity: "warning" });
  }

  static note(opts = {}) {
    return new UtoSourceError({ ...opts, kind: "note", severity: "note" });
  }

  static internal(opts = {}) {
    return new UtoSourceError({ ...opts, kind: "internal", severity: opts.severity || "fatal" });
  }

  static macro(opts = {}) {
    return new UtoSourceError({
      ...opts,
      kind: "macro",
      stage: opts.stage || "macro",
      severity: opts.severity || "error",
    });
  }

  static makeSourcePath({ entityKind, name, propName } = {}) {
    if (!entityKind || name == null) return null;
    const head = `${entityKind}:${name}`;
    return propName ? `${head}.${propName}` : head;
  }

  attachSourceIndex(sourceIndex) {
    if (!sourceIndex || !this.entityKind || this.name == null) return this;

    const block = sourceIndex.getBlock?.(this.entityKind, this.name);
    if (block?.id) this.blockId = block.id;

    if (this.propName != null) {
      const prop = sourceIndex.getProperty?.(this.entityKind, this.name, this.propName);
      if (prop?.id) this.propertyId = prop.id;
    }

    return this;
  }

  static attachSourceIndex(errors, sourceIndex) {
    if (!Array.isArray(errors)) return;
    for (const err of errors) {
      if (err && typeof err.attachSourceIndex === "function") {
        err.attachSourceIndex(sourceIndex);
      }
    }
  }
}
