/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// src/index.js
export { Utomata } from "./core/Utomata.js";

/**
 * The engine version. Hosts stamp it into the files they save, so a project
 * records which engine produced it.
 *
 * Hand-maintained and kept honest by tests/node/test-version.mjs, which fails the
 * suite if it drifts from package.json. A build-time injection would break the
 * raw-source path hosts use in development, and reading package.json at
 * runtime does not survive bundling — a constant plus a drift guard is the
 * cheapest thing that is always correct.
 */
export const UTOMATA_VERSION = "0.3.0-beta.2";


// Canonical, read-only description of the DSL surface (for syntax highlighting,
// docs/ref generation, and the in-lib error handler).
export { Feeder, getSyntaxFeed } from "./lang/feeder.js";
export { UtoSourceIndex } from "./compiler/UtoSourceIndex.js";
export { UtoSourceError } from "./compiler/UtoSourceError.js";

// The sketch codec without an engine instance: a sketch ({ source, settings })
// ⇄ a URL-safe capsule string. Pure — no GPU, runs in Node.
// Same format as utomata.encodeBlob()/decodeBlob(), which encode the
// instance's last valid program.
export { encode as encodeSketch, decode as decodeSketch } from "./core/UtoBlobCodec.js";

// A program as JSON, and edits that keep the source's comments and layout.
export { toJSON as programToJSON, fromJSON as programFromJSON, patch as patchProgram } from "./core/UtoJSON.js";

// A field as a file, and back: encodeField(frame) → bytes, decodeFields(bytes) →
// frames. An output of format BIN writes such a file, setStreamData reads one.
export { encodeField, decodeFields } from "./core/FieldFile.js";
