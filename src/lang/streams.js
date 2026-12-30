/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// What a shader reads as it reads a field, without being one: the input streams,
// written <name>, and the camera values of a viewport, ^name.position. <cam> is
// never #cam, so inside the engine each goes by a key of its own.

const PREFIX = "_in_";
const VIEWPORT_PREFIX = "_vp_";

/** The key of the stream <name> among what a program reads. */
export const streamKey = (name) => PREFIX + name;

/** The name of the stream a key stands for, or null if it is a field's. */
export const streamNameOf = (key) => (typeof key === "string" && key.startsWith(PREFIX) ? key.slice(PREFIX.length) : null);

/** The key of the camera values of ^name among what a program reads. */
export const viewportKey = (name) => VIEWPORT_PREFIX + name;

/** The name of the viewport whose camera values a key stands for, or null. */
export const viewportNameOf = (key) =>
   (typeof key === "string" && key.startsWith(VIEWPORT_PREFIX) ? key.slice(VIEWPORT_PREFIX.length) : null);

/** What a program reads, as it is written: #A, <cam> or ^view. */
export const sourceLabel = (key) => {
   if (viewportNameOf(key) !== null) return `^${viewportNameOf(key)}`;
   const name = streamNameOf(key);
   return name === null ? `#${key ?? ""}` : `<${name}>`;
};
