/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// Input streams, written <name>. A shader reads one as it reads a field, but
// <cam> is never #cam: inside the engine a stream goes by a key of its own.

const PREFIX = "_in_";

/** The key of the stream <name> among what a program reads. */
export const streamKey = (name) => PREFIX + name;

/** The name of the stream a key stands for, or null if it is a field's. */
export const streamNameOf = (key) => (typeof key === "string" && key.startsWith(PREFIX) ? key.slice(PREFIX.length) : null);

/** What a program reads, as it is written: #A or <cam>. */
export const sourceLabel = (key) => {
   const name = streamNameOf(key);
   return name === null ? `#${key ?? ""}` : `<${name}>`;
};
