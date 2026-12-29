/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// FieldSampleCache.js
// ---------------------------------------------------------------------------
// Single-cell field-value retrieval for triggers and viewports.
//
// This is deliberately SEPARATE from the offline batch reader (UtoReader /
// scheduler emit() drain), for two reasons:
//   1. The batch reader is SYNCHRONOUS (it blocks the offline loop on a GPU
//      sync so output order is exact) and can read many cells / whole fields.
//   2. This path is ASYNC and last-available: clients register a single cell
//      and read whatever value most recently landed. Nothing ever waits — not
//      in realtime, not offline. A read before the first landing returns null.
//
// Mechanism: each tick the scheduler calls refresh(), which fires a
// fire-and-forget readback for every registered cell (coalesced — at most one
// read in flight per cell). When a read resolves, the cached value updates.
// Triggers and viewports call get() to register + read the latest value.
//
// Coordinates are domain coordinates (SIGNED/UNIT), matching `emit(#A[x,y])` and
// the `#A[x,y]` kernel lookup — they are literal numbers (CPU-side), not WGSL
// expressions, since the read happens on the CPU.
// ---------------------------------------------------------------------------

import { UtoReader } from "./UtoReader.js";

export class FieldSampleCache {
   constructor(utomata) {
      this.utomata = utomata;
      this._values = new Map();     // key -> decoded [r,g,b,(a)]
      this._inflight = new Set();   // keys with a readback in flight (coalesce)
      this._registered = new Set(); // keys to refresh each tick
      this._epoch = 0;              // bumped on invalidate/reset; stale reads dropped
      this._reader = null;
   }

   _key(field, x, y) {
      return `${field}|${x}|${y}`;
   }

   _ensureReader() {
      if (!this._reader) {
         this._reader = this.utomata.reader || (this.utomata.reader = new UtoReader(this.utomata));
      }
      return this._reader;
   }

   /**
    * Latest available value of field cell (x, y), registering it for refresh.
    * Returns null until the first readback lands. `field` is the bare name
    * (no '#'); coords are domain coordinates.
    */
   get(field, x, y) {
      const name = typeof field === "string" && field.startsWith("#") ? field.slice(1) : field;
      const key = this._key(name, x, y);
      this._registered.add(key);
      return this._values.get(key) ?? null;
   }

   /**
    * Fire async readbacks for every registered cell. Fire-and-forget, never
    * awaited; coalesced per cell so a slow read can't pile up. Called by the
    * scheduler once per tick (realtime and offline alike).
    */
   refresh() {
      if (this._registered.size === 0) return;
      for (const key of this._registered) {
         if (this._inflight.has(key)) continue;
         const sep1 = key.indexOf("|");
         const sep2 = key.lastIndexOf("|");
         const name = key.slice(0, sep1);
         const x = Number(key.slice(sep1 + 1, sep2));
         const y = Number(key.slice(sep2 + 1));
         const field = this.utomata.getField?.(name);
         if (!field) continue;
         this._inflight.add(key);
         this._readCell(key, field, x, y, this._epoch);
      }
   }

   async _readCell(key, field, x, y, epoch) {
      try {
         const reader = this._ensureReader();
         const sample = await reader.readFieldTexel(field, { x, y });
         // Drop the result if the cache was invalidated/reset while this read
         // was in flight — otherwise a pre-reset value could land post-reset
         // and re-fire a trigger (the reset "double-click" bug).
         if (epoch === this._epoch && sample && Array.isArray(sample.value)) {
            this._values.set(key, sample.value);
         }
      } catch (_) {
         // Swallow: a failed/timed-out read leaves the last-available value in
         // place. This path must never throw into the tick/render loop.
      } finally {
         this._inflight.delete(key);
      }
   }

   /**
    * Discard cached values but keep watching the same cells. Called on a
    * scheduler reset/program (re)start so triggers/viewports don't react to a
    * pre-reset value before a fresh one lands. Bumps the epoch so in-flight
    * reads from before the reset are dropped when they resolve.
    */
   invalidate() {
      this._epoch++;
      this._values.clear();
      this._inflight.clear();
      // _registered is kept: the same cells re-fetch on the next refresh().
   }

   /** Drop all cached values, in-flight reads, AND registrations (full teardown). */
   reset() {
      this.invalidate();
      this._registered.clear();
   }
}
