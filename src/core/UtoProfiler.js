/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

// UtoProfiler.js
// =============================================================================
// Performance instrumentation for Utomata.
//
// All probes throughout the lib are marked with the comment tag:
//
//     // [PROFILER]
//
// grep for that tag to find every probe insertion point.
//
// Design:
//   - Off by default. Zero cost when disabled (one boolean check at each probe).
//   - Categories are dot-namespaced strings (e.g. "field.pipeline").
//   - Each timing emits an event through utomata._emitSystemEvent under
//     "profile.<category>"; existing subscribers consume it normally.
//   - Aggregated stats per category: count, total, min, max, mean, p50, p95
//     (over a rolling window).
//   - WGSL cache-hint classifier: per-WGSL-hash history with heuristic labels
//     that infer browser-side caching ("fast-first" = likely disk cache hit,
//     "cold" = real Tint work, etc).
//   - snapshot() returns plain structured data; humanReport() returns UI-ready
//     text + sectioned data for a status panel.
// =============================================================================

const DEFAULT_FAST_THRESHOLD_MS = 5;      // pipeline compiles under this are "fast"
const DEFAULT_WINDOW_SIZE = 128;          // rolling samples kept per category for percentiles
const DEFAULT_SUMMARY_INTERVAL_MS = 1000; // how often "profile.summary" fires when enabled


// -- tiny deterministic hash (djb2) -------------------------------------------
// Exposed so other call sites (Field.js, lab.html) can produce hashes that line
// up with profiler cache-hint keys without pulling another dep.
export function djb2Hex(str) {
  let h = 5381;
  for (let i = 0; i < str.length; i++) {
    h = ((h << 5) + h + str.charCodeAt(i)) | 0;
  }
  return (h >>> 0).toString(16);
}


// -- small rolling-window stat aggregator -------------------------------------
class CategoryStats {
  constructor(windowSize = DEFAULT_WINDOW_SIZE) {
    this.count = 0;
    this.total = 0;
    this.min = Infinity;
    this.max = -Infinity;
    this.window = new Float64Array(windowSize);
    this.windowSize = windowSize;
    this.windowCursor = 0;
    this.windowFilled = 0;
  }

  record(ms) {
    this.count += 1;
    this.total += ms;
    if (ms < this.min) this.min = ms;
    if (ms > this.max) this.max = ms;
    this.window[this.windowCursor] = ms;
    this.windowCursor = (this.windowCursor + 1) % this.windowSize;
    if (this.windowFilled < this.windowSize) this.windowFilled += 1;
  }

  snapshot() {
    const mean = this.count ? this.total / this.count : 0;
    let p50 = 0;
    let p95 = 0;
    if (this.windowFilled > 0) {
      const arr = Array.from(this.window.slice(0, this.windowFilled));
      arr.sort((a, b) => a - b);
      p50 = arr[Math.floor(arr.length * 0.5)];
      p95 = arr[Math.min(arr.length - 1, Math.floor(arr.length * 0.95))];
    }
    return {
      count: this.count,
      total: round(this.total),
      mean: round(mean),
      min: this.count ? round(this.min) : 0,
      max: this.count ? round(this.max) : 0,
      p50: round(p50),
      p95: round(p95),
      windowSize: this.windowFilled,
    };
  }

  reset() {
    this.count = 0;
    this.total = 0;
    this.min = Infinity;
    this.max = -Infinity;
    this.windowCursor = 0;
    this.windowFilled = 0;
  }
}


function round(n, digits = 2) {
  const m = 10 ** digits;
  return Math.round(n * m) / m;
}


// -- main profiler ------------------------------------------------------------
export class UtoProfiler {
  constructor(utomata) {
    this.utomata = utomata;

    this.enabled = false;
    this.categoryFilters = ["*"];         // patterns: "*" or "prefix.*" or exact
    this.fastThresholdMs = DEFAULT_FAST_THRESHOLD_MS;
    this.summaryIntervalMs = DEFAULT_SUMMARY_INTERVAL_MS;
    this.windowSize = DEFAULT_WINDOW_SIZE;

    /** @type {Map<string, CategoryStats>} */
    this.stats = new Map();

    /**
     * WGSL hash -> compile history. Lets us infer browser-side caching.
     * @type {Map<string, {
     *   count: number,
     *   firstMs: number,
     *   lastMs: number,
     *   minMs: number,
     *   maxMs: number,
     *   totalMs: number,
     *   fields: Set<string>,
     *   wgslChars: number,
     *   classification: string,
     *   classificationCounts: Record<string, number>
     * }>}
     */
    this.wgslHistory = new Map();

    this._sessionStartMs = performance.now();
    this._summaryTimer = null;
  }

  // ---------------------------------------------------------------- lifecycle
  enable(options = {}) {
    if (options.categories) this.categoryFilters = [...options.categories];
    if (options.fastThresholdMs != null) this.fastThresholdMs = options.fastThresholdMs;
    if (options.summaryIntervalMs != null) this.summaryIntervalMs = options.summaryIntervalMs;
    if (options.windowSize != null) this.windowSize = options.windowSize;

    this.enabled = true;
    this._sessionStartMs = performance.now();
    this._startSummaryTimer();
    return this;
  }

  disable() {
    this.enabled = false;
    this._stopSummaryTimer();
    return this;
  }

  reset() {
    for (const s of this.stats.values()) s.reset();
    this.wgslHistory.clear();
    this._sessionStartMs = performance.now();
    return this;
  }

  // -------------------------------------------------------------- timing API
  /**
   * Start a sync timing. Returns { end(extra) } that records and emits when
   * called. If the profiler is disabled or the category is filtered out,
   * returns a no-op handle (no allocations beyond the small object).
   */
  start(category, payload = {}) {
    if (!this.enabled || !this._matchesFilter(category)) return NO_OP_HANDLE;
    const t0 = performance.now();
    return {
      end: (extra) => {
        const ms = performance.now() - t0;
        this._record(category, ms, extra ? { ...payload, ...extra } : payload);
        return ms;
      },
    };
  }

  /**
   * Wrap an async operation. Returns a promise of the original result.
   * Always runs the inner fn even when the profiler is disabled.
   */
  async timeAsync(category, payload, fn) {
    if (!this.enabled || !this._matchesFilter(category)) {
      return fn();
    }
    const t0 = performance.now();
    try {
      const result = await fn();
      this._record(category, performance.now() - t0, payload);
      return result;
    } catch (err) {
      this._record(category, performance.now() - t0, { ...payload, error: true });
      throw err;
    }
  }

  /**
   * Convenience for marking a point-in-time event (no duration).
   * Used for things like "supersession fired" or "kernelKey cache hit".
   */
  mark(category, payload = {}) {
    if (!this.enabled || !this._matchesFilter(category)) return;
    this._emit(category, { ts: performance.now() - this._sessionStartMs, ...payload });
  }

  // ----------------------------------------------------------------- readout
  /**
   * Subscribe to profile.* system events. Returns the unsubscribe function
   * from the underlying onSystemEvent registration. The callback receives
   * (eventName, payload, ctx) — eventName is "profile.<category>".
   */
  subscribe(callback) {
    if (typeof this.utomata.onSystemEvent !== "function") {
      console.warn("[UtoProfiler] utomata.onSystemEvent not available");
      return () => {};
    }
    // The lib's _emitSystemEvent fires per-listener by exact event name, not
    // wildcard. We register a small fan-out on every known profile.* prefix.
    // The simpler/robust path: register on a sentinel "profile.*" name and
    // emit also on that bucket. To avoid touching the event system, we hook
    // every category we have stats for AND register for new ones lazily.
    // For now, wrap by listening to the broadcast event we emit alongside.
    return this.utomata.onSystemEvent("profile.event", callback);
  }

  /**
   * Plain-object stats dump. Suitable for serialization and UI rendering.
   */
  snapshot() {
    const categories = {};
    for (const [name, s] of this.stats) categories[name] = s.snapshot();

    const cacheHints = {};
    for (const [hash, h] of this.wgslHistory) {
      cacheHints[hash] = {
        count: h.count,
        firstMs: round(h.firstMs),
        lastMs: round(h.lastMs),
        minMs: round(h.minMs),
        maxMs: round(h.maxMs),
        meanMs: round(h.totalMs / h.count),
        fields: [...h.fields],
        wgslChars: h.wgslChars,
        classification: h.classification,
        classificationCounts: { ...h.classificationCounts },
      };
    }

    return {
      enabled: this.enabled,
      sessionMs: round(performance.now() - this._sessionStartMs),
      fastThresholdMs: this.fastThresholdMs,
      categories,
      cacheHints,
      memory: this.memorySnapshot(),
    };
  }

  /**
   * Live GPU texture memory by field (reads FieldRuntime.getMemoryInfo —
   * always current, no sampling involved, works with the profiler OFF).
   */
  memorySnapshot() {
    const fields = this.utomata?.listFields?.() ?? [];
    const rows = [];
    let totalBytes = 0;

    for (const field of fields) {
      const info = field?._runtime?.getMemoryInfo?.();
      if (!info) continue;
      totalBytes += info.bytes;
      rows.push({
        field: field.name,
        size: Array.isArray(field.size) ? field.size.join("×") : "?",
        mode: info.mode,
        store: info.store,
        policy: info.policy,
        textureCount: info.textureCount,
        bytes: info.bytes,
      });
    }

    rows.sort((a, b) => b.bytes - a.bytes);
    return { totalBytes, fields: rows };
  }

  /**
   * Human-friendly snapshot: { lines: string[], sections: [...] }.
   * `lines` is one long printable block. `sections` is structured for a UI
   * panel (each section: { title, rows: [{label, value, hint?}] }).
   */
  humanReport() {
    const snap = this.snapshot();
    const lines = [];
    const sections = [];

    lines.push(`Utomata Profiler — ${snap.enabled ? "ON" : "OFF"}  session=${formatMs(snap.sessionMs)}`);
    lines.push("");

    // ---- categories ---------------------------------------------------------
    const catRows = [];
    const sortedCats = Object.keys(snap.categories).sort();
    if (sortedCats.length === 0) {
      lines.push("(no events recorded yet)");
    } else {
      lines.push(padCols(["category", "n", "mean", "p50", "p95", "max", "total"], COL_WIDTHS));
      lines.push("-".repeat(COL_WIDTHS.reduce((a, b) => a + b, 0)));
      for (const name of sortedCats) {
        const s = snap.categories[name];
        lines.push(padCols([
          name,
          String(s.count),
          formatMs(s.mean),
          formatMs(s.p50),
          formatMs(s.p95),
          formatMs(s.max),
          formatMs(s.total),
        ], COL_WIDTHS));
        catRows.push({
          label: name,
          value: `${s.count} × mean ${formatMs(s.mean)} (p95 ${formatMs(s.p95)}, max ${formatMs(s.max)})`,
          hint: `total ${formatMs(s.total)}`,
        });
      }
    }
    sections.push({ title: "Categories", rows: catRows });

    // ---- cache hints --------------------------------------------------------
    const hashes = Object.entries(snap.cacheHints);
    if (hashes.length > 0) {
      lines.push("");
      lines.push(`WGSL cache hints  (fastThreshold=${snap.fastThresholdMs}ms)`);
      lines.push("-".repeat(60));

      // Roll up classifications.
      const rollup = {};
      for (const [, h] of hashes) {
        for (const [k, v] of Object.entries(h.classificationCounts)) {
          rollup[k] = (rollup[k] || 0) + v;
        }
      }
      const rollupRows = Object.entries(rollup)
        .sort((a, b) => b[1] - a[1])
        .map(([k, v]) => `${k}=${v}`)
        .join("  ");
      lines.push(`pipelines by class: ${rollupRows}`);

      // Top N slow hashes.
      const sortedHashes = hashes
        .slice()
        .sort((a, b) => b[1].maxMs - a[1].maxMs)
        .slice(0, 8);
      lines.push("");
      lines.push(padCols(["wgslHash", "n", "min", "max", "first", "class", "fields"], CACHE_COL_WIDTHS));
      for (const [hash, h] of sortedHashes) {
        lines.push(padCols([
          hash,
          String(h.count),
          formatMs(h.minMs),
          formatMs(h.maxMs),
          formatMs(h.firstMs),
          h.classification,
          String(h.fields.length),
        ], CACHE_COL_WIDTHS));
      }

      const rollupSection = {
        title: "Pipeline cache classifications",
        rows: Object.entries(rollup).map(([k, v]) => ({
          label: k,
          value: String(v),
          hint: CLASS_HINTS[k] || "",
        })),
      };
      sections.push(rollupSection);

      sections.push({
        title: "Slowest unique shaders (by max compile ms)",
        rows: sortedHashes.map(([hash, h]) => ({
          label: hash,
          value: `${h.count} × ${formatMs(h.meanMs)} mean, max ${formatMs(h.maxMs)}`,
          hint: `first ${formatMs(h.firstMs)}, class=${h.classification}, ${h.fields.length} field(s)`,
        })),
      });
    }

    // ---- GPU texture memory -------------------------------------------------
    const mem = snap.memory;
    if (mem && mem.fields.length > 0) {
      lines.push("");
      lines.push(`GPU texture memory — total ${formatBytes(mem.totalBytes)}`);
      lines.push(padCols(["field", "size", "mode/store", "policy", "tex", "bytes"], MEM_COL_WIDTHS));
      lines.push("-".repeat(MEM_COL_WIDTHS.reduce((a, b) => a + b, 0)));
      for (const r of mem.fields) {
        lines.push(padCols([
          r.field,
          r.size,
          `${r.mode}/${r.store}`,
          r.policy,
          String(r.textureCount),
          formatBytes(r.bytes),
        ], MEM_COL_WIDTHS));
      }

      sections.push({
        title: `GPU texture memory (${formatBytes(mem.totalBytes)} total)`,
        rows: mem.fields.map((r) => ({
          label: r.field,
          value: `${formatBytes(r.bytes)} — ${r.textureCount} tex, ${r.size}`,
          hint: `${r.mode}/${r.store}, ${r.policy}`,
        })),
      });
    }

    return {
      enabled: snap.enabled,
      sessionMs: snap.sessionMs,
      lines,
      sections,
    };
  }

  // -------------------------------------------------------------- internals
  _record(category, ms, payload) {
    let s = this.stats.get(category);
    if (!s) {
      s = new CategoryStats(this.windowSize);
      this.stats.set(category, s);
    }
    s.record(ms);

    let classification = null;
    if (payload && payload.wgslHash) {
      classification = this._recordWgsl(payload.wgslHash, ms, payload);
    }

    this._emit(category, {
      ts: performance.now() - this._sessionStartMs,
      ms: round(ms),
      ...(payload || {}),
      ...(classification ? { classification } : {}),
    });
  }

  _recordWgsl(hash, ms, payload) {
    let h = this.wgslHistory.get(hash);
    const isFirst = !h;
    if (isFirst) {
      h = {
        count: 0,
        firstMs: ms,
        lastMs: ms,
        minMs: Infinity,
        maxMs: -Infinity,
        totalMs: 0,
        fields: new Set(),
        wgslChars: payload?.wgslChars || 0,
        classification: "unknown",
        classificationCounts: {},
      };
      this.wgslHistory.set(hash, h);
    }
    h.count += 1;
    h.lastMs = ms;
    h.totalMs += ms;
    if (ms < h.minMs) h.minMs = ms;
    if (ms > h.maxMs) h.maxMs = ms;
    if (payload?.field) h.fields.add(payload.field);
    if (payload?.wgslChars && !h.wgslChars) h.wgslChars = payload.wgslChars;

    const cls = this._classify(h, ms);
    h.classification = cls;
    h.classificationCounts[cls] = (h.classificationCounts[cls] || 0) + 1;
    return cls;
  }

  _classify(history, ms) {
    const fast = ms < this.fastThresholdMs;
    if (history.count === 1) {
      return fast ? "fast-first" : "cold";
    }
    if (fast) return "fast-repeat";
    // Repeat compile that took noticeably longer than the first — suspicious.
    if (ms > history.firstMs * 2 && ms > this.fastThresholdMs * 4) return "anomaly";
    return "repeat";
  }

  _emit(category, payload) {
    const eventName = `profile.${category}`;
    this.utomata._emitSystemEvent?.(eventName, payload, { source: "UtoProfiler" });
    // Broadcast bucket so subscribers can listen to all profile events.
    this.utomata._emitSystemEvent?.("profile.event", { category, ...payload }, {
      source: "UtoProfiler",
    });
  }

  _matchesFilter(category) {
    for (const pattern of this.categoryFilters) {
      if (pattern === "*") return true;
      if (pattern === category) return true;
      if (pattern.endsWith(".*") && category.startsWith(pattern.slice(0, -1))) return true;
    }
    return false;
  }

  _startSummaryTimer() {
    this._stopSummaryTimer();
    if (this.summaryIntervalMs <= 0) return;
    this._summaryTimer = setInterval(() => {
      if (!this.enabled) return;
      this.utomata._emitSystemEvent?.("profile.summary", this.snapshot(), {
        source: "UtoProfiler",
      });
    }, this.summaryIntervalMs);
  }

  _stopSummaryTimer() {
    if (this._summaryTimer) {
      clearInterval(this._summaryTimer);
      this._summaryTimer = null;
    }
  }
}


// -- no-op handle returned when probe is filtered or disabled -----------------
const NO_OP_HANDLE = Object.freeze({ end: () => 0 });


// -- formatting helpers -------------------------------------------------------
const COL_WIDTHS = [28, 6, 9, 9, 9, 9, 10];
const CACHE_COL_WIDTHS = [12, 5, 9, 9, 9, 13, 8];
const MEM_COL_WIDTHS = [20, 14, 11, 18, 5, 10];

function formatBytes(bytes) {
  if (bytes == null || !isFinite(bytes)) return "-";
  if (bytes >= 1024 * 1024 * 1024) return `${(bytes / (1024 * 1024 * 1024)).toFixed(2)}GB`;
  if (bytes >= 1024 * 1024) return `${(bytes / (1024 * 1024)).toFixed(1)}MB`;
  if (bytes >= 1024) return `${(bytes / 1024).toFixed(1)}KB`;
  return `${bytes}B`;
}

function formatMs(ms) {
  if (ms == null || !isFinite(ms)) return "-";
  if (ms >= 1000) return `${(ms / 1000).toFixed(2)}s`;
  if (ms >= 10) return `${ms.toFixed(0)}ms`;
  return `${ms.toFixed(2)}ms`;
}

function padCols(cells, widths) {
  return cells.map((c, i) => String(c).padEnd(widths[i] ?? 12)).join("");
}

const CLASS_HINTS = {
  "fast-first":
    "first time seen this session AND compiled quickly — strongly suggests browser-side disk cache (Dawn pipeline cache blob).",
  "fast-repeat":
    "previously compiled this session, served fast — in-session cache (expected).",
  cold:
    "first time seen this session and took real time — true Tint/driver compile.",
  repeat:
    "compiled before, took roughly similar time — cache may or may not be involved.",
  anomaly:
    "same WGSL compiled much slower than its first occurrence — possible cache eviction or driver pressure.",
};
