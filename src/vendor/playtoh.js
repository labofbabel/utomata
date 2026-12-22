/*
 * This Source Code Form is subject to the terms of the Mozilla Public
 * License, v. 2.0. If a copy of the MPL was not distributed with this
 * file, You can obtain one at https://mozilla.org/MPL/2.0/.
 *
 * Copyright (c) 2026 Lior Ben-Gai
 */

/**
 * playtoh — parametric 3D primitive meshes from six bounded numbers.
 *
 * A surface of revolution: a 2D cross-section (r, y) spun around the Y axis to
 * get spheres, cones, cylinders, tori, cubes, the Platonic-ish family,
 * antiprisms, and flat 2D shapes. Output is plain typed arrays for WebGPU,
 * WebGL, or three.js.
 *
 *   import { generate, presets } from "playtoh";
 *   const mesh = generate({ profile: 1, ratio: 0, segments: 48 }); // sphere
 *   // mesh.positions / normals / uvs : Float32Array
 *   // mesh.indices                   : Uint32Array
 *   // mesh.interleaved()             : single strided [p,n,uv] buffer + layout
 *
 * No dependencies.
 *
 * Vendored from https://github.com/labofbabel/playtoh (MPL-2.0, same author).
 */

const HALF_PI = Math.PI * 0.5;
const TWO_PI = Math.PI * 2;
const EPS = 1e-6;

// --- scalar helpers ---------------------------------------------------------
const lerp = (a, b, t) => a + (b - a) * t;
const clamp = (v, lo, hi) => (v < lo ? lo : v > hi ? hi : v);
const map = (v, a, b, c, d) => c + (d - c) * ((v - a) / (b - a));

// ---------------------------------------------------------------------------
// Cross-section model
// ---------------------------------------------------------------------------

const effectiveProfile = (profile) => (profile - 1) * 0.5;
const isTorusProfile = (profile) => effectiveProfile(profile) < -0.5;

// All 27 [top, mid, bottom] silhouettes over {0, 0.5, 1}, ordered as a
// Hamiltonian path so that: ratio = -1 -> [0,0,0] (empty), ratio = 0 ->
// [0,1,0] (sphere/diamond, dead-center), and every step changes one radius by
// 0.5 — except the very first (leaving the empty state), the lone parity jump.
function radiusPath() {
  return [
    [0, 0, 0], [0, 0, 1], [0, 0, 0.5], [0.5, 0, 0.5], [0.5, 0, 1],
    [0.5, 0.5, 1], [0.5, 1, 1], [1, 1, 1], [1, 1, 0.5], [1, 1, 0],
    [1, 0.5, 0], [0.5, 0.5, 0], [0, 0.5, 0], [0, 1, 0], [0.5, 1, 0],
    [0.5, 1, 0.5], [0, 1, 0.5], [0, 1, 1], [0, 0.5, 1], [0, 0.5, 0.5],
    [0.5, 0.5, 0.5], [1, 0.5, 0.5], [1, 0.5, 1], [1, 0, 1], [1, 0, 0.5],
    [1, 0, 0], [0.5, 0, 0],
  ];
}

function interpolatedState(path, x) {
  const i = Math.floor(x);
  const f = x - i;
  const a = path[i];
  const b = path[Math.min(i + 1, path.length - 1)];
  return [lerp(a[0], b[0], f), lerp(a[1], b[1], f), lerp(a[2], b[2], f)];
}

function radiiFromRatio(ratio) {
  const path = radiusPath();
  const x = map(ratio, -1, 1, 0, path.length - 1);
  const rr = interpolatedState(path, x);
  return { top: rr[0], mid: rr[1], bottom: rr[2] };
}

function anchorForHemisphere(hemi, poleR0, midR, profile, bias) {
  const p = effectiveProfile(profile);
  const y = hemi * (1 + 2 * p);
  let r = poleR0;
  if (p < -0.5) r = lerp(poleR0, midR, map(p, -0.5, -1, 0, 1));
  if (bias < 0) r = lerp(r, midR, -bias);
  return { y, r };
}

function profileSample(m, radii, profile, bias) {
  const hemi = m.hemi;
  const p = effectiveProfile(profile);
  const midR = radii.mid;
  const poleR0 = hemi > 0 ? radii.top : radii.bottom;

  const poleY = hemi * (1 + 2 * p);
  let poleR = poleR0;
  if (p < -0.5) poleR = lerp(poleR0, midR, map(p, -0.5, -1, 0, 1));
  if (bias < 0) poleR = lerp(poleR, midR, -bias);

  const theta = clamp(m.t, 0, 1) * HALF_PI;
  const r = lerp(midR, poleR, 1 - Math.cos(theta));

  if (bias >= 0) {
    const b = clamp(bias, 0, 0.999999);
    return { y: hemi * Math.abs(poleY) * (b + (1 - b) * Math.sin(theta)), r };
  }
  return { y: hemi * Math.abs(poleY) * Math.sin(theta), r };
}

function innerProfilePoint(m, radii, profile, bias) {
  const sourceMeta = { hemi: -m.hemi, t: m.t };
  const source = profileSample(sourceMeta, radii, profile, bias);
  const sourcePole = anchorForHemisphere(
    sourceMeta.hemi, sourceMeta.hemi > 0 ? radii.top : radii.bottom,
    radii.mid, profile, bias);
  const targetPole = anchorForHemisphere(
    m.hemi, m.hemi > 0 ? radii.top : radii.bottom,
    radii.mid, profile, bias);
  return {
    r: Math.max(0, targetPole.r + (sourcePole.r - source.r)),
    y: -source.y,
  };
}

function buildOuterRightBranch(radii, profile, bias, rings) {
  const n = Math.max(0, rings | 0);
  const branch = [];
  if (n === 0) {
    // no latitude bands: just the two poles (a single edge per side).
    // With bias<0 or a wide ratio the poles have r>0 -> minimal prism/cube.
    for (const hemi of [-1, 1]) {
      const m = { hemi, t: 1 };
      const p = profileSample(m, radii, profile, bias);
      branch.push({ r: p.r, y: p.y, meta: m });
    }
    return branch;
  }
  // bottom pole -> equator
  for (let i = n; i >= 0; i--) {
    const m = { hemi: -1, t: i / n };
    const p = profileSample(m, radii, profile, bias);
    branch.push({ r: p.r, y: p.y, meta: m });
  }
  // equator -> top pole
  for (let i = 0; i <= n; i++) {
    const m = { hemi: 1, t: i / n };
    const p = profileSample(m, radii, profile, bias);
    branch.push({ r: p.r, y: p.y, meta: m });
  }
  return branch;
}

/**
 * Build the revolved profile: an array of { r, y } points and a `closed` flag.
 * Non-torus -> open polyline (pole to pole). Torus -> closed loop (outer wall +
 * inner wall) that revolves into a tube.
 */
function buildProfile(opts) {
  const { profile, bias, rings } = opts;
  const radii = radiiFromRatio(opts.ratio);
  const outer = buildOuterRightBranch(radii, profile, bias, rings);

  let pts;
  let closed;
  if (isTorusProfile(profile)) {
    const inner = outer.map((o) =>
      innerProfilePoint(o.meta, radii, profile, bias));
    pts = outer.map((o) => ({ r: o.r, y: o.y })).concat(inner.reverse());
    closed = true;
  } else {
    pts = outer.map((o) => ({ r: o.r, y: o.y }));
    closed = false;
  }

  // Scale and drop near-coincident consecutive points. The epsilon matters:
  // bias≈1 squeezes a whole hemisphere of rings to within ~1e-6 of the pole,
  // and keeping those as distinct rings makes degenerate slivers + non-manifold
  // welds that defeat orientation. 1e-5 collapses them into one clean ring while
  // leaving any genuinely-distinct ring (even rings=64) untouched.
  const DEDUP = 1e-5;
  const s = opts.radius;
  const out = [];
  for (const p of pts) {
    const q = { r: p.r * s, y: p.y * s };
    const last = out[out.length - 1];
    if (last && Math.hypot(q.r - last.r, q.y - last.y) < DEDUP) continue;
    out.push(q);
  }
  if (closed && out.length > 1) {
    const a = out[0];
    const b = out[out.length - 1];
    if (Math.hypot(a.r - b.r, a.y - b.y) < DEDUP) out.pop();
  }
  return { pts: out, closed };
}

// ---------------------------------------------------------------------------
// Revolution mesher
// ---------------------------------------------------------------------------

function buildBaseMesh(profilePts, closed, segments, twist, phase) {
  // segments === 2 collapses the revolution into the XY plane -> the flat 2D
  // cross-section (rectangle / triangle / circle / trapezoid …).
  const S = Math.max(2, segments | 0);
  const positions = []; // flat x,y,z
  const uvs = [];       // flat u,v
  const tris = [];      // [a,b,c]

  const rows = closed ? profilePts.concat([profilePts[0]]) : profilePts;
  const M = rows.length;

  // Twist is measured in SEGMENT-STEPS: each successive ring is rotated by
  // `twist` segments relative to the previous one. So twist = 0.5 is always a
  // half-segment offset (-> antiprism) for ANY segment count, and integers
  // realign to a prism. (offset of ring i = twist · (2π/S) · i)
  const stepAngle = TWO_PI / S;
  let perStep = twist * stepAngle;
  if (closed) {
    // torus: the seam ring (row M-1) duplicates row 0, so the accumulated
    // offset around the loop must be a whole number of segments or the seam
    // won't meet its twin — snap the total, keeping the per-step uniform.
    const steps = M - 1;
    if (steps > 0) {
      const snappedTotal = Math.round(perStep * steps / stepAngle) * stepAngle;
      perStep = snappedTotal / steps;
    }
  }

  // emit one vertex, return its index
  const vert = (x, y, z, u, v) => {
    const idx = positions.length / 3;
    positions.push(x, y, z);
    uvs.push(u, v);
    return idx;
  };

  // per-row vertex index tables
  const rowIdx = new Array(M);
  const rowApex = new Array(M);
  for (let i = 0; i < M; i++) {
    const p = rows[i];
    const v = M > 1 ? i / (M - 1) : 0;
    if (p.r < EPS) {
      rowApex[i] = true;
      rowIdx[i] = [vert(0, p.y, 0, 0.5, v)];
    } else {
      rowApex[i] = false;
      const ring = new Array(S + 1); // duplicate seam vertex for clean UVs
      const off = perStep * i + phase; // ring i rotated by perStep per step (+ constant phase)
      for (let j = 0; j <= S; j++) {
        const a = (j / S) * TWO_PI + off;
        ring[j] = vert(p.r * Math.cos(a), p.y, p.r * Math.sin(a), j / S, v);
      }
      rowIdx[i] = ring;
    }
  }

  // stitch consecutive rows
  for (let i = 0; i < M - 1; i++) {
    const lo = rowIdx[i];
    const hi = rowIdx[i + 1];
    const loApex = rowApex[i];
    const hiApex = rowApex[i + 1];

    if (loApex && hiApex) continue; // degenerate band, skip
    if (loApex) {
      const a = lo[0];
      for (let j = 0; j < S; j++) tris.push([a, hi[j], hi[j + 1]]);
    } else if (hiApex) {
      const a = hi[0];
      for (let j = 0; j < S; j++) tris.push([lo[j + 1], lo[j], a]);
    } else {
      for (let j = 0; j < S; j++) {
        const a = lo[j], b = lo[j + 1], c = hi[j + 1], d = hi[j];
        tris.push([a, b, c], [a, c, d]);
      }
    }
  }

  // end caps for open profiles whose tips are rings (cylinders, cones, …).
  // skip when flat (S < 3): the cap fan would be a degenerate in-plane sliver.
  if (!closed && S >= 3) {
    addCap(rows[0], rowIdx[0], rowApex[0], S, true, vert, tris);
    addCap(rows[M - 1], rowIdx[M - 1], rowApex[M - 1], S, false, vert, tris);
  }

  return { positions, uvs, tris };
}

function addCap(row, ring, apex, S, isBottom, vert, tris) {
  if (apex || row.r < EPS) return; // already a point, nothing to cap
  const c = vert(0, row.y, 0, 0.5, 0.5);
  for (let j = 0; j < S; j++) {
    // winding flipped between the two caps so both face outward
    if (isBottom) tris.push([c, ring[j], ring[j + 1]]);
    else tris.push([c, ring[j + 1], ring[j]]);
  }
}

// ---------------------------------------------------------------------------
// Normals
// ---------------------------------------------------------------------------

function faceNormal(positions, a, b, c) {
  const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
  const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
  const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];
  const ux = bx - ax, uy = by - ay, uz = bz - az;
  const vx = cx - ax, vy = cy - ay, vz = cz - az;
  return [uy * vz - uz * vy, uz * vx - ux * vz, ux * vy - uy * vx];
}

// Orient the whole mesh: first make the winding CONSISTENT across shared edges
// (flood-fill — so caps, twisted antiprism bands, and the body all agree), then
// flip everything once so the consistent side faces outward (signed volume).
// Without the consistency pass, a single global flip can't fix a wrong subset
// (e.g. inward cap fans), which shows up as black faces under single-sided
// rendering (three.js) even though the viewer's double-sided shader hides it.
function orientMesh(positions, tris) {
  const F = tris.length;
  if (F === 0) return;

  // weld vertices by position -> canonical id (seam/cap verts are duplicated)
  const q = 1e5;
  const cidMap = new Map();
  const cidOf = (vi) => {
    const k = `${Math.round(positions[vi * 3] * q)},${Math.round(positions[vi * 3 + 1] * q)},${Math.round(positions[vi * 3 + 2] * q)}`;
    let id = cidMap.get(k);
    if (id === undefined) { id = cidMap.size; cidMap.set(k, id); }
    return id;
  };
  const cids = tris.map((t) => [cidOf(t[0]), cidOf(t[1]), cidOf(t[2])]);

  // undirected edge (by canonical id) -> faces touching it
  const ekey = (a, b) => (a < b ? a + "_" + b : b + "_" + a);
  const edgeFaces = new Map();
  for (let f = 0; f < F; f++) {
    for (let i = 0; i < 3; i++) {
      const key = ekey(cids[f][i], cids[f][(i + 1) % 3]);
      let l = edgeFaces.get(key);
      if (!l) edgeFaces.set(key, (l = []));
      l.push(f);
    }
  }

  // BFS: a neighbour across edge a->b must traverse it b->a; if it goes a->b
  // too, flip it. (Adjacency is flip-invariant; read orientation live.)
  const visited = new Uint8Array(F);
  for (let start = 0; start < F; start++) {
    if (visited[start]) continue;
    visited[start] = 1;
    const stack = [start];
    while (stack.length) {
      const f = stack.pop();
      for (let i = 0; i < 3; i++) {
        const a = cids[f][i], b = cids[f][(i + 1) % 3];
        const faces = edgeFaces.get(ekey(a, b));
        if (faces.length !== 2) continue; // boundary / non-manifold: don't cross
        const nf = faces[0] === f ? faces[1] : faces[0];
        if (visited[nf]) continue;
        const c = cids[nf];
        let same = false;
        for (let j = 0; j < 3; j++) {
          if (c[j] === a && c[(j + 1) % 3] === b) { same = true; break; }
        }
        if (same) {
          const t = tris[nf]; const tmp = t[1]; t[1] = t[2]; t[2] = tmp;
          const cm = c[1]; c[1] = c[2]; c[2] = cm;
        }
        visited[nf] = 1;
        stack.push(nf);
      }
    }
  }

  // now globally flip toward outward via signed volume
  let vol = 0;
  for (const [a, b, c] of tris) {
    const ax = positions[a * 3], ay = positions[a * 3 + 1], az = positions[a * 3 + 2];
    const bx = positions[b * 3], by = positions[b * 3 + 1], bz = positions[b * 3 + 2];
    const cx = positions[c * 3], cy = positions[c * 3 + 1], cz = positions[c * 3 + 2];
    vol += ax * (by * cz - bz * cy) - ay * (bx * cz - bz * cx) + az * (bx * cy - by * cx);
  }
  if (vol < 0) for (const t of tris) { const m = t[1]; t[1] = t[2]; t[2] = m; }
}

function smoothNormals(positions, tris) {
  const n = positions.length;
  const normals = new Float32Array(n);
  for (const [a, b, c] of tris) {
    const fn = faceNormal(positions, a, b, c); // area-weighted (un-normalized)
    for (const v of [a, b, c]) {
      normals[v * 3] += fn[0];
      normals[v * 3 + 1] += fn[1];
      normals[v * 3 + 2] += fn[2];
    }
  }
  // weld across coincident positions (seam + pole verts) so shading is
  // continuous despite duplicated UV-seam vertices
  const bucket = new Map();
  const key = (i) => {
    const q = 1e5;
    return `${Math.round(positions[i * 3] * q)},${Math.round(positions[i * 3 + 1] * q)},${Math.round(positions[i * 3 + 2] * q)}`;
  };
  const count = n / 3;
  for (let i = 0; i < count; i++) {
    const k = key(i);
    let g = bucket.get(k);
    if (!g) bucket.set(k, (g = []));
    g.push(i);
  }
  for (const group of bucket.values()) {
    if (group.length < 2) continue;
    // Cluster coincident verts by normal hemisphere before summing, so a UV
    // seam (near-parallel normals) welds smoothly, but the two sides of a flat
    // sheet (opposing normals, S===2) don't cancel to zero.
    const clusters = []; // { nx,ny,nz (representative), members[] }
    for (const i of group) {
      const x = normals[i * 3], y = normals[i * 3 + 1], z = normals[i * 3 + 2];
      let c = clusters.find((k) => k.nx * x + k.ny * y + k.nz * z > 0);
      if (!c) { c = { nx: x, ny: y, nz: z, members: [] }; clusters.push(c); }
      c.members.push(i);
    }
    for (const c of clusters) {
      let sx = 0, sy = 0, sz = 0;
      for (const i of c.members) { sx += normals[i * 3]; sy += normals[i * 3 + 1]; sz += normals[i * 3 + 2]; }
      for (const i of c.members) { normals[i * 3] = sx; normals[i * 3 + 1] = sy; normals[i * 3 + 2] = sz; }
    }
  }
  for (let i = 0; i < count; i++) {
    const x = normals[i * 3], y = normals[i * 3 + 1], z = normals[i * 3 + 2];
    const len = Math.hypot(x, y, z) || 1;
    normals[i * 3] = x / len; normals[i * 3 + 1] = y / len; normals[i * 3 + 2] = z / len;
  }
  return normals;
}

// Faceted: split every triangle into its own 3 vertices, each carrying the
// flat face normal. Still indexed (indices are just sequential).
function facetedMesh(basePos, baseUv, tris) {
  const positions = new Float32Array(tris.length * 9);
  const normals = new Float32Array(tris.length * 9);
  const uvs = new Float32Array(tris.length * 6);
  const indices = new Uint32Array(tris.length * 3);
  for (let f = 0; f < tris.length; f++) {
    const [a, b, c] = tris[f];
    const fn = faceNormal(basePos, a, b, c);
    const len = Math.hypot(fn[0], fn[1], fn[2]) || 1;
    const nx = fn[0] / len, ny = fn[1] / len, nz = fn[2] / len;
    const src = [a, b, c];
    for (let k = 0; k < 3; k++) {
      const vi = f * 3 + k;
      const s = src[k];
      positions[vi * 3] = basePos[s * 3];
      positions[vi * 3 + 1] = basePos[s * 3 + 1];
      positions[vi * 3 + 2] = basePos[s * 3 + 2];
      normals[vi * 3] = nx; normals[vi * 3 + 1] = ny; normals[vi * 3 + 2] = nz;
      uvs[vi * 2] = baseUv[s * 2]; uvs[vi * 2 + 1] = baseUv[s * 2 + 1];
      indices[vi] = vi;
    }
  }
  return { positions, normals, uvs, indices };
}

// ---------------------------------------------------------------------------
// Public API
// ---------------------------------------------------------------------------

/** Default parameters. Any subset can be overridden in `generate(opts)`. */
export const DEFAULTS = {
  profile: 1,        // -1 torus … 1 sphere
  bias: 0,           // -1 pole band … 1 equator band
  ratio: 0,          // -1 … 1 silhouette path (radiusPath)
  rings: 16,         // latitude subdivisions (0 = poles only)
  segments: 48,      // longitude subdivisions / n-gon base (2 = flat 2D)
  twist: 0,          // -1 … 1 per-ring rotation in segment-steps (0.5 = antiprism)
  radius: 1,         // target size (with normalizeScale, the max bounding extent)
  normals: "smooth", // "smooth" | "faceted"
  phaseAlign: false, // rotate S>2 rings by π/segments so n-gon faces sit square to the axes
  normalizeScale: true, // scale so the largest bounding dimension == radius (unit by default)
};

/** Named recipes — one source of truth for consumers (viewer, bridges, examples). */
export const presets = {
  sphere:      { profile: 1,    bias: 0,     ratio: 0,      rings: 8, segments: 32, normals: "faceted" },
  torus:       { profile: -0.35, bias: -0.5, ratio: 0, rings: 4, segments: 32, twist: 0, radius: 1, normals: "faceted" },
  cylinder:    { profile: 1, bias: 0, ratio: -0.462, rings: 0, segments: 32, twist: 0, radius: 1, normals: "faceted" },
  cone:        { profile: 1, bias: 0, ratio: 0.385, rings: 0, segments: 32, twist: 0, radius: 1, normals: "smooth" },
  cube:        { profile: 0.707, bias: 1,     ratio: -0.4615385, rings: 0,  segments: 4,  normals: "faceted" },
  octahedron:  { profile: 1,    bias: 0,     ratio: 0,      rings: 1,  segments: 4,  normals: "faceted" },
  hexprism:    { profile: 0.5, bias: 1, ratio: -0.462, rings: 2, segments: 6, twist: -0.5, radius: 1, normals: "faceted" },
  bipyramid:   { profile: 1,    bias: 0,     ratio: 0,      rings: 1,  segments: 3,  normals: "faceted" },
  antiprism:   { profile: 0.75, bias: 1, ratio: -0.462, rings: 0, segments: 4, twist: -0.5, radius: 1, normals: "faceted" },
  icosahedron: { profile: 1,    bias: 0.448, ratio: -0.016, rings: 1,  segments: 5,  twist: -0.5, normals: "faceted" },
  geosphere:   { profile: 1,    bias: 0,     ratio: 0,      rings: 2,  segments: 6,  twist: -0.5, normals: "faceted" },
  square:      { profile: 1,    bias: 0,     ratio: -0.4615385, rings: 0,  segments: 2,  normals: "faceted" },
  disk:        { profile: 1,    bias: 0,     ratio: 0,      rings: 32, segments: 2,  normals: "faceted" },
  triangle:    { profile: 1,    bias: 0,     ratio: 0.3846154,  rings: 8,  segments: 2,  normals: "faceted" },
  pinecone:    { profile: 1, bias: 0, ratio: -0.077, rings: 8, segments: 8, twist: -0.5, radius: 1, normals: "faceted" },
};

// Uniformly scale positions so the largest bounding-box dimension equals
// `target`. Normals are unaffected by uniform scaling, so they're left alone.
function normalizeExtent(positions, target) {
  const n = positions.length;
  if (n === 0) return;
  let mnx = Infinity, mny = Infinity, mnz = Infinity;
  let mxx = -Infinity, mxy = -Infinity, mxz = -Infinity;
  for (let i = 0; i < n; i += 3) {
    const x = positions[i], y = positions[i + 1], z = positions[i + 2];
    if (x < mnx) mnx = x; if (x > mxx) mxx = x;
    if (y < mny) mny = y; if (y > mxy) mxy = y;
    if (z < mnz) mnz = z; if (z > mxz) mxz = z;
  }
  const e = Math.max(mxx - mnx, mxy - mny, mxz - mnz);
  if (e < 1e-9) return;
  const s = target / e;
  for (let i = 0; i < n; i++) positions[i] *= s;
}

function makeResult(positions, normals, uvs, indices) {
  return {
    positions, normals, uvs, indices,
    vertexCount: positions.length / 3,
    indexCount: indices.length,
    // interleaved [px,py,pz, nx,ny,nz, u,v] per vertex, 32-byte stride
    interleaved() {
      const count = positions.length / 3;
      const data = new Float32Array(count * 8);
      for (let i = 0; i < count; i++) {
        data[i * 8] = positions[i * 3];
        data[i * 8 + 1] = positions[i * 3 + 1];
        data[i * 8 + 2] = positions[i * 3 + 2];
        data[i * 8 + 3] = normals[i * 3];
        data[i * 8 + 4] = normals[i * 3 + 1];
        data[i * 8 + 5] = normals[i * 3 + 2];
        data[i * 8 + 6] = uvs[i * 2];
        data[i * 8 + 7] = uvs[i * 2 + 1];
      }
      return {
        data,
        stride: 32,
        attributes: {
          position: { offset: 0, format: "float32x3" },
          normal: { offset: 12, format: "float32x3" },
          uv: { offset: 24, format: "float32x2" },
        },
        indices,
      };
    },
  };
}

/**
 * Generate a primitive mesh.
 * @param {Partial<typeof DEFAULTS>} options
 * @returns {{ positions: Float32Array, normals: Float32Array, uvs: Float32Array,
 *            indices: Uint32Array, vertexCount: number, indexCount: number,
 *            interleaved: () => object }}
 */
export function generate(options) {
  const opts = Object.assign({}, DEFAULTS, options);
  // phaseAlign offsets real revolved n-gons by half a segment so their faces
  // (not their vertices) sit square to the axes — an axis-aligned cube, etc.
  // segments:2 is the flat 2D collapse path, not a real revolution ring;
  // rotating it would move the flat shape from XY into YZ.
  const segmentCount = Math.max(2, opts.segments | 0);
  const phase = opts.phaseAlign && segmentCount > 2 ? Math.PI / segmentCount : 0;
  const { pts, closed } = buildProfile(opts);
  const { positions, uvs, tris } = buildBaseMesh(pts, closed, opts.segments, opts.twist, phase);
  orientMesh(positions, tris);

  if (opts.normals === "faceted") {
    const m = facetedMesh(positions, uvs, tris);
    if (opts.normalizeScale) normalizeExtent(m.positions, opts.radius);
    return makeResult(m.positions, m.normals, m.uvs, m.indices);
  }

  const normals = smoothNormals(positions, tris);
  const indices = new Uint32Array(tris.length * 3);
  for (let f = 0; f < tris.length; f++) {
    indices[f * 3] = tris[f][0];
    indices[f * 3 + 1] = tris[f][1];
    indices[f * 3 + 2] = tris[f][2];
  }
  const pos = new Float32Array(positions);
  if (opts.normalizeScale) normalizeExtent(pos, opts.radius);
  return makeResult(pos, normals, new Float32Array(uvs), indices);
}

/** The raw 2D cross-section (for debugging / 2D rendering). */
export function crossSection(options) {
  const opts = Object.assign({}, DEFAULTS, options);
  return buildProfile(opts);
}

export default { generate, crossSection, presets, DEFAULTS };
