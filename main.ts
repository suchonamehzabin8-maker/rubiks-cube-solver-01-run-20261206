// Rubik's Cube solver: two-phase search with deterministic node budgets.
//
// Strategy (time safety first):
//   1. Every cube is solved quickly with a plain first-solution two-phase
//      pass and the solutions are written out, so a valid solution always
//      exists before any improvement work starts.
//   2. A fixed, deterministic node budget (never the wall clock) is then
//      spent improving solutions. Per view (three subgroup axes UD/RL/FB,
//      each also on the inverse cube), one phase-1 traversal to depth 12
//      collects subgroup-entry candidates; each batch of candidates gets
//      optimal phase-2 solves, and after the traversal the candidates get
//      full-move IDA* tail solves (which may leave the subgroup) under the
//      tightened incumbent bound. A window-shortening pass and a depth-14
//      tail pass run afterwards. The best valid solution found so far is
//      always kept, so exhausting the budget can only leave a slightly
//      longer solution, never an unsolved cube.
//   3. Every candidate solution is replay-verified on the cubie model before
//      it is accepted; a failed verification falls back to the fast-pass
//      result.
//
// Search strength comes from exact tables generated at startup: a depth-7
// exact phase-1 distance table (13.2M coordinate triples) driving the
// traversal pruning, pattern databases (corner permutation, two 6-edge
// subsets, 5 corners with orientation) for the IDA* heuristic, and an exact
// table of all states within 6 moves of solved for tail finishes.
//
// The cubie conventions (corner/edge numbering, facelet order, 18 HTM moves)
// follow the competition kit's cube definition. Coordinates and tables are
// generated at startup into typed arrays; the hot search loops are
// allocation-free (candidates live in a flat reusable pool).
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const FACES = 'URFDLB';

// ---------------------------------------------------------------------------
// Cubie model. Corners: URF UFL ULB UBR DFR DLF DBL DRB (0..7).
// Edges: UR UF UL UB DR DF DL DB FR FL BL BR (0..11).
// A move number m is face * 3 + power (power 0 = quarter, 1 = half, 2 = prime).
// ---------------------------------------------------------------------------

const fidx = (face, n) => 9 * FACES.indexOf(face) + n - 1;
const CORNER_FACELET = [
  [fidx('U', 9), fidx('R', 1), fidx('F', 3)], [fidx('U', 7), fidx('F', 1), fidx('L', 3)],
  [fidx('U', 1), fidx('L', 1), fidx('B', 3)], [fidx('U', 3), fidx('B', 1), fidx('R', 3)],
  [fidx('D', 3), fidx('F', 9), fidx('R', 7)], [fidx('D', 1), fidx('L', 9), fidx('F', 7)],
  [fidx('D', 7), fidx('B', 9), fidx('L', 7)], [fidx('D', 9), fidx('R', 9), fidx('B', 7)],
];
const EDGE_FACELET = [
  [fidx('U', 6), fidx('R', 2)], [fidx('U', 8), fidx('F', 2)], [fidx('U', 4), fidx('L', 2)], [fidx('U', 2), fidx('B', 2)],
  [fidx('D', 6), fidx('R', 8)], [fidx('D', 2), fidx('F', 8)], [fidx('D', 4), fidx('L', 8)], [fidx('D', 8), fidx('B', 8)],
  [fidx('F', 6), fidx('R', 4)], [fidx('F', 4), fidx('L', 6)], [fidx('B', 6), fidx('L', 4)], [fidx('B', 4), fidx('R', 6)],
];
const CORNER_COLOR = ['URF', 'UFL', 'ULB', 'UBR', 'DFR', 'DLF', 'DBL', 'DRB'];
const EDGE_COLOR = ['UR', 'UF', 'UL', 'UB', 'DR', 'DF', 'DL', 'DB', 'FR', 'FL', 'BL', 'BR'];

// The six clockwise face turns as cubie permutations/orientation deltas (U R F D L B).
const BASIC = [
  { cp: [3, 0, 1, 2, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [3, 0, 1, 2, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [4, 1, 2, 0, 7, 5, 6, 3], co: [2, 0, 0, 1, 1, 0, 0, 2], ep: [8, 1, 2, 3, 11, 5, 6, 7, 4, 9, 10, 0], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [1, 5, 2, 3, 0, 4, 6, 7], co: [1, 2, 0, 0, 2, 1, 0, 0], ep: [0, 9, 2, 3, 4, 8, 6, 7, 1, 5, 10, 11], eo: [0, 1, 0, 0, 0, 1, 0, 0, 1, 1, 0, 0] },
  { cp: [0, 1, 2, 3, 5, 6, 7, 4], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 5, 6, 7, 4, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 2, 6, 3, 4, 1, 5, 7], co: [0, 1, 2, 0, 0, 2, 1, 0], ep: [0, 1, 10, 3, 4, 5, 9, 7, 8, 2, 6, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] },
  { cp: [0, 1, 3, 7, 4, 5, 2, 6], co: [0, 0, 1, 2, 0, 0, 2, 1], ep: [0, 1, 2, 11, 4, 5, 6, 10, 8, 9, 3, 7], eo: [0, 0, 0, 1, 0, 0, 0, 1, 0, 0, 1, 1] },
];

function identityCubie() {
  return { cp: [0, 1, 2, 3, 4, 5, 6, 7], co: [0, 0, 0, 0, 0, 0, 0, 0], ep: [0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11], eo: [0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0] };
}

// Cubie product a * b: the state reached by applying turn b to state a.
function multiplyCubie(a, b) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let to = 0; to < 8; to++) {
    const from = b.cp[to];
    cp[to] = a.cp[from];
    co[to] = (a.co[from] + b.co[to]) % 3;
  }
  for (let to = 0; to < 12; to++) {
    const from = b.ep[to];
    ep[to] = a.ep[from];
    eo[to] = (a.eo[from] + b.eo[to]) % 2;
  }
  return { cp, co, ep, eo };
}

// All 18 HTM moves as cubies.
const MOVES = [];
for (let face = 0; face < 6; face++) {
  let m = identityCubie();
  for (let power = 0; power < 3; power++) {
    m = multiplyCubie(m, BASIC[face]);
    MOVES.push(m);
  }
}

function applyMoves(cubie, moves) {
  let c = cubie;
  for (let i = 0; i < moves.length; i++) c = multiplyCubie(c, MOVES[moves[i]]);
  return c;
}

function isSolvedCubie(c) {
  for (let i = 0; i < 8; i++) if (c.cp[i] !== i || c.co[i] !== 0) return false;
  for (let i = 0; i < 12; i++) if (c.ep[i] !== i || c.eo[i] !== 0) return false;
  return true;
}

function inverseCubie(c) {
  const cp = new Array(8);
  const co = new Array(8);
  const ep = new Array(12);
  const eo = new Array(12);
  for (let i = 0; i < 8; i++) cp[c.cp[i]] = i;
  for (let to = 0; to < 8; to++) co[to] = (3 - c.co[cp[to]]) % 3;
  for (let i = 0; i < 12; i++) ep[c.ep[i]] = i;
  for (let to = 0; to < 12; to++) eo[to] = c.eo[ep[to]];
  return { cp, co, ep, eo };
}

function cubieToFacelets(c) {
  const out = new Array(54);
  for (let i = 0; i < 6; i++) out[9 * i + 4] = FACES[i];
  for (let i = 0; i < 8; i++) {
    for (let n = 0; n < 3; n++) out[CORNER_FACELET[i][(n + c.co[i]) % 3]] = CORNER_COLOR[c.cp[i]][n];
  }
  for (let i = 0; i < 12; i++) {
    for (let n = 0; n < 2; n++) out[EDGE_FACELET[i][(n + c.eo[i]) % 2]] = EDGE_COLOR[c.ep[i]][n];
  }
  return out.join('');
}

function cubieFromFacelets(s) {
  if (typeof s !== 'string' || !/^[URFDLB]{54}$/.test(s)) return null;
  for (let i = 0; i < 6; i++) if (s[9 * i + 4] !== FACES[i]) return null;
  const c = identityCubie();
  const seenC = new Set();
  for (let i = 0; i < 8; i++) {
    let ori = 0;
    while (ori < 3 && s[CORNER_FACELET[i][ori]] !== 'U' && s[CORNER_FACELET[i][ori]] !== 'D') ori++;
    if (ori === 3) return null;
    const a = s[CORNER_FACELET[i][ori]];
    const b = s[CORNER_FACELET[i][(ori + 1) % 3]];
    const d = s[CORNER_FACELET[i][(ori + 2) % 3]];
    let j = -1;
    for (let k = 0; k < 8; k++) {
      if (CORNER_COLOR[k][0] === a && CORNER_COLOR[k][1] === b && CORNER_COLOR[k][2] === d) { j = k; break; }
    }
    if (j < 0 || seenC.has(j)) return null;
    seenC.add(j);
    c.cp[i] = j;
    c.co[i] = ori;
  }
  const seenE = new Set();
  for (let i = 0; i < 12; i++) {
    const a = s[EDGE_FACELET[i][0]];
    const b = s[EDGE_FACELET[i][1]];
    let j = -1;
    let o = 0;
    for (let k = 0; k < 12; k++) {
      if (EDGE_COLOR[k][0] === a && EDGE_COLOR[k][1] === b) { j = k; o = 0; break; }
    }
    if (j < 0) {
      for (let k = 0; k < 12; k++) {
        if (EDGE_COLOR[k][0] === b && EDGE_COLOR[k][1] === a) { j = k; o = 1; break; }
      }
    }
    if (j < 0 || seenE.has(j)) return null;
    seenE.add(j);
    c.ep[i] = j;
    c.eo[i] = o;
  }
  if (cubieToFacelets(c) !== s) return null;
  return c;
}

const moveName = (m) => FACES[(m / 3) | 0] + ['', '2', "'"][m % 3];
const invertMove = (m) => ((m / 3) | 0) * 3 + (m % 3 === 1 ? 1 : 2 - (m % 3));

// Merge adjacent same-face moves (and same-face moves separated only by a
// commuting opposite-face move). Only ever shortens the sequence.
function shortcutMoves(moves) {
  let seq = moves.slice();
  let changed = true;
  while (changed) {
    changed = false;
    for (let i = 0; i < seq.length && !changed; i++) {
      const fi = (seq[i] / 3) | 0;
      for (let j = i + 1; j < seq.length; j++) {
        const fj = (seq[j] / 3) | 0;
        if (fj === fi) {
          const total = ((seq[i] % 3) + 1 + (seq[j] % 3) + 1) % 4;
          const next = seq.slice(0, i).concat(seq.slice(i + 1, j), seq.slice(j + 1));
          if (total !== 0) next.splice(i, 0, fi * 3 + total - 1);
          seq = next;
          changed = true;
          break;
        }
        if (fj % 3 !== fi % 3) break; // a non-commuting move in between: stop
      }
    }
  }
  return seq;
}

// ---------------------------------------------------------------------------
// Coordinates.
// Phase 1: twist (3^7), flip (2^11), slice (C(12,4)) — distance to the
// subgroup <U,D,R2,F2,L2,B2>. Phase 2: corner perm (8!), UD-edge perm (8!),
// slice-edge perm (4!).
// ---------------------------------------------------------------------------

const FACT = [1, 1, 2, 6, 24, 120, 720, 5040, 40320, 362880, 3628800, 39916800, 479001600];
const BINOM = [];
for (let n = 0; n <= 12; n++) {
  BINOM.push(new Array(13).fill(0));
  BINOM[n][0] = 1;
  for (let k = 1; k <= n; k++) BINOM[n][k] = (n === k) ? 1 : BINOM[n - 1][k - 1] + BINOM[n - 1][k];
}
const binom = (n, k) => (k < 0 || k > n || n < 0) ? 0 : BINOM[n][k];

const POPCOUNT8 = new Uint8Array(256);
for (let i = 1; i < 256; i++) POPCOUNT8[i] = POPCOUNT8[i >> 1] + (i & 1);

function permRank(arr, n) {
  let mask = (1 << n) - 1;
  let rank = 0;
  for (let i = 0; i < n; i++) {
    const v = arr[i];
    rank += POPCOUNT8[mask & ((1 << v) - 1)] * FACT[n - 1 - i];
    mask &= ~(1 << v);
  }
  return rank;
}

function permUnrank(rank, n, out) {
  const avail = [];
  for (let i = 0; i < n; i++) avail.push(i);
  for (let i = 0; i < n; i++) {
    const f = FACT[n - 1 - i];
    const d = (rank / f) | 0;
    rank -= d * f;
    out[i] = avail[d];
    avail.splice(d, 1);
  }
}

const twistOf = (co) => {
  let t = 0;
  for (let i = 0; i < 7; i++) t = t * 3 + co[i];
  return t;
};
function twistToCo(t, co) {
  let sum = 0;
  for (let i = 6; i >= 0; i--) {
    co[i] = t % 3;
    sum += co[i];
    t = (t / 3) | 0;
  }
  co[7] = (3 - (sum % 3)) % 3;
}

const flipOf = (eo) => {
  let f = 0;
  for (let i = 0; i < 11; i++) f = f * 2 + eo[i];
  return f;
};
function flipToEo(f, eo) {
  let sum = 0;
  for (let i = 10; i >= 0; i--) {
    eo[i] = f & 1;
    sum += eo[i];
    f >>= 1;
  }
  eo[11] = sum & 1;
}

const SLICE_SOLVED = 494;
function sliceOf(ep) {
  const p = [0, 0, 0, 0];
  let k = 0;
  for (let i = 0; i < 12; i++) if (ep[i] >= 8) p[k++] = i;
  return binom(p[3], 4) + binom(p[2], 3) + binom(p[1], 2) + binom(p[0], 1);
}
function sliceToEp(s, ep) {
  const p = [0, 0, 0, 0];
  let rank = s;
  for (let k = 4; k >= 1; k--) {
    let pos = k - 1;
    while (binom(pos + 1, k) <= rank) pos++;
    p[k - 1] = pos;
    rank -= binom(pos, k);
  }
  let ud = 0;
  let sl = 8;
  let pi = 0;
  for (let i = 0; i < 12; i++) {
    if (pi < 4 && p[pi] === i) { ep[i] = sl++; pi++; } else ep[i] = ud++;
  }
}

// Phase-2 moves: U U2 U' D D2 D' R2 F2 L2 B2.
const P2MOVES = [0, 1, 2, 9, 10, 11, 4, 7, 13, 16];

// Move tables (flat typed arrays).
const twistMove = new Uint16Array(2187 * 18);
const flipMove = new Uint16Array(2048 * 18);
const sliceMove = new Uint16Array(495 * 18);
const cornerMove2 = new Uint16Array(40320 * 10);
const edgeMove2 = new Uint16Array(40320 * 10);
const slicePermMove2 = new Uint16Array(24 * 10);

// Pruning tables (exact BFS distances in the projected coordinate graphs).
const twistSlicePrune = new Uint8Array(2187 * 495);
const flipSlicePrune = new Uint8Array(2048 * 495);
const cornerSlicePrune = new Uint8Array(40320 * 24);
const edgeSlicePrune = new Uint8Array(40320 * 24);

function buildMoveTables() {
  const co = new Array(8);
  const eo = new Array(12);
  const ep = new Array(12);
  const cp = new Array(8);
  const tmp8 = new Array(8);
  const tmp4 = new Array(4);
  for (let t = 0; t < 2187; t++) {
    twistToCo(t, co);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) tmp8[to] = (co[mv.cp[to]] + mv.co[to]) % 3;
      twistMove[t * 18 + m] = twistOf(tmp8);
    }
  }
  for (let f = 0; f < 2048; f++) {
    flipToEo(f, eo);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 12; to++) ep[to] = (eo[mv.ep[to]] + mv.eo[to]) % 2;
      flipMove[f * 18 + m] = flipOf(ep);
    }
  }
  for (let s = 0; s < 495; s++) {
    sliceToEp(s, ep);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      const ne = new Array(12);
      for (let to = 0; to < 12; to++) ne[to] = ep[mv.ep[to]];
      sliceMove[s * 18 + m] = sliceOf(ne);
    }
  }
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, cp);
    for (let pm = 0; pm < 10; pm++) {
      const mv = MOVES[P2MOVES[pm]];
      for (let to = 0; to < 8; to++) tmp8[to] = cp[mv.cp[to]];
      cornerMove2[c * 10 + pm] = permRank(tmp8, 8);
    }
  }
  for (let e = 0; e < 40320; e++) {
    permUnrank(e, 8, tmp8);
    for (let i = 0; i < 8; i++) ep[i] = tmp8[i];
    for (let i = 8; i < 12; i++) ep[i] = i;
    for (let pm = 0; pm < 10; pm++) {
      const mv = MOVES[P2MOVES[pm]];
      for (let to = 0; to < 8; to++) tmp8[to] = ep[mv.ep[to]];
      edgeMove2[e * 10 + pm] = permRank(tmp8, 8);
    }
  }
  for (let s = 0; s < 24; s++) {
    permUnrank(s, 4, tmp4);
    for (let i = 0; i < 8; i++) ep[i] = i;
    for (let i = 0; i < 4; i++) ep[8 + i] = 8 + tmp4[i];
    for (let pm = 0; pm < 10; pm++) {
      const mv = MOVES[P2MOVES[pm]];
      for (let to = 0; to < 4; to++) tmp4[to] = ep[mv.ep[8 + to]] - 8;
      slicePermMove2[s * 10 + pm] = permRank(tmp4, 4);
    }
  }
}

function buildPruningTables() {
  // twist x slice
  twistSlicePrune.fill(255);
  {
    const q = new Int32Array(2187 * 495);
    let head = 0;
    let tail = 0;
    twistSlicePrune[SLICE_SOLVED] = 0;
    q[tail++] = SLICE_SOLVED;
    while (head < tail) {
      const idx = q[head++];
      const d = twistSlicePrune[idx] + 1;
      const twist = (idx / 495) | 0;
      const slice = idx - twist * 495;
      const tBase = twist * 18;
      const sBase = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = twistMove[tBase + m] * 495 + sliceMove[sBase + m];
        if (twistSlicePrune[nidx] === 255) {
          twistSlicePrune[nidx] = d;
          q[tail++] = nidx;
        }
      }
    }
  }
  // flip x slice
  flipSlicePrune.fill(255);
  {
    const q = new Int32Array(2048 * 495);
    let head = 0;
    let tail = 0;
    flipSlicePrune[SLICE_SOLVED] = 0;
    q[tail++] = SLICE_SOLVED;
    while (head < tail) {
      const idx = q[head++];
      const d = flipSlicePrune[idx] + 1;
      const flip = (idx / 495) | 0;
      const slice = idx - flip * 495;
      const fBase = flip * 18;
      const sBase = slice * 18;
      for (let m = 0; m < 18; m++) {
        const nidx = flipMove[fBase + m] * 495 + sliceMove[sBase + m];
        if (flipSlicePrune[nidx] === 255) {
          flipSlicePrune[nidx] = d;
          q[tail++] = nidx;
        }
      }
    }
  }
  // corner perm x slice perm
  cornerSlicePrune.fill(255);
  {
    const q = new Int32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    cornerSlicePrune[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const idx = q[head++];
      const d = cornerSlicePrune[idx] + 1;
      const c = (idx / 24) | 0;
      const s = idx - c * 24;
      const cBase = c * 10;
      const sBase = s * 10;
      for (let pm = 0; pm < 10; pm++) {
        const nidx = cornerMove2[cBase + pm] * 24 + slicePermMove2[sBase + pm];
        if (cornerSlicePrune[nidx] === 255) {
          cornerSlicePrune[nidx] = d;
          q[tail++] = nidx;
        }
      }
    }
  }
  // UD edge perm x slice perm
  edgeSlicePrune.fill(255);
  {
    const q = new Int32Array(40320 * 24);
    let head = 0;
    let tail = 0;
    edgeSlicePrune[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const idx = q[head++];
      const d = edgeSlicePrune[idx] + 1;
      const e = (idx / 24) | 0;
      const s = idx - e * 24;
      const eBase = e * 10;
      const sBase = s * 10;
      for (let pm = 0; pm < 10; pm++) {
        const nidx = edgeMove2[eBase + pm] * 24 + slicePermMove2[sBase + pm];
        if (edgeSlicePrune[nidx] === 255) {
          edgeSlicePrune[nidx] = d;
          q[tail++] = nidx;
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Extra pattern databases for the near-optimal IDA* search. All are exact BFS
// distances in projections of the full 18-move cube graph, hence admissible
// lower bounds on the true solving distance:
//   - corner permutation (8!), in each of the three axis frames;
//   - positions of two disjoint 6-edge subsets (P(12,6) each);
//   - positions + orientations of 5 tracked corners (P(8,5) * 3^5).
// ---------------------------------------------------------------------------

const cornerPermMove18 = new Uint16Array(40320 * 18);
const cornerPermDist = new Uint8Array(40320);
const EDGE6_SIZE = 665280;
const edge6Move6 = new Int32Array(EDGE6_SIZE * 6);

// Edge-6 transition for any of the 18 moves, composed from the 6 stored
// quarter-turn transitions (keeps the table at a third of the size).
function edge6Next(r, m) {
  const f = (m / 3) | 0;
  r = edge6Move6[r * 6 + f];
  if (m % 3 >= 1) r = edge6Move6[r * 6 + f];
  if (m % 3 === 2) r = edge6Move6[r * 6 + f];
  return r;
}
const edge6DistA = new Uint8Array(EDGE6_SIZE);
const edge6DistB = new Uint8Array(EDGE6_SIZE);
const EDGE6_GOAL_B = 366288;
const CORNER5_SIZE = 6720 * 243;
const corner5PosTrans = new Int32Array(6720 * 18);
const corner5OrientAdd = new Int32Array(243 * 243);
const corner5PosRankOf = new Uint16Array(6720 * 243);
const corner5OrientOf = new Uint8Array(6720 * 243);
const corner5TransRank = new Uint16Array(6720 * 18);
const corner5TransDelta = new Uint8Array(6720 * 18);
const corner5Dist = new Uint8Array(CORNER5_SIZE);

function corner5Next(c5, m) {
  const idx = corner5PosRankOf[c5] * 18 + m;
  return corner5TransRank[idx] * 243 + corner5OrientAdd[corner5OrientOf[c5] * 243 + corner5TransDelta[idx]];
}
const TRACKED_CORNERS = [0, 1, 2, 3, 4];

const POPCOUNT = new Uint8Array(4096);
for (let i = 1; i < 4096; i++) POPCOUNT[i] = POPCOUNT[i >> 1] + (i & 1);

function partialPermRank(positions, universe, k) {
  let mask = (1 << universe) - 1;
  let rank = 0;
  for (let i = 0; i < k; i++) {
    const p = positions[i];
    const idx = POPCOUNT[mask & ((1 << p) - 1)];
    rank = rank * (universe - i) + idx;
    mask &= ~(1 << p);
  }
  return rank;
}

function partialPermUnrank(rank, universe, k, out) {
  let mask = (1 << universe) - 1;
  for (let i = 0; i < k; i++) {
    const block = FACT[universe - 1 - i] / FACT[universe - k];
    let idx = (rank / block) | 0;
    rank -= idx * block;
    let p = 0;
    while (true) {
      if (mask & (1 << p)) {
        if (idx === 0) break;
        idx--;
      }
      p++;
    }
    out[i] = p;
    mask &= ~(1 << p);
  }
}

const posOfTmp = new Int32Array(12);
function edge6RankOf(ep, tracked) {
  for (let i = 0; i < 12; i++) posOfTmp[ep[i]] = i;
  const pos = [posOfTmp[tracked[0]], posOfTmp[tracked[1]], posOfTmp[tracked[2]], posOfTmp[tracked[3]], posOfTmp[tracked[4]], posOfTmp[tracked[5]]];
  return partialPermRank(pos, 12, 6);
}

function corner5RankOf(cp, co) {
  for (let i = 0; i < 8; i++) posOfTmp[cp[i]] = i;
  let mask = 255;
  let rank = 0;
  let orient = 0;
  for (let i = 0; i < 5; i++) {
    const p = posOfTmp[TRACKED_CORNERS[i]];
    rank = rank * (8 - i) + POPCOUNT[mask & ((1 << p) - 1)];
    mask &= ~(1 << p);
    orient = orient * 3 + co[p];
  }
  return rank * 243 + orient;
}

function buildPatternTables() {
  const cp = new Array(8);
  const tmp8 = new Array(8);
  for (let c = 0; c < 40320; c++) {
    permUnrank(c, 8, cp);
    for (let m = 0; m < 18; m++) {
      const mv = MOVES[m];
      for (let to = 0; to < 8; to++) tmp8[to] = cp[mv.cp[to]];
      cornerPermMove18[c * 18 + m] = permRank(tmp8, 8);
    }
  }
  cornerPermDist.fill(255);
  {
    const q = new Int32Array(40320);
    let head = 0;
    let tail = 0;
    cornerPermDist[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const c = q[head++];
      const d = cornerPermDist[c] + 1;
      for (let m = 0; m < 18; m++) {
        const nc = cornerPermMove18[c * 18 + m];
        if (cornerPermDist[nc] === 255) { cornerPermDist[nc] = d; q[tail++] = nc; }
      }
    }
  }
  // Edge-6 position table: a move permutes edge positions; the new position
  // of a tracked edge depends only on its old position.
  {
    const pos = [0, 0, 0, 0, 0, 0];
    const invPosAll = [];
    for (let f = 0; f < 6; f++) {
      const invPos = new Array(12);
      for (let to = 0; to < 12; to++) invPos[MOVES[f * 3].ep[to]] = to;
      invPosAll.push(invPos);
    }
    for (let r = 0; r < EDGE6_SIZE; r++) {
      partialPermUnrank(r, 12, 6, pos);
      for (let m = 0; m < 6; m++) {
        const invPos = invPosAll[m];
        let mask = 4095;
        let rank = 0;
        for (let i = 0; i < 6; i++) {
          const p = invPos[pos[i]];
          rank = rank * (12 - i) + POPCOUNT[mask & ((1 << p) - 1)];
          mask &= ~(1 << p);
        }
        edge6Move6[r * 6 + m] = rank;
      }
    }
    for (const [dist, goal] of [[edge6DistA, 0], [edge6DistB, EDGE6_GOAL_B]]) {
      dist.fill(255);
      const q = new Int32Array(EDGE6_SIZE);
      let head = 0;
      let tail = 0;
      dist[goal] = 0;
      q[tail++] = goal;
      while (head < tail) {
        const c = q[head++];
        const d = dist[c] + 1;
        for (let m = 0; m < 18; m++) {
          const nc = edge6Next(c, m);
          if (dist[nc] === 255) { dist[nc] = d; q[tail++] = nc; }
        }
      }
    }
  }
  // Corner-5 table (positions + orientations of 5 tracked corners), built
  // in factored form: a position transition (new position rank plus the
  // per-corner orientation deltas packed base-3) and a digitwise mod-3
  // orientation-addition table.
  {
    const pos = [0, 0, 0, 0, 0];
    const invPosAll = [];
    for (let m = 0; m < 18; m++) {
      const invPos = new Array(8);
      for (let to = 0; to < 8; to++) invPos[MOVES[m].cp[to]] = to;
      invPosAll.push(invPos);
    }
    const posTrans = corner5PosTrans;
    for (let pr = 0; pr < 6720; pr++) {
      partialPermUnrank(pr, 8, 5, pos);
      for (let m = 0; m < 18; m++) {
        const invPos = invPosAll[m];
        const mv = MOVES[m];
        let mask = 255;
        let rank = 0;
        let delta = 0;
        for (let i = 0; i < 5; i++) {
          const p = invPos[pos[i]];
          rank = rank * (8 - i) + POPCOUNT8[mask & ((1 << p) - 1)];
          mask &= ~(1 << p);
          delta = delta * 3 + mv.co[p];
        }
        posTrans[pr * 18 + m] = rank * 243 + delta;
      }
    }
    const orientAdd = corner5OrientAdd;
    for (let a = 0; a < 243; a++) {
      const da = [0, 0, 0, 0, 0];
      let x = a;
      for (let i = 4; i >= 0; i--) { da[i] = x % 3; x = (x / 3) | 0; }
      for (let b = 0; b < 243; b++) {
        const db = [0, 0, 0, 0, 0];
        let y = b;
        for (let i = 4; i >= 0; i--) { db[i] = y % 3; y = (y / 3) | 0; }
        let v = 0;
        for (let i = 0; i < 5; i++) v = v * 3 + ((da[i] + db[i]) % 3);
        orientAdd[a * 243 + b] = v;
      }
    }
    for (let r = 0; r < CORNER5_SIZE; r++) {
      const posRank = (r / 243) | 0;
      corner5PosRankOf[r] = posRank;
      corner5OrientOf[r] = r - posRank * 243;
    }
    for (let i = 0; i < 6720 * 18; i++) {
      const pt = posTrans[i];
      const nr = (pt / 243) | 0;
      corner5TransRank[i] = nr;
      corner5TransDelta[i] = pt - nr * 243;
    }
    corner5Dist.fill(255);
    const q = new Int32Array(CORNER5_SIZE);
    let head = 0;
    let tail = 0;
    corner5Dist[0] = 0;
    q[tail++] = 0;
    while (head < tail) {
      const c = q[head++];
      const d = corner5Dist[c] + 1;
      const base = c * 18;
      for (let m = 0; m < 18; m++) {
        const nc = corner5Next(c, m);
        if (corner5Dist[nc] === 255) { corner5Dist[nc] = d; q[tail++] = nc; }
      }
    }
  }
}

// Exact phase-1 distances to depth 6 in (twist, flip, slice) space, in an
// open-addressing hash table over typed arrays. The pairwise pruning tables
// underestimate phase-1 distance by several moves at mid depths; exact
// values (and the bound 7 for triples absent from the table) cut the
// phase-1 traversal tree substantially.
const P1EXACT_SIZE = 1 << 24;
const P1EXACT_MASK = P1EXACT_SIZE - 1;
const p1ExactKeys = new Uint32Array(P1EXACT_SIZE);
const p1ExactDist = new Uint8Array(P1EXACT_SIZE);

function p1ExactLookup(key) {
  const hh0 = Math.imul(key, 2654435761) >>> 0;
  let h = hh0 & P1EXACT_MASK;
  const step = ((hh0 >>> 8) & P1EXACT_MASK) | 1;
  while (true) {
    const k = p1ExactKeys[h];
    if (k === key) return p1ExactDist[h];
    if (k === 0xFFFFFFFF) return -1;
    h = (h + step) & P1EXACT_MASK;
  }
}

function buildPhase1Exact() {
  p1ExactKeys.fill(0xFFFFFFFF);
  p1ExactDist.fill(255);
  const solvedKey = SLICE_SOLVED;
  let h = Math.imul(solvedKey, 2654435761) >>> 0 & P1EXACT_MASK;
  p1ExactKeys[h] = solvedKey;
  p1ExactDist[h] = 0;
  // Breadth-first expansion by scanning the table once per distance level
  // (no frontier arrays, so peak memory stays at the table size).
  for (let d = 0; d < 7; d++) {
    for (let slot = 0; slot < P1EXACT_SIZE; slot++) {
      if (p1ExactDist[slot] !== d) continue;
      const key = p1ExactKeys[slot];
      const sl = key % 495;
      const tmp = (key / 495) | 0;
      const fl = tmp % 2048;
      const tw = (tmp / 2048) | 0;
      const tBase = tw * 18;
      const fBase = fl * 18;
      const sBase = sl * 18;
      for (let m = 0; m < 18; m++) {
        const nkey = (twistMove[tBase + m] * 2048 + flipMove[fBase + m]) * 495 + sliceMove[sBase + m];
        const hh0 = Math.imul(nkey, 2654435761) >>> 0;
        let hh = hh0 & P1EXACT_MASK;
        const step = ((hh0 >>> 8) & P1EXACT_MASK) | 1;
        while (true) {
          const k = p1ExactKeys[hh];
          if (k === nkey) break;
          if (k === 0xFFFFFFFF) {
            p1ExactKeys[hh] = nkey;
            p1ExactDist[hh] = d + 1;
            break;
          }
          hh = (hh + step) & P1EXACT_MASK;
        }
      }
    }
  }
}

// Exact BFS table of every state within 6 moves of solved, keyed by the
// full-state coordinates (twist, flip, corner perm, edge6A, edge6B) which
// together determine the cube. The value packs distance * 18 + a move that
// steps toward solved, so a tail search reaching a table state with at most
// 6 moves remaining can finish exactly instead of searching: this turns
// shallow tail proofs into a handful of lookups.
const EXACT_SIZE = 12000000;
const exactW0 = new Uint32Array(EXACT_SIZE);
const exactW1 = new Uint32Array(EXACT_SIZE);
const exactW2 = new Uint16Array(EXACT_SIZE);
const exactVal = new Uint8Array(EXACT_SIZE);
exactVal.fill(255);

function exactLookup(tw, fl, cp, e6a, e6b) {
  const w0 = (tw * 2048 + fl) * 512 + (cp >> 7);
  const w1 = (cp & 127) * 33554432 + e6a * 32 + (e6b >> 15);
  const w2 = e6b & 32767;
  let h = ((Math.imul(w0, 2654435761) ^ Math.imul(w1, 2246822519) ^ w2) >>> 0) % EXACT_SIZE;
  while (true) {
    const v = exactVal[h];
    if (v === 255) return -1;
    if (exactW0[h] === w0 && exactW1[h] === w1 && exactW2[h] === w2) return v;
    h = h + 1 === EXACT_SIZE ? 0 : h + 1;
  }
}

function buildExactTable() {
  const startW1 = EDGE6_GOAL_B >> 15;
  const startW2 = EDGE6_GOAL_B & 32767;
  {
    const h = ((Math.imul(0, 2654435761) ^ Math.imul(startW1, 2246822519) ^ startW2) >>> 0) % EXACT_SIZE;
    exactW0[h] = 0;
    exactW1[h] = startW1;
    exactW2[h] = startW2;
    exactVal[h] = 0;
  }
  // Breadth-first expansion by scanning the table once per distance level
  // (no frontier arrays, so peak memory stays at the table size).
  for (let d = 0; d < 6; d++) {
    for (let slot = 0; slot < EXACT_SIZE; slot++) {
      const v = exactVal[slot];
      if (v === 255 || ((v / 18) | 0) !== d) continue;
      const w0 = exactW0[slot];
      const w1 = exactW1[slot];
      const twfl = (w0 / 512) | 0;
      const tw = (twfl / 2048) | 0;
      const fl = twfl - tw * 2048;
      const cp = ((w0 & 511) << 7) | (w1 >>> 25);
      const e6a = (w1 >>> 5) & 1048575;
      const e6b = ((w1 & 31) << 15) | exactW2[slot];
      for (let m = 0; m < 18; m++) {
        const ntw = twistMove[tw * 18 + m];
        const nfl = flipMove[fl * 18 + m];
        const ncp = cornerPermMove18[cp * 18 + m];
        const ne6a = edge6Next(e6a, m);
        const ne6b = edge6Next(e6b, m);
        const nw0 = (ntw * 2048 + nfl) * 512 + (ncp >> 7);
        const nw1 = (ncp & 127) * 33554432 + ne6a * 32 + (ne6b >> 15);
        const nw2 = ne6b & 32767;
        let h = ((Math.imul(nw0, 2654435761) ^ Math.imul(nw1, 2246822519) ^ nw2) >>> 0) % EXACT_SIZE;
        let found = false;
        while (true) {
          const vv = exactVal[h];
          if (vv === 255) break;
          if (exactW0[h] === nw0 && exactW1[h] === nw1 && exactW2[h] === nw2) { found = true; break; }
          h = h + 1 === EXACT_SIZE ? 0 : h + 1;
        }
        if (!found) {
          exactW0[h] = nw0;
          exactW1[h] = nw1;
          exactW2[h] = nw2;
          exactVal[h] = (d + 1) * 18 + invertMove(m);
        }
      }
    }
  }
}

// ---------------------------------------------------------------------------
// Search. All budgets are deterministic node counts.
// ---------------------------------------------------------------------------

// Per-cube improvement budget in search nodes (phase-1 + phase-2 DFS nodes,
// summed over all views). Calibrated by measurement so that even when every
// cube consumes its full budget, table generation plus search stays far
// inside the 60 s wall on a slower CPU. See README for the measurements.
const IMPROVE_NODE_BUDGET = 1300000;
// Node budgets for the later improvement stages (per cube).
const WINDOW_NODE_BUDGET = 150000;
const WINDOW2_NODE_BUDGET = 150000;
// Node cap for the fast first-solution pass (it normally uses far less).
const QUICK_NODE_BUDGET = 3000000;

const stats = { nodes: 0, phase1Nodes: 0, phase2Nodes: 0, idaNodes: 0, candidates: 0, phase2Solves: 0 };

const P1LB_CACHE_SIZE = 1 << 20;
const P1LB_CACHE_MASK = P1LB_CACHE_SIZE - 1;
const p1LbCacheKeys = new Uint32Array(P1LB_CACHE_SIZE);
const p1LbCacheVals = new Uint8Array(P1LB_CACHE_SIZE);
p1LbCacheKeys.fill(0xFFFFFFFF);

function phase1LB(twist, flip, slice) {
  const key = (twist * 2048 + flip) * 495 + slice;
  const h = Math.imul(key, 2654435761) >>> 0 & P1LB_CACHE_MASK;
  if (p1LbCacheKeys[h] === key) return p1LbCacheVals[h];
  const a = twistSlicePrune[twist * 495 + slice];
  const b = flipSlicePrune[flip * 495 + slice];
  let lb = a > b ? a : b;
  if (lb < 8) {
    const d = p1ExactLookup(key);
    if (d < 0) lb = 8;
    else if (d > lb) lb = d;
  }
  p1LbCacheKeys[h] = key;
  p1LbCacheVals[h] = lb;
  return lb;
}

function phase2LB(cperm, eperm, sperm) {
  const a = cornerSlicePrune[cperm * 24 + sperm];
  const b = edgeSlicePrune[eperm * 24 + sperm];
  return a > b ? a : b;
}

// Move-pruning rule shared by both phases: never the same face twice, and
// opposite faces only in canonical order (U before D, R before L, F before B),
// which is complete because opposite face turns commute.
function moveAllowed(face, prevFace) {
  if (prevFace < 0) return true;
  if (face === prevFace) return false;
  if (face % 3 === prevFace % 3 && face < prevFace) return false;
  return true;
}

const ALLOWED_MOVES = [];
for (let prev = -1; prev < 6; prev++) {
  const list = [];
  for (let m = 0; m < 18; m++) if (moveAllowed((m / 3) | 0, prev)) list.push(m);
  ALLOWED_MOVES.push(Int32Array.from(list));
}

// Phase-2 IDA*. Finds a phase-2 solution of length <= maxDepth, optimal for
// the given phase-2 state. Returns the move array or null. `search` carries
// the shared node counter / budget / abort flag.
const p2Path = new Int32Array(32);
const p2Order = [];
for (let i = 0; i < 32; i++) p2Order.push(new Int32Array(10));
const p2OrderLB = [];
for (let i = 0; i < 32; i++) p2OrderLB.push(new Int32Array(10));

function dfsPhase2(cperm, eperm, sperm, rem, prevFace, depthIdx, search) {
  stats.nodes++;
  stats.phase2Nodes++;
  if (stats.nodes > search.nodeCap) { search.aborted = true; return false; }
  if (cperm === 0 && eperm === 0 && sperm === 0) {
    search.foundLen = depthIdx;
    return true;
  }
  if (rem === 0) return false;
  const lb = phase2LB(cperm, eperm, sperm);
  if (lb > rem) return false;
  // Generate candidate moves, cheapest lower bound first.
  const ord = p2Order[depthIdx];
  const ordLB = p2OrderLB[depthIdx];
  let n = 0;
  const cBase = cperm * 10;
  const eBase = eperm * 10;
  const sBase = sperm * 10;
  for (let pm = 0; pm < 10; pm++) {
    const mv = P2MOVES[pm];
    const face = (mv / 3) | 0;
    if (!moveAllowed(face, prevFace)) continue;
    const nc = cornerMove2[cBase + pm];
    const ne = edgeMove2[eBase + pm];
    const ns = slicePermMove2[sBase + pm];
    const nlb = phase2LB(nc, ne, ns);
    if (nlb > rem - 1) continue;
    // insertion sort by nlb
    let k = n++;
    while (k > 0 && ordLB[k - 1] > nlb) {
      ord[k] = ord[k - 1];
      ordLB[k] = ordLB[k - 1];
      k--;
    }
    ord[k] = pm;
    ordLB[k] = nlb;
  }
  for (let i = 0; i < n; i++) {
    const pm = ord[i];
    const mv = P2MOVES[pm];
    p2Path[depthIdx] = mv;
    if (dfsPhase2(cornerMove2[cBase + pm], edgeMove2[eBase + pm], slicePermMove2[sBase + pm], rem - 1, (mv / 3) | 0, depthIdx + 1, search)) {
      return true;
    }
    if (search.aborted) return false;
  }
  return false;
}

function solvePhase2(cperm, eperm, sperm, maxDepth, search) {
  const lb = phase2LB(cperm, eperm, sperm);
  if (lb > maxDepth) return null;
  stats.phase2Solves++;
  for (let depth = lb; depth <= maxDepth; depth++) {
    search.foundLen = -1;
    if (dfsPhase2(cperm, eperm, sperm, depth, -1, 0, search)) {
      const out = [];
      for (let i = 0; i < search.foundLen; i++) out.push(p2Path[i]);
      return out;
    }
    if (search.aborted) return null;
  }
  return null;
}

// Phase-1 enumeration at exact depth d1. Candidates are processed in batches
// so phase-2 work interleaves with enumeration instead of waiting for a
// possibly huge candidate list at large d1.
const p1Path = new Int32Array(16);
const BATCH_SIZE = 1024;

function processBatch(batch, d1, viewCubie, search) {
  // Compute phase-2 coordinates and lower bounds, cheapest first.
  const items = [];
  for (let i = 0; i < batch.length; i++) {
    const moves1 = batch[i];
    const c2 = applyMoves(viewCubie, moves1);
    const cperm = permRank(c2.cp, 8);
    const eperm = permRank(c2.ep.slice(0, 8), 8);
    const spermArr = [c2.ep[8] - 8, c2.ep[9] - 8, c2.ep[10] - 8, c2.ep[11] - 8];
    const sperm = permRank(spermArr, 4);
    const lb2 = phase2LB(cperm, eperm, sperm);
    items.push({ moves1, cperm, eperm, sperm, lb2 });
  }
  items.sort((x, y) => {
    if (x.lb2 !== y.lb2) return x.lb2 - y.lb2;
    for (let i = 0; i < x.moves1.length; i++) {
      if (x.moves1[i] !== y.moves1[i]) return x.moves1[i] - y.moves1[i];
    }
    return 0;
  });
  for (let i = 0; i < items.length; i++) {
    if (search.aborted) return;
    const it = items[i];
    if (d1 + it.lb2 >= search.best) return; // sorted: nothing later can improve
    const moves2 = solvePhase2(it.cperm, it.eperm, it.sperm, search.best - 1 - d1, search);
    if (moves2 !== null) {
      const total = d1 + moves2.length;
      if (total < search.best) {
        search.best = total;
        search.bestMoves = it.moves1.concat(moves2);
        if (search.firstOnly) { search.done = true; return; }
        if (search.best <= 14) { search.done = true; return; } // 14 <= par always: full points
      }
    }
  }
}

function dfsPhase1(twist, flip, slice, rem, prevFace, depthIdx, d1, viewCubie, search, batch) {
  stats.nodes++;
  stats.phase1Nodes++;
  if (stats.nodes > search.nodeCap) { search.aborted = true; return; }
  if (rem === 0) {
    if (twist === 0 && flip === 0 && slice === SLICE_SOLVED) {
      const moves1 = [];
      for (let i = 0; i < d1; i++) moves1.push(p1Path[i]);
      batch.push(moves1);
      stats.candidates++;
      if (batch.length >= BATCH_SIZE) {
        processBatch(batch, d1, viewCubie, search);
        batch.length = 0;
      }
    }
    return;
  }
  if (phase1LB(twist, flip, slice) > rem) return;
  const tBase = twist * 18;
  const fBase = flip * 18;
  const sBase = slice * 18;
  const allowed1 = ALLOWED_MOVES[prevFace + 1];
  for (let mi = 0; mi < allowed1.length; mi++) {
    const m = allowed1[mi];
    const face = (m / 3) | 0;
    p1Path[depthIdx] = m;
    dfsPhase1(twistMove[tBase + m], flipMove[fBase + m], sliceMove[sBase + m], rem - 1, face, depthIdx + 1, d1, viewCubie, search, batch);
    if (search.aborted || search.done) return;
  }
}

// Two-phase search on one view of the cube. Starts from `bestBound` (only
// strictly shorter solutions are kept) and spends at most until the shared
// node counter passes `nodeCap`. Returns {moves, length} or null.
function solveView(viewCubie, bestBound, nodeCap, firstOnly) {
  const search = {
    best: bestBound,
    bestMoves: null,
    nodeCap,
    aborted: false,
    done: false,
    firstOnly: !!firstOnly,
    foundLen: -1,
  };
  const twist = twistOf(viewCubie.co);
  const flip = flipOf(viewCubie.eo);
  const slice = sliceOf(viewCubie.ep);
  const lb1 = phase1LB(twist, flip, slice);
  for (let d1 = lb1; d1 <= 12; d1++) {
    if (search.done || search.aborted) break;
    if (d1 >= search.best) break;
    if (stats.nodes > nodeCap) break;
    const batch = [];
    dfsPhase1(twist, flip, slice, d1, -1, 0, d1, viewCubie, search, batch);
    if (batch.length > 0 && !search.done) processBatch(batch, d1, viewCubie, search);
  }
  if (search.bestMoves === null) return null;
  return { moves: search.bestMoves, length: search.best };
}

// Fast first-solution pass: plain two-phase, first solution found.
function quickSolve(cubie) {
  const startNodes = stats.nodes;
  let bound = 22;
  while (bound <= 34) {
    const res = solveView(cubie, bound + 1, startNodes + QUICK_NODE_BUDGET, true);
    if (res !== null) return res;
    bound += 4;
  }
  return null;
}

// ---------------------------------------------------------------------------
// Views: three subgroup axes via facelet rotation + colour renaming, each
// with and without the inverse cube. Renaming faces is a cube-group
// isomorphism, so a solution of the transformed cube maps back by renaming
// its moves with the inverse renaming; inverse-cube solutions map back by
// reversing and inverting each move. Every mapped solution is replay-
// verified on the original cube before it can replace the incumbent.
// ---------------------------------------------------------------------------

const FACE_DIR = [[0, 1, 0], [1, 0, 0], [0, 0, 1], [0, -1, 0], [-1, 0, 0], [0, 0, -1]];
const FACELET_POS = [];
const FACELET_NORM = [];
for (let face = 0; face < 6; face++) {
  for (let n = 1; n <= 9; n++) {
    const row = ((n - 1) / 3) | 0;
    const col = (n - 1) % 3;
    let pos;
    if (face === 0) pos = [col - 1, 1, row - 1];        // U: row 0 at back
    else if (face === 3) pos = [col - 1, -1, 1 - row];  // D: row 0 at front
    else if (face === 1) pos = [1, 1 - row, 1 - col];   // R: col 0 at front
    else if (face === 4) pos = [-1, 1 - row, col - 1];  // L: col 0 at back
    else if (face === 2) pos = [col - 1, 1 - row, 1];   // F
    else pos = [1 - col, 1 - row, -1];                  // B: col 0 at right
    FACELET_POS.push(pos);
    FACELET_NORM.push(FACE_DIR[face]);
  }
}

function makeRotation(rotFn) {
  const keyOf = (pos, norm) => pos.join(',') + '|' + norm.join(',');
  const indexByKey = new Map();
  for (let i = 0; i < 54; i++) indexByKey.set(keyOf(FACELET_POS[i], FACELET_NORM[i]), i);
  const perm = new Array(54);
  for (let i = 0; i < 54; i++) {
    perm[i] = indexByKey.get(keyOf(rotFn(FACELET_POS[i]), rotFn(FACELET_NORM[i])));
  }
  const rename = new Array(6);
  const invRename = new Array(6);
  for (let f = 0; f < 6; f++) {
    const d = rotFn(FACE_DIR[f]);
    for (let g = 0; g < 6; g++) {
      if (FACE_DIR[g][0] === d[0] && FACE_DIR[g][1] === d[1] && FACE_DIR[g][2] === d[2]) rename[f] = g;
    }
  }
  for (let f = 0; f < 6; f++) invRename[rename[f]] = f;
  return { perm, rename, invRename };
}

const ROTATIONS = [
  makeRotation((v) => [v[0], v[1], v[2]]),          // UD axis (identity)
  makeRotation((v) => [-v[1], v[0], v[2]]),         // RL axis becomes UD
  makeRotation((v) => [v[0], -v[2], v[1]]),         // FB axis becomes UD
];

function rotateFacelets(s, rot) {
  const out = new Array(54);
  for (let i = 0; i < 54; i++) {
    out[rot.perm[i]] = FACES[rot.rename[FACES.indexOf(s[i])]];
  }
  return out.join('');
}

function mapMovesBack(moves, rot, inverted) {
  let seq = moves;
  if (inverted) {
    seq = [];
    for (let i = moves.length - 1; i >= 0; i--) seq.push(invertMove(moves[i]));
  }
  const out = [];
  for (let i = 0; i < seq.length; i++) {
    const m = seq[i];
    out.push(rot.invRename[(m / 3) | 0] * 3 + (m % 3));
  }
  return out;
}

// ---------------------------------------------------------------------------
// Near-optimal IDA* search on the full cube. The heuristic is the maximum of
// the admissible pattern-database bounds above (phase-1 bounds in all three
// axis frames, corner-permutation bounds in all three frames, two 6-edge
// bounds, and the 5-corner bound). It is used in descending mode: search for
// a solution of length at most (best - 1); each success lowers the target,
// an exhaustive failure proves the incumbent optimal, and a node-cap abort
// simply keeps the incumbent. Coordinates are maintained per depth in flat
// arrays; candidate moves are ordered by child heuristic.
// ---------------------------------------------------------------------------

const REN_MOVES = ROTATIONS.map((rot) => {
  const a = new Int32Array(18);
  for (let m = 0; m < 18; m++) a[m] = rot.rename[(m / 3) | 0] * 3 + (m % 3);
  return a;
});

const IDA_COORDS = 15;
const idaCoords = new Int32Array(40 * IDA_COORDS);
const idaPath = new Int32Array(40);
const idaCandMove = [];
const idaCandH = [];
const idaCandCoords = [];
for (let d = 0; d < 40; d++) {
  idaCandMove.push(new Int32Array(18));
  idaCandH.push(new Int32Array(18));
  idaCandCoords.push(new Int32Array(18 * IDA_COORDS));
}
const idaTemp = new Int32Array(IDA_COORDS);

// Candidate pool: subgroup-entry candidates (phase-1 path + full coordinates
// + heuristic) are stored in flat reusable arrays instead of per-candidate
// objects, so the search allocates almost nothing per candidate. Batches and
// candidate lists hold pool indices. Reset per view; recording stops (safely)
// if a view ever fills the pool.
const CAND_POOL_SIZE = 65536;
const candCoordsPool = new Int32Array(CAND_POOL_SIZE * IDA_COORDS);
const candMovesPool = new Int32Array(CAND_POOL_SIZE * 14);
const candD1 = new Int32Array(CAND_POOL_SIZE);
const candHR = new Int32Array(CAND_POOL_SIZE);
const candCperm = new Int32Array(CAND_POOL_SIZE);
const candEperm = new Int32Array(CAND_POOL_SIZE);
const candSperm = new Int32Array(CAND_POOL_SIZE);
const candLb2 = new Int32Array(CAND_POOL_SIZE);
let candCount = 0;

function recordCandidate(ctx, depthIdx, coordsArr, hR, flushFn) {
  if (candCount >= CAND_POOL_SIZE) return;
  const idx = candCount++;
  const co = idx * IDA_COORDS;
  for (let j = 0; j < IDA_COORDS; j++) candCoordsPool[co + j] = coordsArr[j];
  const mo = idx * 14;
  for (let i = 0; i < depthIdx; i++) candMovesPool[mo + i] = p1Path[i];
  candD1[idx] = depthIdx;
  candHR[idx] = hR;
  ctx.batch.push(idx);
  if (ctx.batch.length >= 256) flushFn(ctx);
}

function candViewSeq(idx, tailMoves) {
  const seq = [];
  const mo = idx * 14;
  for (let i = 0; i < candD1[idx]; i++) seq.push(candMovesPool[mo + i]);
  return seq.concat(tailMoves);
}

function idaHOf(arr, off) {
  let h = phase1LB(arr[off], arr[off + 1], arr[off + 2]);
  const hR = phase1LB(arr[off + 3], arr[off + 4], arr[off + 5]);
  if (hR > h) h = hR;
  const hF = phase1LB(arr[off + 6], arr[off + 7], arr[off + 8]);
  if (hF > h) h = hF;
  let v = cornerPermDist[arr[off + 9]];
  if (v > h) h = v;
  v = edge6DistA[arr[off + 12]];
  if (v > h) h = v;
  v = edge6DistB[arr[off + 13]];
  if (v > h) h = v;
  v = corner5Dist[arr[off + 14]];
  if (v > h) h = v;
  return h;
}

// Heuristic with early exit: returns as soon as the value reaches `cap`
// (callers only need to know whether h >= cap for pruning).
function idaHOfCapped(arr, off, cap) {
  const key1 = (arr[off] * 2048 + arr[off + 1]) * 495 + arr[off + 2];
  const h1 = Math.imul(key1, 2654435761) >>> 0 & P1LB_CACHE_MASK;
  let h = p1LbCacheKeys[h1] === key1 ? p1LbCacheVals[h1] : phase1LB(arr[off], arr[off + 1], arr[off + 2]);
  if (h >= cap) return h;
  const key2 = (arr[off + 3] * 2048 + arr[off + 4]) * 495 + arr[off + 5];
  const h2 = Math.imul(key2, 2654435761) >>> 0 & P1LB_CACHE_MASK;
  let v = p1LbCacheKeys[h2] === key2 ? p1LbCacheVals[h2] : phase1LB(arr[off + 3], arr[off + 4], arr[off + 5]);
  if (v > h) { h = v; if (h >= cap) return h; }
  const key3 = (arr[off + 6] * 2048 + arr[off + 7]) * 495 + arr[off + 8];
  const h3 = Math.imul(key3, 2654435761) >>> 0 & P1LB_CACHE_MASK;
  v = p1LbCacheKeys[h3] === key3 ? p1LbCacheVals[h3] : phase1LB(arr[off + 6], arr[off + 7], arr[off + 8]);
  if (v > h) { h = v; if (h >= cap) return h; }
  v = corner5Dist[arr[off + 14]];
  if (v > h) { h = v; if (h >= cap) return h; }
  v = cornerPermDist[arr[off + 9]];
  if (v > h) { h = v; if (h >= cap) return h; }
  v = edge6DistA[arr[off + 12]];
  if (v > h) { h = v; if (h >= cap) return h; }
  v = edge6DistB[arr[off + 13]];
  if (v > h) h = v;
  return h;
}

function dfsIDA(depthIdx, rem, prevFace, search) {
  stats.nodes++;
  stats.idaNodes++;
  if (stats.nodes > search.nodeCap) { search.aborted = true; return false; }
  const off = depthIdx * IDA_COORDS;
  const c = idaCoords;
  if (c[off] === 0 && c[off + 1] === 0 && c[off + 2] === SLICE_SOLVED && c[off + 9] === 0 && c[off + 12] === 0 && c[off + 13] === EDGE6_GOAL_B) {
    search.foundLen = depthIdx;
    return true;
  }
  if (rem === 0) return false;
  if (rem <= 6) {
    // Exact finish: states absent from the depth-6 table are at distance
    // >= 6 > rem; states present carry their exact distance and a first
    // move toward solved.
    let tw = c[off], fl = c[off + 1], cp = c[off + 9], e6a = c[off + 12], e6b = c[off + 13];
    const packed = exactLookup(tw, fl, cp, e6a, e6b);
    if (packed < 0) return false;
    const dist = (packed / 18) | 0;
    if (dist > rem) return false;
    for (let step = 0; step < dist; step++) {
      const mv = exactLookup(tw, fl, cp, e6a, e6b) % 18;
      idaPath[depthIdx + step] = mv;
      tw = twistMove[tw * 18 + mv];
      fl = flipMove[fl * 18 + mv];
      cp = cornerPermMove18[cp * 18 + mv];
      e6a = edge6Next(e6a, mv);
      e6b = edge6Next(e6b, mv);
    }
    search.foundLen = depthIdx + dist;
    return true;
  }
  if (idaHOf(c, off) > rem) return false;
  const tw = c[off], fl = c[off + 1], sl = c[off + 2];
  const twR = c[off + 3], flR = c[off + 4], slR = c[off + 5];
  const twF = c[off + 6], flF = c[off + 7], slF = c[off + 8];
  const cp = c[off + 9], cpR = c[off + 10], cpF = c[off + 11];
  const e6a = c[off + 12], e6b = c[off + 13], c5 = c[off + 14];
  const cm = idaCandMove[depthIdx];
  const ch = idaCandH[depthIdx];
  const cc = idaCandCoords[depthIdx];
  const renR = REN_MOVES[1];
  const renF = REN_MOVES[2];
  let n = 0;
  const allowedI = ALLOWED_MOVES[prevFace + 1];
  for (let mi = 0; mi < allowedI.length; mi++) {
    const m = allowedI[mi];
    if (depthIdx === 0 && m === search.forbiddenFirst) continue;
    const rm = renR[m];
    const fm = renF[m];
    const t = idaTemp;
    t[0] = twistMove[tw * 18 + m];
    t[1] = flipMove[fl * 18 + m];
    t[2] = sliceMove[sl * 18 + m];
    t[3] = twistMove[twR * 18 + rm];
    t[4] = flipMove[flR * 18 + rm];
    t[5] = sliceMove[slR * 18 + rm];
    t[6] = twistMove[twF * 18 + fm];
    t[7] = flipMove[flF * 18 + fm];
    t[8] = sliceMove[slF * 18 + fm];
    t[9] = cornerPermMove18[cp * 18 + m];
    t[10] = 0;
    t[11] = 0;
    t[12] = edge6Next(e6a, m);
    t[13] = edge6Next(e6b, m);
    t[14] = corner5Next(c5, m);
    const hv = idaHOfCapped(t, 0, rem);
    if (hv > rem - 1) continue;
    let k = n++;
    while (k > 0 && ch[k - 1] > hv) {
      cm[k] = cm[k - 1];
      ch[k] = ch[k - 1];
      for (let j = 0; j < IDA_COORDS; j++) cc[k * IDA_COORDS + j] = cc[(k - 1) * IDA_COORDS + j];
      k--;
    }
    cm[k] = m;
    ch[k] = hv;
    for (let j = 0; j < IDA_COORDS; j++) cc[k * IDA_COORDS + j] = t[j];
  }
  const nextOff = (depthIdx + 1) * IDA_COORDS;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < IDA_COORDS; j++) idaCoords[nextOff + j] = cc[i * IDA_COORDS + j];
    idaPath[depthIdx] = cm[i];
    if (dfsIDA(depthIdx + 1, rem - 1, (cm[i] / 3) | 0, search)) return true;
    if (search.aborted) return false;
  }
  return false;
}

function computeIdaCoords(cubie, out) {
  const facelets = cubieToFacelets(cubie);
  const cR = cubieFromFacelets(rotateFacelets(facelets, ROTATIONS[1]));
  const cF = cubieFromFacelets(rotateFacelets(facelets, ROTATIONS[2]));
  if (cR === null || cF === null) return false;
  out[0] = twistOf(cubie.co);
  out[1] = flipOf(cubie.eo);
  out[2] = sliceOf(cubie.ep);
  out[3] = twistOf(cR.co);
  out[4] = flipOf(cR.eo);
  out[5] = sliceOf(cR.ep);
  out[6] = twistOf(cF.co);
  out[7] = flipOf(cF.eo);
  out[8] = sliceOf(cF.ep);
  out[9] = permRank(cubie.cp, 8);
  out[10] = permRank(cR.cp, 8);
  out[11] = permRank(cF.cp, 8);
  out[12] = edge6RankOf(cubie.ep, [0, 1, 2, 3, 4, 5]);
  out[13] = edge6RankOf(cubie.ep, [6, 7, 8, 9, 10, 11]);
  out[14] = corner5RankOf(cubie.cp, cubie.co);
  return true;
}

function solveLECoords(coords, off, T, nodeCap, forbiddenFirst) {
  for (let j = 0; j < IDA_COORDS; j++) idaCoords[j] = coords[off + j];
  const search = { nodeCap, aborted: false, foundLen: -1, forbiddenFirst: forbiddenFirst === undefined ? -1 : forbiddenFirst };
  if (dfsIDA(0, T, -1, search)) {
    const moves = [];
    for (let i = 0; i < search.foundLen; i++) moves.push(idaPath[i]);
    return { moves, exhausted: false };
  }
  return { moves: null, exhausted: !search.aborted };
}

// Search for a solution of `cubie` with length at most T. Returns
// {moves, exhausted}: moves is null when none was found; exhausted is true
// when the search completed (so no solution of length <= T exists).
function solveLE(cubie, T, nodeCap, forbiddenFirst) {
  const coords = new Int32Array(IDA_COORDS);
  if (!computeIdaCoords(cubie, coords)) return { moves: null, exhausted: false };
  return solveLECoords(coords, 0, T, nodeCap, forbiddenFirst);
}

// Local window shortening: replace a contiguous window of moves by a
// shorter sequence with the same cube effect (found by the IDA* search on
// the window's inverse cube), or by an equal-length alternative whose
// neighbours then merge. Every accepted replacement is replay-verified.
function windowShorten(cubie, seq, nodeCap) {
  let cur = seq;
  let improved = true;
  while (improved && stats.nodes < nodeCap && cur.length > 14) {
    improved = false;
    let done = false;
    for (let w = 4; w <= Math.min(9, cur.length) && !done; w++) {
      for (let i = 0; i + w <= cur.length && !done; i++) {
        if (stats.nodes >= nodeCap) { done = true; break; }
        const window = cur.slice(i, i + w);
        const E = inverseCubie(applyMoves(identityCubie(), window));
        const capW = Math.min(nodeCap, stats.nodes + (w <= 6 ? 150000 : 400000));
        const r = solveLE(E, w - 1, capW, -1);
        if (r.moves !== null) {
          const cand = shortcutMoves(cur.slice(0, i).concat(r.moves, cur.slice(i + w)));
          if (cand.length < cur.length && isSolvedCubie(applyMoves(cubie, cand))) {
            cur = cand;
            improved = true;
            done = true;
          }
          continue;
        }
        if (r.exhausted && w >= 5) {
          const r2 = solveLE(E, w, Math.min(nodeCap, stats.nodes + 400000), window[0]);
          if (r2.moves !== null && r2.moves.length === w) {
            const cand = shortcutMoves(cur.slice(0, i).concat(r2.moves, cur.slice(i + w)));
            if (cand.length < cur.length && isSolvedCubie(applyMoves(cubie, cand))) {
              cur = cand;
              improved = true;
              done = true;
            }
          }
        }
      }
    }
  }
  return cur;
}

// ---------------------------------------------------------------------------
// Phase-1 + IDA* tail improvement. Pure two-phase search cannot beat the
// two-phase optimum, which can sit several moves above the true optimum.
// Here every phase-1 sequence (to the subgroup, depth <= 12) becomes a
// candidate: the remaining subgroup state is then solved with the full-move
// IDA* search above, whose depth is only the tail length (typically 5-9),
// where the pattern-database heuristic is strong enough to be effective.
// Candidates are tried in order of (phase1 depth + tail lower bound); a
// candidate whose tail search exhausts cannot beat the incumbent, and one
// whose tail search hits its node cap is retried once with a larger cap.
// ---------------------------------------------------------------------------

const collectCoords = new Int32Array(16 * IDA_COORDS);
const collCandMove = [];
const collCandH = [];
const collCandCoords = [];
const collOrder = [];
for (let d = 0; d < 16; d++) {
  collCandMove.push(new Int32Array(18));
  collCandH.push(new Int32Array(18));
  collCandCoords.push(new Int32Array(18 * IDA_COORDS));
  collOrder.push(new Int32Array(18));
}

// Unified phase-1 + tail DFS for one view. A single traversal to depth 12
// records a candidate whenever the subgroup is reached; candidates are
// tail-processed in batches (cheapest lower bound first), and every
// improvement tightens the incumbent bound that prunes the rest of the
// traversal. Two prunes guard the traversal: the phase-1 bound (the
// subgroup must be reachable by depth 12) and the full-cube bound
// depth + h(state) < best (valid by heuristic consistency).
// Traversal heuristic from the three axis phase-1 bounds only (the full
// heuristic is computed at candidate leaves, where it matters most).
function axesH(c, off, cap, udLB) {
  let h = udLB === undefined ? phase1LB(c[off], c[off + 1], c[off + 2]) : udLB;
  if (h >= cap) return h;
  const hR = phase1LB(c[off + 3], c[off + 4], c[off + 5]);
  if (hR > h) { h = hR; if (h >= cap) return h; }
  const hF = phase1LB(c[off + 6], c[off + 7], c[off + 8]);
  if (hF > h) h = hF;
  return h;
}

function dfsTail(depthIdx, prevFace, ctx) {
  stats.nodes++;
  stats.phase1Nodes++;
  if (stats.nodes > ctx.nodeCap) { ctx.aborted = true; return; }
  const off = depthIdx * IDA_COORDS;
  const c = collectCoords;
  if (depthIdx > ctx.minCandDepth && c[off] === 0 && c[off + 1] === 0 && c[off + 2] === SLICE_SOLVED) {
    // Candidate: build its full coordinates by chaining the remaining
    // coordinate transitions from the view root along the path.
    const coords = new Int32Array(IDA_COORDS);
    for (let j = 0; j < 9; j++) coords[j] = c[off + j];
    let cp = ctx.rootCoords[9];
    let e6a = ctx.rootCoords[12];
    let e6b = ctx.rootCoords[13];
    let c5 = ctx.rootCoords[14];
    for (let i = 0; i < depthIdx; i++) {
      const m = p1Path[i];
      cp = cornerPermMove18[cp * 18 + m];
      e6a = edge6Next(e6a, m);
      e6b = edge6Next(e6b, m);
      c5 = corner5Next(c5, m);
    }
    coords[9] = cp;
    coords[10] = 0;
    coords[11] = 0;
    coords[12] = e6a;
    coords[13] = e6b;
    coords[14] = c5;
    const hR = idaHOf(coords, 0);
    if (depthIdx + hR < ctx.best) {
      recordCandidate(ctx, depthIdx, coords, hR, processTailBatch);
      if (ctx.aborted || ctx.best <= 14) return;
    }
  }
  if (depthIdx >= ctx.maxDepth) return;
  if (phase1LB(c[off], c[off + 1], c[off + 2]) > ctx.maxDepth - depthIdx) return;
  if (depthIdx + axesH(c, off, ctx.best - depthIdx) >= ctx.best) return;
  const tw = c[off], fl = c[off + 1], sl = c[off + 2];
  const twR = c[off + 3], flR = c[off + 4], slR = c[off + 5];
  const twF = c[off + 6], flF = c[off + 7], slF = c[off + 8];
  const renR = REN_MOVES[1];
  const renF = REN_MOVES[2];
  const cm = collCandMove[depthIdx];
  const ch = collCandH[depthIdx];
  const cc = collCandCoords[depthIdx];
  let n = 0;
  const allowedT = ALLOWED_MOVES[prevFace + 1];
  for (let mi = 0; mi < allowedT.length; mi++) {
    const m = allowedT[mi];
    const rm = renR[m];
    const fm = renF[m];
    const t = idaTemp;
    t[0] = twistMove[tw * 18 + m];
    t[1] = flipMove[fl * 18 + m];
    t[2] = sliceMove[sl * 18 + m];
    const udLB = phase1LB(t[0], t[1], t[2]);
    if (udLB > ctx.maxDepth - 1 - depthIdx) continue;
    t[3] = twistMove[twR * 18 + rm];
    t[4] = flipMove[flR * 18 + rm];
    t[5] = sliceMove[slR * 18 + rm];
    t[6] = twistMove[twF * 18 + fm];
    t[7] = flipMove[flF * 18 + fm];
    t[8] = sliceMove[slF * 18 + fm];
    const hv = depthIdx >= 7 ? axesH(t, 0, ctx.best - depthIdx - 1, udLB) : udLB;
    if (depthIdx + 1 + hv >= ctx.best) continue;
    let k = n++;
    while (k > 0 && ch[k - 1] > hv) {
      cm[k] = cm[k - 1];
      ch[k] = ch[k - 1];
      for (let j = 0; j < 9; j++) cc[k * IDA_COORDS + j] = cc[(k - 1) * IDA_COORDS + j];
      k--;
    }
    cm[k] = m;
    ch[k] = hv;
    for (let j = 0; j < 9; j++) cc[k * IDA_COORDS + j] = t[j];
  }
  const nextOff = (depthIdx + 1) * IDA_COORDS;
  for (let i = 0; i < n; i++) {
    for (let j = 0; j < 9; j++) collectCoords[nextOff + j] = cc[i * IDA_COORDS + j];
    p1Path[depthIdx] = cm[i];
    dfsTail(depthIdx + 1, (cm[i] / 3) | 0, ctx);
    if (ctx.aborted || ctx.best <= 14) return;
  }
}

function processTailBatch(ctx) {
  const batch = ctx.batch;
  ctx.batch = [];
  batch.sort((a, b) => (candD1[a] + candHR[a]) - (candD1[b] + candHR[b]) || candD1[a] - candD1[b]);
  for (const idx of batch) {
    if (ctx.best <= 14 || stats.nodes >= ctx.nodeCap) { ctx.aborted = stats.nodes >= ctx.nodeCap; return; }
    if (candD1[idx] + candHR[idx] >= ctx.best) continue;
    const capC = Math.min(ctx.nodeCap, stats.nodes + 250000);
    const r = solveLECoords(candCoordsPool, idx * IDA_COORDS, ctx.best - 1 - candD1[idx], capC, -1);
    if (r.moves !== null) {
      const viewSeq = candViewSeq(idx, r.moves);
      const mapped = shortcutMoves(mapMovesBack(viewSeq, ctx.rot, ctx.inverted));
      if (mapped.length < ctx.best && isSolvedCubie(applyMoves(ctx.cubie, mapped))) {
        ctx.best = mapped.length;
        ctx.bestSeq = mapped;
      }
    } else if (!r.exhausted) {
      ctx.abortedCands.push(idx);
    }
  }
}

function tailImprove(cubie, bestMoves, nodeCap) {
  const ctx = {
    cubie,
    best: bestMoves.length,
    bestSeq: bestMoves,
    nodeCap,
    aborted: false,
    batch: [],
    abortedCands: [],
    rot: ROTATIONS[0],
    inverted: false,
    maxDepth: 12,
    minCandDepth: -1,
  };
  const facelets = cubieToFacelets(cubie);
  // One pass to phase-1 depth 14, recording subgroup entries at depths
  // 13-14 only (the merged search already covers depths up to 12; optimal
  // paths can enter the subgroup later than that).
  const passes = [
    { maxDepth: 14, minCandDepth: 12, budgetEnd: nodeCap },
  ];
  for (const pass of passes) {
    ctx.maxDepth = pass.maxDepth;
    ctx.minCandDepth = pass.minCandDepth;
    let weightLeft = 0;
    for (const v of VIEWS) weightLeft += v.weight;
    for (const view of VIEWS) {
      if (ctx.best <= 14 || stats.nodes >= pass.budgetEnd) break;
      const remaining = pass.budgetEnd - stats.nodes;
      const share = Math.floor((remaining * view.weight) / weightLeft);
      weightLeft -= view.weight;
      ctx.nodeCap = stats.nodes + share;
      ctx.aborted = false;
      ctx.batch = [];
      ctx.abortedCands = [];
      candCount = 0;
      ctx.rot = ROTATIONS[view.rot];
      ctx.inverted = view.inverted;
      let viewCubie = cubieFromFacelets(rotateFacelets(facelets, ctx.rot));
      if (viewCubie === null) continue;
      if (view.inverted) viewCubie = inverseCubie(viewCubie);
      if (!computeIdaCoords(viewCubie, collectCoords)) continue;
      ctx.rootCoords = new Int32Array(IDA_COORDS);
      for (let j = 0; j < IDA_COORDS; j++) ctx.rootCoords[j] = collectCoords[j];
      dfsTail(0, -1, ctx);
      if (ctx.batch.length > 0) processTailBatch(ctx);
      // One retry pass over cap-aborted candidates with a larger cap.
      for (const idx of ctx.abortedCands) {
        if (ctx.best <= 14 || stats.nodes >= ctx.nodeCap) break;
        if (candD1[idx] + candHR[idx] >= ctx.best) continue;
        const capC = Math.min(ctx.nodeCap, stats.nodes + 1500000);
        const r = solveLECoords(candCoordsPool, idx * IDA_COORDS, ctx.best - 1 - candD1[idx], capC, -1);
        if (r.moves !== null) {
          const viewSeq = candViewSeq(idx, r.moves);
          const mapped = shortcutMoves(mapMovesBack(viewSeq, ctx.rot, ctx.inverted));
          if (mapped.length < ctx.best && isSolvedCubie(applyMoves(cubie, mapped))) {
            ctx.best = mapped.length;
            ctx.bestSeq = mapped;
          }
        }
      }
    }
  }
  return ctx.bestSeq;
}

// ---------------------------------------------------------------------------
// Merged per-view search: one phase-1 traversal (cheap phase-1 coordinates
// only) whose candidate batches receive both phase-2 optimal solves and
// full-move IDA* tail solves. This replaces separate two-phase and tail
// stages, which enumerated the same phase-1 tree twice.
// ---------------------------------------------------------------------------

function dfsMerged(depthIdx, prevFace, ctx, hvIn) {
  stats.nodes++;
  stats.phase1Nodes++;
  if (stats.nodes > ctx.nodeCap) { ctx.aborted = true; return; }
  const off = depthIdx * IDA_COORDS;
  const c = collectCoords;
  if (depthIdx === 7) {
    // Axis coordinates are only maintained from depth 7 down; rebuild them
    // here by chaining the path from the view root.
    let twR0 = ctx.rootCoords[3], flR0 = ctx.rootCoords[4], slR0 = ctx.rootCoords[5];
    let twF0 = ctx.rootCoords[6], flF0 = ctx.rootCoords[7], slF0 = ctx.rootCoords[8];
    const renR0 = REN_MOVES[1];
    const renF0 = REN_MOVES[2];
    for (let i = 0; i < 7; i++) {
      const rm0 = renR0[p1Path[i]];
      const fm0 = renF0[p1Path[i]];
      twR0 = twistMove[twR0 * 18 + rm0];
      flR0 = flipMove[flR0 * 18 + rm0];
      slR0 = sliceMove[slR0 * 18 + rm0];
      twF0 = twistMove[twF0 * 18 + fm0];
      flF0 = flipMove[flF0 * 18 + fm0];
      slF0 = sliceMove[slF0 * 18 + fm0];
    }
    c[off + 3] = twR0; c[off + 4] = flR0; c[off + 5] = slR0;
    c[off + 6] = twF0; c[off + 7] = flF0; c[off + 8] = slF0;
  }
  if (c[off] === 0 && c[off + 1] === 0 && c[off + 2] === SLICE_SOLVED && depthIdx + hvIn < ctx.best) {
    // Full coordinates: axis coordinates come from the traversal (or a path
    // chain above depth 7); the remaining coordinates are chained from the
    // view root along the path. hvIn is a lower bound on the tail heuristic,
    // so the guard above skips chains that cannot improve.
    let cp = ctx.rootCoords[9];
    let e6a = ctx.rootCoords[12];
    let e6b = ctx.rootCoords[13];
    let c5 = ctx.rootCoords[14];
    let twR0 = ctx.rootCoords[3], flR0 = ctx.rootCoords[4], slR0 = ctx.rootCoords[5];
    let twF0 = ctx.rootCoords[6], flF0 = ctx.rootCoords[7], slF0 = ctx.rootCoords[8];
    const renR0 = REN_MOVES[1];
    const renF0 = REN_MOVES[2];
    for (let i = 0; i < depthIdx; i++) {
      const m = p1Path[i];
      cp = cornerPermMove18[cp * 18 + m];
      e6a = edge6Next(e6a, m);
      e6b = edge6Next(e6b, m);
      c5 = corner5Next(c5, m);
      if (depthIdx < 7) {
        const rm0 = renR0[m];
        const fm0 = renF0[m];
        twR0 = twistMove[twR0 * 18 + rm0];
        flR0 = flipMove[flR0 * 18 + rm0];
        slR0 = sliceMove[slR0 * 18 + rm0];
        twF0 = twistMove[twF0 * 18 + fm0];
        flF0 = flipMove[flF0 * 18 + fm0];
        slF0 = sliceMove[slF0 * 18 + fm0];
      }
    }
    const t = idaTemp;
    for (let j = 0; j < 9; j++) t[j] = c[off + j];
    if (depthIdx < 7) {
      t[3] = twR0; t[4] = flR0; t[5] = slR0;
      t[6] = twF0; t[7] = flF0; t[8] = slF0;
    }
    t[9] = cp;
    t[10] = 0;
    t[11] = 0;
    t[12] = e6a;
    t[13] = e6b;
    t[14] = c5;
    const hR = idaHOf(t, 0);
    if (depthIdx + hR < ctx.best) {
      recordCandidate(ctx, depthIdx, t, hR, processMergedBatch);
      if (ctx.aborted || ctx.best <= 14) return;
    }
  }
  if (depthIdx >= ctx.maxDepth) return;
  if (depthIdx + hvIn >= ctx.best) return;
  const tw = c[off], fl = c[off + 1], sl = c[off + 2];
  const twR = c[off + 3], flR = c[off + 4], slR = c[off + 5];
  const twF = c[off + 6], flF = c[off + 7], slF = c[off + 8];
  const renR = REN_MOVES[1];
  const renF = REN_MOVES[2];
  const cm = collCandMove[depthIdx];
  const ch = collCandH[depthIdx];
  const cc = collCandCoords[depthIdx];
  let n = 0;
  const allowedM = ALLOWED_MOVES[prevFace + 1];
  for (let mi = 0; mi < allowedM.length; mi++) {
    const m = allowedM[mi];
    const rm = renR[m];
    const fm = renF[m];
    const t = idaTemp;
    t[0] = twistMove[tw * 18 + m];
    t[1] = flipMove[fl * 18 + m];
    t[2] = sliceMove[sl * 18 + m];
    const keyUD = (t[0] * 2048 + t[1]) * 495 + t[2];
    const hUD = Math.imul(keyUD, 2654435761) >>> 0 & P1LB_CACHE_MASK;
    const udLB = p1LbCacheKeys[hUD] === keyUD ? p1LbCacheVals[hUD] : phase1LB(t[0], t[1], t[2]);
    if (udLB > ctx.maxDepth - 1 - depthIdx) continue;
    let hv = udLB;
    if (depthIdx >= 7) {
      t[3] = twistMove[twR * 18 + rm];
      t[4] = flipMove[flR * 18 + rm];
      t[5] = sliceMove[slR * 18 + rm];
      t[6] = twistMove[twF * 18 + fm];
      t[7] = flipMove[flF * 18 + fm];
      t[8] = sliceMove[slF * 18 + fm];
      const capH = ctx.best - depthIdx - 1;
      if (hv < capH) {
        const keyR = (t[3] * 2048 + t[4]) * 495 + t[5];
        const hR2 = Math.imul(keyR, 2654435761) >>> 0 & P1LB_CACHE_MASK;
        const lbR = p1LbCacheKeys[hR2] === keyR ? p1LbCacheVals[hR2] : phase1LB(t[3], t[4], t[5]);
        if (lbR > hv) hv = lbR;
      }
      if (hv < capH) {
        const keyF = (t[6] * 2048 + t[7]) * 495 + t[8];
        const hF2 = Math.imul(keyF, 2654435761) >>> 0 & P1LB_CACHE_MASK;
        const lbF = p1LbCacheKeys[hF2] === keyF ? p1LbCacheVals[hF2] : phase1LB(t[6], t[7], t[8]);
        if (lbF > hv) hv = lbF;
      }
    }
    if (depthIdx + 1 + hv >= ctx.best) continue;
    cm[n] = m;
    ch[n] = hv;
    for (let j = 0; j < 9; j++) cc[n * IDA_COORDS + j] = t[j];
    n++;
  }
  const ord = collOrder[depthIdx];
  for (let i = 0; i < n; i++) ord[i] = i;
  for (let i = 1; i < n; i++) {
    const oi = ord[i];
    const hv = ch[oi];
    let k = i;
    while (k > 0 && ch[ord[k - 1]] > hv) { ord[k] = ord[k - 1]; k--; }
    ord[k] = oi;
  }
  const nextOff = (depthIdx + 1) * IDA_COORDS;
  for (let ii = 0; ii < n; ii++) {
    const i = ord[ii];
    for (let j = 0; j < 9; j++) collectCoords[nextOff + j] = cc[i * IDA_COORDS + j];
    p1Path[depthIdx] = cm[i];
    dfsMerged(depthIdx + 1, (cm[i] / 3) | 0, ctx, ch[i]);
    if (ctx.aborted || ctx.best <= 14) return;
  }
}

function acceptViewSeq(ctx, viewSeq) {
  const mapped = shortcutMoves(mapMovesBack(viewSeq, ctx.rot, ctx.inverted));
  if (mapped.length < ctx.best && isSolvedCubie(applyMoves(ctx.cubie, mapped))) {
    ctx.best = mapped.length;
    ctx.bestSeq = mapped;
    return true;
  }
  return false;
}

function processMergedBatch(ctx) {
  const batch = ctx.batch;
  ctx.batch = [];
  // Phase-2 coordinates and bounds per candidate, via an edge-permutation
  // chain from the view root (allocation-free).
  const epScratch = new Int32Array(12);
  const epNext = new Int32Array(12);
  for (const idx of batch) {
    for (let i = 0; i < 12; i++) epScratch[i] = ctx.viewCubie.ep[i];
    const mo = idx * 14;
    for (let i = 0; i < candD1[idx]; i++) {
      const mv = MOVES[candMovesPool[mo + i]];
      for (let to = 0; to < 12; to++) epNext[to] = epScratch[mv.ep[to]];
      for (let to = 0; to < 12; to++) epScratch[to] = epNext[to];
    }
    candCperm[idx] = candCoordsPool[idx * IDA_COORDS + 9];
    candEperm[idx] = permRank(epScratch.subarray(0, 8), 8);
    candSperm[idx] = permRank([epScratch[8] - 8, epScratch[9] - 8, epScratch[10] - 8, epScratch[11] - 8], 4);
    candLb2[idx] = phase2LB(candCperm[idx], candEperm[idx], candSperm[idx]);
  }
  // Phase-2 optimal solves, cheapest bound first (capped per batch: the
  // tail search below covers the same candidates with full moves).
  const byLb2 = batch.slice().sort((a, b) => candLb2[a] - candLb2[b] || candD1[a] - candD1[b]);
  let p2Count = 0;
  for (const idx of byLb2) {
    if (ctx.best <= 14 || stats.nodes >= ctx.nodeCap) { ctx.aborted = stats.nodes >= ctx.nodeCap; return; }
    if (candD1[idx] + candLb2[idx] >= ctx.best) break;
    if (p2Count >= 40) break;
    p2Count++;
    const search = { nodeCap: Math.min(ctx.nodeCap, stats.nodes + 20000), aborted: false, foundLen: -1 };
    const moves2 = solvePhase2(candCperm[idx], candEperm[idx], candSperm[idx], ctx.best - 1 - candD1[idx], search);
    if (moves2 !== null) acceptViewSeq(ctx, candViewSeq(idx, moves2));
  }
  // Tail candidates are collected and solved after the traversal, when the
  // incumbent (tightened by the phase-2 solves above) makes their IDA*
  // bounds much cheaper.
  for (const idx of batch) {
    if (candD1[idx] + candHR[idx] < ctx.best) ctx.allCands.push(idx);
  }
}

function mergedImprove(cubie, bestMoves, nodeCap) {
  const ctx = {
    cubie,
    best: bestMoves.length,
    bestSeq: bestMoves,
    nodeCap,
    aborted: false,
    batch: [],
    abortedCands: [],
    allCands: [],
    maxDepth: 12,
    rot: ROTATIONS[0],
    inverted: false,
    viewCubie: cubie,
    rootCoords: new Int32Array(IDA_COORDS),
  };
  const facelets = cubieToFacelets(cubie);
  let weightLeft = 0;
  for (const v of VIEWS) weightLeft += v.weight;
  for (const view of VIEWS) {
    if (ctx.best <= 14 || stats.nodes >= nodeCap) break;
    const remaining = nodeCap - stats.nodes;
    const share = view.rot === 0 && !view.inverted
      ? Math.min(remaining, Math.max(600000, Math.floor((remaining * view.weight) / weightLeft)))
      : Math.floor((remaining * view.weight) / weightLeft);
    weightLeft -= view.weight;
    ctx.nodeCap = stats.nodes + share;
    ctx.aborted = false;
    ctx.batch = [];
    ctx.abortedCands = [];
    ctx.allCands = [];
    candCount = 0;
    ctx.maxDepth = view.rot !== 0 && view.inverted ? 11 : 12;
    ctx.rot = ROTATIONS[view.rot];
    ctx.inverted = view.inverted;
    let viewCubie = cubieFromFacelets(rotateFacelets(facelets, ctx.rot));
    if (viewCubie === null) continue;
    if (view.inverted) viewCubie = inverseCubie(viewCubie);
    ctx.viewCubie = viewCubie;
    if (!computeIdaCoords(viewCubie, ctx.rootCoords)) continue;
    for (let j = 0; j < 9; j++) collectCoords[j] = ctx.rootCoords[j];
    dfsMerged(0, -1, ctx, axesH(collectCoords, 0, ctx.best));
    if (ctx.batch.length > 0) processMergedBatch(ctx);
    // Tail solves over all collected candidates, cheapest bound first.
    ctx.allCands.sort((a, b) => (candD1[a] + candHR[a]) - (candD1[b] + candHR[b]) || candD1[a] - candD1[b]);
    let tailSolves = 0;
    for (const idx of ctx.allCands) {
      if (ctx.best <= 14 || stats.nodes >= ctx.nodeCap || tailSolves >= 4000) break;
      if (candD1[idx] + candHR[idx] >= ctx.best) break;
      tailSolves++;
      const slack = ctx.best - 1 - candD1[idx] - candHR[idx];
      const capC = Math.min(ctx.nodeCap, stats.nodes + (slack >= 2 ? 150000 : 40000));
      const r = solveLECoords(candCoordsPool, idx * IDA_COORDS, ctx.best - 1 - candD1[idx], capC, -1);
      if (r.moves !== null) acceptViewSeq(ctx, candViewSeq(idx, r.moves));
      else if (!r.exhausted) ctx.abortedCands.push(idx);
    }
    let tailRetries = 0;
    for (const idx of ctx.abortedCands) {
      if (tailRetries >= 200) break;
      tailRetries++;
      if (ctx.best <= 14 || stats.nodes >= ctx.nodeCap) break;
      if (candD1[idx] + candHR[idx] >= ctx.best) continue;
      const capC = Math.min(ctx.nodeCap, stats.nodes + 1500000);
      const r = solveLECoords(candCoordsPool, idx * IDA_COORDS, ctx.best - 1 - candD1[idx], capC, -1);
      if (r.moves !== null) acceptViewSeq(ctx, candViewSeq(idx, r.moves));
    }
  }
  return ctx.bestSeq;
}

// View order and budget weights: main axis first (deepest), then its inverse,
// then the other two axes and their inverses.
const VIEWS = [
  { rot: 0, inverted: false, weight: 5 },
  { rot: 0, inverted: true, weight: 1.5 },
  { rot: 1, inverted: false, weight: 2 },
  { rot: 2, inverted: false, weight: 2 },
  { rot: 1, inverted: true, weight: 1 },
  { rot: 2, inverted: true, weight: 1 },
];

function main() {
  const inDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  buildMoveTables();
  buildPruningTables();
  buildPhase1Exact();
  buildPatternTables();
  buildExactTable();
  const ids = readdirSync(inDir).sort();
  const cubes = [];
  for (const id of ids) {
    let cubie = null;
    try {
      cubie = cubieFromFacelets(readFileSync(join(inDir, id, 'cube.txt'), 'utf8').trim());
    } catch (e) {
      cubie = null;
    }
    cubes.push({ id, cubie });
  }
  // Stage 1: guaranteed valid solutions.
  const solutions = new Map();
  for (const { id, cubie } of cubes) {
    let moves = [];
    if (cubie !== null && !isSolvedCubie(cubie)) {
      const quick = quickSolve(cubie);
      moves = quick === null ? [] : quick.moves;
    }
    solutions.set(id, moves);
    mkdirSync(join(outDir, id), { recursive: true });
    writeFileSync(join(outDir, id, 'solution.txt'), moves.map(moveName).join(' ') + '\n');
  }
  // Stage 2: budgeted improvement.
  for (const { id, cubie } of cubes) {
    if (cubie === null || isSolvedCubie(cubie)) continue;
    const incumbent = solutions.get(id);
    if (incumbent.length > 0 && incumbent.length <= 14) continue;
    const improved = improveCube(cubie, incumbent);
    if (improved !== null && improved.length < incumbent.length) {
      solutions.set(id, improved);
      writeFileSync(join(outDir, id, 'solution.txt'), improved.map(moveName).join(' ') + '\n');
    }
  }
}

function improveCube(cubie, incumbent) {
  let bestMoves = shortcutMoves(incumbent);
  if (!isSolvedCubie(applyMoves(cubie, bestMoves))) bestMoves = incumbent;
  let best = bestMoves.length;
  if (best > 14) {
    const merged = mergedImprove(cubie, bestMoves, stats.nodes + IMPROVE_NODE_BUDGET);
    if (merged.length < best && isSolvedCubie(applyMoves(cubie, merged))) { bestMoves = merged; best = merged.length; }
  }
  let windowImproved = false;
  if (best > 14) {
    const w2 = windowShorten(cubie, bestMoves, stats.nodes + WINDOW2_NODE_BUDGET);
    if (w2.length < best && isSolvedCubie(applyMoves(cubie, w2))) { bestMoves = w2; best = w2.length; windowImproved = true; }
  }
  if (best > 14 && windowImproved) {
    const tail2 = tailImprove(cubie, bestMoves, stats.nodes + WINDOW_NODE_BUDGET);
    if (tail2.length < best && isSolvedCubie(applyMoves(cubie, tail2))) { bestMoves = tail2; best = tail2.length; }
  }
  if (!isSolvedCubie(applyMoves(cubie, bestMoves))) return null;
  return bestMoves;
}

main();
