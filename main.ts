// Nonogram solver: exact line DP + propagation to a fixed point, bounded probing at the
// root, and depth-first search that branches over the placements of the most
// constrained line (falling back to a single-cell branch when a line has too many
// placements). Fully deterministic: the search is budgeted by counted work units
// (line solves), never by the wall clock, so two runs write the same bytes.
// Plain JavaScript in a .ts file (erasable syntax only), Node 22, no dependencies.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// ---------------------------------------------------------------------------
// Work budget: counted in line-solve units (one solveLine / placement count /
// placement enumeration pass = 1 unit). Deterministic across runs.
let work = 0;
let workLimit = 0;
const overBudget = () => work > workLimit;

// ---------------------------------------------------------------------------
// Line solver. solveLine(line, clue, out): every placement of the blocks that
// fits `line` is weighed; `out` gets the cells all placements agree on.
// Returns false on contradiction. Scratch buffers are module-level and sized
// for the largest line this program ever sees (70 cells, <= 35 blocks).
const MAXL = 128;
const MAXK = 64;
const fwd = new Uint8Array((MAXK + 1) * (MAXL + 1));
const bwd = new Uint8Array((MAXK + 1) * (MAXL + 2));
const filledPref = new Int32Array(MAXL + 1);
const emptyPref = new Int32Array(MAXL + 1);
const canEmpty = new Uint8Array(MAXL);
const fillDiff = new Int32Array(MAXL + 1);

function solveLine(line, clue, out) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    filledPref[i + 1] = filledPref[i] + (line[i] === FILLED ? 1 : 0);
    emptyPref[i + 1] = emptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noEmpty = (a, b) => emptyPref[b] - emptyPref[a] === 0;
  const noFilled = (a, b) => filledPref[b] - filledPref[a] === 0;
  const W1 = L + 1;
  const W2 = L + 2;
  // Scratch is reused across calls: clear the regions this call reads,
  // including the boundary cells the recurrences never write (fwd[j][0],
  // bwd[j][L] and bwd[j][L+1]).
  fwd.fill(0, 0, (k + 1) * W1);
  bwd.fill(0, 0, (k + 1) * W2);
  // fwd[j * W1 + i]: blocks 0..j-1 fit in [0, i).
  for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && fwd[base + i - 1]) ok = 1;
      else {
        const s = i - len;
        if (s >= 0 && noEmpty(s, i)) {
          if (j === 1) ok = fwd[s] ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1]) ok = 1;
        }
      }
      fwd[base + i] = ok;
    }
  }
  if (!fwd[k * W1 + L]) return false;
  // bwd[j * W2 + i]: blocks j..k-1 fit in [i, L).
  for (let i = 0; i <= L; i++) bwd[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && bwd[base + i + 1]) ok = 1;
      else {
        const e = i + len;
        if (e <= L && noEmpty(i, e)) {
          if (j === k - 1) ok = bwd[k * W2 + e] ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[next + e + 1]) ok = 1;
        }
      }
      bwd[base + i] = ok;
    }
  }
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    canEmpty[c] = 0;
    for (let j = 0; j <= k; j++) {
      if (fwd[j * W1 + c] && bwd[j * W2 + c + 1]) { canEmpty[c] = 1; break; }
    }
  }
  fillDiff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? fwd[s] : (s >= 1 && line[s - 1] !== FILLED && fwd[j * W1 + s - 1]);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      fillDiff[s]++;
      fillDiff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += fillDiff[c];
    if (line[c] === FILLED) { out[c] = FILLED; continue; }
    const f = run > 0;
    const e = canEmpty[c] === 1;
    if (!f && !e) return false;
    out[c] = f && e ? UNKNOWN : f ? FILLED : EMPTY;
  }
  return true;
}

// ---------------------------------------------------------------------------
// Placement counting / enumeration for one line (same DP, counting instead of
// deciding). countPlacements caps at cap + 1 so "many" is cheap to detect.
const cnt = new Float64Array((MAXK + 1) * (MAXL + 1));
const cntPref = new Int32Array(MAXL + 1);
const cntEmptyPref = new Int32Array(MAXL + 1);

function countPlacements(line, clue, cap) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    cntPref[i + 1] = cntPref[i] + (line[i] === FILLED ? 1 : 0);
    cntEmptyPref[i + 1] = cntEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => cntPref[b] - cntPref[a] === 0;
  const noEmpty = (a, b) => cntEmptyPref[b] - cntEmptyPref[a] === 0;
  const W = L + 1;
  cnt.fill(0, 0, (k + 1) * W); // reused scratch: clear, incl. cnt[j][0]
  for (let i = 0; i <= L; i++) cnt[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += cnt[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += cnt[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += cnt[prev + s - 1];
      }
      cnt[base + i] = v > cap ? cap + 1 : v;
    }
  }
  return cnt[k * W + L];
}

// Enumerate up to `limit` placements of the blocks on `line`, in deterministic
// order (block starts ascending, lexicographic). Each placement is an Int8Array
// of the whole line: FILLED inside blocks, EMPTY elsewhere. Returns the count
// found (<= limit); placements are appended to `out`.
function enumeratePlacements(line, clue, limit, out) {
  const L = line.length;
  const k = clue.length;
  // Reuse the fwd/bwd tables from a solveLine pass: run one first so the
  // tables describe this line. (solveLine returns false only on contradiction,
  // which the caller has already ruled out by propagating.)
  const tmp = new Int8Array(L);
  if (!solveLine(line, clue, tmp)) return 0;
  const W1 = L + 1;
  const W2 = L + 2;
  const starts = new Int32Array(k);
  let found = 0;
  const place = new Int8Array(L);
  const rec = (j, from) => {
    if (found >= limit) return;
    if (j === k) {
      place.fill(EMPTY);
      for (let b = 0; b < k; b++) {
        const s = starts[b];
        for (let c = s; c < s + clue[b]; c++) place[c] = FILLED;
      }
      out.push(place.slice());
      found++;
      return;
    }
    const len = clue[j];
    for (let s = from; s + len <= L; s++) {
      if (found >= limit) return;
      if (line[s] === EMPTY) continue;
      // block [s, s+len) must hold no EMPTY cell
      let bad = false;
      for (let c = s; c < s + len; c++) if (line[c] === EMPTY) { bad = true; break; }
      if (bad) continue;
      // separator before the block (unless first) must not be FILLED
      if (j > 0 && line[s - 1] === FILLED) continue;
      // prefix feasibility: first j blocks fit before s (with separator)
      const left = j === 0 ? fwd[s] : (s >= 1 && fwd[j * W1 + s - 1]);
      if (!left) continue;
      // suffix feasibility: remaining blocks fit after this one, and the
      // separator cell right after the block is not FILLED
      const e = s + len;
      const right = j === k - 1 ? bwd[k * W2 + e] : (e < L && line[e] !== FILLED && bwd[(j + 1) * W2 + e + 1]);
      if (!right) continue;
      starts[j] = s;
      rec(j + 1, e + 1);
    }
  };
  rec(0, 0);
  return found;
}

// ---------------------------------------------------------------------------
// Puzzle + propagation.
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0].split(' ').map(Number);
  const clue = (l) => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  const rows = lines.slice(1, 1 + height).map(clue);
  const cols = lines.slice(1 + height, 1 + height + width).map(clue);
  return { width, height, rows, cols };
}

function verify(puzzle, grid) {
  const { width: W, height: H, rows, cols } = puzzle;
  const clueOf = (cells) => {
    const out = [];
    let run = 0;
    for (const c of cells) {
      if (c === FILLED) run++;
      else if (run > 0) { out.push(run); run = 0; }
    }
    if (run > 0) out.push(run);
    return out;
  };
  const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < H; y++) if (!same(clueOf(grid.subarray(y * W, (y + 1) * W)), rows[y])) return false;
  for (let x = 0; x < W; x++) {
    const col = [];
    for (let y = 0; y < H; y++) col.push(grid[y * W + x]);
    if (!same(clueOf(col), cols[x])) return false;
  }
  return true;
}

// Line solving to a fixed point on `grid` (changed in place). Returns
// 'solved' | 'stuck' | 'contradiction' | 'budget'. `dirtyRows`/`dirtyCols`
// restrict the first pass; null means every line is dirty.
function propagate(puzzle, grid, dirtyRows = null, dirtyCols = null) {
  const { width: W, height: H, rows, cols } = puzzle;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const rowBuf = new Int8Array(W);
  const rowOut = new Int8Array(W);
  const colBuf = new Int8Array(H);
  const colOut = new Int8Array(H);
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) {
        rowBuf[x] = grid[y * W + x];
        if (rowBuf[x] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workLimit) return 'budget';
      if (!solveLine(rowBuf, rows[y], rowOut)) return 'contradiction';
      for (let x = 0; x < W; x++) {
        if (rowOut[x] !== rowBuf[x]) {
          grid[y * W + x] = rowOut[x];
          colDirty[x] = 1;
          more = true;
        }
      }
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) {
        colBuf[y] = grid[y * W + x];
        if (colBuf[y] === UNKNOWN) unknown++;
      }
      if (unknown === 0) continue;
      if (++work > workLimit) return 'budget';
      if (!solveLine(colBuf, cols[x], colOut)) return 'contradiction';
      for (let y = 0; y < H; y++) {
        if (colOut[y] !== colBuf[y]) {
          grid[y * W + x] = colOut[y];
          rowDirty[y] = 1;
          more = true;
        }
      }
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
  return verify(puzzle, grid) ? 'solved' : 'contradiction';
}

// Trial: copy the grid, set one cell, propagate only the affected lines.
function trial(puzzle, grid, cell, value) {
  const g = grid.slice();
  g[cell] = value;
  const { width: W, height: H } = puzzle;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[(cell / W) | 0] = 1;
  dc[cell % W] = 1;
  const status = propagate(puzzle, g, dr, dc);
  return { grid: g, status };
}

// ---------------------------------------------------------------------------
// Bounded probing at the root: for each unknown cell try both values; a value
// that contradicts is ruled out, cells both trials agree on are set. One pass
// over the cells, at most, and only while work remains.
function probeRoot(puzzle, grid) {
  let status = propagate(puzzle, grid);
  if (status !== 'stuck') return status;
  // Repeat passes until a full pass moves nothing: one pass only scratches
  // the surface, the forced cells of a pass unlock the next one's.
  for (let pass = 0; pass < 20; pass++) {
    let moved = false;
    for (let cell = 0; cell < grid.length; cell++) {
      if (overBudget()) return 'budget';
      if (grid[cell] !== UNKNOWN) continue;
      const a = trial(puzzle, grid, cell, FILLED);
      if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
      const b = trial(puzzle, grid, cell, EMPTY);
      if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
      if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        moved = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        moved = true;
      } else {
        let changed = false;
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i];
            changed = true;
          }
        }
        if (changed) {
          status = propagate(puzzle, grid);
          if (status !== 'stuck') return status;
          moved = true;
        }
      }
      if (a.status === 'budget' || b.status === 'budget') return 'budget';
    }
    if (!moved) break;
    status = propagate(puzzle, grid);
    if (status !== 'stuck') return status;
  }
  return 'stuck';
}

// ---------------------------------------------------------------------------
// Search. At a node: propagate, then (at shallow depth) probe the cells of
// the most constrained line, then branch on that line: over its placements
// when it has few, else on its most balanced unknown cell (by the share of
// placements that fill each cell). Branching stays on one line at a time, so
// a line is built up with propagation pruning every step, instead of
// scattering single-cell guesses across the grid.
const MAX_BRANCH_PLACEMENTS = 24;
const lineBuf = new Int8Array(MAXL);

// The line with the fewest unknown cells (rows first, lowest index wins ties).
function branchLine(puzzle, grid) {
  const { width: W, height: H } = puzzle;
  let best = null;
  for (let y = 0; y < H; y++) {
    let unk = 0;
    for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unk++;
    if (unk === 0) continue;
    if (!best || unk < best.unk) best = { isRow: true, idx: y, unk };
    if (unk === 1) break;
  }
  if (!best || best.unk > 1) {
    for (let x = 0; x < W; x++) {
      let unk = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unk++;
      if (unk === 0) continue;
      if (!best || unk < best.unk) best = { isRow: false, idx: x, unk };
      if (unk === 1) break;
    }
  }
  return best;
}

// Per-cell fill fractions of one line: frac[c] = the share of the line's
// placements that fill cell c. Forward/backward placement counts (Float64:
// counts can exceed 2^53, fractions stay meaningful).
const prefC = new Float64Array((MAXK + 1) * (MAXL + 1));
const suffC = new Float64Array((MAXK + 1) * (MAXL + 2));
const fracC = new Float64Array(MAXL);

function fillFractions(line, clue) {
  const L = line.length;
  const k = clue.length;
  for (let i = 0; i < L; i++) {
    cntPref[i + 1] = cntPref[i] + (line[i] === FILLED ? 1 : 0);
    cntEmptyPref[i + 1] = cntEmptyPref[i] + (line[i] === EMPTY ? 1 : 0);
  }
  const noFilled = (a, b) => cntPref[b] - cntPref[a] === 0;
  const noEmpty = (a, b) => cntEmptyPref[b] - cntEmptyPref[a] === 0;
  const W = L + 1;
  const W2 = L + 2;
  for (let i = 0; i <= L; i++) prefC[i] = noFilled(0, i) ? 1 : 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1];
    const base = j * W;
    const prev = (j - 1) * W;
    for (let i = 1; i <= L; i++) {
      let v = 0;
      if (line[i - 1] !== FILLED) v += prefC[base + i - 1];
      const s = i - len;
      if (s >= 0 && noEmpty(s, i)) {
        if (j === 1) v += prefC[s];
        else if (s >= 1 && line[s - 1] !== FILLED) v += prefC[prev + s - 1];
      }
      prefC[base + i] = v;
    }
  }
  const total = prefC[k * W + L];
  if (total === 0) return { total: 0, frac: fracC };
  for (let i = 0; i <= L; i++) suffC[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j];
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let v = 0;
      if (line[i] !== FILLED) v += suffC[base + i + 1];
      const e = i + len;
      if (e <= L && noEmpty(i, e)) {
        if (j === k - 1) v += suffC[k * W2 + e];
        else if (e < L && line[e] !== FILLED) v += suffC[next + e + 1];
      }
      suffC[base + i] = v;
    }
  }
  fracC.fill(0, 0, L);
  for (let j = 0; j < k; j++) {
    const len = clue[j];
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? (noFilled(0, s) ? 1 : 0) : (s >= 1 && line[s - 1] !== FILLED ? prefC[j * W + s - 1] : 0);
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1 ? (noFilled(e, L) ? 1 : 0) : (e < L && line[e] !== FILLED ? suffC[(j + 1) * W2 + e + 1] : 0);
      if (!right) continue;
      const w = left * right;
      for (let c = s; c < e; c++) fracC[c] += w;
    }
  }
  for (let c = 0; c < L; c++) fracC[c] /= total;
  return { total, frac: fracC };
}

// One round of probing restricted to the branch line's unknown cells: both
// values tried, contradictions force the other value, cells both trials agree
// on are set. Returns the status after a final propagation when it moved.
function probeLine(puzzle, grid, br) {
  const { width: W, height: H } = puzzle;
  const cells = [];
  if (br.isRow) {
    for (let x = 0; x < W; x++) if (grid[br.idx * W + x] === UNKNOWN) cells.push(br.idx * W + x);
  } else {
    for (let y = 0; y < H; y++) if (grid[y * W + br.idx] === UNKNOWN) cells.push(y * W + br.idx);
  }
  let moved = false;
  for (const cell of cells) {
    if (overBudget()) return 'budget';
    if (grid[cell] !== UNKNOWN) continue;
    const a = trial(puzzle, grid, cell, FILLED);
    if (a.status === 'solved') { grid.set(a.grid); return 'solved'; }
    const b = trial(puzzle, grid, cell, EMPTY);
    if (b.status === 'solved') { grid.set(b.grid); return 'solved'; }
    if (a.status === 'contradiction' && b.status === 'contradiction') return 'contradiction';
    if (a.status === 'contradiction') {
      grid.set(b.grid);
      moved = true;
    } else if (b.status === 'contradiction') {
      grid.set(a.grid);
      moved = true;
    } else {
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          changed = true;
        }
      }
      if (changed) moved = true;
    }
    if (a.status === 'budget' || b.status === 'budget') return 'budget';
  }
  if (!moved) return 'stuck';
  return propagate(puzzle, grid);
}

function search(puzzle, grid) {
  // Iterative DFS with an explicit stack to avoid recursion depth issues.
  // Each frame carries the dirty lines its branch changed, so settling a
  // child re-solves only the lines its assignment touched (the parent was
  // already at a fixed point): a full propagate per node would cost ~130
  // line solves, a dirty one ~2-10.
  const { width: W, height: H } = puzzle;
  const stack = [{ grid, tried: 0, branches: null, depth: 0, dr: null, dc: null }];
  while (stack.length > 0) {
    const frame = stack[stack.length - 1];
    if (frame.tried === 0) {
      let status = propagate(puzzle, frame.grid, frame.dr, frame.dc);
      if (status === 'stuck' && frame.depth <= 4) {
        const br0 = branchLine(puzzle, frame.grid);
        if (br0 && br0.unk <= 24) {
          status = probeLine(puzzle, frame.grid, br0); // propagates itself when it moves
        }
      }
      if (status === 'solved') return { solved: true, grid: frame.grid };
      if (status === 'contradiction' || status === 'budget') {
        stack.pop();
        if (status === 'budget') return { solved: false, grid, budget: true };
        continue;
      }
      const br = branchLine(puzzle, frame.grid);
      if (!br) { stack.pop(); continue; }
      if (overBudget()) return { solved: false, grid, budget: true };
      const { width: W, height: H } = puzzle;
      const len = br.isRow ? W : H;
      const clue = br.isRow ? puzzle.rows[br.idx] : puzzle.cols[br.idx];
      for (let i = 0; i < len; i++) {
        lineBuf[i] = br.isRow ? frame.grid[br.idx * W + i] : frame.grid[i * W + br.idx];
      }
      work += 5;
      const n = countPlacements(lineBuf.subarray(0, len), clue, MAX_BRANCH_PLACEMENTS);
      if (n >= 2 && n <= MAX_BRANCH_PLACEMENTS) {
        const placements = [];
        work++;
        enumeratePlacements(lineBuf.subarray(0, len), clue, n, placements);
        frame.branches = placements.map((p) => ({ kind: 'line', isRow: br.isRow, idx: br.idx, place: p }));
      } else {
        work += 10;
        const { frac } = fillFractions(lineBuf.subarray(0, len), clue);
        // Crossing-line demand: for a cell of this line, how much does the
        // line crossing it want it filled? (needed fills left over unknowns.)
        // Combine the row and column evidence (independent-evidence product)
        // and branch on the cell whose combined likelihood is most extreme,
        // trying that likelier value first.
        const otherDemand = new Float64Array(len);
        if (br.isRow) {
          for (let x = 0; x < W; x++) {
            let need = 0;
            let filled = 0;
            let unk = 0;
            for (let y = 0; y < H; y++) {
              const c = frame.grid[y * W + x];
              if (c === FILLED) filled++;
              else if (c === UNKNOWN) unk++;
            }
            need = puzzle.cols[x].reduce((s, v) => s + v, 0);
            otherDemand[x] = unk > 0 ? (need - filled) / unk : 0.5;
          }
        } else {
          for (let y = 0; y < H; y++) {
            let filled = 0;
            let unk = 0;
            for (let x = 0; x < W; x++) {
              const c = frame.grid[y * W + x];
              if (c === FILLED) filled++;
              else if (c === UNKNOWN) unk++;
            }
            const need = puzzle.rows[y].reduce((s, v) => s + v, 0);
            otherDemand[y] = unk > 0 ? (need - filled) / unk : 0.5;
          }
        }
        let cell = -1;
        let bestD = -1;
        let bestF = 0.5;
        for (let i = 0; i < len; i++) {
          const c = br.isRow ? br.idx * W + i : i * W + br.idx;
          if (frame.grid[c] !== UNKNOWN) continue;
          const pr = Math.min(0.99, Math.max(0.01, frac[i]));
          const pc = Math.min(0.99, Math.max(0.01, otherDemand[i]));
          const p = (pr * pc) / (pr * pc + (1 - pr) * (1 - pc));
          const d = Math.abs(p - 0.5);
          if (d > bestD) { bestD = d; cell = c; bestF = p; }
        }
        if (cell < 0) { stack.pop(); continue; }
        const order = bestF >= 0.5 ? [FILLED, EMPTY] : [EMPTY, FILLED];
        frame.branches = order.map((v) => ({ kind: 'cell', cell, value: v }));
      }
      frame.tried = 1;
    }
    if (frame.tried <= frame.branches.length) {
      const b = frame.branches[frame.tried - 1];
      frame.tried++;
      const g = frame.grid.slice();
      let dr = null;
      let dc = null;
      if (b.kind === 'line') {
        const { width: W } = puzzle;
        if (b.isRow) {
          for (let i = 0; i < b.place.length; i++) g[b.idx * W + i] = b.place[i];
          dr = new Uint8Array(puzzle.height); // placed row is full; its columns changed
          dc = new Uint8Array(puzzle.width).fill(1);
        } else {
          for (let i = 0; i < b.place.length; i++) g[i * W + b.idx] = b.place[i];
          dr = new Uint8Array(puzzle.height).fill(1);
          dc = new Uint8Array(puzzle.width);
        }
      } else {
        g[b.cell] = b.value;
        dr = new Uint8Array(puzzle.height);
        dc = new Uint8Array(puzzle.width);
        dr[(b.cell / W) | 0] = 1;
        dc[b.cell % W] = 1;
      }
      stack.push({ grid: g, tried: 0, branches: null, depth: frame.depth + 1, dr, dc });
    } else {
      stack.pop();
    }
    if (overBudget()) return { solved: false, grid, budget: true };
  }
  return { solved: false, grid, budget: false };
}

// ---------------------------------------------------------------------------
// Solve one puzzle with a work allowance. Returns the grid to write
// (unknowns become EMPTY, which keeps the answer in the stated format).
function solvePuzzle(puzzle, allowance) {
  work = 0;
  workLimit = allowance;
  const grid = new Int8Array(puzzle.width * puzzle.height);
  const root = process.env.MAKEFUN_NO_PROBE ? propagate(puzzle, grid) : probeRoot(puzzle, grid);
  if (root === 'solved') return grid;
  if (root === 'contradiction') return grid; // cannot happen on a valid puzzle; still answer in format
  if (root === 'budget') return grid;
  const r = search(puzzle, grid);
  return r.grid;
}

// ---------------------------------------------------------------------------
// Main: one run over the whole set, work split across the puzzles that remain.
const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles = ids.map((id) => ({
  id,
  puzzle: parsePuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8')),
}));

// Total work budget, split by puzzle size; a puzzle may use up to 3x its
// fair share of what is left, so an easy set leaves room for a hard puzzle.
const TOTAL_WORK = 400000;
let remaining = TOTAL_WORK;
const cells = puzzles.map((p) => p.puzzle.width * p.puzzle.height);
const totalCells = cells.reduce((s, v) => s + v, 0);
for (let k = 0; k < puzzles.length; k++) {
  const { id, puzzle } = puzzles[k];
  const left = puzzles.length - k;
  const share = Math.floor((remaining / left) * 1.5);
  const floorShare = Math.floor((TOTAL_WORK * cells[k]) / totalCells);
  const allowance = Math.min(remaining, Math.max(share, floorShare));
  const t0 = Date.now();
  const grid = solvePuzzle(puzzle, allowance);
  const solved = verify(puzzle, grid);
  if (process.env.MAKEFUN_DEBUG) console.error(`${id} ${puzzle.width}x${puzzle.height} work=${work}/${allowance} solved=${solved} ${Date.now() - t0}ms`);
  remaining -= work;
  if (remaining < 0) remaining = 0;
  const out = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid[y * puzzle.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), out.join('\n') + '\n');
}

