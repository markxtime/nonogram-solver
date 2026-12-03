// Nonogram solver: exact line solving (DP over clue blocks) to a fixed point,
// single-cell probing, and depth-first search with probing at each node.
// Pure, deterministic, work-budgeted (line-solve counts, never the clock):
// two runs on the same set write byte-identical outputs.
// Node 22, erasable TypeScript only; Node built-ins only.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function readPuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.split(' ').map(Number);
  const clue = (l: string): number[] => (l.trim() === '0' ? [] : l.trim().split(/\s+/).map(Number));
  return {
    width: width!,
    height: height!,
    rows: lines.slice(1, 1 + height!).map(clue),
    cols: lines.slice(1 + height!, 1 + height! + width!).map(clue),
  };
}

/**
 * One line solved exactly. `line` holds UNKNOWN/FILLED/EMPTY cells, `clue` the
 * block lengths. Writes the cells every consistent arrangement agrees on into
 * `out` (leaving the rest UNKNOWN) and returns true, or false on contradiction.
 *
 * Forward table f[j][i]: the first j blocks fit in the first i cells.
 * Backward table b[j][i]: blocks j..k-1 fit in cells [i, L).
 * A cell can be empty iff some split (j blocks before it, the rest after it)
 * is feasible; it can be filled iff some block covers it with feasible
 * flanks. Scratch arrays are caller-owned and reused (no allocation here).
 */
function solveLine(
  line: Int8Array, clue: number[], out: Int8Array,
  f: Uint8Array, b: Uint8Array, preE: Int32Array, preF: Int32Array,
  canEmpty: Uint8Array, canFill: Uint8Array,
): boolean {
  const L = line.length;
  const k = clue.length;
  const W1 = L + 1;
  const W2 = L + 2;
  preE[0] = 0;
  preF[0] = 0;
  for (let i = 0; i < L; i++) {
    preE[i + 1] = preE[i] + (line[i] === EMPTY ? 1 : 0);
    preF[i + 1] = preF[i] + (line[i] === FILLED ? 1 : 0);
  }
  const noEmpty = (a: number, c: number): boolean => preE[c] - preE[a] === 0;
  const noFilled = (a: number, c: number): boolean => preF[c] - preF[a] === 0;

  for (let i = 0; i <= L; i++) f[i] = noFilled(0, i) ? 1 : 0;
  // Boundary column (reused scratch is stale): no block fits in zero cells.
  for (let j = 1; j <= k; j++) f[j * W1] = 0;
  for (let j = 1; j <= k; j++) {
    const len = clue[j - 1]!;
    const base = j * W1;
    const prev = (j - 1) * W1;
    for (let i = 1; i <= L; i++) {
      let ok = 0;
      if (line[i - 1] !== FILLED && f[base + i - 1] === 1) ok = 1;
      const s = i - len;
      if (ok === 0 && s >= 0 && noEmpty(s, i)) {
        if (j === 1) {
          if (f[s] === 1) ok = 1;
        } else if (s >= 1 && line[s - 1] !== FILLED && f[prev + s - 1] === 1) {
          ok = 1;
        }
      }
      f[base + i] = ok;
    }
  }
  if (f[k * W1 + L] !== 1) return false;

  for (let i = 0; i <= L; i++) b[k * W2 + i] = noFilled(i, L) ? 1 : 0;
  // Boundary column (reused scratch is stale): no block fits past the end.
  for (let j = 0; j < k; j++) b[j * W2 + L] = 0;
  for (let j = k - 1; j >= 0; j--) {
    const len = clue[j]!;
    const base = j * W2;
    const next = (j + 1) * W2;
    for (let i = L - 1; i >= 0; i--) {
      let ok = 0;
      if (line[i] !== FILLED && b[base + i + 1] === 1) ok = 1;
      const e = i + len;
      if (ok === 0 && e <= L && noEmpty(i, e)) {
        if (j === k - 1) {
          if (b[k * W2 + e] === 1) ok = 1;
        } else if (e < L && line[e] !== FILLED && b[next + e + 1] === 1) {
          ok = 1;
        }
      }
      b[base + i] = ok;
    }
  }

  // Cells that can be empty: a split with j blocks before and the rest after.
  canEmpty.fill(0);
  for (let c = 0; c < L; c++) {
    if (line[c] === FILLED) continue;
    for (let j = 0; j <= k; j++) {
      if (f[j * W1 + c] === 1 && b[j * W2 + c + 1] === 1) {
        canEmpty[c] = 1;
        break;
      }
    }
  }
  // Cells that can be filled: some block covers them with feasible flanks.
  // Difference array: mark [s, e) for every feasible block placement, then
  // prefix-sum it (avoids re-marking each covered cell per placement).
  canFill.fill(0);
  const diff = preF; // reuse the prefix-sum scratch (no longer needed here)
  diff.fill(0, 0, L + 1);
  for (let j = 0; j < k; j++) {
    const len = clue[j]!;
    for (let s = 0; s + len <= L; s++) {
      if (!noEmpty(s, s + len)) continue;
      const left = j === 0 ? f[s] === 1 : s >= 1 && line[s - 1] !== FILLED && f[j * W1 + s - 1] === 1;
      if (!left) continue;
      const e = s + len;
      const right = j === k - 1
        ? b[k * W2 + e] === 1
        : e < L && line[e] !== FILLED && b[(j + 1) * W2 + e + 1] === 1;
      if (!right) continue;
      diff[s]++;
      diff[e]--;
    }
  }
  let run = 0;
  for (let c = 0; c < L; c++) {
    run += diff[c];
    if (run > 0) canFill[c] = 1;
  }
  for (let c = 0; c < L; c++) {
    const fl = canFill[c] === 1;
    const em = canEmpty[c] === 1;
    if (!fl && !em) return false;
    if (line[c] === FILLED) {
      if (!fl) return false;
      out[c] = FILLED;
    } else if (line[c] === EMPTY) {
      if (!em) return false;
      out[c] = EMPTY;
    } else {
      out[c] = fl && em ? UNKNOWN : fl ? FILLED : EMPTY;
    }
  }
  return true;
}

/** Scratch buffers for the line solver, sized for the largest line. */
class Engine {
  f: Uint8Array;
  b: Uint8Array;
  preE: Int32Array;
  preF: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  canEmpty: Uint8Array;
  canFill: Uint8Array;
  work: number;

  constructor(maxL: number, maxK: number) {
    this.f = new Uint8Array((maxK + 1) * (maxL + 1));
    this.b = new Uint8Array((maxK + 1) * (maxL + 2));
    this.preE = new Int32Array(maxL + 1);
    this.preF = new Int32Array(maxL + 1);
    this.rowBuf = new Int8Array(maxL);
    this.rowOut = new Int8Array(maxL);
    this.colBuf = new Int8Array(maxL);
    this.colOut = new Int8Array(maxL);
    this.canEmpty = new Uint8Array(maxL);
    this.canFill = new Uint8Array(maxL);
    this.work = 0;
  }

  // -1: contradiction, 1: changed cells, 0: consistent but unchanged.
  // Marks the perpendicular dirty flags for exactly the cells that changed.
  line(
    p: Puzzle, grid: Int8Array, y: number, x: number, isRow: boolean,
    rowDirty: Uint8Array, colDirty: Uint8Array,
  ): number {
    const clue = isRow ? p.rows[y]! : p.cols[x]!;
    const L = isRow ? p.width : p.height;
    // Buffers are sized to the largest line; use views of exactly this line's
    // length (solveLine reads line.length).
    const buf = (isRow ? this.rowBuf : this.colBuf).subarray(0, L);
    const out = (isRow ? this.rowOut : this.colOut).subarray(0, L);
    if (isRow) {
      for (let i = 0; i < L; i++) buf[i] = grid[y * p.width + i]!;
    } else {
      for (let i = 0; i < L; i++) buf[i] = grid[i * p.width + x]!;
    }
    this.work++;
    if (!solveLine(buf, clue, out, this.f, this.b, this.preE, this.preF, this.canEmpty, this.canFill)) return -1;
    let changed = false;
    if (isRow) {
      for (let i = 0; i < L; i++) {
        if (out[i] !== buf[i]) {
          grid[y * p.width + i] = out[i]!;
          colDirty[i] = 1;
          changed = true;
        }
      }
    } else {
      for (let i = 0; i < L; i++) {
        if (out[i] !== buf[i]) {
          grid[i * p.width + x] = out[i]!;
          rowDirty[i] = 1;
          changed = true;
        }
      }
    }
    return changed ? 1 : 0;
  }
}

type Status = 'solved' | 'stuck' | 'contradiction';

/** Line solving to a fixed point, from the dirty lines given. */
function lineSolve(
  eng: Engine, p: Puzzle, grid: Int8Array, budget: number,
  dirtyRows: Uint8Array | null, dirtyCols: Uint8Array | null,
): { status: Status; work: number } {
  const W = p.width;
  const H = p.height;
  const rowDirty = dirtyRows ?? new Uint8Array(H).fill(1);
  const colDirty = dirtyCols ?? new Uint8Array(W).fill(1);
  const startWork = eng.work;
  for (let more = true; more;) {
    more = false;
    for (let y = 0; y < H; y++) {
      if (!rowDirty[y]) continue;
      rowDirty[y] = 0;
      let unknown = 0;
      for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      if (eng.work - startWork >= budget) return { status: 'stuck', work: eng.work - startWork };
      const r = eng.line(p, grid, y, 0, true, rowDirty, colDirty);
      if (r === -1) return { status: 'contradiction', work: eng.work - startWork };
      if (r === 1) more = true;
    }
    for (let x = 0; x < W; x++) {
      if (!colDirty[x]) continue;
      colDirty[x] = 0;
      let unknown = 0;
      for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
      if (unknown === 0) continue;
      if (eng.work - startWork >= budget) return { status: 'stuck', work: eng.work - startWork };
      const r = eng.line(p, grid, 0, x, false, rowDirty, colDirty);
      if (r === -1) return { status: 'contradiction', work: eng.work - startWork };
      if (r === 1) more = true;
    }
  }
  for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return { status: 'stuck', work: eng.work - startWork };
  return { status: verify(p, grid) ? 'solved' : 'contradiction', work: eng.work - startWork };
}

function verify(p: Puzzle, grid: Int8Array): boolean {
  const same = (a: number[], b: number[]): boolean => a.length === b.length && a.every((v, i) => v === b[i]);
  for (let y = 0; y < p.height; y++) {
    if (!same(lineClue(grid, y * p.width, p.width, 1), p.rows[y]!)) return false;
  }
  for (let x = 0; x < p.width; x++) {
    if (!same(lineClue(grid, x, p.height, p.width), p.cols[x]!)) return false;
  }
  return true;
}

function lineClue(grid: Int8Array, start: number, len: number, step: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < len; i++) {
    const c = grid[start + i * step]!;
    if (c === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

function countUnknown(grid: Int8Array): number {
  let n = 0;
  for (const c of grid) if (c === UNKNOWN) n++;
  return n;
}

/** One cell set, line-solved on a copy: the copy and its status. */
function trial(
  eng: Engine, p: Puzzle, grid: Int8Array, cell: number, value: number, budget: number,
): { grid: Int8Array; status: Status } {
  const g = grid.slice();
  g[cell] = value;
  const W = p.width;
  const H = p.height;
  const dr = new Uint8Array(H);
  const dc = new Uint8Array(W);
  dr[((cell / W) | 0)] = 1;
  dc[cell % W] = 1;
  const r = lineSolve(eng, p, g, budget, dr, dc);
  return { grid: g, status: r.status };
}

/**
 * Probing: line solve, then every unknown cell tried both ways; a value that
 * contradicts is ruled out, and cells both trials agree on are set. Repeats
 * until a full pass moves nothing or the work budget is spent. Stops early
 * when a pass fixes almost nothing (probing is not paying off here).
 */
function probe(
  eng: Engine, p: Puzzle, grid: Int8Array, budget: number,
): { status: Status; work: number; fixed: number } {
  const startWork = eng.work;
  const spent = (): number => eng.work - startWork;
  let fixedTotal = 0;
  const r = lineSolve(eng, p, grid, budget);
  if (r.status !== 'stuck' || spent() >= budget) return { status: r.status, work: spent(), fixed: 0 };
  for (let moved = true; moved;) {
    moved = false;
    const before = countUnknown(grid);
    for (let cell = 0; cell < grid.length; cell++) {
      if (grid[cell] !== UNKNOWN) continue;
      if (spent() >= budget) return { status: 'stuck', work: spent(), fixed: fixedTotal };
      const a = trial(eng, p, grid, cell, FILLED, budget - spent());
      if (a.status === 'solved') {
        grid.set(a.grid);
        return { status: 'solved', work: spent(), fixed: fixedTotal + (before - countUnknown(grid)) };
      }
      const b = trial(eng, p, grid, cell, EMPTY, budget - spent());
      if (b.status === 'solved' && a.status === 'contradiction') {
        grid.set(b.grid);
        return { status: 'solved', work: spent(), fixed: fixedTotal + (before - countUnknown(grid)) };
      }
      if (a.status === 'contradiction' && b.status === 'contradiction') {
        return { status: 'contradiction', work: spent(), fixed: fixedTotal };
      }
      let changed = false;
      if (a.status === 'contradiction') {
        grid.set(b.grid);
        changed = true;
      } else if (b.status === 'contradiction') {
        grid.set(a.grid);
        changed = true;
      } else {
        for (let i = 0; i < grid.length; i++) {
          if (grid[i] === UNKNOWN && a.grid[i] !== UNKNOWN && a.grid[i] === b.grid[i]) {
            grid[i] = a.grid[i]!;
            changed = true;
          }
        }
        if (changed) {
          const rr = lineSolve(eng, p, grid, budget - spent());
          if (rr.status !== 'stuck') return { status: rr.status, work: spent(), fixed: fixedTotal + (before - countUnknown(grid)) };
        }
      }
      if (changed) moved = true;
    }
    const fixedThisPass = before - countUnknown(grid);
    fixedTotal += fixedThisPass;
    // A pass that fixes almost nothing is not worth another: probing stalls.
    if (fixedThisPass < Math.max(4, Math.floor(grid.length / 200))) break;
  }
  return { status: 'stuck', work: spent(), fixed: fixedTotal };
}

/** The unknown cell to branch on: first unknown cell of the line with the fewest unknown cells. */
function branchCell(p: Puzzle, grid: Int8Array): number {
  const W = p.width;
  const H = p.height;
  let best = -1;
  let bestCount = Infinity;
  for (let y = 0; y < H; y++) {
    let n = 0;
    let first = -1;
    for (let x = 0; x < W; x++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  for (let x = 0; x < W; x++) {
    let n = 0;
    let first = -1;
    for (let y = 0; y < H; y++) {
      if (grid[y * W + x] === UNKNOWN) {
        n++;
        if (first < 0) first = y * W + x;
      }
    }
    if (n > 0 && n < bestCount) {
      bestCount = n;
      best = first;
    }
  }
  return best;
}

interface SolveResult {
  grid: Int8Array;
  solved: boolean;
  work: number;
  nodes: number;
}

/**
 * Solve one puzzle within a work budget (line solves). Phases: line solve,
 * probe, then depth-first search with probing at each node (probing only at
 * shallow depth: deeper nodes use line solving alone, which is far cheaper).
 */
function solvePuzzle(eng: Engine, p: Puzzle, probeBudget: number, dfsBudget: number): SolveResult {
  const startWork = eng.work;
  const grid = new Int8Array(p.width * p.height);
  const ls = lineSolve(eng, p, grid, probeBudget);
  if (process.env.NONO_DEBUG) {
    console.error(`  root lineSolve: ${ls.status} work=${ls.work} unknown=${countUnknown(grid)}`);
  }
  if (ls.status === 'solved') return { grid, solved: true, work: eng.work - startWork, nodes: 0 };
  if (ls.status === 'contradiction') return { grid, solved: false, work: eng.work - startWork, nodes: 0 };
  const pr = probe(eng, p, grid, probeBudget - (eng.work - startWork));
  if (process.env.NONO_DEBUG) {
    console.error(`  root probe: ${pr.status} work=${pr.work} fixed=${pr.fixed} unknown=${countUnknown(grid)}`);
  }
  if (pr.status === 'solved') return { grid, solved: true, work: eng.work - startWork, nodes: 0 };
  if (pr.status === 'contradiction') return { grid, solved: false, work: eng.work - startWork, nodes: 0 };

  const budget = eng.work - startWork + dfsBudget;

  let nodes = 0;
  let solution: Int8Array | null = null;
  const visit = (g: Int8Array, depth: number, branched: number): void => {
    if (solution || eng.work - startWork >= budget) return;
    nodes++;
    const gg = g.slice();
    if (branched >= 0) {
      // The parent set one cell; settle from that cell's row and column only.
      const W = p.width;
      const H = p.height;
      const dr = new Uint8Array(H);
      const dc = new Uint8Array(W);
      dr[((branched / W) | 0)] = 1;
      dc[branched % W] = 1;
      const unknown = countUnknown(gg);
      // Probing is worth it only when few cells are left (it tries every
      // unknown cell); with thousands left it burns the budget for nothing.
      const useProbe = depth >= 1 && depth <= 2 && unknown < 500;
      const status = useProbe
        ? probe(eng, p, gg, budget - (eng.work - startWork)).status
        : lineSolve(eng, p, gg, budget - (eng.work - startWork), dr, dc).status;
      if (status === 'contradiction' || eng.work - startWork >= budget) return;
      if (status === 'solved') {
        solution = gg;
        return;
      }
    }
    const cell = branchCell(p, gg);
    if (cell < 0) return;
    for (const v of [FILLED, EMPTY]) {
      const g2 = gg.slice();
      g2[cell] = v;
      visit(g2, depth + 1, cell);
      if (solution || eng.work - startWork >= budget) return;
    }
  };
  visit(grid, 0, -1);
  if (solution) return { grid: solution, solved: true, work: eng.work - startWork, nodes };
  // Best effort: the propagated grid, unknowns written empty (valid format).
  return { grid, solved: false, work: eng.work - startWork, nodes };
}

function gridText(p: Puzzle, grid: Int8Array): string {
  const out: string[] = [];
  for (let y = 0; y < p.height; y++) {
    let row = '';
    for (let x = 0; x < p.width; x++) row += grid[y * p.width + x] === FILLED ? '#' : '.';
    out.push(row);
  }
  return out.join('\n') + '\n';
}

// Work budgets (line solves) per puzzle by size. Probing is what solves the
// "cascade" puzzles, so it gets the generous share; depth-first search after
// a failed probe almost never finishes a hard puzzle, so it gets a small one.
// The whole set is ordered smallest first so cheap puzzles finish first.
function budgetsFor(p: Puzzle): { probe: number; dfs: number } {
  const n = p.width * p.height;
  if (n <= 900) return { probe: 40_000, dfs: 40_000 };
  if (n <= 2500) return { probe: 160_000, dfs: 40_000 };
  return { probe: 160_000, dfs: 20_000 };
}

const I = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const O = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
const ids = readdirSync(I).sort();
const puzzles: { id: string; p: Puzzle }[] = [];
let maxL = 0;
let maxK = 0;
for (const id of ids) {
  const p = readPuzzle(readFileSync(join(I, id, 'puzzle.txt'), 'utf8'));
  puzzles.push({ id, p });
  maxL = Math.max(maxL, p.width, p.height);
  for (const c of [...p.rows, ...p.cols]) maxK = Math.max(maxK, c.length);
}
puzzles.sort((a, b) => a.p.width * a.p.height - b.p.width * b.p.height);
const eng = new Engine(maxL, maxK);
for (const { id, p } of puzzles) {
  const b = budgetsFor(p);
  const r = solvePuzzle(eng, p, b.probe, b.dfs);
  if (process.env.NONO_DEBUG) {
    console.error(`${id} ${p.width}x${p.height} solved=${r.solved} work=${r.work} nodes=${r.nodes}`);
  }
  mkdirSync(join(O, id), { recursive: true });
  writeFileSync(join(O, id, 'solution.txt'), gridText(p, r.grid));
}
