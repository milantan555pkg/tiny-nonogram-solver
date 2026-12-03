// Nonogram solver: exact line propagation (forward/backward DP over block
// placements) to a fixed point, full probing (every unknown cell tried both
// ways, keeping what all trials agree on), plus deterministic backtracking
// search when probing stalls. The search branches on the line with the
// fewest consistent placements, trials every placement of that line, keeps
// the cells all surviving trials agree on, and recurses. All budgets are
// counted in line solves / search nodes, never wall-clock time, so two runs
// produce byte-identical output. No dependencies beyond node:fs / node:path.
//
// Usage: MAKEFUN_INPUT_DIR=<dir> MAKEFUN_OUTPUT_DIR=<dir> node main.ts
// Defaults: /input and /output. Writes <output>/<id>/solution.txt per id.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const UNKNOWN = 0;
const FILLED = 1;
const EMPTY = 2;

// Deterministic work budgets (counted in line solves / search nodes).
// A puzzle that exhausts its budget is answered with its best partial grid
// (unknowns left empty) so every instance is always answered in the valid
// format. The probe cap bounds how much probing one search node may spend;
// the per-puzzle cap bounds one puzzle, and the global cap bounds the whole
// run, so a few very hard puzzles cannot eat the 60 s wall for the set.
const WORK_PER_PUZZLE = 250000;
const GLOBAL_WORK_BUDGET = 450000;
const NODES_PER_PUZZLE = 100000;
const PROBE_CAP_ROOT = 4000000;
const PROBE_CAP_NODE = 30000;
const PROBE_PASSES_ROOT = 100;
// Search nodes at or below this depth also get one probing pass (in
// addition to the full root probe in solve()). 0 means the root only.
const PROBE_DEPTH = 0;
// Branch on whole-line placements while the chosen line has at most this
// many consistent placements; otherwise branch on a single cell.
const PLACE_CAP = 24;

interface Puzzle {
  width: number;
  height: number;
  rows: number[][];
  cols: number[][];
}

function parsePuzzle(text: string): Puzzle {
  const lines = text.trim().split('\n');
  const [width, height] = lines[0]!.trim().split(/\s+/).map(Number);
  const clue = (l: string): number[] => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  const rows: number[][] = [];
  const cols: number[][] = [];
  for (let y = 0; y < height; y++) rows.push(clue(lines[1 + y] ?? '0'));
  for (let x = 0; x < width; x++) cols.push(clue(lines[1 + height + x] ?? '0'));
  return { width, height, rows, cols };
}

function sameClue(a: number[], b: number[]): boolean {
  return a.length === b.length && a.every((v, i) => v === b[i]);
}

function lineClueOf(grid: Int8Array, start: number, step: number, n: number): number[] {
  const out: number[] = [];
  let run = 0;
  for (let i = 0; i < n; i++) {
    if (grid[start + i * step] === FILLED) run++;
    else if (run > 0) {
      out.push(run);
      run = 0;
    }
  }
  if (run > 0) out.push(run);
  return out;
}

type Status = 'solved' | 'stuck' | 'contradiction' | 'budget';

class Solver {
  W: number;
  H: number;
  rows: number[][];
  cols: number[][];
  work = 0;
  nodes = 0;
  outOfBudget = false;
  // The line-solve budget for this puzzle (per-puzzle cap, possibly
  // reduced by the run's remaining global budget). Set by the driver.
  limit = WORK_PER_PUZZLE;
  // Reused scratch, sized to the longest line / longest clue in the puzzle.
  maxL: number;
  maxK: number;
  fwd: Uint8Array;
  bwd: Uint8Array;
  emptyBefore: Int32Array;
  filledBefore: Int32Array;
  cnt: Int32Array;
  rowBuf: Int8Array;
  rowOut: Int8Array;
  colBuf: Int8Array;
  colOut: Int8Array;
  pickRow: Int8Array;
  pickCol: Int8Array;
  trialRowDirty: Uint8Array;
  trialColDirty: Uint8Array;

  constructor(p: Puzzle) {
    this.W = p.width;
    this.H = p.height;
    this.rows = p.rows;
    this.cols = p.cols;
    this.maxL = Math.max(p.width, p.height);
    this.maxK = 0;
    for (const c of [...p.rows, ...p.cols]) if (c.length > this.maxK) this.maxK = c.length;
    const L = this.maxL;
    const K = this.maxK;
    this.fwd = new Uint8Array((K + 1) * (L + 1));
    this.bwd = new Uint8Array((K + 1) * (L + 2));
    this.emptyBefore = new Int32Array(L + 1);
    this.filledBefore = new Int32Array(L + 1);
    this.cnt = new Int32Array((K + 1) * (L + 1));
    this.rowBuf = new Int8Array(p.width);
    this.rowOut = new Int8Array(p.width);
    this.colBuf = new Int8Array(p.height);
    this.colOut = new Int8Array(p.height);
    this.pickRow = new Int8Array(p.width);
    this.pickCol = new Int8Array(p.height);
    this.trialRowDirty = new Uint8Array(p.height);
    this.trialColDirty = new Uint8Array(p.width);
  }

  // -- Line DP -------------------------------------------------------------
  //
  // fwd[j * w1 + i]: blocks 0..j-1 fit inside cells [0, i), covering every
  // FILLED cell there. bwd[j * w2 + i]: blocks j..k-1 fit inside [i, L).
  // Returns false when no placement of the clue fits the known cells.

  private buildTables(line: Int8Array, clue: number[]): boolean {
    const L = line.length;
    const k = clue.length;
    const { fwd, bwd, emptyBefore, filledBefore } = this;
    const w1 = L + 1;
    const w2 = L + 2;
    // Zero the tables: the recurrences never write the boundary cells
    // fwd[j][0] (j>=1) and bwd[j][L] (j<k), which must read as 0, and the
    // scratch is shared across lines of different lengths.
    fwd.fill(0);
    bwd.fill(0);
    for (let i = 0; i < L; i++) {
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
    }
    const noEmpty = (a: number, b: number): boolean => emptyBefore[b] - emptyBefore[a] === 0;
    const noFilled = (a: number, b: number): boolean => filledBefore[b] - filledBefore[a] === 0;
    for (let i = 0; i <= L; i++) fwd[i] = noFilled(0, i) ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * w1;
      const prev = (j - 1) * w1;
      for (let i = 1; i <= L; i++) {
        let ok = 0;
        if (fwd[base + i - 1] === 1 && line[i - 1] !== FILLED) {
          ok = 1;
        } else {
          const s = i - len;
          if (s >= 0 && noEmpty(s, i)) {
            if (j === 1) {
              if (fwd[s] === 1) ok = 1;
            } else if (s >= 1 && line[s - 1] !== FILLED && fwd[prev + s - 1] === 1) {
              ok = 1;
            }
          }
        }
        fwd[base + i] = ok;
      }
    }
    if (fwd[k * w1 + L] !== 1) return false;
    for (let i = 0; i <= L; i++) bwd[k * w2 + i] = noFilled(i, L) ? 1 : 0;
    for (let j = k - 1; j >= 0; j--) {
      const len = clue[j]!;
      const base = j * w2;
      const next = (j + 1) * w2;
      for (let i = L - 1; i >= 0; i--) {
        let ok = 0;
        if (line[i] !== FILLED && bwd[base + i + 1] === 1) {
          ok = 1;
        } else {
          const e = i + len;
          if (e <= L && noEmpty(i, e)) {
            if (j === k - 1) {
              if (bwd[k * w2 + e] === 1) ok = 1;
            } else if (e < L && line[e] !== FILLED && bwd[next + e + 1] === 1) {
              ok = 1;
            }
          }
        }
        bwd[base + i] = ok;
      }
    }
    return true;
  }

  // Solve one line exactly: write into `out` every cell all consistent
  // placements agree on (FILLED / EMPTY / UNKNOWN). Returns false on
  // contradiction. `line` itself is not modified.
  solveLine(line: Int8Array, clue: number[], out: Int8Array): boolean {
    const L = line.length;
    const k = clue.length;
    if (!this.buildTables(line, clue)) return false;
    const { fwd, bwd, emptyBefore } = this;
    const w1 = L + 1;
    const w2 = L + 2;
    for (let c = 0; c < L; c++) {
      if (line[c] === FILLED) {
        out[c] = FILLED;
        continue;
      }
      let canEmpty = 0;
      for (let j = 0; j <= k; j++) {
        if (fwd[j * w1 + c] === 1 && bwd[j * w2 + c + 1] === 1) {
          canEmpty = 1;
          break;
        }
      }
      let canFill = 0;
      for (let j = 0; j < k && canFill === 0; j++) {
        const len = clue[j]!;
        const sMin = Math.max(0, c - len + 1);
        const sMax = Math.min(c, L - len);
        for (let s = sMin; s <= sMax; s++) {
          const e = s + len;
          if (emptyBefore[e] - emptyBefore[s] !== 0) continue;
          let left = 0;
          if (j === 0) left = fwd[s] === 1 ? 1 : 0;
          else if (s >= 1 && line[s - 1] !== FILLED && fwd[j * w1 + s - 1] === 1) left = 1;
          if (left === 0) continue;
          let right = 0;
          if (j === k - 1) right = bwd[k * w2 + e] === 1 ? 1 : 0;
          else if (e < L && line[e] !== FILLED && bwd[(j + 1) * w2 + e + 1] === 1) right = 1;
          if (right === 1) {
            canFill = 1;
            break;
          }
        }
      }
      if (canEmpty === 0 && canFill === 0) return false;
      out[c] = canFill === 1 && canEmpty === 1 ? UNKNOWN : canFill === 1 ? FILLED : EMPTY;
    }
    return true;
  }

  // Count the placements of a line's clue consistent with its known cells,
  // stopping as soon as the count exceeds `cap` (returns cap + 1 then).
  countPlacements(line: Int8Array, clue: number[], cap: number): number {
    const L = line.length;
    const k = clue.length;
    const { cnt, emptyBefore, filledBefore } = this;
    const w = L + 1;
    // Zero the table: cnt[j][0] (j>=1) is never written by the recurrence
    // but is read, and must be 0; the scratch is shared across lines of
    // different lengths.
    cnt.fill(0);
    for (let i = 0; i < L; i++) {
      filledBefore[i + 1] = filledBefore[i] + (line[i] === FILLED ? 1 : 0);
      emptyBefore[i + 1] = emptyBefore[i] + (line[i] === EMPTY ? 1 : 0);
    }
    for (let i = 0; i <= L; i++) cnt[i] = filledBefore[i] === 0 ? 1 : 0;
    for (let j = 1; j <= k; j++) {
      const len = clue[j - 1]!;
      const base = j * w;
      const prev = (j - 1) * w;
      for (let i = 1; i <= L; i++) {
        let n = line[i - 1] !== FILLED ? cnt[base + i - 1] : 0;
        const s = i - len;
        if (s >= 0 && emptyBefore[i] - emptyBefore[s] === 0) {
          if (j === 1) n += cnt[s];
          else if (s >= 1 && line[s - 1] !== FILLED) n += cnt[prev + s - 1];
        }
        cnt[base + i] = n > cap ? cap + 1 : n;
      }
    }
    return cnt[k * w + L];
  }

  // Enumerate up to `cap` placements of a line's clue consistent with its
  // known cells. Each placement is a full line (FILLED inside blocks, EMPTY
  // elsewhere), in deterministic left-to-right order.
  enumPlacements(line: Int8Array, clue: number[], cap: number): Int8Array[] {
    const L = line.length;
    const k = clue.length;
    const out: Int8Array[] = [];
    if (!this.buildTables(line, clue)) return out;
    const { bwd, emptyBefore, filledBefore } = this;
    const w2 = L + 2;
    const cur = new Int8Array(L).fill(EMPTY);
    const place = (j: number, from: number): void => {
      if (out.length >= cap) return;
      if (j === k) {
        for (let i = from; i < L; i++) if (line[i] === FILLED) return;
        out.push(cur.slice());
        return;
      }
      const len = clue[j]!;
      let rem = 0;
      for (let m = j + 1; m < k; m++) rem += clue[m]! + 1;
      const last = L - len - rem;
      for (let s = from; s <= last; s++) {
        if (out.length >= cap) return;
        if (emptyBefore[s + len] - emptyBefore[s] !== 0) continue;
        // Every cell between the previous block's end and this block's
        // start is a gap cell, so none of them may be FILLED: the earlier
        // blocks are already fixed, so the global fwd table (which could
        // cover such a cell with a differently placed earlier block) is
        // not a valid check here.
        const gapStart = j === 0 ? 0 : from - 1;
        if (filledBefore[s] - filledBefore[gapStart] !== 0) continue;
        const e = s + len;
        let right = 0;
        if (j === k - 1) right = bwd[k * w2 + e] === 1 ? 1 : 0;
        else if (e < L && line[e] !== FILLED && bwd[(j + 1) * w2 + e + 1] === 1) right = 1;
        if (right === 0) continue;
        for (let i = s; i < e; i++) cur[i] = FILLED;
        place(j + 1, e + 1);
        for (let i = s; i < e; i++) cur[i] = EMPTY;
      }
    };
    place(0, 0);
    return out;
  }

  // -- Propagation ---------------------------------------------------------

  private solveRowInto(grid: Int8Array, y: number, colDirty: Uint8Array): boolean {
    const W = this.W;
    for (let x = 0; x < W; x++) this.rowBuf[x] = grid[y * W + x];
    this.work++;
    if (this.work > this.limit) {
      this.outOfBudget = true;
      return false;
    }
    if (!this.solveLine(this.rowBuf, this.rows[y]!, this.rowOut)) return false;
    for (let x = 0; x < W; x++) {
      if (this.rowOut[x] !== this.rowBuf[x]) {
        grid[y * W + x] = this.rowOut[x];
        colDirty[x] = 1;
      }
    }
    return true;
  }

  private solveColInto(grid: Int8Array, x: number, rowDirty: Uint8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) this.colBuf[y] = grid[y * W + x];
    this.work++;
    if (this.work > this.limit) {
      this.outOfBudget = true;
      return false;
    }
    if (!this.solveLine(this.colBuf, this.cols[x]!, this.colOut)) return false;
    for (let y = 0; y < H; y++) {
      if (this.colOut[y] !== this.colBuf[y]) {
        grid[y * W + x] = this.colOut[y];
        rowDirty[y] = 1;
      }
    }
    return true;
  }

  // Line propagation to a fixed point. `rowDirty`/`colDirty` say which
  // lines still need solving; all-ones when null.
  propagate(grid: Int8Array, rowDirtyIn: Uint8Array | null, colDirtyIn: Uint8Array | null): Status {
    const { W, H } = this;
    const rowDirty = rowDirtyIn ?? new Uint8Array(H).fill(1);
    const colDirty = colDirtyIn ?? new Uint8Array(W).fill(1);
    for (let more = true; more; ) {
      more = false;
      for (let y = 0; y < H; y++) {
        if (rowDirty[y] === 0) continue;
        rowDirty[y] = 0;
        let unknown = 0;
        for (let x = 0; x < W; x++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveRowInto(grid, y, colDirty)) {
          return this.outOfBudget ? 'budget' : 'contradiction';
        }
      }
      for (let x = 0; x < W; x++) {
        if (colDirty[x] === 0) continue;
        colDirty[x] = 0;
        let unknown = 0;
        for (let y = 0; y < H; y++) if (grid[y * W + x] === UNKNOWN) unknown++;
        if (unknown === 0) continue;
        if (!this.solveColInto(grid, x, rowDirty)) {
          return this.outOfBudget ? 'budget' : 'contradiction';
        }
      }
      for (let y = 0; y < H; y++) if (rowDirty[y] === 1) {
        more = true;
        break;
      }
      if (!more) {
        for (let x = 0; x < W; x++) if (colDirty[x] === 1) {
          more = true;
          break;
        }
      }
    }
    for (let i = 0; i < grid.length; i++) if (grid[i] === UNKNOWN) return 'stuck';
    return this.verify(grid) ? 'solved' : 'contradiction';
  }

  verify(grid: Int8Array): boolean {
    const { W, H } = this;
    for (let y = 0; y < H; y++) {
      if (!sameClue(lineClueOf(grid, y * W, 1, W), this.rows[y]!)) return false;
    }
    for (let x = 0; x < W; x++) {
      if (!sameClue(lineClueOf(grid, x, W, H), this.cols[x]!)) return false;
    }
    return true;
  }

  // -- Probing -------------------------------------------------------------
  //
  // Line solving, then every unknown cell tried both ways: a value that
  // contradicts is ruled out (the other value, and everything it forces,
  // is kept), and the cells both trials agree on are kept. Repeats until
  // a full pass moves nothing. `workCap` bounds the work this call may
  // spend (a local cap: hitting it just stops probing with 'stuck').

  probe(grid: Int8Array, workCap: number, maxPasses: number, skipPropagate = false): Status {
    let st: Status = 'stuck';
    if (!skipPropagate) {
      st = this.propagate(grid, null, null);
      if (st !== 'stuck') return st;
    }
    const { W, H } = this;
    const cap = this.work + workCap;
    for (let pass = 0; pass < maxPasses; pass++) {
      let changed = false;
      for (let cell = 0; cell < grid.length; cell++) {
        if (grid[cell] !== UNKNOWN) continue;
        if (this.work > cap || this.outOfBudget) {
          const s = this.propagate(grid, null, null);
          return this.outOfBudget ? 'budget' : s === 'contradiction' ? 'contradiction' : 'stuck';
        }
        const y = (cell / W) | 0;
        const x = cell % W;
        // Trial FILLED.
        const gF = grid.slice();
        gF[cell] = FILLED;
        this.trialRowDirty.fill(0);
        this.trialColDirty.fill(0);
        this.trialRowDirty[y] = 1;
        this.trialColDirty[x] = 1;
        const stF = this.propagate(gF, this.trialRowDirty, this.trialColDirty);
        if (stF === 'solved') {
          grid.set(gF);
          return 'solved';
        }
        if (stF === 'budget') return 'budget';
        // Trial EMPTY.
        const gE = grid.slice();
        gE[cell] = EMPTY;
        this.trialRowDirty.fill(0);
        this.trialColDirty.fill(0);
        this.trialRowDirty[y] = 1;
        this.trialColDirty[x] = 1;
        const stE = this.propagate(gE, this.trialRowDirty, this.trialColDirty);
        if (stE === 'solved') {
          grid.set(gE);
          return 'solved';
        }
        if (stE === 'budget') return 'budget';
        if (stF === 'contradiction' && stE === 'contradiction') return 'contradiction';
        if (stF === 'contradiction') {
          grid.set(gE);
          changed = true;
        } else if (stE === 'contradiction') {
          grid.set(gF);
          changed = true;
        } else {
          let setAny = false;
          for (let i = 0; i < grid.length; i++) {
            if (grid[i] === UNKNOWN && gF[i] !== UNKNOWN && gF[i] === gE[i]) {
              grid[i] = gF[i];
              changed = true;
              setAny = true;
            }
          }
          if (setAny) {
            // The intersection just set cells; restore the fixed point
            // before the next trial, or trials work from a stale grid
            // and miss deductions.
            const s = this.propagate(grid, null, null);
            if (s === 'solved') return 'solved';
            if (s === 'contradiction') return 'contradiction';
            if (s === 'budget') return 'budget';
          }
        }
      }
      if (!changed) return 'stuck';
      st = this.propagate(grid, null, null);
      if (st !== 'stuck') return st;
    }
    return 'stuck';
  }

  // -- Search ---------------------------------------------------------------

  // The unsolved line with the fewest consistent placements (>1), or the
  // line with the fewest unknown cells when every line is placement-rich.
  private pickBranchLine(grid: Int8Array): { isRow: boolean; index: number; count: number; unknowns: number } {
    const { W, H } = this;
    let best: { isRow: boolean; index: number; count: number; unknowns: number } | null = null;
    const consider = (isRow: boolean, index: number, line: Int8Array, clue: number[]): void => {
      let unknowns = 0;
      for (let i = 0; i < line.length; i++) if (line[i] === UNKNOWN) unknowns++;
      if (unknowns === 0) return;
      const count = this.countPlacements(line, clue, PLACE_CAP);
      if (
        best === null ||
        count < best.count ||
        (count === best.count && unknowns < best.unknowns) ||
        (count === best.count && unknowns === best.unknowns && isRow && !best.isRow) ||
        (count === best.count && unknowns === best.unknowns && isRow === best.isRow && index < best.index)
      ) {
        best = { isRow, index, count, unknowns };
      }
    };
    for (let y = 0; y < H; y++) {
      for (let x = 0; x < W; x++) this.pickRow[x] = grid[y * W + x];
      consider(true, y, this.pickRow, this.rows[y]!);
    }
    for (let x = 0; x < W; x++) {
      for (let y = 0; y < H; y++) this.pickCol[y] = grid[y * W + x];
      consider(false, x, this.pickCol, this.cols[x]!);
    }
    // A stuck grid always has an unsolved line.
    return best!;
  }

  private lineInto(grid: Int8Array, isRow: boolean, index: number, buf: Int8Array): void {
    const { W, H } = this;
    if (isRow) {
      for (let x = 0; x < W; x++) buf[x] = grid[index * W + x];
    } else {
      for (let y = 0; y < H; y++) buf[y] = grid[y * W + index];
    }
  }

  // Write a placement into a line. Marks the branch line dirty and, for
  // every cell whose value actually changes, its crossing line dirty: the
  // crossing lines must be re-solved, since a cell they relied on moved.
  private applyLine(
    grid: Int8Array,
    isRow: boolean,
    index: number,
    placement: Int8Array,
    rowDirty: Uint8Array,
    colDirty: Uint8Array,
  ): void {
    const { W, H } = this;
    if (isRow) {
      rowDirty[index] = 1;
      for (let x = 0; x < W; x++) {
        if (grid[index * W + x] !== placement[x]) {
          grid[index * W + x] = placement[x]!;
          colDirty[x] = 1;
        }
      }
    } else {
      colDirty[index] = 1;
      for (let y = 0; y < H; y++) {
        if (grid[y * W + index] !== placement[y]) {
          grid[y * W + index] = placement[y]!;
          rowDirty[y] = 1;
        }
      }
    }
  }

  // Depth-first search. `settled` means the grid is already propagated to
  // a fixed point (no need to propagate again before branching).
  // Returns a solved grid, or null (unsolvable from this state, or budget
  // exhausted).
  dfs(grid: Int8Array, depth: number, settled: boolean): Int8Array | null {
    this.nodes++;
    if (this.nodes > NODES_PER_PUZZLE || this.outOfBudget) return null;
    const { W, H } = this;
    let status: Status = 'stuck';
    if (!settled) {
      status = this.propagate(grid, null, null);
      if (status === 'solved') return grid;
      if (status === 'contradiction' || status === 'budget') return null;
    }
    if (depth >= 1 && depth <= PROBE_DEPTH) {
      status = this.probe(grid, PROBE_CAP_NODE, 1, true);
      if (status === 'solved') return grid;
      if (status === 'contradiction' || status === 'budget') return null;
    }
    const choice = this.pickBranchLine(grid);
    if (choice.count <= PLACE_CAP) {
      const len = choice.isRow ? W : H;
      const buf = new Int8Array(len);
      this.lineInto(grid, choice.isRow, choice.index, buf);
      const clue = choice.isRow ? this.rows[choice.index]! : this.cols[choice.index]!;
      const placements = this.enumPlacements(buf, clue, PLACE_CAP);
      const survivors: Int8Array[] = [];
      for (const p of placements) {
        const g = grid.slice();
        this.trialRowDirty.fill(0);
        this.trialColDirty.fill(0);
        this.applyLine(g, choice.isRow, choice.index, p, this.trialRowDirty, this.trialColDirty);
        const st = this.propagate(g, this.trialRowDirty, this.trialColDirty);
        if (st === 'solved') return g;
        if (st === 'contradiction' || st === 'budget') {
          if (this.outOfBudget) return null;
          continue;
        }
        survivors.push(g);
      }
      if (survivors.length === 0) return null;
      // Cells every surviving trial agrees on are forced.
      let changed = false;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] !== UNKNOWN) continue;
        const v = survivors[0]![i]!;
        if (v === UNKNOWN) continue;
        let all = true;
        for (let s = 1; s < survivors.length; s++) {
          if (survivors[s]![i] !== v) {
            all = false;
            break;
          }
        }
        if (all) {
          grid[i] = v;
          changed = true;
        }
      }
      if (changed) return this.dfs(grid, depth, false);
      for (const s of survivors) {
        const r = this.dfs(s, depth + 1, true);
        if (r !== null) return r;
        if (this.outOfBudget) return null;
      }
      return null;
    }
    // Placement-rich line: branch on its first unknown cell.
    const len = choice.isRow ? W : H;
    const buf = new Int8Array(len);
    this.lineInto(grid, choice.isRow, choice.index, buf);
    let cell = -1;
    for (let i = 0; i < len; i++) {
      if (buf[i] === UNKNOWN) {
        cell = choice.isRow ? choice.index * W + i : i * W + choice.index;
        break;
      }
    }
    for (const v of [FILLED, EMPTY]) {
      const g = grid.slice();
      g[cell] = v;
      const r = this.dfs(g, depth + 1, false);
      if (r !== null) return r;
      if (this.outOfBudget) return null;
    }
    return null;
  }

  solve(): Int8Array {
    const grid = new Int8Array(this.W * this.H);
    // Full probing at the root, to a fixed point: this is where probing
    // pays, since a completed pass forces many cells at once.
    const rootStatus = this.probe(grid, PROBE_CAP_ROOT, PROBE_PASSES_ROOT);
    let solved: Int8Array | null = null;
    if (rootStatus === 'solved') {
      solved = grid;
    } else if (rootStatus !== 'budget' && rootStatus !== 'contradiction') {
      solved = this.dfs(grid, 0, true);
    }
    const out = solved ?? grid;
    // Unknown cells stay empty in the fallback answer (valid format).
    for (let i = 0; i < out.length; i++) if (out[i] === UNKNOWN) out[i] = EMPTY;
    return out;
  }
}

// ---------------------------------------------------------------------------
// Driver
// ---------------------------------------------------------------------------

function gridText(grid: Int8Array, width: number, height: number): string {
  const rows: string[] = [];
  for (let y = 0; y < height; y++) {
    let s = '';
    for (let x = 0; x < width; x++) s += grid[y * width + x] === FILLED ? '#' : '.';
    rows.push(s);
  }
  return rows.join('\n') + '\n';
}

function main(): void {
  const inputDir = process.env.MAKEFUN_INPUT_DIR ?? '/input';
  const outputDir = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';
  const ids = readdirSync(inputDir).sort();
  let globalUsed = 0;
  for (const id of ids) {
    let text: string;
    try {
      text = readFileSync(join(inputDir, id, 'puzzle.txt'), 'utf8');
    } catch {
      continue;
    }
    let puzzle: Puzzle;
    try {
      puzzle = parsePuzzle(text);
    } catch {
      continue;
    }
    const remaining = GLOBAL_WORK_BUDGET - globalUsed;
    let grid: Int8Array;
    if (remaining <= 0) {
      // No work budget left in the run: answer the fallback grid.
      grid = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
    } else {
      const solver = new Solver(puzzle);
      solver.limit = Math.min(WORK_PER_PUZZLE, remaining);
      try {
        grid = solver.solve();
      } catch {
        grid = new Int8Array(puzzle.width * puzzle.height).fill(EMPTY);
      }
      globalUsed += solver.work;
    }
    mkdirSync(join(outputDir, id), { recursive: true });
    writeFileSync(join(outputDir, id, 'solution.txt'), gridText(grid, puzzle.width, puzzle.height));
  }
}

main();
