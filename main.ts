// Nonogram solver: exact line propagation with a block automaton, probing, and
// depth-first search. Work is budgeted in line solves (never by the clock), so
// two runs on the same input write the same bytes. Every instance gets a
// well-formed grid, solved or not.
import { mkdirSync, readdirSync, readFileSync, writeFileSync } from 'node:fs';
import { join } from 'node:path';

const IN = process.env.MAKEFUN_INPUT_DIR ?? '/input';
const OUT = process.env.MAKEFUN_OUTPUT_DIR ?? '/output';

// Cell values.
const U = 0; // unknown
const F = 1; // filled
const E = 2; // empty

// ---------------------------------------------------------------------------
// Line automaton. A state is (block index, run length inside that block);
// run 0 means "between blocks". Reading a cell moves between states; a line
// matches its clue when a walk from the start state ends in an accept state.
// ---------------------------------------------------------------------------
function buildAutomaton(clue) {
  const k = clue.length;
  let maxRun = 0;
  for (const c of clue) if (c > maxRun) maxRun = c;
  const idOf = [];
  for (let b = 0; b <= k; b++) idOf.push(new Int16Array(maxRun + 1).fill(-1));
  let n = 0;
  for (let b = 0; b <= k; b++) idOf[b][0] = n++;
  for (let b = 0; b < k; b++) for (let r = 1; r <= clue[b]; r++) idOf[b][r] = n++;
  const onEmpty = new Int16Array(n).fill(-1);
  const onFilled = new Int16Array(n).fill(-1);
  const accept = new Uint8Array(n);
  for (let b = 0; b <= k; b++) {
    for (let r = 0; r <= maxRun; r++) {
      const s = idOf[b][r];
      if (s < 0) continue;
      if (r === 0) onEmpty[s] = idOf[b][0];
      else if (r === clue[b]) onEmpty[s] = idOf[b + 1][0];
      if (b < k && r < clue[b]) onFilled[s] = idOf[b][r + 1];
    }
  }
  accept[idOf[k][0]] = 1;
  if (k > 0) accept[idOf[k - 1][clue[k - 1]]] = 1;
  return { n, onEmpty, onFilled, accept, start: idOf[0][0] };
}

const automatonCache = new Map();
function automatonFor(clue) {
  const key = clue.join(',');
  let a = automatonCache.get(key);
  if (!a) {
    a = buildAutomaton(clue);
    automatonCache.set(key, a);
  }
  return a;
}

// ---------------------------------------------------------------------------
// Solver for one puzzle.
// ---------------------------------------------------------------------------
class Solver {
  constructor(width, height, rowClues, colClues, budget) {
    this.W = width;
    this.H = height;
    this.rowClues = rowClues;
    this.colClues = colClues;
    this.rowAuto = rowClues.map(automatonFor);
    this.colAuto = colClues.map(automatonFor);
    this.budget = budget;
    this.work = 0; // line solves spent
    const maxL = Math.max(width, height);
    let maxS = 1;
    for (const a of [...this.rowAuto, ...this.colAuto]) if (a.n > maxS) maxS = a.n;
    this.fwd = new Uint8Array((maxL + 1) * maxS);
    this.bwd = new Uint8Array((maxL + 1) * maxS);
    this.cntF = new Float64Array((maxL + 1) * maxS);
    this.cntB = new Float64Array((maxL + 1) * maxS);
    this.line = new Int8Array(maxL);
    this.lineOut = new Int8Array(maxL);
    this.inRowQ = new Uint8Array(height);
    this.inColQ = new Uint8Array(width);
  }

  // Solve one line exactly: write into `out` the value every completion of
  // `line` agrees on (U where completions disagree). False = no completion.
  solveLine(line, len, auto, out) {
    const S = auto.n;
    const onE = auto.onEmpty;
    const onF = auto.onFilled;
    const fwd = this.fwd;
    const bwd = this.bwd;
    fwd.fill(0, 0, (len + 1) * S);
    fwd[auto.start] = 1;
    for (let i = 0; i < len; i++) {
      const cell = line[i];
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        if (!fwd[base + s]) continue;
        if (cell !== F) {
          const ns = onE[s];
          if (ns >= 0) fwd[next + ns] = 1;
        }
        if (cell !== E) {
          const ns = onF[s];
          if (ns >= 0) fwd[next + ns] = 1;
        }
      }
    }
    for (let s = 0; s < S; s++) bwd[len * S + s] = auto.accept[s];
    for (let i = len - 1; i >= 0; i--) {
      const cell = line[i];
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let ok = 0;
        if (cell !== F) {
          const ns = onE[s];
          if (ns >= 0 && bwd[next + ns]) ok = 1;
        }
        if (!ok && cell !== E) {
          const ns = onF[s];
          if (ns >= 0 && bwd[next + ns]) ok = 1;
        }
        bwd[base + s] = ok;
      }
    }
    if (!bwd[auto.start]) return false;
    for (let i = 0; i < len; i++) {
      const cell = line[i];
      const base = i * S;
      const next = (i + 1) * S;
      let canE = 0;
      let canF = 0;
      for (let s = 0; s < S; s++) {
        if (!fwd[base + s]) continue;
        if (!canE && cell !== F) {
          const ns = onE[s];
          if (ns >= 0 && bwd[next + ns]) canE = 1;
        }
        if (!canF && cell !== E) {
          const ns = onF[s];
          if (ns >= 0 && bwd[next + ns]) canF = 1;
        }
        if (canE && canF) break;
      }
      if (!canE && !canF) return false;
      out[i] = canE && canF ? U : canF ? F : E;
    }
    return true;
  }

  // Fraction of completions of `line` in which position `idx` is filled.
  fillProb(line, len, auto, idx) {
    const S = auto.n;
    const onE = auto.onEmpty;
    const onF = auto.onFilled;
    const cf = this.cntF;
    const cb = this.cntB;
    cf.fill(0, 0, (len + 1) * S);
    cf[auto.start] = 1;
    for (let i = 0; i < len; i++) {
      const cell = line[i];
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        const v = cf[base + s];
        if (v === 0) continue;
        if (cell !== F) {
          const ns = onE[s];
          if (ns >= 0) cf[next + ns] += v;
        }
        if (cell !== E) {
          const ns = onF[s];
          if (ns >= 0) cf[next + ns] += v;
        }
      }
    }
    for (let s = 0; s < S; s++) cb[len * S + s] = auto.accept[s];
    for (let i = len - 1; i >= 0; i--) {
      const cell = line[i];
      const base = i * S;
      const next = (i + 1) * S;
      for (let s = 0; s < S; s++) {
        let sum = 0;
        if (cell !== F) {
          const ns = onE[s];
          if (ns >= 0) sum += cb[next + ns];
        }
        if (cell !== E) {
          const ns = onF[s];
          if (ns >= 0) sum += cb[next + ns];
        }
        cb[base + s] = sum;
      }
    }
    const cell = line[idx];
    const base = idx * S;
    const next = (idx + 1) * S;
    let f = 0;
    let e = 0;
    for (let s = 0; s < S; s++) {
      const v = cf[base + s];
      if (v === 0) continue;
      if (cell !== F) {
        const ns = onE[s];
        if (ns >= 0) e += v * cb[next + ns];
      }
      if (cell !== E) {
        const ns = onF[s];
        if (ns >= 0) f += v * cb[next + ns];
      }
    }
    return f + e > 0 ? f / (f + e) : 0.5;
  }

  countUnknown(grid) {
    let n = 0;
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) n++;
    return n;
  }

  verify(grid) {
    const { W, H } = this;
    const clueOf = (get, len) => {
      const out = [];
      let run = 0;
      for (let i = 0; i < len; i++) {
        if (get(i) === F) run++;
        else if (run > 0) {
          out.push(run);
          run = 0;
        }
      }
      if (run > 0) out.push(run);
      return out;
    };
    const same = (a, b) => a.length === b.length && a.every((v, i) => v === b[i]);
    for (let y = 0; y < H; y++) if (!same(clueOf((x) => grid[y * W + x], W), this.rowClues[y])) return false;
    for (let x = 0; x < W; x++) if (!same(clueOf((y) => grid[y * W + x], H), this.colClues[x])) return false;
    return true;
  }

  // Line propagation to a fixed point. Seeds are line indexes to start from,
  // or null for every line. `unk0` is the unknown-cell count of `grid` on
  // entry; the count on exit is left in `this.lastUnk`. Returns 'solved' |
  // 'stuck' | 'contradiction' | 'budget'. Mutates `grid`.
  propagate(grid, seedRows, seedCols, unk0) {
    const { W, H } = this;
    let unk = unk0 === undefined ? this.countUnknown(grid) : unk0;
    this.inRowQ.fill(0);
    this.inColQ.fill(0);
    const rowQ = [];
    const colQ = [];
    let rHead = 0;
    let cHead = 0;
    const pushRow = (y) => {
      if (!this.inRowQ[y]) {
        this.inRowQ[y] = 1;
        rowQ.push(y);
      }
    };
    const pushCol = (x) => {
      if (!this.inColQ[x]) {
        this.inColQ[x] = 1;
        colQ.push(x);
      }
    };
    if (seedRows === null) for (let y = 0; y < H; y++) pushRow(y);
    else for (const y of seedRows) pushRow(y);
    if (seedCols === null) for (let x = 0; x < W; x++) pushCol(x);
    else for (const x of seedCols) pushCol(x);
    while (rHead < rowQ.length || cHead < colQ.length) {
      while (rHead < rowQ.length) {
        const y = rowQ[rHead++];
        this.inRowQ[y] = 0;
        if (++this.work > this.budget) {
          this.lastUnk = unk;
          return 'budget';
        }
        const off = y * W;
        for (let x = 0; x < W; x++) this.line[x] = grid[off + x];
        if (!this.solveLine(this.line, W, this.rowAuto[y], this.lineOut)) {
          this.lastUnk = unk;
          return 'contradiction';
        }
        for (let x = 0; x < W; x++) {
          if (this.lineOut[x] !== this.line[x]) {
            if (this.line[x] === U) unk--;
            grid[off + x] = this.lineOut[x];
            pushCol(x);
          }
        }
      }
      while (cHead < colQ.length) {
        const x = colQ[cHead++];
        this.inColQ[x] = 0;
        if (++this.work > this.budget) {
          this.lastUnk = unk;
          return 'budget';
        }
        for (let y = 0; y < H; y++) this.line[y] = grid[y * W + x];
        if (!this.solveLine(this.line, H, this.colAuto[x], this.lineOut)) {
          this.lastUnk = unk;
          return 'contradiction';
        }
        for (let y = 0; y < H; y++) {
          if (this.lineOut[y] !== this.line[y]) {
            if (this.line[y] === U) unk--;
            grid[y * W + x] = this.lineOut[y];
            pushRow(y);
          }
        }
      }
    }
    this.lastUnk = unk;
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  trial(grid, cell, value, unk0) {
    const g = grid.slice();
    g[cell] = value;
    const y = (cell / this.W) | 0;
    const x = cell % this.W;
    const status = this.propagate(g, [y], [x], unk0 - 1);
    return { grid: g, status, unk: this.lastUnk };
  }

  // One probing pass: try each unknown cell both ways (most constrained
  // lines first). A value that contradicts is ruled out; cells both trials
  // settle the same way are settled. Mutates `grid`. `limit` caps how many
  // cells get probed. Returns a propagate-style status.
  probePass(grid, limit) {
    const { W, H } = this;
    const rowUnk = new Int32Array(H);
    const colUnk = new Int32Array(W);
    for (let y = 0; y < H; y++)
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === U) {
          rowUnk[y]++;
          colUnk[x]++;
        }
    const cells = [];
    for (let i = 0; i < grid.length; i++) if (grid[i] === U) cells.push(i);
    cells.sort((a, b) => {
      const sa = rowUnk[(a / W) | 0] + colUnk[a % W];
      const sb = rowUnk[(b / W) | 0] + colUnk[b % W];
      return sa - sb || a - b;
    });
    let unk = cells.length;
    this.lastUnk = unk;
    let probed = 0;
    for (const cell of cells) {
      if (grid[cell] !== U) continue;
      if (probed >= limit) break;
      if (this.work > this.budget) return 'budget';
      probed++;
      const a = this.trial(grid, cell, F, unk);
      if (a.status === 'budget') return 'budget';
      if (a.status === 'solved') {
        grid.set(a.grid);
        this.lastUnk = 0;
        return 'solved';
      }
      const b = this.trial(grid, cell, E, unk);
      if (b.status === 'budget') return 'budget';
      if (b.status === 'solved') {
        grid.set(b.grid);
        this.lastUnk = 0;
        return 'solved';
      }
      const aBad = a.status === 'contradiction';
      const bBad = b.status === 'contradiction';
      if (aBad && bBad) return 'contradiction';
      if (aBad || bBad) {
        const keep = aBad ? b : a;
        grid.set(keep.grid);
        unk = keep.unk;
        this.lastUnk = unk;
        continue;
      }
      // Both survive: keep whatever they agree on, then re-propagate.
      const seedR = new Set();
      const seedC = new Set();
      let nSet = 0;
      for (let i = 0; i < grid.length; i++) {
        if (grid[i] === U && a.grid[i] !== U && a.grid[i] === b.grid[i]) {
          grid[i] = a.grid[i];
          seedR.add((i / W) | 0);
          seedC.add(i % W);
          nSet++;
        }
      }
      if (nSet > 0) {
        const st = this.propagate(grid, [...seedR], [...seedC], unk - nSet);
        unk = this.lastUnk;
        if (st !== 'stuck') return st;
      }
    }
    this.lastUnk = unk;
    if (unk === 0) return this.verify(grid) ? 'solved' : 'contradiction';
    return 'stuck';
  }

  branchCell(grid) {
    const { W, H } = this;
    let best = -1;
    let bestN = Infinity;
    for (let y = 0; y < H; y++) {
      let n = 0;
      let first = -1;
      for (let x = 0; x < W; x++)
        if (grid[y * W + x] === U) {
          n++;
          if (first < 0) first = y * W + x;
        }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    for (let x = 0; x < W; x++) {
      let n = 0;
      let first = -1;
      for (let y = 0; y < H; y++)
        if (grid[y * W + x] === U) {
          n++;
          if (first < 0) first = y * W + x;
        }
      if (n > 0 && n < bestN) {
        bestN = n;
        best = first;
      }
    }
    return best;
  }

  // Depth-first search over a propagated grid with `unk` unknown cells.
  // Returns a solved grid or null.
  search(grid, unk) {
    if (this.work > this.budget) return null;
    if (unk === 0) return this.verify(grid) ? grid : null;
    if (unk <= 800) {
      const st = this.probePass(grid, 400);
      if (st === 'solved') return grid;
      if (st === 'contradiction' || st === 'budget') return null;
      unk = this.lastUnk;
      if (unk === 0) return this.verify(grid) ? grid : null;
    }
    const cell = this.branchCell(grid);
    if (cell < 0) return null;
    const { W, H } = this;
    const y = (cell / W) | 0;
    const x = cell % W;
    let order = [F, E];
    if (unk <= 800) {
      this.work += 2;
      for (let j = 0; j < W; j++) this.line[j] = grid[y * W + j];
      const pr = this.fillProb(this.line, W, this.rowAuto[y], x);
      for (let j = 0; j < H; j++) this.line[j] = grid[j * W + x];
      const pc = this.fillProb(this.line, H, this.colAuto[x], y);
      order = pr + pc >= 1 ? [F, E] : [E, F];
    }
    for (const v of order) {
      if (this.work > this.budget) return null;
      const g = grid.slice();
      g[cell] = v;
      const st = this.propagate(g, [y], [x], unk - 1);
      if (st === 'solved') return g;
      if (st === 'stuck') {
        const found = this.search(g, this.lastUnk);
        if (found) return found;
      }
    }
    return null;
  }

  solve() {
    const grid = new Int8Array(this.W * this.H);
    let st = this.propagate(grid, null, null, this.W * this.H);
    if (st === 'solved') return grid;
    if (st !== 'stuck') return grid;
    let unk = this.lastUnk;
    // Probing rounds while they keep paying off.
    for (let round = 0; round < 8; round++) {
      const before = unk;
      if (before === 0) break;
      st = this.probePass(grid, Infinity);
      unk = this.lastUnk;
      if (st !== 'stuck') break;
      if (unk === 0) break;
      if (before - unk < Math.max(10, before * 0.01)) break;
    }
    if (st === 'solved') return grid;
    if (st === 'contradiction' || st === 'budget') return grid;
    if (unk === 0) return grid;
    const found = this.search(grid, unk);
    return found ?? grid;
  }
}

// ---------------------------------------------------------------------------
// Driver: read every instance, solve smallest first so cheap wins are banked
// before large puzzles spend the shared work budget, write every answer.
// ---------------------------------------------------------------------------
function parsePuzzle(text) {
  const lines = text.trim().split('\n');
  const [w, h] = lines[0].trim().split(/\s+/).map(Number);
  const clue = (l) => {
    const t = l.trim();
    return t === '0' || t === '' ? [] : t.split(/\s+/).map(Number);
  };
  return {
    width: w,
    height: h,
    rows: lines.slice(1, 1 + h).map(clue),
    cols: lines.slice(1 + h, 1 + h + w).map(clue),
  };
}

const TOTAL_BUDGET = 480000; // line solves across the whole set
function capFor(area) {
  if (area <= 800) return 40000;
  if (area <= 2500) return 150000;
  return 100000;
}

const ids = readdirSync(IN).sort();
const jobs = [];
for (const id of ids) {
  try {
    const p = parsePuzzle(readFileSync(join(IN, id, 'puzzle.txt'), 'utf8'));
    jobs.push({ id, puzzle: p, area: p.width * p.height });
  } catch {
    jobs.push({ id, puzzle: null, area: 0 });
  }
}
jobs.sort((a, b) => a.area - b.area || (a.id < b.id ? -1 : 1));

let spent = 0;
const answers = new Map();
for (const job of jobs) {
  const { id, puzzle } = job;
  if (!puzzle) continue;
  let grid = null;
  try {
    const allowance = Math.min(capFor(job.area), Math.max(0, TOTAL_BUDGET - spent));
    const solver = new Solver(puzzle.width, puzzle.height, puzzle.rows, puzzle.cols, allowance);
    grid = solver.solve();
    spent += solver.work;
  } catch {
    grid = null;
  }
  const rows = [];
  for (let y = 0; y < puzzle.height; y++) {
    let row = '';
    for (let x = 0; x < puzzle.width; x++) row += grid && grid[y * puzzle.width + x] === F ? '#' : '.';
    rows.push(row);
  }
  answers.set(id, rows.join('\n') + '\n');
}
for (const [id, text] of answers) {
  mkdirSync(join(OUT, id), { recursive: true });
  writeFileSync(join(OUT, id, 'solution.txt'), text);
}
