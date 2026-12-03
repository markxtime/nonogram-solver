# Nonogram solver

A deterministic nonogram solver in a single TypeScript file (`main.ts`,
Node 22, erasable syntax only, no dependencies, no network, no clock).

## Method

- **Line solving**: each row and column is solved exactly by a
  forward/backward dynamic program over its clue blocks. Every placement
  consistent with the cells known so far is weighed; cells every placement
  agrees on are fixed. Rows and columns are solved to a fixed point, only
  re-solving lines whose cells changed (dirty flags), with all scratch
  buffers reused (no allocation in the hot loop).
- **Probing**: when line solving stalls, every unknown cell is tried both
  ways; a value that contradicts is ruled out, and cells both trials agree
  on are fixed. A probing pass that fixes almost nothing is abandoned
  (probing is not paying off on that puzzle).
- **Search**: depth-first search with probing at shallow nodes and line
  solving deeper, branching on the first unknown cell of the line with the
  fewest unknown cells, filled first. The search is bounded by work
  (line-solve counts), never by the clock, so two runs write byte-identical
  outputs.

## Budgets

Puzzles are solved smallest first. Each puzzle gets a work budget by size:
probing gets the generous share (it is what finishes the "cascade"
puzzles), search after a failed probe gets a small one. If a puzzle exhausts
its budget, the best-effort grid from propagation is written, still in the
stated format, so every instance is always answered.

## Running

    node main.ts

Reads `/input/<id>/puzzle.txt` (or `$MAKEFUN_INPUT_DIR`) and writes
`/output/<id>/solution.txt` (or `$MAKEFUN_OUTPUT_DIR`): one line per row,
`#` filled, `.` empty.

## License

MIT (see LICENSE).
