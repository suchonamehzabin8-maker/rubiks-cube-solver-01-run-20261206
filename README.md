# Rubik's Cube Solver — make.fun entry

[![make.fun · rubiks-cube-solver-01-run-20261206](https://make.fun/badge/rubiks-cube-solver-01-run-20261206.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![rank](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/suchonamehzabin8-maker/rubiks-cube-solver-01-run-20261206/rank.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206/leaderboard?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)
[![reward](https://make.fun/badge/rubiks-cube-solver-01-run-20261206/suchonamehzabin8-maker/rubiks-cube-solver-01-run-20261206/reward.svg)](https://make.fun/bounty/rubiks-cube-solver-01-run-20261206?utm_source=github&utm_medium=readme&utm_campaign=rubiks-cube-solver-01-run-20261206)

A time-safe Rubik's Cube solver for the make.fun bounty
`rubiks-cube-solver-01-run-20261206`. It reads `/input/<id>/cube.txt`
(facelet strings, Kociemba order) and writes `/output/<id>/solution.txt`
(space-separated HTM moves), honouring `MAKEFUN_INPUT_DIR` /
`MAKEFUN_OUTPUT_DIR`. Single self-contained file `main.ts`, plain JavaScript
syntax (runs under Node 22 type stripping), imports only `node:fs` and
`node:path`.

## Approach

**Stage 1 — guaranteed solutions.** Every cube is first solved with a plain
first-solution Kociemba two-phase pass and written out, so a valid solution
exists before any improvement work starts.

**Stage 2 — budgeted improvement.** A fixed deterministic node budget (never
the wall clock) is spent per cube:

- Six views: three subgroup axes (UD, RL, FB — implemented by rotating the
  facelet string and renaming colours) × normal/inverse cube.
- Per view, one phase-1 traversal to depth 12 (11 for the inverse rotation
  views) over twist/flip/slice coordinates in all three axis frames.
  Subgroup-entry candidates are recorded with their full coordinates
  (chained from the view root) and a pattern-database heuristic bound.
- Candidate batches receive optimal phase-2 solves (IDA* over corner perm /
  UD-edge perm / slice perm with pruning tables) during the traversal.
- After the traversal, candidates get full-move IDA* tail solves under the
  tightened incumbent bound — tails may leave the subgroup, which is how
  solutions shorter than the two-phase optimum are found.
- A window-shortening pass (replace a contiguous window by a shorter
  equal-effect sequence) and, if it improves, a depth-14 tail pass follow.
- Every accepted solution is replay-verified on the cubie model; the
  incumbent is only ever replaced by a verified shorter solution.

**Tables generated at startup** (typed arrays, ~8 s):

- Phase-1/phase-2 move tables and BFS pruning tables (twist×slice,
  flip×slice, corner×slice-perm, edge×slice-perm).
- An exact phase-1 distance table to depth 7 (13,209,134 twist/flip/slice
  triples in an open-addressing hash) — the traversal's main pruning bound.
- Pattern databases for the IDA* heuristic: corner permutation (40,320),
  two 6-edge position subsets (665,280 each), and 5 corners with positions
  and orientations (1,632,960, factored transitions).
- An exact table of all 8,240,087 states within 6 moves of solved, so tail
  searches finish exactly instead of searching once ≤6 moves remain.

Hot loops are allocation-free: candidates live in a flat reusable pool
(indices into typed arrays), move generation uses precomputed allowed-move
lists per previous face, and phase-1 bounds are served from a direct-mapped
cache over the exact table.

## Deterministic budgets

All limits are node counts, calibrated by measurement:

| Constant | Value | Meaning |
| --- | --- | --- |
| `QUICK_NODE_BUDGET` | 3,000,000 | safety cap for the first-solution pass (normally <150k/cube) |
| `IMPROVE_NODE_BUDGET` | 1,300,000 | merged multi-view search, per cube (main view share ≥600,000) |
| `WINDOW2_NODE_BUDGET` | 150,000 | window shortening, per cube |
| `WINDOW_NODE_BUDGET` | 150,000 | depth-14 tail pass after a window improvement |

Measured throughput on the build machine: ≈500k search nodes/second blended
(practice set: 8.18M nodes, ≈16 s of search after ≈8 s of table generation).
Observed consumption is ≈0.8M nodes/cube on practice and ≈1.1M/cube on the
hardest adversarial sets — views complete their traversals well under the
caps, so the caps bind only on pathological cubes.

## Measured results (build machine, Node 24; grader runs Node 22)

Practice set (10 cubes, pars 14–16): **716,323** points
(1000 × mean), all solved, 22–24 s total.

| Cube | Moves | Par | Points |
| --- | --- | --- | --- |
| i001 | 19 | 16 | 767.31 |
| i002 | 20 | 14 | 592.00 |
| i003 | 19 | 15 | 698.61 |
| i004 | 19 | 14 | 634.35 |
| i005 | 19 | 16 | 767.31 |
| i006 | 19 | 14 | 634.35 |
| i007 | 20 | 16 | 712.00 |
| i008 | 18 | 15 | 755.56 |
| i009 | 19 | 15 | 698.61 |
| i010 | 16 | 15 | 903.13 |

House baseline (kit two-phase, first solution ≤22) on the same set:
**585,405** points in 1.9 s — this entry scores 22% above it.

Adversarial sets (own generator implementing the kit's scramble rules,
seeded RNG; solutions replay-verified with the kit checker logic):

| Set | Runtime | Moves | Solved |
| --- | --- | --- | --- |
| L=18, seed 11 | 23.5 s | 17–20 | 10/10 |
| L=18, seed 222 | 23.6 s | 17–20 | 10/10 |
| L=18, seed 3333 | 25.6 s | 18–20 | 10/10 |
| L=18, seed 44444 | 23.7 s | 17–20 | 10/10 |
| L=18, seed 555555 | 24.0 s | 16–20 | 10/10 |
| Random states, seed 777 | 24.4 s | 19–20 | 10/10 |
| Random states, seed 8888 | 22.4 s | 17–20 | 10/10 |

Worst observed runtime 25.6 s of the 60 s wall (2.3× margin), peak memory
≈381 MB of the 512 MB limit. Two consecutive runs produce byte-identical
output. Edge cases: solved cube → empty solution (0 moves), 1-move cube →
1 move, 2-move cube → 2 moves.

## License

MIT — see `LICENSE`.
