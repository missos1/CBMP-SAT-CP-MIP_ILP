# CBMP — SAT, CP and MIP/ILP

Solving the **Cyclic Bandwidth Minimization Problem (CBMP)** with SAT encodings
and comparing against exact CP/MIP/ILP solvers.

For a graph `G(V, E)` with `n = |V|` and a bijection `phi: V -> {1..n}`, the
cyclic bandwidth is

```
CB(G, phi) = max over {u,v} in E of min(|phi(u)-phi(v)|, n - |phi(u)-phi(v)|)
```

and the problem is to find a labeling minimizing `CB`. The decision version is
NP-complete.

## Installation

Requires Python 3.11+.

```powershell
python -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
```

The pinned freeze in `requirements.txt` includes PySAT, the exact baselines
(CPLEX, Gurobi, OR-Tools, HiGHS) and `cnsplots`. Configure CPLEX once:

```powershell
.venv\Scripts\docplex.exe config --upgrade "C:\Program Files\IBM\ILOG\CPLEX_Studio222"
```

Gurobi reads its license from `%USERPROFILE%\gurobi.lic` (academic WLS license).

## Encodings (`benchmark/cbmp_cnf.py`)

Both build a CNF for the decision problem `CB(G) <= B`:

```python
from classes.graph import Graph
from benchmark.cbmp_cnf import build_cnf, decode_model
from pysat.solvers import Solver

graph = Graph("cycle5", 5)
for u, v in [(1, 2), (2, 3), (3, 4), (4, 5), (5, 1)]:
    graph.add_edge(u, v)

cnf = build_cnf(graph, bound=1, encoding="order")
with Solver(name="cadical195", bootstrap_with=cnf.clauses) as solver:
    if solver.solve():
        print(decode_model(solver.get_model(), graph, encoding="order"))
```

- `pairwise`: one-hot `x[v,l]`, exactly-one per vertex and per label, and a
  clause `(-x[u,l1] or -x[v,l2])` for every edge and every label pair with
  cyclic distance `> B`.
- `order`: `o[v,k] = [label(v) >= k]` with monotonicity clauses, all-different
  via per-threshold cardinality (`sum_v o[v,k] = n-k+1`), and the cyclic bound
  expressed with three mutually exclusive regions (linear band + two wrap
  regions) guarded by selectors.

The pairwise encoding accepts `amo_encoding` for the exactly-one constraints;
the order encoding accepts `card_encoding` for the per-threshold cardinality
constraints (`pairwise`, `seqcounter`, `totalizer`, ...). Both support
`break_symmetry` (rotation) and `break_reflection` (rotation + reflection).

## Dataset

`dataset/` contains 292 matrices from the NIST Harwell-Boeing collection,
grouped by application (`bcspwr`, `bcsstruc`, `cannes`, `dwt`, `psadmit`,
`smtape`, ...). `benchmark/mtx_parser.py` parses MatrixMarket and Harwell-Boeing
files (including elemental `xxE` matrices) into simple undirected graphs; the
full shape table is in `matrix_shapes.csv`.

```powershell
.venv\Scripts\python.exe -m benchmark.mtx_parser dataset
.venv\Scripts\python.exe -m benchmark.mtx_parser --shapes dataset
```

## Solving a single instance

`benchmark/cbmp_search.py` computes the minimum bound `B` (binary search, or
incremental for the pairwise encoding), verifies the labeling, and reports the
valid interval `[lower_bound, upper_bound]`:

```powershell
.venv\Scripts\python.exe -m benchmark.cbmp_search dataset/counterx/jgl009.mtx.gz --encoding pairwise
.venv\Scripts\python.exe -m benchmark.cbmp_search dataset/counterx/jgl009.mtx.gz --encoding order
.venv\Scripts\python.exe -m benchmark.cbmp_search dataset/counterx/jgl009.mtx.gz --incremental
.venv\Scripts\python.exe -m benchmark.cbmp_search dataset/bcsstruc1/bcsstk01.mtx.gz --encoding pairwise `
    --time-limit 60 --total-time-limit 600
```

With a time limit each SAT decision runs in an isolated process, so any solver
(including crash-prone ones) can be stopped and still yields a valid
`[lower_bound, upper_bound]` interval.

## Exact baselines

All baselines return a `BenchmarkResult` with status, valid bounds, the best
labeling found and a verification flag:

```python
from benchmark.benchmark_gurobi import benchmap_gurobi_mip
from benchmark.benchmark_cplex import benchmap_cplex_mip, benchmap_cplex_cp
from benchmark.benchmark_highs import benchmap_highs
from benchmark.benchmark_ortools import benchmap_cpsat
from benchmark.benchmark_sat import benchmap_sat

result = benchmap_cpsat(graph, time_limit=60.0)
print(result.status, result.bandwidth, result.verified)
```

- `gurobi_mip`: Gurobi MIP, compact assignment formulation with integer
  positions and wrap/arc binaries.
- `cplex_mip`: CPLEX MIP, same compact formulation.
- `highs_mip`: HiGHS MIP, same compact formulation.
- `cplex_cp`: CPLEX CP Optimizer, `all_diff` plus the cyclic distance
  disjunction.
- `cpsat`: OR-Tools CP-SAT, positions with `AddAllDifferent` and modulo/min
  distance constraints.
- `benchmap_sat`: wraps the SAT bound search (pairwise, order or incremental)
  as a comparable result.

Statuses are normalised to `OPTIMAL`, `FEASIBLE`, `TIMEOUT`, `INFEASIBLE`,
`UNKNOWN` and `ERROR`; every returned labeling is checked independently.

## Running benchmarks

The full suite uses the 300 s per-instance limit configured in
`benchmark/config.py`:

```powershell
.venv\Scripts\python.exe run_benchmarks.py --solver all
.venv\Scripts\python.exe run_benchmarks.py --solver sat_order --time-limit 300
```

`--solver` accepts `sat_pairwise`, `sat_incremental`, `sat_order`, `gurobi`,
`highs`, `ortools`, `cplex_cp`, `cplex_mip`, `cplex_both` and `all`.

Results are appended to `result_csv/<solver>.csv`. The runner resumes by
skipping completed `(graph, symmetry, reflection, encoding)` tuples and retries
rows with `status=ERROR`. On Windows, run `run_all_sequential.sh` from Git Bash
or WSL.

Generate the report figures and build the manuscript:

```powershell
.venv\Scripts\python.exe generate_figures.py
```

## Tests

```powershell
.venv\Scripts\python.exe -m pytest -q
```

The suite covers encoding correctness against brute force, agreement between the
pairwise and order encodings, symmetry breaking, search bounds and known optima,
and every exact baseline.

## Layout

```
benchmark/             SAT encodings (cbmp_cnf.py), search (cbmp_search.py),
                       parser (mtx_parser.py), exact baselines, config, runner
classes/               Graph structure (graph.py), result dataclass, verifier
run_benchmarks.py      CLI entry point for running benchmark suites
run_all_sequential.sh  Shell helper to run all 7 benchmark suites sequentially
generate_figures.py    Publication figures generator using cnsplots
dataset/               Harwell-Boeing matrices
matrix_shapes.csv      matrix header information
result_csv/            Benchmark CSV result files (8 solvers/encodings)
report/                Elsevier cas-sc manuscript and figures
tests/                 encoding, search, and baseline tests
pyproject.toml         Project metadata and pytest configuration
requirements.txt       Pinned Python environment
```
