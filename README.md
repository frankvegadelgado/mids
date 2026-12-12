# Siriaisa: Approximate Independent Dominating Set Solver

![To my mother who I love.](docs/siriaisa.jpg)

This work builds upon [Siriaisa: Approximate Independent Dominating Set Solver](https://github.com/frankvegadelgado/mids).

---

# Overview of the Minimum Independent Dominating Set (MIDS)

## Definition:

An **independent dominating set** in a graph $G = (V, E)$ is a subset $D \subseteq V$ such that no two vertices in $D$ are adjacent and every vertex not in $D$ is adjacent to at least one vertex in $D$. The **minimum independent dominating set (MIDS)** is the smallest possible independent dominating set in terms of the number of vertices.

## Key Concepts:

1. **Graph Representation**:

   - $V$: Set of vertices.
   - $E$: Set of edges connecting the vertices.

2. **Independent Dominating Set**:

   - A set $D$ where no two vertices in $D$ are adjacent, and for every vertex $v \in V$, either $v \in D$ or $v$ is adjacent to some vertex in $D$.

3. **Minimum Independent Dominating Set**:
   - The independent dominating set with the smallest cardinality (i.e., the fewest number of vertices).

## Applications:

- **Network Design**: Ensuring coverage in wireless sensor networks.
- **Social Networks**: Identifying influential nodes.
- **Game Theory**: Strategies in certain types of games.
- **Biology**: Modeling protein-protein interaction networks.

## Computational Complexity:

- **NP-Hard**: Finding the minimum independent dominating set is computationally intensive for large graphs.
- **Approximation Algorithms**: Used to find near-optimal solutions in polynomial time.

## Algorithms:

1. **Siriaisa (version 0.1.0)**:

   - An ensemble of nineteen strategies. Fourteen base strategies: the certified almost-tree candidate `c0`, spanning-tree peeling, the endpoints of a minimum maximal matching, a max-gain greedy, a star-forest reduction, Min-to-Min, a primal-dual method, BFS and DFS spanning forests, induced-forest layers, a forest core re-solved exactly, feedback-core peeling, the Caro-Wei minimum-degree greedy, and degree splitting at `floor(sqrt(n))`. Five improvers: a union re-prune, a weighted swap search, reduce-and-search with a forest large-neighbourhood search, consensus forcing, and a final refinement of every candidate.
   - Every exact subproblem is a forest, solved by a linear-time tree dynamic program, and every candidate is repaired into an independent dominating set.
   - Strategy `c0` is the certified almost-tree candidate: take a feedback vertex set `X` (supplied through `modulator`, or computed by the reducing-peeling of `c11`), try every independent subset `I` of `X` as the part of the solution inside `X`, solve the forest `G - X - N(I)` exactly with the tree DP, and complete the still undominated vertices of `X` with a maximal independent set. When `|X| <= 8` (`max_modulator`) it returns at most `i(G) + |X|` vertices and certifies the lower bound `i(G) >= min_I (|I| + |D_I|)`, so the returned set `c18` is also within `i(G) + |X|`; `c0` runs in `O(2^max_modulator (n + m))`, that is `O(n + m)` for the default `max_modulator = 8` (at most 256 forest solves; above the cap only two are tried and the candidate is not certified). After `c13`, `c0` is also formed from guided choices in linear time: the part inside `X` is taken from the other strategies (`c_j ∩ X` for `c1`…`c13`, the vertices of `X` most of them choose, `∅`, a greedy set), each solved by the plain and the conditioned forest solver; the bound `i(G) + |X|` holds whenever the part `D* ∩ X` of a minimum solution is among these choices. The study is `car/car_almost_tree.py`.
   - Always returns a verified independent dominating set, is optimal on forests, and runs in `O(n + m)` time for the default parameters.

2. **Integer Linear Programming (ILP)**:

   - Formulates the problem as an optimization problem.
   - Solvable using ILP solvers for exact solutions, though computationally expensive.

3. **Heuristics and Metaheuristics**:
   - Genetic algorithms, simulated annealing, etc., for large-scale problems.

## Challenges:

- **Scalability**: Exact algorithms are infeasible for very large graphs.
- **Dynamic Graphs**: Maintaining a minimum independent dominating set in graphs that change over time.

## Research Directions:

- **Parallel Algorithms**: Leveraging multi-core processors and distributed computing.
- **Machine Learning**: Using learning-based approaches to predict dominating sets.
- **Hybrid Methods**: Combining exact and heuristic methods for better performance.

## Conclusion:

The minimum independent dominating set problem is a fundamental issue in graph theory with wide-ranging applications. While it is computationally challenging, various algorithms and heuristics provide practical solutions for different scenarios. Ongoing research continues to improve the efficiency and applicability of these methods.

---

## Problem Statement

Input: A Boolean Adjacency Matrix $M$.

Answer: Find a Minimum Independent Dominating Set.

### Example Instance: 5 x 5 matrix

|        | c1  | c2  | c3  | c4  | c5  |
| ------ | --- | --- | --- | --- | --- |
| **r1** | 0   | 0   | 1   | 0   | 1   |
| **r2** | 0   | 0   | 0   | 1   | 0   |
| **r3** | 1   | 0   | 0   | 0   | 1   |
| **r4** | 0   | 1   | 0   | 0   | 0   |
| **r5** | 1   | 0   | 1   | 0   | 0   |

The input for undirected graph is typically provided in [DIMACS](http://dimacs.rutgers.edu/Challenges) format. In this way, the previous adjacency matrix is represented in a text file using the following string representation:

```
p edge 5 4
e 1 3
e 1 5
e 2 4
e 3 5
```

This represents a 5x5 matrix in DIMACS format such that each edge $(v,w)$ appears exactly once in the input file and is not repeated as $(w,v)$. In this format, every edge appears in the form of

```
e W V
```

where the fields W and V specify the endpoints of the edge while the lower-case character `e` signifies that this is an edge descriptor line.

_Example Solution:_

Independent Dominating Set Found `1, 2`: Nodes `1` and `2` constitute an optimal solution.

---

# Compile and Environment

## Prerequisites

- Python >= 3.12

## Installation

```bash
pip install siriaisa
```

## Execution

1. Clone the repository:

   ```bash
   git clone https://github.com/frankvegadelgado/mids.git
   cd mids
   ```

2. Run the script:

   ```bash
   iris -i ./benchmarks/testMatrix1
   ```

   utilizing the `iris` command provided by Siriaisa's library to execute the Boolean adjacency matrix `mids\benchmarks\testMatrix1`. The file `testMatrix1` represents the example described herein. We also support `.xz`, `.lzma`, `.bz2`, and `.bzip2` compressed text files.

   **Example Output:**

   ```
   testMatrix1: Independent Dominating Set Found 1, 2
   ```

   This indicates nodes `1, 2` form an Independent Dominating Set.

---

## Independent Dominating Set Size

Use the `-c` flag to count the nodes in the Independent Dominating Set:

```bash
iris -i ./benchmarks/testMatrix2 -c
```

**Output:**

```
testMatrix2: Independent Dominating Set Size 2
```

---

# Command Options

Display help and options:

```bash
iris -h
```

**Output:**

```bash
usage: iris [-h] -i INPUTFILE [-a] [-b] [-c] [-v] [-l] [--version]

Solve the Approximate Independent Dominating Set for undirected graph encoded in DIMACS format.

options:
  -h, --help            show this help message and exit
  -i INPUTFILE, --inputFile INPUTFILE
                        input file path
  -a, --approximation   enable comparison with a polynomial-time approximation approach within a maximum degree factor
  -b, --bruteForce      enable comparison with the exponential-time brute-force approach
  -c, --count           calculate the size of the Independent Dominating Set
  -v, --verbose         enable verbose output
  -l, --log             enable file logging
  --version             show program's version number and exit
```

---

# Batch Execution

Batch execution allows you to solve multiple graphs within a directory consecutively.

To view available command-line options for the `batch_iris` command, use the following in your terminal or command prompt:

```bash
batch_iris -h
```

This will display the following help information:

```bash
usage: batch_iris [-h] -i INPUTDIRECTORY [-a] [-b] [-c] [-v] [-l] [--version]

Solve the Approximate Independent Dominating Set for all undirected graphs encoded in DIMACS format and stored in a directory.

options:
  -h, --help            show this help message and exit
  -i INPUTDIRECTORY, --inputDirectory INPUTDIRECTORY
                        Input directory path
  -a, --approximation   enable comparison with a polynomial-time approximation approach within a maximum degree factor
  -b, --bruteForce      enable comparison with the exponential-time brute-force approach
  -c, --count           calculate the size of the Independent Dominating Set
  -v, --verbose         enable verbose output
  -l, --log             enable file logging
  --version             show program's version number and exit
```

---

# Testing Application

A command-line utility named `test_iris` is provided for evaluating the Algorithm using randomly generated, large sparse matrices. It supports the following options:

```bash
usage: test_iris [-h] -d DIMENSION [-n NUM_TESTS] [-s SPARSITY] [-a] [-b] [-c] [-w] [-v] [-l] [--version]

The Siriaisa Testing Application using randomly generated, large sparse matrices.

options:
  -h, --help            show this help message and exit
  -d DIMENSION, --dimension DIMENSION
                        an integer specifying the dimensions of the square matrices
  -n NUM_TESTS, --num_tests NUM_TESTS
                        an integer specifying the number of tests to run
  -s SPARSITY, --sparsity SPARSITY
                        sparsity of the matrices (0.0 for dense, close to 1.0 for very sparse)
  -a, --approximation   enable comparison with a polynomial-time approximation approach within a maximum degree factor
  -b, --bruteForce      enable comparison with the exponential-time brute-force approach
  -c, --count           calculate the size of the Independent Dominating Set
  -w, --write           write the generated random matrix to a file in the current directory
  -v, --verbose         enable verbose output
  -l, --log             enable file logging
  --version             show program's version number and exit
```

---

# Code

- Python implementation by **Frank Vega**.

---

# License

- MIT License.
