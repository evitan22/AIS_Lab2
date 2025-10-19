from __future__ import annotations
from dataclasses import dataclass
import heapq
import random
import time
import argparse
from typing import List, Tuple, Optional

Board = List[List[int]]

# ================================================================
#  Допоміжні функції Sudoku
# ================================================================
def is_valid(board: Board, row: int, col: int, val: int) -> bool:
    if val in board[row]:
        return False
    if val in [board[r][col] for r in range(9)]:
        return False
    start_r, start_c = 3 * (row // 3), 3 * (col // 3)
    for r in range(start_r, start_r + 3):
        for c in range(start_c, start_c + 3):
            if board[r][c] == val:
                return False
    return True


def find_empty(board: Board) -> Optional[Tuple[int, int]]:
    for r in range(9):
        for c in range(9):
            if board[r][c] == 0:
                return r, c
    return None


def count_conflicts(board: Board) -> int:
    conflicts = 0
    for r in range(9):
        vals = [v for v in board[r] if v != 0]
        conflicts += len(vals) - len(set(vals))
    for c in range(9):
        vals = [board[r][c] for r in range(9) if board[r][c] != 0]
        conflicts += len(vals) - len(set(vals))
    for br in range(0, 9, 3):
        for bc in range(0, 9, 3):
            vals = []
            for r in range(br, br + 3):
                for c in range(bc, bc + 3):
                    if board[r][c] != 0:
                        vals.append(board[r][c])
            conflicts += len(vals) - len(set(vals))
    return conflicts


def heuristic(board: Board) -> int:
    empty = sum(cell == 0 for row in board for cell in row)
    return empty + count_conflicts(board)


# ================================================================
#  DFS з поверненням
# ================================================================
@dataclass
class SearchResult:
    solved: bool
    visited_count: int
    max_frontier: int
    elapsed_sec: float


def dfs_sudoku(board: Board) -> SearchResult:
    t0 = time.perf_counter()
    visited = 0
    max_front = 0

    def dfs():
        nonlocal visited, max_front
        visited += 1
        max_front = max(max_front, visited)
        pos = find_empty(board)
        if not pos:
            return True
        r, c = pos
        for val in range(1, 10):
            if is_valid(board, r, c, val):
                board[r][c] = val
                if dfs():
                    return True
                board[r][c] = 0
        return False

    solved = dfs()
    return SearchResult(solved, visited, max_front, time.perf_counter() - t0)


# ================================================================
#  A* пошук
# ================================================================
def expand_states(board: Board) -> List[Board]:
    pos = find_empty(board)
    if not pos:
        return []
    r, c = pos
    new_states = []
    for val in range(1, 10):
        if is_valid(board, r, c, val):
            new_b = [row[:] for row in board]
            new_b[r][c] = val
            new_states.append(new_b)
    return new_states


def is_complete(board: Board) -> bool:
    return all(all(cell != 0 for cell in row) for row in board) and count_conflicts(board) == 0


def astar_sudoku(board: Board) -> SearchResult:
    t0 = time.perf_counter()
    heap = [(heuristic(board), 0, board)]
    visited = 0
    max_front = 1
    seen = set()

    while heap:
        f, g, state = heapq.heappop(heap)
        visited += 1
        if is_complete(state):
            return SearchResult(True, visited, max_front, time.perf_counter() - t0)

        key = tuple(tuple(row) for row in state)
        if key in seen:
            continue
        seen.add(key)

        for next_state in expand_states(state):
            nf = g + 1 + heuristic(next_state)
            heapq.heappush(heap, (nf, g + 1, next_state))
        max_front = max(max_front, len(heap))

    return SearchResult(False, visited, max_front, time.perf_counter() - t0)


# ================================================================
#  Генерація Sudoku
# ================================================================
def generate_puzzle(rnd: random.Random, filled: int = 25) -> Board:
    board = [[0 for _ in range(9)] for _ in range(9)]
    count = 0
    while count < filled:
        r, c, val = rnd.randint(0, 8), rnd.randint(0, 8), rnd.randint(1, 9)
        if board[r][c] == 0 and is_valid(board, r, c, val):
            board[r][c] = val
            count += 1
    return board


# ================================================================
#  Експерименти
# ================================================================
def run_experiments(experiments: int = 20, seed: Optional[int] = None):
    rnd = random.Random(seed)
    results = []
    for i in range(1, experiments + 1):
        puzzle = generate_puzzle(rnd)
        dfs_board = [row[:] for row in puzzle]
        a_board = [row[:] for row in puzzle]

        dfs_res = dfs_sudoku(dfs_board)
        a_res = astar_sudoku(a_board)

        results.append({
            "exp": i,
            "dfs_time": dfs_res.elapsed_sec,
            "dfs_visited": dfs_res.visited_count,
            "dfs_maxQ": dfs_res.max_frontier,
            "a_time": a_res.elapsed_sec,
            "a_visited": a_res.visited_count,
            "a_maxQ": a_res.max_frontier
        })
    return results


def print_table(results):
    header = "Exp | DFS time(s) | DFS visited | DFS maxQ | A* time(s) | A* visited | A* maxQ"
    print(header)
    print("-" * len(header))
    for r in results:
        print(f"{r['exp']:>3} | {r['dfs_time']:.4f}     | {r['dfs_visited']:>11} | "
              f"{r['dfs_maxQ']:>8} | {r['a_time']:.4f}     | {r['a_visited']:>10} | {r['a_maxQ']:>7}")


def print_summary(results):
    import statistics as stats
    def avg(key): return stats.fmean(r[key] for r in results)
    print("\n=== СЕРЕДНІ ПОКАЗНИКИ ===")
    print(f"DFS: time={avg('dfs_time'):.4f}s, visited={avg('dfs_visited'):.1f}, maxQ={avg('dfs_maxQ'):.1f}")
    print(f"A*:  time={avg('a_time'):.4f}s, visited={avg('a_visited'):.1f}, maxQ={avg('a_maxQ'):.1f}")


def try_plot(results):
    try:
        import matplotlib.pyplot as plt
    except Exception:
        print("\n(Модуль matplotlib не знайдено — графіки пропущено.)")
        return

    xs = [r["exp"] for r in results]
    plt.figure(figsize=(8, 4))
    plt.plot(xs, [r["dfs_visited"] for r in results], label="DFS visited")
    plt.plot(xs, [r["a_visited"] for r in results], label="A* visited")
    plt.title("Кількість відвіданих станів")
    plt.xlabel("Експеримент")
    plt.ylabel("Відвідані стани")
    plt.legend()
    plt.tight_layout()
    plt.show()

    plt.figure(figsize=(8, 4))
    plt.plot(xs, [r["dfs_time"] for r in results], label="DFS time (s)")
    plt.plot(xs, [r["a_time"] for r in results], label="A* time (s)")
    plt.title("Час виконання алгоритмів DFS та A*")
    plt.xlabel("Експеримент")
    plt.ylabel("Час (с)")
    plt.legend()
    plt.tight_layout()
    plt.show()


def main():
    parser = argparse.ArgumentParser(description="KP2: Sudoku 9x9 — DFS vs A*")
    parser.add_argument("--experiments", type=int, default=20, help="Кількість експериментів")
    parser.add_argument("--seed", type=int, default=None, help="Seed для випадкових чисел")
    parser.add_argument("--no-plot", action="store_true", help="Не показувати графіки")
    args = parser.parse_args()

    print(f"▶ Виконується {args.experiments} експериментів для Sudoku 9x9")
    results = run_experiments(args.experiments, args.seed)
    print_table(results)
    print_summary(results)

    if not args.no_plot:
        try_plot(results)


if __name__ == "__main__":
    main()
