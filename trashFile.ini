from __future__ import annotations 
from dataclasses import dataclass 
from collections import deque 
import heapq 
import random 
import time 
import argparse 
from typing import Callable, Iterable, List, Tuple, Optional 
 
Coord = Tuple[int, int] 
 
def generate_perfect_maze(cells: int, rnd: random.Random) -> List[List[int]]: 
    W, H = 2 * cells + 1, 2 * cells + 1 
    grid = [[1] * W for _ in range(H)] 
    for r in range(1, H, 2): 
        for c in range(1, W, 2): 
            grid[r][c] = 0 
 
    visited = [[False] * cells for _ in range(cells)] 
 
    def neighbors_cells(cr: int, cc: int) -> List[Tuple[int, int, int, int]]: 
        dirs = [] 
        for dr, dc in [(-1,0), (1,0), (0,-1), (0,1)]: 
            nr, nc = cr + dr, cc + dc 
            if 0 <= nr < cells and 0 <= nc < cells and not visited[nr][nc]: 
                wall_r = cr*2+1 + dr 
                wall_c = cc*2+1 + dc 
                dirs.append((nr, nc, wall_r, wall_c)) 
        rnd.shuffle(dirs) 
        return dirs 
 
    def carve(cr: int, cc: int): 
        visited[cr][cc] = True 
        for nr, nc, wr, wc in neighbors_cells(cr, cc): 
            if not visited[nr][nc]: 
                grid[wr][wc] = 0 
                carve(nr, nc) 
 
    carve(0, 0) 
 
    grid[1][1] = 0 
    grid[H-2][W-2] = 0 
    return grid 
 
def manhattan(a: Coord, b: Coord) -> int: 
    return abs(a[0] - b[0]) + abs(a[1] - b[1]) 
 
@dataclass
class SearchResult: 
    path: Optional[List[Coord]] 
    visited_count: int 
    max_frontier: int 
    elapsed_sec: float 
 
def neighbors_passable(maze: List[List[int]], pos: Coord) -> Iterable[Coord]: 
    r, c = pos 
    for dr, dc in [(-1,0),(1,0),(0,-1),(0,1)]: 
        nr, nc = r+dr, c+dc 
        if 0 <= nr < len(maze) and 0 <= nc < len(maze[0]) and maze[nr][nc] == 0: 
            yield (nr, nc) 
 
def bfs(maze: List[List[int]], start: Coord, goal: Coord) -> SearchResult: 
    t0 = time.perf_counter() 
    q = deque([(start, [start])]) 
    visited = {start} 
    max_front = 1 
    popped = 0 
 
    while q: 
        state, path = q.popleft() 
        popped += 1 
        if state == goal: 
            return SearchResult(path=path, 
                                visited_count=popped, 
                                max_frontier=max_front, 
                                elapsed_sec=time.perf_counter()-t0) 
        for nb in neighbors_passable(maze, state): 
            if nb not in visited: 
                visited.add(nb) 
                q.append((nb, path+[nb])) 
        if len(q) > max_front: 
            max_front = len(q) 
 
    return SearchResult(path=None, 
                        visited_count=popped, 
                        max_frontier=max_front, 
                        elapsed_sec=time.perf_counter()-t0) 
 
def astar(maze: List[List[int]], start: Coord, goal: Coord, 
          h: Callable[[Coord], int]) -> SearchResult: 
    t0 = time.perf_counter() 
    heap: List[Tuple[int,int,Coord,List[Coord]]] = [] 
    heapq.heappush(heap, (h(start), 0, start, [start])) 
    best_g = {start: 0} 
    max_front = 1 
    popped = 0 
 
    while heap: 
        f, g, state, path = heapq.heappop(heap) 
        popped += 1 
        if state == goal: 
            return SearchResult(path=path, 
                                visited_count=popped, 
                                max_frontier=max_front, 
                                elapsed_sec=time.perf_counter()-t0) 
        if g > best_g.get(state, float("inf")): 
            continue 
        for nb in neighbors_passable(maze, state): 
            ng = g + 1 
            if ng < best_g.get(nb, float("inf")): 
                best_g[nb] = ng 
                nf = ng + h(nb) 
                heapq.heappush(heap, (nf, ng, nb, path+[nb])) 
        if len(heap) > max_front: 
            max_front = len(heap) 
 
    return SearchResult(path=None, 
                        visited_count=popped, 
                        max_frontier=max_front, 
                        elapsed_sec=time.perf_counter()-t0) 
 
def run_experiments(cells: int, experiments: int, seed: Optional[int]=None): 
    rnd = random.Random(seed) 
    results = [] 
 
    for exp in range(1, experiments+1): 
        maze = generate_perfect_maze(cells, rnd) 
        H, W = len(maze), len(maze[0]) 
        start, goal = (1,1), (H-2, W-2) 
 
        bfs_res = bfs(maze, start, goal) 
        a_res = astar(maze, start, goal, lambda p: manhattan(p, goal)) 
 
        bfs_len = len(bfs_res.path) if bfs_res.path else None 
        a_len = len(a_res.path) if a_res.path else None 
 
        results.append({ 
            "exp": exp, 
            "bfs_time": bfs_res.elapsed_sec, 
            "bfs_visited": bfs_res.visited_count, 
            "bfs_max_frontier": bfs_res.max_frontier, 
            "bfs_path_len": bfs_len, 
            "a_time": a_res.elapsed_sec, 
            "a_visited": a_res.visited_count, 
            "a_max_frontier": a_res.max_frontier, 
            "a_path_len": a_len, 
        }) 
 
    return results 
 
def print_table(results): 
    header = ( 
        "Exp | BFS time (s) | BFS visited | BFS maxQ | BFS path | " 
        "A* time (s) | A* visited | A* maxQ | A* path" 
    ) 
    print(header) 
    print("-"*len(header)) 
    for r in results: 
        print(f"{r['exp']:>3} | " 
              f"{r['bfs_time']:.4f}       | {r['bfs_visited']:>11} | "
              f"{r['bfs_max_frontier']:>8} | {r['bfs_path_len']!s:>8} | "
              f"{r['a_time']:.4f}     | {r['a_visited']:>10} | "
              f"{r['a_max_frontier']:>7} | {r['a_path_len']!s:>7}") 
 
def print_summary(results): 
    import statistics as stats 
    def avg(key): return stats.fmean(r[key] for r in results) 
    def same_path():  
        vals = {(r["bfs_path_len"], r["a_path_len"]) for r in results} 
        return len(vals) == 1 and next(iter(vals))[0] == next(iter(vals))[1] 
 
    print("\n=== СЕРЕДНІ ПОКАЗНИКИ (за всі експерименти) ===") 
    print(f"BFS:  time={avg('bfs_time'):.4f}s, visited={avg('bfs_visited'):.1f}, "
          f"maxQ={avg('bfs_max_frontier'):.1f}, path_len={avg('bfs_path_len'):.1f}") 
    print(f"A*:   time={avg('a_time'):.4f}s, visited={avg('a_visited'):.1f}, "
          f"maxQ={avg('a_max_frontier'):.1f}, path_len={avg('a_path_len'):.1f}") 
    if same_path(): 
        print("Примітка: довжини шляхів у BFS та A* збігаються (евристика допустима).") 
 
def try_plot(results): 
    try: 
        import matplotlib.pyplot as plt 
    except Exception: 
        print("\n(Модуль matplotlib не знайдено — графік пропущено.)") 
        return 
    xs = [r["exp"] for r in results] 
    plt.figure() 
    plt.plot(xs, [r["bfs_visited"] for r in results], label="BFS visited") 
    plt.plot(xs, [r["a_visited"] for r in results], label="A* visited") 
    plt.xlabel("Експеримент") 
    plt.ylabel("Кількість відвіданих станів") 
    plt.title("BFS vs A* — відвідані стани") 
    plt.legend() 
    plt.tight_layout() 
    plt.show() 
 
def main(): 
    parser = argparse.ArgumentParser(description="KP2: BFS vs A* у лабіринті") 
    parser.add_argument("--cells", type=int, default=15, help="Кількість осередків по стороні") 
    parser.add_argument("--experiments", type=int, default=20, help="Кількість експериментів") 
    parser.add_argument("--seed", type=int, default=None, help="Seed для відтворюваності") 
    parser.add_argument("--no-plot", action="store_true", help="Не малювати графік") 
    args = parser.parse_args() 
 
    print(f"▶ Генерація {args.experiments} лабіринтів із cells={args.cells} "
          f"(розмір матриці: {2*args.cells+1}x{2*args.cells+1})") 
    results = run_experiments(args.cells, args.experiments, args.seed) 
    print_table(results) 
    print_summary(results) 
 
    if not args.no_plot: 
        try_plot(results) 
 
if __name__ == "__main__": 
    main() 
