"""Checks the search algorithms against brute force on every start/goal pair.

Run with:  python -m pytest test_pathfinder.py
"""
import itertools
import sys
import types

import pytest

# The tests only need the search code. On headless machines without Tk,
# stub the GUI modules so path_assistant can still be imported.
try:
    import tkinter  # noqa: F401
except ImportError:
    for name in ["tkinter", "tkinter.ttk", "tkinter.messagebox",
                 "matplotlib.backends.backend_tkagg"]:
        sys.modules[name] = types.ModuleType(name)
    sys.modules["tkinter"].ttk = sys.modules["tkinter.ttk"]
    sys.modules["tkinter"].messagebox = sys.modules["tkinter.messagebox"]
    sys.modules["matplotlib.backends.backend_tkagg"].FigureCanvasTkAgg = None

from path_assistant import Graph, PathFinder  # noqa: E402


@pytest.fixture(scope="module")
def city():
    g = Graph()
    g.create_realistic_city()
    return g, PathFinder(g)


def all_simple_paths(graph, start, goal, path=None):
    path = path or [start]
    if path[-1] == goal:
        yield path
        return
    for nxt, _ in graph.get_neighbors(path[-1]):
        if nxt not in path:
            yield from all_simple_paths(graph, start, goal, path + [nxt])


def cost(graph, path, weight):
    return sum(weight(*graph.graph[a][b]) for a, b in zip(path, path[1:]))


def pairs(g):
    return list(itertools.permutations(g.get_all_nodes(), 2))


def test_heuristic_is_admissible(city):
    g, pf = city
    for s, t in pairs(g):
        best = min(cost(g, p, lambda d, _s: d) for p in all_simple_paths(g, s, t))
        assert pf.heuristic(s, t) <= best + 1e-9


def test_astar_finds_cheapest_safety_weighted_path(city):
    g, pf = city
    for s, t in pairs(g):
        path, _ = pf.a_star_balanced_search(s, t)
        best = min(cost(g, p, PathFinder.safety_cost) for p in all_simple_paths(g, s, t))
        assert cost(g, path, PathFinder.safety_cost) == pytest.approx(best)


def test_dijkstra_finds_shortest_distance(city):
    g, pf = city
    for s, t in pairs(g):
        path, dist = pf.dijkstra_shortest_search(s, t)
        best = min(cost(g, p, lambda d, _s: d) for p in all_simple_paths(g, s, t))
        assert dist == best == cost(g, path, lambda d, _s: d)


def test_bfs_finds_fewest_stops(city):
    g, pf = city
    for s, t in pairs(g):
        path, _ = pf.bfs_shortest_search(s, t)
        assert len(path) == min(len(p) for p in all_simple_paths(g, s, t))


def test_known_example_home_to_mall(city):
    _, pf = city
    # BFS (fewest stops) is not the shortest walk: Dijkstra finds 220 m vs 240 m.
    assert pf.bfs_shortest_search("Home", "Mall")[1] == 240
    assert pf.dijkstra_shortest_search("Home", "Mall") == (["Home", "Market", "Bank", "Mall"], 220)
