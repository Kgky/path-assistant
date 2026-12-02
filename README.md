# Path Assistant

A desktop route planner that suggests walking routes for people with memory impairment (for example Alzheimer's disease). It compares routes by **distance** and **safety**. A small city of 10 landmarks is modelled as a weighted graph. Each street has a length in metres and a safety rating from 1 to 10, and four search strategies give different kinds of route.

Built with Python, Tkinter, NetworkX and Matplotlib as a 7-person group project for **SOF106 Principles of Artificial Intelligence** (Xiamen University Malaysia, semester 2025/09).

## Search strategies

| Option in the app | Algorithm | What it optimises |
|---|---|---|
| A* (Balanced) | A* search | Cheapest route on `cost = distance + (10 − safety) × 50`, guided by the straight-line distance to the goal |
| Greedy (Safety-first) | Greedy search | Always expands the node reached by the safest next street. Stays on safe streets but may walk further. |
| Dijkstra (Shortest distance) | Dijkstra | Fewest metres. Ignores safety. |
| BFS (Fewest stops) | Breadth-first search | Fewest landmarks to pass, which is the simplest route to remember |

The A\* heuristic is the straight-line distance between node coordinates, multiplied by the largest scale that never exceeds a street's real length. That makes it admissible and consistent, so A\* always returns the cheapest route.

Example, Café → Mall:

| Strategy | Route | Distance | Avg. safety |
|---|---|---|---|
| A* (Balanced) | Café → Community → Library → Pharmacy → Mall | 410 m | 7.5 |
| Greedy (Safety-first) | Café → Community → Park → Library → Pharmacy → Mall | 510 m | 8.0 |
| Dijkstra | Café → Home → Market → Bank → Mall | 290 m | 4.0 |
| BFS | Café → Home → Market → Hospital → Mall | 310 m | 3.25 |

## Run it

```bash
pip install -r requirements.txt
python path_assistant.py
python -m pytest test_pathfinder.py   # checks every algorithm against brute force
```

## Changes since submission

The first commit is the code as submitted. Fixes made afterwards:

- The A\* "heuristic" was `edge_distance * 0.5`. That is a property of the street just used, not an estimate of the distance left to the goal. It has been replaced by the scaled straight-line distance, and stale queue entries are now skipped.
- BFS was labelled "Shortest" but finds the fewest stops. For Home → Mall it returns 240 m, while a 220 m route exists. BFS is now labelled "Fewest stops", and Dijkstra was added for the real shortest distance.
- The greedy search is described as what it is (safest next step). Textbook greedy best-first search ranks nodes by distance to the goal.
- Added tests that compare every algorithm with brute force on all 90 start/goal pairs.

## Limitations

The city is a hand-made graph and the safety ratings are fixed by hand. A real version would need map data (for example OpenStreetMap), safety data that changes over time, and GPS.
