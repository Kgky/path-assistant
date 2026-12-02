# Core libraries for priority queue operations
import heapq
# GUI framework
import tkinter as tk
from tkinter import ttk, messagebox
# Visualization
import matplotlib.pyplot as plt
from matplotlib.backends.backend_tkagg import FigureCanvasTkAgg
# Graph operations
import networkx as nx
# Queue data structure
from collections import deque


class Graph:
    """Represents the city network structure."""

    def __init__(self):
        # Adjacency list for node connections
        self.graph = {}
        # Coordinate storage for visual layout
        self.node_positions = {}
        # Textual info for each location
        self.node_descriptions = {}

    def add_edge(self, node1, node2, cost, safety):
        """Establishes bidirectional connection between locations."""
        if node1 not in self.graph:
            self.graph[node1] = {}
        if node2 not in self.graph:
            self.graph[node2] = {}
        # Store distance and safety rating
        self.graph[node1][node2] = (cost, safety)
        self.graph[node2][node1] = (cost, safety)

    def add_node_position(self, node, x, y, description=""):
        """Records spatial coordinates and metadata for node."""
        self.node_positions[node] = (x, y)
        self.node_descriptions[node] = description

    def get_neighbors(self, node):
        """Returns adjacent nodes and edge properties."""
        return self.graph.get(node, {}).items()

    def get_all_nodes(self):
        """Retrieves complete node list."""
        return list(self.graph.keys())

    def create_realistic_city(self):
        """Constructs city topology with intentionally diverse path characteristics."""
        self.graph = {}
        self.node_positions = {}

        # Key locations with coordinates
        landmarks = {
            'Home': (0, 0, "Your Home"),
            'Park': (3, 2, "Central Park - Safe walking paths"),
            'Hospital': (5, -1, "City Hospital - Medical services"),
            'Market': (2, -2, "Grocery Market - Daily shopping"),
            'Library': (4, 3, "Public Library - Quiet area"),
            'Community': (1, 4, "Community Center - Senior activities"),
            'Pharmacy': (6, 1, "Pharmacy - Medicine needs"),
            'Mall': (7, -2, "Shopping Mall - Various stores"),
            'Bank': (3, -3, "Bank - Financial services"),
            'Cafe': (-1, 2, "Coffee Shop - Social spot")
        }

        # Register all landmarks
        for name, (x, y, desc) in landmarks.items():
            self.add_node_position(name, x, y, desc)

        # Route 1: Minimal distance but compromised safety
        self.add_edge('Home', 'Market', 80, 3)
        self.add_edge('Market', 'Hospital', 90, 2)
        self.add_edge('Hospital', 'Mall', 70, 2)

        # Route 2: Maximum safety with increased distance
        self.add_edge('Home', 'Park', 120, 9)
        self.add_edge('Park', 'Library', 110, 9)
        self.add_edge('Library', 'Pharmacy', 130, 8)
        self.add_edge('Pharmacy', 'Mall', 100, 8)

        # Route 3: Moderate tradeoff
        self.add_edge('Home', 'Community', 100, 6)
        self.add_edge('Community', 'Library', 90, 7)
        self.add_edge('Library', 'Pharmacy', 130, 8)
        self.add_edge('Pharmacy', 'Mall', 100, 8)

        # Supplementary connections
        self.add_edge('Park', 'Community', 80, 8)
        self.add_edge('Market', 'Bank', 60, 4)
        self.add_edge('Bank', 'Mall', 80, 3)
        self.add_edge('Cafe', 'Home', 70, 6)
        self.add_edge('Cafe', 'Community', 90, 7)
        self.add_edge('Hospital', 'Pharmacy', 150, 5)


class PathFinder:
    """Implements search algorithms for route optimization."""

    def __init__(self, graph):
        self.graph = graph

    @staticmethod
    def safety_cost(distance, safety):
        """Edge cost used by A*: distance plus a penalty for low safety."""
        return distance + (10 - safety) * 50

    def _meters_per_unit(self):
        """Largest scale k such that k * straight-line distance never exceeds an
        edge's walking distance. Using it keeps the heuristic admissible."""
        pos = self.graph.node_positions
        ratios = []
        for u, nbrs in self.graph.graph.items():
            for v, (dist, _) in nbrs.items():
                (x1, y1), (x2, y2) = pos[u], pos[v]
                d = ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5
                if d > 0:
                    ratios.append(dist / d)
        return min(ratios) if ratios else 0.0

    def heuristic(self, node, goal):
        """Straight-line distance to the goal in metres (never overestimates)."""
        (x1, y1), (x2, y2) = self.graph.node_positions[node], self.graph.node_positions[goal]
        return self._meters_per_unit() * ((x1 - x2) ** 2 + (y1 - y2) ** 2) ** 0.5

    def a_star_balanced_search(self, start, goal):
        """A* on cost = distance + safety penalty, guided by straight-line distance.

        The heuristic is the straight-line distance to the goal, scaled so it is
        never larger than the real walking distance. The safety penalty only
        adds to the cost, so the heuristic is admissible and consistent and
        A* returns the cheapest path.
        """
        if start not in self.graph.graph:
            return f"Error: Start '{start}' not found", 0
        if goal not in self.graph.graph:
            return f"Error: Goal '{goal}' not found", 0

        open_set = [(self.heuristic(start, goal), start)]
        came_from = {}
        g_score = {node: float('inf') for node in self.graph.graph}
        g_score[start] = 0
        closed = set()

        while open_set:
            _, current_node = heapq.heappop(open_set)
            if current_node in closed:
                continue  # stale queue entry
            if current_node == goal:
                path = self.reconstruct_path(came_from, current_node)
                return path, self.path_distance(path)
            closed.add(current_node)

            for neighbor, (edge_distance, edge_safety) in self.graph.get_neighbors(current_node):
                tentative = g_score[current_node] + self.safety_cost(edge_distance, edge_safety)
                if tentative < g_score[neighbor]:
                    came_from[neighbor] = current_node
                    g_score[neighbor] = tentative
                    heapq.heappush(open_set, (tentative + self.heuristic(neighbor, goal), neighbor))

        return "No path found", 0

    def dijkstra_shortest_search(self, start, goal):
        """Dijkstra on walking distance: the truly shortest route in metres."""
        if start not in self.graph.graph:
            return f"Error: Start '{start}' not found", 0
        if goal not in self.graph.graph:
            return f"Error: Goal '{goal}' not found", 0
        dist = {start: 0}
        came_from = {}
        queue = [(0, start)]
        done = set()
        while queue:
            d, node = heapq.heappop(queue)
            if node in done:
                continue
            if node == goal:
                return self.reconstruct_path(came_from, goal), d
            done.add(node)
            for neighbor, (edge_distance, _) in self.graph.get_neighbors(node):
                nd = d + edge_distance
                if nd < dist.get(neighbor, float('inf')):
                    dist[neighbor] = nd
                    came_from[neighbor] = node
                    heapq.heappush(queue, (nd, neighbor))
        return "No path found", 0

    def path_distance(self, path):
        return sum(self.graph.graph[path[i]][path[i + 1]][0] for i in range(len(path) - 1))

    def greedy_safety_search(self, start, goal):
        """Greedy search that always expands the next node reached by the safest edge.

        This is a safety-first heuristic search, not textbook greedy best-first
        search (which ranks nodes by estimated distance to the goal). It tends
        to keep the walk on high-safety edges but does not guarantee the
        safest possible route.
        """
        if start not in self.graph.graph:
            return f"Error: Start '{start}' not found", 0
        if goal not in self.graph.graph:
            return f"Error: Goal '{goal}' not found", 0

        # Min-heap with inverted safety values
        open_set = [(-10, start, 0, [start])]
        visited = set()

        while open_set:
            current_neg_safety, current_node, current_dist, current_path = heapq.heappop(open_set)

            if current_node in visited:
                continue

            visited.add(current_node)

            # Destination check
            if current_node == goal:
                return current_path, current_dist

            # Collect and sort by safety
            neighbors = []
            for neighbor, (edge_cost, edge_safety) in self.graph.get_neighbors(current_node):
                if neighbor not in visited:
                    neighbors.append((neighbor, edge_cost, edge_safety))

            neighbors.sort(key=lambda x: x[2], reverse=True)

            # Queue sorted neighbors
            for neighbor, edge_cost, edge_safety in neighbors:
                new_path = current_path + [neighbor]
                new_distance = current_dist + edge_cost
                priority = -edge_safety
                heapq.heappush(open_set, (priority, neighbor, new_distance, new_path))

        return "No path found", 0

    def bfs_shortest_search(self, start, goal):
        """Standard BFS for minimum hop count."""
        if start not in self.graph.graph:
            return f"Error: Start '{start}' not found", 0
        if goal not in self.graph.graph:
            return f"Error: Goal '{goal}' not found", 0

        # FIFO queue
        queue = deque([(start, 0, [start])])
        visited = set()

        while queue:
            current_node, current_dist, current_path = queue.popleft()

            if current_node in visited:
                continue

            visited.add(current_node)

            # Success condition
            if current_node == goal:
                return current_path, current_dist

            # Expand frontier
            for neighbor, (edge_cost, edge_safety) in self.graph.get_neighbors(current_node):
                if neighbor not in visited:
                    new_path = current_path + [neighbor]
                    new_distance = current_dist + edge_cost
                    queue.append((neighbor, new_distance, new_path))

        return "No path found", 0

    def reconstruct_path(self, came_from, current):
        """Backtrack from goal to start."""
        path = []
        while current is not None:
            path.append(current)
            current = came_from.get(current)
        path.reverse()
        return path


class MapVisualizer:
    """Handles graphical representation of city network."""

    def __init__(self, graph):
        self.graph = graph
        self.fig, self.ax = plt.subplots(figsize=(12, 10))
        self.current_path = None

    def draw_realistic_map(self, path=None):
        """Renders city layout with optional route highlight."""
        self.ax.clear()

        # Build networkx structure
        G = nx.Graph()

        for node, pos in self.graph.node_positions.items():
            G.add_node(node, pos=pos)

        # Add edges with metadata
        for node1 in self.graph.graph:
            for node2, (cost, safety) in self.graph.graph[node1].items():
                if node1 < node2:
                    G.add_edge(node1, node2, cost=cost, safety=safety)

        pos = nx.get_node_attributes(G, 'pos')

        # Color-code edges by safety level
        edge_colors = []
        edge_widths = []
        for (u, v, d) in G.edges(data=True):
            safety = d['safety']
            if safety >= 8:
                edge_colors.append('green')
                edge_widths.append(3)
            elif safety >= 5:
                edge_colors.append('orange')
                edge_widths.append(2.5)
            else:
                edge_colors.append('red')
                edge_widths.append(2)

        nx.draw_networkx_edges(G, pos, edge_color=edge_colors, width=edge_widths,
                               alpha=0.7, ax=self.ax)

        # Overlay selected route
        if path and isinstance(path, list):
            path_edges = list(zip(path[:-1], path[1:]))
            nx.draw_networkx_edges(G, pos, edgelist=path_edges,
                                   edge_color='blue', width=6, alpha=0.9, ax=self.ax,
                                   style='-', edge_cmap=plt.cm.Blues)
            self.current_path = path

        # Categorize nodes by type
        node_colors = []
        for node in G.nodes():
            if node == 'Home':
                node_colors.append('gold')
            elif node in ['Hospital', 'Pharmacy']:
                node_colors.append('red')
            elif node in ['Park', 'Library', 'Community']:
                node_colors.append('green')
            else:
                node_colors.append('lightblue')

        nx.draw_networkx_nodes(G, pos, node_color=node_colors,
                               node_size=800, ax=self.ax, edgecolors='black', linewidths=1)

        # Annotate nodes
        labels = {node: f"{node}\n({self.graph.node_descriptions.get(node, '')})"
                  for node in G.nodes()}
        nx.draw_networkx_labels(G, pos, labels=labels, font_size=7,
                                font_weight='bold', ax=self.ax)

        # Show edge weights
        edge_labels = {(u, v): f"{d['cost']}m\ns:{d['safety']}" for u, v, d in G.edges(data=True)}
        nx.draw_networkx_edge_labels(G, pos, edge_labels=edge_labels,
                                     font_size=6, ax=self.ax)

        self.ax.set_title("\nAlzheimer Path Assistant\nAn AI-Based Navigation Aid for Memory-Impaired Users\n",
                          fontsize=14, fontweight='bold')
        self.ax.set_facecolor('#f0f8ff')
        self.ax.grid(True, alpha=0.3)
        self.ax.axis('on')

        # Set boundaries
        all_x = [pos[0] for pos in self.graph.node_positions.values()]
        all_y = [pos[1] for pos in self.graph.node_positions.values()]
        self.ax.set_xlim(min(all_x) - 1, max(all_x) + 1)
        self.ax.set_ylim(min(all_y) - 1, max(all_y) + 1)

        self.fig.tight_layout()


def create_realistic_city():
    """Factory function for city graph instance."""
    city = Graph()
    city.create_realistic_city()
    return city


class App:
    """Main application controller."""

    def __init__(self, root):
        self.root = root
        self.root.geometry("1400x800")

        # Initialize core components
        self.graph = create_realistic_city()
        self.finder = PathFinder(self.graph)
        self.visualizer = MapVisualizer(self.graph)
        self.current_path = None

        self.setup_ui()

    def setup_ui(self):
        """Constructs interface layout."""
        main_frame = ttk.Frame(self.root, padding="10")
        main_frame.pack(fill=tk.BOTH, expand=True)

        # Control panel
        left_frame = ttk.Frame(main_frame, width=400)
        left_frame.pack(side=tk.LEFT, fill=tk.BOTH, padx=(0, 10))
        left_frame.pack_propagate(False)

        # User inputs
        input_frame = ttk.LabelFrame(left_frame, text="Route Selection", padding="15")
        input_frame.pack(fill=tk.X, pady=10)

        ttk.Label(input_frame, text="Start Location:", font=('Arial', 10, 'bold')).pack(anchor=tk.W)
        self.start_var = tk.StringVar(value="Home")
        start_combo = ttk.Combobox(input_frame, textvariable=self.start_var,
                                   values=sorted(self.graph.get_all_nodes()),
                                   state="readonly", height=12)
        start_combo.pack(fill=tk.X, pady=5)

        ttk.Label(input_frame, text="Destination:", font=('Arial', 10, 'bold')).pack(anchor=tk.W, pady=(10, 0))
        self.goal_var = tk.StringVar(value="Mall")
        goal_combo = ttk.Combobox(input_frame, textvariable=self.goal_var,
                                  values=sorted(self.graph.get_all_nodes()),
                                  state="readonly", height=12)
        goal_combo.pack(fill=tk.X, pady=5)

        # Algorithm picker
        ttk.Label(input_frame, text="Path Finding Algorithm:", font=('Arial', 10, 'bold')).pack(anchor=tk.W,
                                                                                                pady=(10, 0))
        self.algorithm_var = tk.StringVar(value="A* (Balanced)")
        algorithm_combo = ttk.Combobox(input_frame, textvariable=self.algorithm_var,
                                       values=["A* (Balanced)", "Greedy (Safety-first)", "Dijkstra (Shortest distance)", "BFS (Fewest stops)"],
                                       state="readonly")
        algorithm_combo.pack(fill=tk.X, pady=5)

        ttk.Button(input_frame, text="🚶 Find Path",
                   command=self.find_path, style='Accent.TButton').pack(pady=10)

        # Location reference
        info_frame = ttk.LabelFrame(left_frame, text="City Landmarks", padding="10")
        info_frame.pack(fill=tk.X, pady=10)

        info_text = """
 Home
 Park - Safe walking paths
 Hospital - Medical services  
 Market - Grocery shopping
 Library - Quiet reading area
 Community - Senior activities
 Pharmacy - Medicine needs
 Mall - Various stores
 Bank - Financial services
 Cafe - Social spot
"""
        info_label = ttk.Label(info_frame, text=info_text, justify=tk.LEFT)
        info_label.pack()

        # Output display
        results_frame = ttk.LabelFrame(left_frame, text="Route Results", padding="10")
        results_frame.pack(fill=tk.BOTH, expand=True, pady=10)

        self.results_text = tk.Text(results_frame, height=15, wrap=tk.WORD, font=('Consolas', 9))
        scrollbar = ttk.Scrollbar(results_frame, orient="vertical", command=self.results_text.yview)
        self.results_text.configure(yscrollcommand=scrollbar.set)

        self.results_text.pack(side=tk.LEFT, fill=tk.BOTH, expand=True)
        scrollbar.pack(side=tk.RIGHT, fill=tk.Y)

        # Visualization area
        right_frame = ttk.Frame(main_frame)
        right_frame.pack(side=tk.RIGHT, fill=tk.BOTH, expand=True)

        # Render initial map
        self.visualizer.draw_realistic_map()
        self.canvas = FigureCanvasTkAgg(self.visualizer.fig, master=right_frame)
        self.canvas.draw()
        self.canvas.get_tk_widget().pack(fill=tk.BOTH, expand=True)

        self.show_welcome()

    def show_welcome(self):
        """Displays introductory information."""
        welcome = """
 Welcome to Path Assistant!

ALGORITHM COMPARISON:

1. A* (Balanced) - Smart Balance
   • Considers both safety and distance
   • Uses heuristic to find optimal balance
   • Best for general elderly navigation

2. Greedy (Safety-first)
   • Always expands the safest next step
   • Keeps to high-safety streets, may walk further
   • Best when safety is critical

3. Dijkstra (Shortest distance)
   • Finds the route with the fewest metres
   • Ignores safety
   • Best when distance is critical

4. BFS (Fewest stops)
   • Finds the route with the fewest landmarks to pass
   • Ignores safety and distance
   • Best for the simplest route to remember

Try different algorithms to see how they find different paths!
"""
        self.results_text.insert(tk.END, welcome)

    def find_path(self):
        """Executes pathfinding and updates display."""
        start = self.start_var.get().strip()
        goal = self.goal_var.get().strip()
        algorithm = self.algorithm_var.get()

        # Validation
        if not start or not goal:
            messagebox.showerror("Error", "Please select both start and destination locations")
            return

        self.results_text.delete(1.0, tk.END)

        # Route algorithm selection
        if algorithm == "A* (Balanced)":
            self.results_text.insert(tk.END, f" Finding balanced path (A*) from {start} to {goal}...\n\n")
            path, distance = self.finder.a_star_balanced_search(start, goal)
            algorithm_name = "A* Algorithm (Balanced Safety & Distance)"
        elif algorithm == "Greedy (Safety-first)":
            self.results_text.insert(tk.END, f" Finding safety-first path (Greedy) from {start} to {goal}...\n\n")
            path, distance = self.finder.greedy_safety_search(start, goal)
            algorithm_name = "Greedy Search (Safest Next Step)"
        elif algorithm == "Dijkstra (Shortest distance)":
            self.results_text.insert(tk.END, f" Finding shortest path (Dijkstra) from {start} to {goal}...\n\n")
            path, distance = self.finder.dijkstra_shortest_search(start, goal)
            algorithm_name = "Dijkstra (Shortest Walking Distance)"
        else:
            self.results_text.insert(tk.END, f" Finding fewest-stops path (BFS) from {start} to {goal}...\n\n")
            path, distance = self.finder.bfs_shortest_search(start, goal)
            algorithm_name = "Breadth-First Search (Fewest Stops)"

        # Results presentation
        if isinstance(path, list):
            self.current_path = path
            self.results_text.insert(tk.END, f" PATH FOUND!\n")
            self.results_text.insert(tk.END, f" Algorithm: {algorithm_name}\n\n")
            self.results_text.insert(tk.END, f" Route: {' → '.join(path)}\n")
            self.results_text.insert(tk.END, f" Total Distance: {distance} meters\n")
            self.results_text.insert(tk.END, f" Total Distance: {distance / 1000:.2f} kilometers\n\n")

            self.results_text.insert(tk.END, " Route Details:\n")
            self.results_text.insert(tk.END, "─" * 50 + "\n")

            # Segment analysis
            total_safety = 0
            segments = len(path) - 1
            min_safety = float('inf')

            for i in range(segments):
                node1, node2 = path[i], path[i + 1]
                cost, safety = self.graph.graph[node1][node2]
                safety_stars = "★" * safety + "☆" * (10 - safety)
                safety_desc = "Very Safe" if safety >= 8 else "Safe" if safety >= 5 else "Less Safe"
                self.results_text.insert(tk.END,
                                         f"{node1} → {node2}: {cost}m, Safety: {safety}/10 {safety_stars} ({safety_desc})\n")
                total_safety += safety
                min_safety = min(min_safety, safety)

            # Summary statistics
            if segments > 0:
                avg_safety = total_safety / segments
                self.results_text.insert(tk.END, f"\n Average Safety: {avg_safety:.1f}/10\n")
                self.results_text.insert(tk.END, f" Minimum Safety: {min_safety}/10\n")
                safety_desc = "Very Safe" if avg_safety >= 8 else "Safe" if avg_safety >= 5 else "Less Safe"
                self.results_text.insert(tk.END, f"️ Overall Safety Level: {safety_desc}\n")

            # Update visualization
            self.visualizer.draw_realistic_map(path)
            self.canvas.draw()

        else:
            self.results_text.insert(tk.END, f" {path}")


# Application entry point
if __name__ == "__main__":
    try:
        root = tk.Tk()
        app = App(root)
        root.mainloop()
    except ImportError as e:
        print("Please install required packages:")
        print("pip install matplotlib networkx")
        input("Press Enter to exit...")