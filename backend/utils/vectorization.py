import numpy as np
import networkx as nx
from typing import List, Tuple

class StrokeVectorizer:
    """
    Converts a skeletonized binary image into a sequence of (x, y) coordinates
    using graph theory to determine stroke order.
    """
    def __init__(self, skeleton: np.ndarray):
        self.skeleton = skeleton
        self.height, self.width = skeleton.shape
        self.graph = self._build_graph()

    def _build_graph(self) -> nx.Graph:
        """
        Converts the skeleton pixels into a NetworkX graph where:
        - Nodes are (y, x) coordinates of non-zero pixels.
        - Edges exist between 8-connected neighbors.
        """
        G = nx.Graph()
        # Get all pixel coordinates where value is > 0
        ys, xs = np.nonzero(self.skeleton)
        
        # Add nodes
        for y, x in zip(ys, xs):
            G.add_node((y, x))
            
        # Add edges (check 8 neighbors for each node)
        # Optimization: We can just iterate nodes and check neighbors
        # A more vectorized approach would be finding neighbors in the grid, 
        # but pure python loop is fine for prototyping small chars.
        for node in G.nodes:
            y, x = node
            # 8-neighbor offsets
            offsets = [(-1, -1), (-1, 0), (-1, 1),
                       (0, -1),           (0, 1),
                       (1, -1),  (1, 0),  (1, 1)]
            
            for dy, dx in offsets:
                ny, nx_ = y + dy, x + dx
                if (ny, nx_) in G.nodes:
                    G.add_edge(node, (ny, nx_))
                    
        return G

    def _get_strokes_dfs(self) -> List[List[Tuple[int, int]]]:
        """
        Original DFS-based traversal (kept for baseline comparison).
        """
        G = self.graph.copy()
        strokes = []

        while G.number_of_nodes() > 0:
            sorted_nodes = sorted(list(G.nodes), key=lambda p: (p[0], p[1]))
            endpoints = [n for n in sorted_nodes if G.degree(n) == 1]

            if endpoints:
                start_node = endpoints[0]
            else:
                start_node = sorted_nodes[0]

            path = list(nx.dfs_preorder_nodes(G, source=start_node))
            strokes.append([(x, y) for y, x in path])
            G.remove_nodes_from(path)

        return strokes

    def _get_strokes_trace(self) -> List[List[Tuple[int, int]]]:
        """
        Direction-aware tracing that follows local continuity.
        Uses edge-visited tracking to avoid DFS jumps.
        """
        G = self.graph
        strokes = []
        visited_edges = set()

        def edge_key(a, b):
            return (a, b) if a <= b else (b, a)

        def neighbors_unvisited(curr):
            out = []
            for n in G.neighbors(curr):
                if edge_key(curr, n) not in visited_edges:
                    out.append(n)
            return out

        def angle_score(prev, curr, nxt):
            # Prefer minimal turn angle (max cosine)
            v1 = np.array([curr[0] - prev[0], curr[1] - prev[1]], dtype=np.float32)
            v2 = np.array([nxt[0] - curr[0], nxt[1] - curr[1]], dtype=np.float32)
            n1 = np.linalg.norm(v1)
            n2 = np.linalg.norm(v2)
            if n1 == 0 or n2 == 0:
                return -1.0
            return float(np.dot(v1, v2) / (n1 * n2))

        # Prefer endpoints to start, else any node with unvisited edges (loops)
        endpoints = [n for n in G.nodes if G.degree(n) == 1]
        start_nodes = sorted(endpoints, key=lambda p: (p[0], p[1]))

        def trace_from(start):
            stroke = [start]
            prev = None
            curr = start
            while True:
                cand = neighbors_unvisited(curr)
                if not cand:
                    break
                if prev is None:
                    # Prefer rightward if possible (smallest |dy|, positive dx)
                    cand_sorted = sorted(
                        cand,
                        key=lambda n: (
                            abs(n[0] - curr[0]),
                            -(n[1] - curr[1]),
                        ),
                    )
                    nxt = cand_sorted[0]
                else:
                    nxt = max(cand, key=lambda n: angle_score(prev, curr, n))

                visited_edges.add(edge_key(curr, nxt))
                prev, curr = curr, nxt
                stroke.append(curr)
            return stroke

        # Trace from endpoints first
        for start in start_nodes:
            if neighbors_unvisited(start):
                stroke = trace_from(start)
                if len(stroke) > 1:
                    strokes.append([(x, y) for y, x in stroke])

        # Handle remaining edges (loops or branches)
        for node in G.nodes:
            if neighbors_unvisited(node):
                stroke = trace_from(node)
                if len(stroke) > 1:
                    strokes.append([(x, y) for y, x in stroke])

        return strokes

    def get_strokes(self, method: str = "dfs") -> List[List[Tuple[int, int]]]:
        """
        method: "dfs" (baseline) or "trace" (direction-aware).
        """
        if method == "dfs":
            return self._get_strokes_dfs()
        if method == "trace":
            return self._get_strokes_trace()
        raise ValueError(f"Unknown method: {method}")
