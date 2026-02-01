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

    def get_strokes(self) -> List[List[Tuple[int, int]]]:
        """
        Traverses the graph to find strokes.
        Heuristic:
        1. Find endpoints (nodes with degree 1) or odd degree nodes.
        2. Perform DFS/Traversals from top-left-most endpoints.
        3. Remove visited edges/nodes and repeat until graph is empty.
        
        Returns: List of strokes, where each stroke is a list of (x, y) tuples.
        """
        G = self.graph.copy()
        strokes = []
        
        while G.number_of_nodes() > 0:
            # Sort nodes by position (top-to-bottom, left-to-right) to mimic writing order
            # This is a naive heuristic for "where to start"
            sorted_nodes = sorted(list(G.nodes), key=lambda p: (p[0], p[1]))
            
            # Prefer endpoints (degree 1) as start points
            endpoints = [n for n in sorted_nodes if G.degree(n) == 1]
            
            if endpoints:
                start_node = endpoints[0]
            else:
                # If loops exist (no endpoints), just pick the top-left most node
                start_node = sorted_nodes[0]
                
            # Traverse connected component
            # DFS usually works okay for simple strokes
            path = list(nx.dfs_preorder_nodes(G, source=start_node))
            
            # Simple cleanup: ensure path is somewhat contiguous (DFS can jump in non-trees)
            # For a proper stroke, we might want to just walk neighbors.
            # Let's refine: walk the component removing nodes as we go.
            
            real_path = []
            stack = [start_node]
            
            # Iterative walk
            curr = start_node
            real_path.append(curr)
            
            # This logic is complex for general graphs, but for skeletons:
            # We follow the line. If branching, we pick one.
            # For this MVP, we will use the DFS result but we need to remove it from G
            # so we don't re-traverse.
            
            strokes.append([(x, y) for y, x in path]) # Swap to x, y for standard coord systems
            
            G.remove_nodes_from(path)
            
        return strokes
