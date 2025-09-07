"""
Efficient graph representation using bitsets for maximum clique algorithms.

This module provides the BitsetGraph class which represents graphs using
numpy boolean arrays for fast bitwise operations.
"""

import numpy as np
from typing import List


class BitsetGraph:
    """
    Efficient graph representation using numpy arrays for bitset operations.
    Optimized for maximum clique finding algorithms.
    """
    
    def __init__(self, adjacency_list: List[List[int]]):
        """
        Initialize graph from adjacency list format.
        
        Args:
            adjacency_list: List where adjacency_list[i] contains neighbors of vertex i
        """
        self.n = len(adjacency_list)
        self.adjacency_list = adjacency_list
        
        # Create bitset representation using boolean numpy arrays
        self.adj_matrix = np.zeros((self.n, self.n), dtype=bool)
        self.neighbors = np.zeros((self.n, self.n), dtype=bool)
        
        self._build_bitset_representation()
        self._compute_degrees()
        
        # Cache for degeneracy ordering
        self._degeneracy_ordering = None
    
    def _build_bitset_representation(self):
        """Convert adjacency list to bitset matrix representation."""
        for i in range(self.n):
            for neighbor in self.adjacency_list[i]:
                if 0 <= neighbor < self.n and neighbor != i:  # Bounds check and no self-loops
                    self.adj_matrix[i][neighbor] = True
                    self.neighbors[i][neighbor] = True
    
    def _compute_degrees(self):
        """Precompute vertex degrees for optimization."""
        self.degrees = np.sum(self.adj_matrix, axis=1, dtype=np.int32)
    
    def are_connected(self, u: int, v: int) -> bool:
        """Check if two vertices are connected."""
        if not (0 <= u < self.n and 0 <= v < self.n):
            return False
        return self.adj_matrix[u][v]
    
    def get_neighbors(self, vertex: int) -> np.ndarray:
        """Get neighbors of a vertex as a boolean array."""
        if not (0 <= vertex < self.n):
            return np.zeros(self.n, dtype=bool)
        return self.neighbors[vertex]
    
    def get_common_neighbors(self, vertices: List[int]) -> np.ndarray:
        """
        Get common neighbors of a set of vertices using bitwise AND.
        This is where the bitset representation shines!
        """
        if not vertices:
            return np.ones(self.n, dtype=bool)
        
        # Filter valid vertices
        valid_vertices = [v for v in vertices if 0 <= v < self.n]
        if not valid_vertices:
            return np.zeros(self.n, dtype=bool)
        
        # Start with neighbors of first vertex
        common = self.neighbors[valid_vertices[0]].copy()
        
        # Intersect with neighbors of all other vertices
        for vertex in valid_vertices[1:]:
            common &= self.neighbors[vertex]
        
        return common
    
    def is_clique(self, vertices: List[int]) -> bool:
        """Check if a set of vertices forms a clique."""
        if len(vertices) <= 1:
            return True
        
        # Filter valid vertices
        valid_vertices = [v for v in vertices if 0 <= v < self.n]
        if len(valid_vertices) != len(vertices):
            return False  # Invalid vertices
        
        # Check all pairs are connected
        for i in range(len(valid_vertices)):
            for j in range(i + 1, len(valid_vertices)):
                if not self.are_connected(valid_vertices[i], valid_vertices[j]):
                    return False
        return True
    
    def get_vertex_degree(self, vertex: int) -> int:
        """Get degree of a vertex."""
        if not (0 <= vertex < self.n):
            return 0
        return self.degrees[vertex]
    
    def get_candidates_bitset(self, current_clique: List[int]) -> np.ndarray:
        """
        Get candidate vertices that can extend current clique.
        Returns a boolean array where True means the vertex can be added.
        """
        if not current_clique:
            return np.ones(self.n, dtype=bool)
        
        # A vertex is a candidate if it's connected to ALL vertices in current clique
        return self.get_common_neighbors(current_clique)
    
    def bitset_size(self, bitset: np.ndarray) -> int:
        """Count number of True values in bitset."""
        return np.sum(bitset)
    
    def bitset_to_vertices(self, bitset: np.ndarray) -> List[int]:
        """Convert boolean array to list of vertex indices."""
        return np.where(bitset)[0].tolist()
    
    def vertices_to_bitset(self, vertices: List[int]) -> np.ndarray:
        """Convert list of vertices to boolean array."""
        bitset = np.zeros(self.n, dtype=bool)
        for v in vertices:
            if 0 <= v < self.n:
                bitset[v] = True
        return bitset
    
    def get_degeneracy_ordering(self):
        """Get or compute the degeneracy ordering for this graph."""
        if self._degeneracy_ordering is None:
            from .degeneracy_ordering import DegeneracyOrdering
            self._degeneracy_ordering = DegeneracyOrdering(self)
            self._degeneracy_ordering.compute_degeneracy_ordering_optimized()
        return self._degeneracy_ordering
    
    def get_subgraph(self, vertices: List[int]) -> 'BitsetGraph':
        """
        Create a subgraph induced by the given vertices.
        
        Args:
            vertices: List of vertices to include in subgraph
            
        Returns:
            BitsetGraph: New graph containing only specified vertices
        """
        valid_vertices = [v for v in vertices if 0 <= v < self.n]
        vertex_map = {old_v: new_v for new_v, old_v in enumerate(valid_vertices)}
        
        # Build new adjacency list
        new_adjacency_list = []
        for old_v in valid_vertices:
            new_neighbors = []
            for neighbor in self.adjacency_list[old_v]:
                if neighbor in vertex_map:
                    new_neighbors.append(vertex_map[neighbor])
            new_adjacency_list.append(new_neighbors)
        
        return BitsetGraph(new_adjacency_list)
    
    def get_statistics(self) -> dict:
        """Get graph statistics."""
        num_edges = np.sum(self.adj_matrix) // 2  # Undirected graph
        avg_degree = np.mean(self.degrees)
        max_degree = np.max(self.degrees) if self.n > 0 else 0
        min_degree = np.min(self.degrees) if self.n > 0 else 0
        
        return {
            'vertices': self.n,
            'edges': num_edges,
            'avg_degree': avg_degree,
            'max_degree': max_degree,
            'min_degree': min_degree,
            'density': (2 * num_edges) / (self.n * (self.n - 1)) if self.n > 1 else 0
        }


if __name__ == "__main__":
    # Test the BitsetGraph implementation
    test_adjacency_list = [
        [1, 2],    # vertex 0 connected to 1, 2
        [0, 2],    # vertex 1 connected to 0, 2  
        [0, 1]     # vertex 2 connected to 0, 1
    ]
    
    graph = BitsetGraph(test_adjacency_list)
    
    print(f"Graph has {graph.n} vertices")
    print(f"Vertex degrees: {graph.degrees}")
    print(f"Is [0, 1, 2] a clique? {graph.is_clique([0, 1, 2])}")
    print(f"Common neighbors of [0, 1]: {graph.bitset_to_vertices(graph.get_common_neighbors([0, 1]))}")
    print(f"Statistics: {graph.get_statistics()}")