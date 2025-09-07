"""
Degeneracy ordering computation using k-core decomposition.

This module computes the degeneracy ordering of graphs, which is crucial
for efficient maximum clique algorithms.
"""

import numpy as np
from typing import List, Tuple
import heapq


class DegeneracyOrdering:
    """
    Computes degeneracy ordering using k-core decomposition.
    This ordering is crucial for effective pruning in maximum clique algorithms.
    """
    
    def __init__(self, graph):
        """
        Initialize with a BitsetGraph instance.
        
        Args:
            graph: BitsetGraph instance
        """
        self.graph = graph
        self.n = graph.n
        self.degeneracy_number = 0
        self.vertex_order = []  # Vertices in degeneracy order (highest core first)
        self.core_numbers = np.zeros(self.n, dtype=np.int32)
        
    def compute_degeneracy_ordering(self) -> Tuple[List[int], np.ndarray, int]:
        """
        Compute the degeneracy ordering using k-core decomposition.
        
        Returns:
            Tuple[List[int], np.ndarray, int]: 
                - vertex_order: Vertices ordered by core number (highest first)
                - core_numbers: Core number for each vertex
                - degeneracy_number: The degeneracy of the graph
        """
        # Initialize working copies
        current_degrees = self.graph.degrees.copy()
        remaining_vertices = set(range(self.n))
        vertex_to_neighbors = {}
        
        # Build initial neighbor sets for remaining vertices
        for v in range(self.n):
            vertex_to_neighbors[v] = set(self.graph.bitset_to_vertices(
                self.graph.get_neighbors(v)
            ))
        
        removal_order = []
        
        # Main k-core decomposition loop
        while remaining_vertices:
            # Find vertex with minimum degree among remaining vertices
            min_degree = float('inf')
            min_vertex = None
            
            for v in remaining_vertices:
                if current_degrees[v] < min_degree:
                    min_degree = current_degrees[v]
                    min_vertex = v
            
            # Remove the minimum degree vertex
            removal_order.append(min_vertex)
            self.core_numbers[min_vertex] = min_degree
            remaining_vertices.remove(min_vertex)
            
            # Update degrees of neighbors
            for neighbor in vertex_to_neighbors[min_vertex]:
                if neighbor in remaining_vertices:
                    current_degrees[neighbor] -= 1
                    # Remove the removed vertex from neighbor's adjacency
                    vertex_to_neighbors[neighbor].discard(min_vertex)
        
        # The degeneracy number is the maximum core number
        self.degeneracy_number = np.max(self.core_numbers) if self.n > 0 else 0
        
        # Create ordering: highest core number first (reverse of removal order)
        self.vertex_order = list(reversed(removal_order))
        
        return self.vertex_order, self.core_numbers, self.degeneracy_number
    
    def compute_degeneracy_ordering_optimized(self) -> Tuple[List[int], np.ndarray, int]:
        """
        Optimized version using min-heap for better performance on larger graphs.
        """
        if self.n == 0:
            return [], self.core_numbers, 0
        
        # Initialize heap with (degree, vertex) pairs
        heap = []
        current_degrees = self.graph.degrees.copy()
        removed = np.zeros(self.n, dtype=bool)
        
        # Build initial heap
        for v in range(self.n):
            heapq.heappush(heap, (current_degrees[v], v))
        
        removal_order = []
        
        while heap:
            # Get minimum degree vertex (that hasn't been removed)
            while heap:
                degree, vertex = heapq.heappop(heap)
                if not removed[vertex] and degree == current_degrees[vertex]:
                    break
            else:
                break  # No more valid vertices
            
            # Remove this vertex
            removal_order.append(vertex)
            removed[vertex] = True
            self.core_numbers[vertex] = degree
            
            # Update neighbors' degrees
            neighbors = self.graph.get_neighbors(vertex)
            for neighbor_idx in range(self.n):
                if neighbors[neighbor_idx] and not removed[neighbor_idx]:
                    current_degrees[neighbor_idx] -= 1
                    # Push updated degree to heap
                    heapq.heappush(heap, (current_degrees[neighbor_idx], neighbor_idx))
        
        self.degeneracy_number = np.max(self.core_numbers) if self.n > 0 else 0
        self.vertex_order = list(reversed(removal_order))
        
        return self.vertex_order, self.core_numbers, self.degeneracy_number
    
    def get_ordered_vertices(self) -> List[int]:
        """Get vertices in degeneracy order (highest core number first)."""
        if not self.vertex_order:
            self.compute_degeneracy_ordering_optimized()
        return self.vertex_order
    
    def get_core_number(self, vertex: int) -> int:
        """Get the core number of a specific vertex."""
        if not (0 <= vertex < self.n):
            return 0
        if len(self.vertex_order) == 0:
            self.compute_degeneracy_ordering_optimized()
        return self.core_numbers[vertex]
    
    def prune_low_degree_vertices(self, min_clique_size: int) -> List[int]:
        """
        Remove vertices that cannot be part of a clique of size min_clique_size.
        A vertex with degree < min_clique_size - 1 cannot be in such a clique.
        
        Args:
            min_clique_size: Minimum size of clique we're looking for
            
        Returns:
            List of vertices that could potentially be in a large enough clique
        """
        if not self.vertex_order:
            self.compute_degeneracy_ordering_optimized()
        
        valid_vertices = []
        min_degree = min_clique_size - 1
        
        for vertex in self.vertex_order:
            if self.graph.get_vertex_degree(vertex) >= min_degree:
                valid_vertices.append(vertex)
        
        return valid_vertices
    
    def prune_by_core_number(self, min_core: int) -> List[int]:
        """
        Remove vertices with core number less than min_core.
        
        Args:
            min_core: Minimum core number required
            
        Returns:
            List of vertices with core number >= min_core
        """
        if not self.vertex_order:
            self.compute_degeneracy_ordering_optimized()
        
        valid_vertices = []
        for vertex in self.vertex_order:
            if self.core_numbers[vertex] >= min_core:
                valid_vertices.append(vertex)
        
        return valid_vertices
    
    def get_k_core(self, k: int) -> List[int]:
        """
        Get all vertices in the k-core (vertices with core number >= k).
        
        Args:
            k: Core number threshold
            
        Returns:
            List of vertices in the k-core
        """
        return self.prune_by_core_number(k)
    
    def print_statistics(self):
        """Print useful statistics about the degeneracy ordering."""
        if not self.vertex_order:
            self.compute_degeneracy_ordering_optimized()
        
        print(f"Graph degeneracy number: {self.degeneracy_number}")
        print(f"Core number distribution:")
        
        for k in range(self.degeneracy_number + 1):
            count = np.sum(self.core_numbers == k)
            if count > 0:
                print(f"  Core {k}: {count} vertices")
        
        print(f"Vertices in degeneracy order (first 10): {self.vertex_order[:10]}")
        if len(self.vertex_order) > 0:
            print(f"Their core numbers: {[self.core_numbers[v] for v in self.vertex_order[:10]]}")
    
    def get_statistics(self) -> dict:
        """Get degeneracy statistics as a dictionary."""
        if not self.vertex_order:
            self.compute_degeneracy_ordering_optimized()
        
        core_counts = {}
        for k in range(self.degeneracy_number + 1):
            count = np.sum(self.core_numbers == k)
            if count > 0:
                core_counts[k] = count
        
        return {
            'degeneracy_number': self.degeneracy_number,
            'core_distribution': core_counts,
            'max_core_vertices': len([v for v in range(self.n) 
                                    if self.core_numbers[v] == self.degeneracy_number])
        }


if __name__ == "__main__":
    # Test the degeneracy ordering
    from .bitset_graph import BitsetGraph
    
    # Example: Create a test graph with interesting k-core structure
    test_adjacency_list = [
        [1, 2, 3],    # vertex 0: connected to triangle + bridge
        [0, 2],       # vertex 1: triangle
        [0, 1],       # vertex 2: triangle  
        [0, 4],       # vertex 3: bridge
        [3],          # vertex 4: end of bridge
        []            # vertex 5: isolated
    ]
    
    graph = BitsetGraph(test_adjacency_list)
    ordering = DegeneracyOrdering(graph)
    
    print("=== Degeneracy Ordering Test ===")
    vertex_order, core_numbers, degeneracy = ordering.compute_degeneracy_ordering_optimized()
    
    print(f"Vertex order: {vertex_order}")
    print(f"Core numbers: {core_numbers}")
    print(f"Degeneracy: {degeneracy}")
    ordering.print_statistics()