"""
Numba-optimized maximum clique solver for ultimate performance.

This module provides JIT-compiled versions of critical functions
for maximum speed in CliqueAI competition.
"""

import numpy as np
from typing import List
import time
from numba import njit
import random


# Numba-optimized core functions
@njit
def numba_count_true(bitset):
    """Fast counting of True values in boolean array."""
    return np.sum(bitset)

@njit
def numba_get_true_indices(bitset):
    """Fast extraction of indices where bitset is True."""
    return np.where(bitset)[0]

@njit
def numba_is_clique_valid(vertices, adj_matrix):
    """Fast clique validation using numba."""
    n_vertices = len(vertices)
    if n_vertices <= 1:
        return True
    
    for i in range(n_vertices):
        for j in range(i + 1, n_vertices):
            if not adj_matrix[vertices[i], vertices[j]]:
                return False
    return True

@njit
def numba_choose_pivot(P_bitset, X_bitset, neighbors_matrix):
    """Fast pivot selection using numba."""
    P_union_X = P_bitset | X_bitset
    candidates = numba_get_true_indices(P_union_X)
    
    if len(candidates) == 0:
        return -1
    
    best_pivot = -1
    max_neighbors_in_P = -1
    
    for candidate in candidates:
        candidate_neighbors = neighbors_matrix[candidate]
        neighbors_in_P = candidate_neighbors & P_bitset
        neighbor_count = numba_count_true(neighbors_in_P)
        
        if neighbor_count > max_neighbors_in_P:
            max_neighbors_in_P = neighbor_count
            best_pivot = candidate
    
    return best_pivot

@njit
def numba_greedy_coloring_bound(P_vertices, neighbors_matrix):
    """Fast greedy coloring upper bound using numba."""
    n_vertices = len(P_vertices)
    if n_vertices == 0:
        return 0
    
    if n_vertices <= 10:
        return n_vertices
    
    # Sort by degree in subgraph (descending)
    degrees = np.zeros(n_vertices, dtype=np.int32)
    for i in range(n_vertices):
        v = P_vertices[i]
        degree = 0
        for j in range(n_vertices):
            u = P_vertices[j]
            if v != u and neighbors_matrix[v, u]:
                degree += 1
        degrees[i] = degree
    
    # Simple bubble sort for numba compatibility
    for i in range(n_vertices):
        for j in range(i + 1, n_vertices):
            if degrees[i] < degrees[j]:
                degrees[i], degrees[j] = degrees[j], degrees[i]
                P_vertices[i], P_vertices[j] = P_vertices[j], P_vertices[i]
    
    # Greedy coloring
    colors = np.full(n_vertices, -1, dtype=np.int32)
    max_color = -1
    
    for i in range(n_vertices):
        vertex = P_vertices[i]
        
        # Find colors used by neighbors
        used_colors = np.zeros(n_vertices, dtype=np.bool_)
        
        for j in range(i):
            neighbor_vertex = P_vertices[j]
            if neighbors_matrix[vertex, neighbor_vertex] and colors[j] != -1:
                used_colors[colors[j]] = True
        
        # Find smallest unused color
        color = 0
        while color < n_vertices and used_colors[color]:
            color += 1
        
        colors[i] = color
        max_color = max(max_color, color)
    
    return max_color + 1

@njit
def numba_greedy_initial_clique(degrees, neighbors_matrix):
    """Fast greedy initial clique construction using numba."""
    n = len(degrees)
    if n == 0:
        return np.empty(0, dtype=np.int32)
    
    # Start with highest degree vertex
    best_vertex = np.argmax(degrees)
    current_clique = np.array([best_vertex], dtype=np.int32)
    
    # Build candidate set
    candidates = numba_get_true_indices(neighbors_matrix[best_vertex]).astype(np.int32)
    
    while len(candidates) > 0:
        best_candidate = np.int32(-1)
        best_score = np.int32(-1)
        
        for candidate in candidates:
            if candidate == best_vertex:
                continue
                
            # Check connections to current clique
            connected_to_all = True
            connections = 0
            
            for clique_vertex in current_clique:
                if neighbors_matrix[candidate, clique_vertex]:
                    connections += 1
                else:
                    connected_to_all = False
                    break
            
            if connected_to_all:
                score = connections * 1000 + degrees[candidate]
                if score > best_score:
                    best_score = score
                    best_candidate = candidate
        
        if best_candidate != -1:
            # Add to clique
            new_clique = np.empty(len(current_clique) + 1, dtype=np.int32)
            new_clique[:-1] = current_clique
            new_clique[-1] = best_candidate
            current_clique = new_clique
            
            # Update candidates
            new_candidates_list = np.empty(0, dtype=np.int32)
            best_neighbors = neighbors_matrix[best_candidate]
            for candidate in candidates:
                if candidate != best_candidate and best_neighbors[candidate]:
                    new_candidates_list = np.append(new_candidates_list, candidate)
            candidates = new_candidates_list
        else:
            break
    
    return current_clique


class NumbaOptimizedCliqueSolver:
    """
    High-performance maximum clique solver with Numba acceleration.
    """
    
    def __init__(self, adjacency_list: List[List[int]], timeout: float = 30.0):
        self.timeout = timeout
        self.n = len(adjacency_list)
        
        # Convert to numpy arrays for numba
        self.adj_matrix = np.zeros((self.n, self.n), dtype=np.bool_)
        self.neighbors_matrix = np.zeros((self.n, self.n), dtype=np.bool_)
        self.degrees = np.zeros(self.n, dtype=np.int32)
        
        self._build_matrices(adjacency_list)
        
        # Results tracking
        self.maximum_clique = []
        self.maximum_clique_size = 0
        self.start_time = None
        self.total_calls = 0
        self.pruned_calls = 0
        self.bound_pruned_calls = 0
        self.initial_heuristic_size = 0
    
    def _build_matrices(self, adjacency_list: List[List[int]]):
        """Build adjacency and neighbor matrices."""
        for i in range(self.n):
            degree = 0
            for neighbor in adjacency_list[i]:
                if 0 <= neighbor < self.n and neighbor != i:
                    self.adj_matrix[i, neighbor] = True
                    self.neighbors_matrix[i, neighbor] = True
                    degree += 1
            self.degrees[i] = degree
    
    def solve(self) -> List[int]:
        """Main solving function with numba optimization."""
        self.start_time = time.time()
        self.maximum_clique = []
        self.maximum_clique_size = 0
        self.total_calls = 0
        self.pruned_calls = 0
        self.bound_pruned_calls = 0
        
        # Step 1: Fast initial heuristic
        initial_clique = numba_greedy_initial_clique(
            self.degrees, self.neighbors_matrix
        )
        
        if len(initial_clique) > 0:
            self.maximum_clique = initial_clique.tolist()
            self.maximum_clique_size = len(initial_clique)
            self.initial_heuristic_size = self.maximum_clique_size
        
        # Step 2: Simple degeneracy ordering (degree-based)
        vertex_degrees = [(self.degrees[i], i) for i in range(self.n)]
        vertex_degrees.sort(reverse=True)
        ordered_vertices = [v for _, v in vertex_degrees]
        
        # Step 3: Prune vertices
        viable_vertices = []
        for vertex in ordered_vertices:
            if self.degrees[vertex] >= self.maximum_clique_size:
                viable_vertices.append(vertex)
        
        if not viable_vertices:
            return self.maximum_clique
        
        # Step 4: Prepare for search
        R = np.zeros(self.n, dtype=np.bool_)
        P = np.zeros(self.n, dtype=np.bool_)
        X = np.zeros(self.n, dtype=np.bool_)
        
        for vertex in viable_vertices:
            P[vertex] = True
        
        # Step 5: Main search
        self._numba_bron_kerbosch(R, P, X)
        
        return self.maximum_clique
    
    def _numba_bron_kerbosch(self, R: np.ndarray, P: np.ndarray, X: np.ndarray):
        """Numba-optimized Bron-Kerbosch."""
        self.total_calls += 1
        
        # Timeout check
        if time.time() - self.start_time > self.timeout:
            return
        
        # Base case
        if not np.any(P) and not np.any(X):
            current_clique_indices = numba_get_true_indices(R)
            if len(current_clique_indices) > self.maximum_clique_size:
                self.maximum_clique = current_clique_indices.tolist()
                self.maximum_clique_size = len(current_clique_indices)
            return
        
        # Advanced bounding
        current_size = numba_count_true(R)
        P_vertices = numba_get_true_indices(P)
        
        if len(P_vertices) > 0:
            if len(P_vertices) > 5:
                upper_bound = current_size + numba_greedy_coloring_bound(
                    P_vertices.copy(), self.neighbors_matrix
                )
            else:
                upper_bound = current_size + len(P_vertices)
                
            if upper_bound <= self.maximum_clique_size:
                self.bound_pruned_calls += 1
                return
        
        # Pivoting
        pivot = numba_choose_pivot(P, X, self.neighbors_matrix)
        if pivot == -1:
            return
        
        # Branch on non-neighbors of pivot
        pivot_neighbors = self.neighbors_matrix[pivot]
        branch_candidates = P & (~pivot_neighbors)
        branch_vertices = numba_get_true_indices(branch_candidates)
        
        # Working copies
        P_working = P.copy()
        X_working = X.copy()
        
        for vertex in branch_vertices:
            if not P_working[vertex]:
                continue
                
            # Timeout check
            if time.time() - self.start_time > self.timeout:
                return
            
            # Create new sets
            R_new = R.copy()
            R_new[vertex] = True
            
            vertex_neighbors = self.neighbors_matrix[vertex]
            P_new = P_working & vertex_neighbors
            X_new = X_working & vertex_neighbors
            
            # Recursive call
            self._numba_bron_kerbosch(R_new, P_new, X_new)
            
            # Update working sets
            P_working[vertex] = False
            X_working[vertex] = True
    
    def get_statistics(self) -> dict:
        """Get performance statistics."""
        elapsed_time = 0
        if self.start_time:
            elapsed_time = time.time() - self.start_time
        
        return {
            'maximum_clique_size': self.maximum_clique_size,
            'initial_heuristic_size': self.initial_heuristic_size,
            'heuristic_effectiveness': (self.initial_heuristic_size / max(self.maximum_clique_size, 1)) * 100,
            'total_recursive_calls': self.total_calls,
            'bound_pruned_calls': self.bound_pruned_calls,
            'elapsed_time': elapsed_time,
            'calls_per_second': self.total_calls / max(elapsed_time, 0.001),
            'total_pruning_efficiency': (self.bound_pruned_calls / max(self.total_calls, 1)) * 100,
        }


class FastMaximumCliqueSolver:
    """
    Drop-in replacement for MaximumCliqueSolver with Numba acceleration.
    """
    
    def __init__(self, adjacency_list: List[List[int]], timeout: float = 30.0):
        self.adjacency_list = adjacency_list
        self.solver = NumbaOptimizedCliqueSolver(adjacency_list, timeout)
    
    def solve(self) -> List[int]:
        """Solve and return maximum clique."""
        return self.solver.solve()
    
    def get_statistics(self) -> dict:
        """Get solver statistics."""
        return self.solver.get_statistics()


if __name__ == "__main__":
    # Test the numba solver
    print("=== Testing Numba-Optimized Solver ===")
    
    # Test graph with embedded clique
    test_graph = [
        [1, 2, 3, 4, 5],          # Main clique {0,1,2,3,4,5}
        [0, 2, 3, 4, 5],
        [0, 1, 3, 4, 5, 6],
        [0, 1, 2, 4, 5],
        [0, 1, 2, 3, 5],
        [0, 1, 2, 3, 4, 7],
        [2, 7, 8, 9, 10],         # Secondary clique
        [5, 6, 8, 9, 10],
        [6, 7, 9, 10],
        [6, 7, 8, 10],
        [6, 7, 8, 9]
    ]
    
    solver = FastMaximumCliqueSolver(test_graph, timeout=10.0)
    result = solver.solve()
    
    print(f"Maximum clique: {sorted(result)}")
    print(f"Clique size: {len(result)}")
    
    stats = solver.get_statistics()
    print("\nStatistics:")
    for key, value in stats.items():
        if isinstance(value, float):
            print(f"  {key}: {value:.4f}")
        else:
            print(f"  {key}: {value}")
    
    print(f"\nSolver is ready for CliqueAI deployment!")