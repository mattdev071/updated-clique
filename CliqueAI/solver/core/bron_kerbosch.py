"""
Bron-Kerbosch algorithm implementation for maximum clique finding.

This module contains the complete Bron-Kerbosch algorithm with all optimizations:
- Pivoting
- Advanced bounding
- Multiple heuristic strategies
- Local search improvement
"""

import numpy as np
from typing import List, Set
import time
import random
from .bitset_graph import BitsetGraph


class BronKerboschSolver:
    """
    Advanced Bron-Kerbosch algorithm for finding maximum clique.
    Includes all optimizations: pivoting, bounding, and heuristics.
    """
    
    def __init__(self, graph: BitsetGraph, timeout: float = 30.0):
        """
        Initialize the solver with a BitsetGraph.
        
        Args:
            graph: BitsetGraph instance
            timeout: Maximum time to spend searching (seconds)
        """
        self.graph = graph
        self.n = graph.n
        self.timeout = timeout
        self.start_time = None
        
        # Results tracking
        self.maximum_clique = []
        self.maximum_clique_size = 0
        self.total_calls = 0
        self.pruned_calls = 0
        self.pivot_calls = 0
        self.bound_pruned_calls = 0
        self.initial_heuristic_size = 0
        
    def find_maximum_clique(self) -> List[int]:
        """
        Find the maximum clique using Bron-Kerbosch algorithm with all optimizations.
        
        Returns:
            List[int]: Vertices forming the maximum clique
        """
        self.start_time = time.time()
        self.maximum_clique = []
        self.maximum_clique_size = 0
        self.total_calls = 0
        self.pruned_calls = 0
        self.pivot_calls = 0
        self.bound_pruned_calls = 0
        self.initial_heuristic_size = 0
        
        # STEP 1: Get initial clique using multiple greedy heuristics
        initial_clique = self._get_initial_clique_greedy()
        if initial_clique:
            # Try to improve it with local search
            improved_clique = self._improve_clique_local_search(initial_clique)
            self.maximum_clique = improved_clique
            self.maximum_clique_size = len(improved_clique)
            self.initial_heuristic_size = self.maximum_clique_size
        
        # STEP 2: Get degeneracy ordering for better performance
        ordering = self.graph.get_degeneracy_ordering()
        ordered_vertices = ordering.get_ordered_vertices()
        
        # STEP 3: Prune vertices that can't improve the solution
        viable_vertices = []
        for vertex in ordered_vertices:
            if self.graph.get_vertex_degree(vertex) >= self.maximum_clique_size:
                viable_vertices.append(vertex)
        
        # STEP 4: Initial sets as bitsets
        R = np.zeros(self.n, dtype=bool)  # Current clique
        P = np.zeros(self.n, dtype=bool)  # Candidate vertices
        X = np.zeros(self.n, dtype=bool)  # Excluded vertices
        
        # Initialize P with viable vertices only
        for vertex in viable_vertices:
            P[vertex] = True
        
        # STEP 5: Start the recursive search with all optimizations
        self._bron_kerbosch_recursive(R, P, X)
        
        return self.maximum_clique.copy()
    
    def _bron_kerbosch_recursive(self, R: np.ndarray, P: np.ndarray, X: np.ndarray):
        """
        Recursive Bron-Kerbosch algorithm with pivoting and advanced bounding.
        
        Args:
            R: Current clique (bitset)
            P: Candidate vertices (bitset) 
            X: Excluded vertices (bitset)
        """
        self.total_calls += 1
        
        # Check timeout
        if self._is_timeout():
            return
        
        # Base case: if P and X are both empty, R is a maximal clique
        if not np.any(P) and not np.any(X):
            current_clique = self.graph.bitset_to_vertices(R)
            if len(current_clique) > self.maximum_clique_size:
                self.maximum_clique = current_clique
                self.maximum_clique_size = len(current_clique)
            return
        
        # Advanced bounding: use greedy coloring upper bound
        current_size = np.sum(R)
        upper_bound = self._compute_upper_bound(P, current_size)
        
        if upper_bound <= self.maximum_clique_size:
            self.bound_pruned_calls += 1
            return
        
        # PIVOTING: Choose the best pivot to minimize branching
        pivot = self._choose_pivot_optimized(P, X)
        self.pivot_calls += 1
        
        if pivot == -1:  # No valid pivot found
            return
        
        # Branch only on vertices in P that are NOT neighbors of the pivot
        pivot_neighbors = self.graph.get_neighbors(pivot)
        branch_vertices = P & (~pivot_neighbors)  # P \ neighbors(pivot)
        
        # Convert to list for iteration
        branch_vertex_list = self.graph.bitset_to_vertices(branch_vertices)
        
        # Create working copy of P and X for modifications
        P_working = P.copy()
        X_working = X.copy()
        
        for vertex in branch_vertex_list:
            if not P_working[vertex]:  # Vertex might have been removed
                continue
                
            if self._is_timeout():
                return
            
            # Create new sets for recursive call
            R_new = R.copy()
            R_new[vertex] = True
            
            # P_new = P ∩ neighbors(vertex)
            vertex_neighbors = self.graph.get_neighbors(vertex)
            P_new = P_working & vertex_neighbors
            
            # X_new = X ∩ neighbors(vertex)  
            X_new = X_working & vertex_neighbors
            
            # Recursive call
            self._bron_kerbosch_recursive(R_new, P_new, X_new)
            
            # Move vertex from P to X
            P_working[vertex] = False
            X_working[vertex] = True
    
    def _choose_pivot_optimized(self, P: np.ndarray, X: np.ndarray) -> int:
        """
        Optimized pivot selection using degree heuristic.
        Among vertices in P ∪ X, choose the one with highest score.
        """
        P_union_X = P | X
        candidate_pivots = self.graph.bitset_to_vertices(P_union_X)
        
        if not candidate_pivots:
            return -1
        
        best_pivot = -1
        best_score = -1
        
        for candidate in candidate_pivots:
            # Score = number of neighbors in P (primary) + degree (tiebreaker)
            candidate_neighbors = self.graph.get_neighbors(candidate)
            neighbors_in_P = np.sum(P & candidate_neighbors)
            degree = self.graph.get_vertex_degree(candidate)
            
            # Primary: maximize neighbors in P, secondary: maximize degree
            score = neighbors_in_P * 1000 + degree
            
            if score > best_score:
                best_score = score
                best_pivot = candidate
        
        return best_pivot
    
    def _compute_upper_bound(self, P: np.ndarray, current_clique_size: int) -> int:
        """
        Compute an upper bound using greedy coloring.
        """
        P_vertices = self.graph.bitset_to_vertices(P)
        
        if not P_vertices:
            return current_clique_size
        
        # Quick bound for small sets
        if len(P_vertices) <= 10:
            return current_clique_size + len(P_vertices)
        
        # Greedy coloring for tighter bound
        return current_clique_size + self._greedy_coloring_bound(P_vertices)
    
    def _greedy_coloring_bound(self, vertices: List[int]) -> int:
        """Fast greedy coloring to get upper bound."""
        if not vertices:
            return 0
        
        # Sort by degree in subgraph (descending)
        vertex_degrees = []
        for v in vertices:
            degree_in_subgraph = sum(1 for u in vertices 
                                   if v != u and self.graph.are_connected(v, u))
            vertex_degrees.append((degree_in_subgraph, v))
        
        vertex_degrees.sort(reverse=True)
        
        # Greedy coloring
        colors = {}
        max_color = 0
        
        for _, vertex in vertex_degrees:
            # Find colors used by neighbors
            neighbor_colors = set()
            for _, other_vertex in vertex_degrees:
                if other_vertex in colors and self.graph.are_connected(vertex, other_vertex):
                    neighbor_colors.add(colors[other_vertex])
            
            # Assign smallest available color
            color = 0
            while color in neighbor_colors:
                color += 1
            
            colors[vertex] = color
            max_color = max(max_color, color)
        
        return max_color + 1
    
    def _get_initial_clique_greedy(self) -> List[int]:
        """
        Find a good initial clique using multiple greedy heuristics.
        """
        if self.n == 0:
            return []
        
        best_clique = []
        
        # Strategy 1: Start with highest degree vertex
        if self.n > 0:
            clique1 = self._greedy_from_vertex(np.argmax(self.graph.degrees))
            if len(clique1) > len(best_clique):
                best_clique = clique1
        
        # Strategy 2: Try vertices from degeneracy order
        ordering = self.graph.get_degeneracy_ordering()
        ordered_vertices = ordering.get_ordered_vertices()
        
        for i in range(min(5, len(ordered_vertices))):
            clique = self._greedy_from_vertex(ordered_vertices[i])
            if len(clique) > len(best_clique):
                best_clique = clique
        
        # Strategy 3: Random starts for diversity
        random.seed(42)
        tried_vertices = set()
        
        for _ in range(min(10, self.n)):
            start_vertex = random.randint(0, self.n - 1)
            if start_vertex in tried_vertices:
                continue
            tried_vertices.add(start_vertex)
            
            clique = self._greedy_from_vertex(start_vertex)
            if len(clique) > len(best_clique):
                best_clique = clique
        
        # Strategy 4: High-degree focus
        clique4 = self._greedy_high_degree_focus()
        if len(clique4) > len(best_clique):
            best_clique = clique4
        
        return best_clique
    
    def _greedy_from_vertex(self, start_vertex: int) -> List[int]:
        """Greedy clique construction from a vertex."""
        if not (0 <= start_vertex < self.n):
            return []
        
        current_clique = [start_vertex]
        candidates = set(self.graph.bitset_to_vertices(
            self.graph.get_neighbors(start_vertex)
        ))
        
        while candidates:
            best_candidate = None
            best_score = -1
            
            for candidate in candidates:
                # Check if connected to all in clique
                candidate_neighbors = self.graph.get_neighbors(candidate)
                connected_to_all = True
                connections = 0
                
                for clique_vertex in current_clique:
                    if candidate_neighbors[clique_vertex]:
                        connections += 1
                    else:
                        connected_to_all = False
                        break
                
                if connected_to_all:
                    score = connections * 1000 + self.graph.get_vertex_degree(candidate)
                    if score > best_score:
                        best_score = score
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_clique.append(best_candidate)
                # Update candidates
                new_candidates = set()
                best_neighbors = self.graph.get_neighbors(best_candidate)
                for candidate in candidates:
                    if candidate != best_candidate and best_neighbors[candidate]:
                        new_candidates.add(candidate)
                candidates = new_candidates
            else:
                break
        
        return current_clique
    
    def _greedy_high_degree_focus(self) -> List[int]:
        """High-degree focused greedy heuristic."""
        vertex_degrees = [(self.graph.degrees[i], i) for i in range(self.n)]
        vertex_degrees.sort(reverse=True)
        
        current_clique = []
        remaining_candidates = set(range(self.n))
        
        for degree, vertex in vertex_degrees:
            if vertex not in remaining_candidates:
                continue
            
            # Check if vertex can be added to clique
            vertex_neighbors = self.graph.get_neighbors(vertex)
            can_add = True
            
            for clique_vertex in current_clique:
                if not vertex_neighbors[clique_vertex]:
                    can_add = False
                    break
            
            if can_add:
                current_clique.append(vertex)
                # Filter candidates
                new_candidates = set()
                for candidate in remaining_candidates:
                    if candidate != vertex and vertex_neighbors[candidate]:
                        new_candidates.add(candidate)
                remaining_candidates = new_candidates
            
            if len(current_clique) + len(remaining_candidates) <= len(current_clique):
                break
        
        return current_clique
    
    def _improve_clique_local_search(self, initial_clique: List[int]) -> List[int]:
        """Local search improvement."""
        if not initial_clique:
            return initial_clique
        
        current_clique = initial_clique.copy()
        improved = True
        max_iterations = 10
        iteration = 0
        
        while improved and iteration < max_iterations:
            improved = False
            iteration += 1
            
            clique_set = set(current_clique)
            non_clique = [v for v in range(self.n) if v not in clique_set]
            
            for i, clique_vertex in enumerate(current_clique):
                for candidate in non_clique:
                    test_clique = current_clique.copy()
                    test_clique[i] = candidate
                    
                    if self.graph.is_clique(test_clique):
                        extended = self._try_extend_clique(test_clique, clique_set | {candidate})
                        if len(extended) > len(current_clique):
                            current_clique = extended
                            improved = True
                            break
                
                if improved:
                    break
        
        return current_clique
    
    def _try_extend_clique(self, clique: List[int], forbidden: set) -> List[int]:
        """Try to extend a clique."""
        current = clique.copy()
        candidates = self.graph.get_common_neighbors(current)
        
        for v in forbidden:
            if v < self.n:
                candidates[v] = False
        
        candidate_list = self.graph.bitset_to_vertices(candidates)
        
        for candidate in candidate_list:
            extended = current + [candidate]
            if self.graph.is_clique(extended):
                current = extended
        
        return current
    
    def _is_timeout(self) -> bool:
        """Check timeout."""
        if self.start_time is None:
            return False
        return time.time() - self.start_time > self.timeout
    
    def get_statistics(self) -> dict:
        """Get solving statistics."""
        elapsed_time = 0
        if self.start_time:
            elapsed_time = time.time() - self.start_time
        
        return {
            'maximum_clique_size': self.maximum_clique_size,
            'initial_heuristic_size': self.initial_heuristic_size,
            'heuristic_effectiveness': (self.initial_heuristic_size / max(self.maximum_clique_size, 1)) * 100,
            'total_recursive_calls': self.total_calls,
            'basic_pruned_calls': self.pruned_calls,
            'bound_pruned_calls': self.bound_pruned_calls,
            'pivot_calls': self.pivot_calls,
            'elapsed_time': elapsed_time,
            'calls_per_second': self.total_calls / max(elapsed_time, 0.001),
            'total_pruning_efficiency': ((self.pruned_calls + self.bound_pruned_calls) / max(self.total_calls, 1)) * 100,
            'bound_pruning_efficiency': (self.bound_pruned_calls / max(self.total_calls, 1)) * 100
        }


class MaximumCliqueSolver:
    """
    Complete maximum clique solver integrating all components.
    """
    
    def __init__(self, adjacency_list: List[List[int]], timeout: float = 30.0):
        self.adjacency_list = adjacency_list
        self.timeout = timeout
        self.graph = None
        self.solver = None
    
    def solve(self) -> List[int]:
        """Solve maximum clique problem."""
        self.graph = BitsetGraph(self.adjacency_list)
        self.solver = BronKerboschSolver(self.graph, self.timeout)
        return self.solver.find_maximum_clique()
    
    def get_statistics(self) -> dict:
        """Get detailed statistics."""
        if not self.solver:
            return {}
        
        stats = self.solver.get_statistics()
        
        if self.graph:
            graph_stats = self.graph.get_statistics()
            ordering = self.graph.get_degeneracy_ordering()
            ordering_stats = ordering.get_statistics()
            
            stats.update({
                'graph_vertices': graph_stats['vertices'],
                'graph_edges': graph_stats['edges'],
                'graph_density': graph_stats['density'],
                'degeneracy_number': ordering_stats['degeneracy_number'],
                'average_degree': graph_stats['avg_degree']
            })
        
        return stats


if __name__ == "__main__":
    # Test the complete solver
    test_graph = [
        [1, 2, 3, 4, 5],
        [0, 2, 3, 4, 5],
        [0, 1, 3, 4, 5, 6],
        [0, 1, 2, 4, 5],
        [0, 1, 2, 3, 5],
        [0, 1, 2, 3, 4, 7],
        [2, 7, 8, 9],
        [5, 6, 8, 9],
        [6, 7, 9],
        [6, 7, 8]
    ]
    
    solver = MaximumCliqueSolver(test_graph, timeout=10.0)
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