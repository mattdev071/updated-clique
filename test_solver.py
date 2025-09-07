"""
Test suite for the CliqueAI maximum clique solver.
"""

import pytest
import numpy as np
from CliqueAI.solver import FastMaximumCliqueSolver
from CliqueAI.solver.core import BitsetGraph, MaximumCliqueSolver


class TestBitsetGraph:
    """Test the BitsetGraph representation."""
    
    def test_triangle_graph(self):
        """Test basic triangle graph."""
        adjacency_list = [
            [1, 2],  # 0 connected to 1, 2
            [0, 2],  # 1 connected to 0, 2
            [0, 1]   # 2 connected to 0, 1
        ]
        
        graph = BitsetGraph(adjacency_list)
        
        assert graph.n == 3
        assert graph.are_connected(0, 1)
        assert graph.are_connected(1, 2)
        assert graph.are_connected(0, 2)
        assert not graph.are_connected(0, 0)  # No self-loops
        
        assert graph.is_clique([0, 1, 2])
        assert graph.is_clique([0, 1])
        assert graph.is_clique([0])
        assert graph.is_clique([])
    
    def test_path_graph(self):
        """Test path graph (not a clique)."""
        adjacency_list = [
            [1],     # 0-1
            [0, 2],  # 1-2  
            [1]      # Path: 0-1-2
        ]
        
        graph = BitsetGraph(adjacency_list)
        
        assert not graph.is_clique([0, 1, 2])  # 0 and 2 not connected
        assert graph.is_clique([0, 1])
        assert graph.is_clique([1, 2])
    
    def test_common_neighbors(self):
        """Test common neighbor computation."""
        adjacency_list = [
            [1, 2],    # 0
            [0, 2, 3], # 1
            [0, 1, 3], # 2
            [1, 2]     # 3
        ]
        
        graph = BitsetGraph(adjacency_list)
        
        # Common neighbors of {0, 1} should be {2}
        common = graph.get_common_neighbors([0, 1])
        common_vertices = graph.bitset_to_vertices(common)
        assert 2 in common_vertices
        assert 3 not in common_vertices
        
        # Common neighbors of {1, 2} should be {0, 3}
        common = graph.get_common_neighbors([1, 2])
        common_vertices = set(graph.bitset_to_vertices(common))
        assert common_vertices == {0, 3}


class TestMaximumCliqueSolver:
    """Test the maximum clique solvers."""
    
    def test_triangle_clique(self):
        """Test finding maximum clique in triangle."""
        adjacency_list = [
            [1, 2],
            [0, 2],
            [0, 1]
        ]
        
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=5.0)
        clique = solver.solve()
        
        assert len(clique) == 3
        assert set(clique) == {0, 1, 2}
    
    def test_larger_clique(self):
        """Test finding clique in larger graph."""
        # Create a 5-clique plus some additional edges
        adjacency_list = [
            [1, 2, 3, 4],        # 5-clique: {0,1,2,3,4}
            [0, 2, 3, 4],
            [0, 1, 3, 4, 5],     # Connected to external vertex 5
            [0, 1, 2, 4],
            [0, 1, 2, 3],
            [2, 6],              # External vertices
            [5]
        ]
        
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=10.0)
        clique = solver.solve()
        
        assert len(clique) == 5
        assert set(clique) == {0, 1, 2, 3, 4}
    
    def test_empty_graph(self):
        """Test empty graph."""
        solver = FastMaximumCliqueSolver([], timeout=5.0)
        clique = solver.solve()
        assert clique == []
    
    def test_single_vertex(self):
        """Test single vertex graph."""
        solver = FastMaximumCliqueSolver([[]], timeout=5.0)
        clique = solver.solve()
        assert len(clique) <= 1
    
    def test_no_edges(self):
        """Test graph with no edges."""
        adjacency_list = [[], [], []]  # 3 isolated vertices
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=5.0)
        clique = solver.solve()
        assert len(clique) == 1  # Any single vertex is a max clique
    
    def test_timeout_handling(self):
        """Test that solver respects timeout."""
        # Create a moderately complex graph
        n = 20
        adjacency_list = [list(range(i+1, min(i+5, n))) for i in range(n)]
        
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=0.1)  # Very short timeout
        start_time = time.time()
        clique = solver.solve()
        elapsed = time.time() - start_time
        
        # Should finish within reasonable time of timeout
        assert elapsed < 1.0  # Much less than 1 second
        assert isinstance(clique, list)  # Should return valid result
    
    def test_solver_statistics(self):
        """Test that solver returns meaningful statistics."""
        adjacency_list = [
            [1, 2, 3],
            [0, 2, 3],
            [0, 1, 3],
            [0, 1, 2]
        ]
        
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=5.0)
        clique = solver.solve()
        stats = solver.get_statistics()
        
        # Check that required statistics are present
        required_keys = [
            'maximum_clique_size',
            'total_recursive_calls',
            'elapsed_time'
        ]
        
        for key in required_keys:
            assert key in stats
        
        assert stats['maximum_clique_size'] == len(clique)
        assert stats['elapsed_time'] >= 0
        assert stats['total_recursive_calls'] >= 0


class TestSolverComparison:
    """Compare different solver implementations."""
    
    def test_consistency_between_solvers(self):
        """Test that both solvers find the same result."""
        # Create a graph with known maximum clique
        adjacency_list = [
            [1, 2, 3, 4],     # 5-clique
            [0, 2, 3, 4],
            [0, 1, 3, 4],
            [0, 1, 2, 4],
            [0, 1, 2, 3],
            [6],              # Additional structure
            [5]
        ]
        
        # Test both implementations
        fast_solver = FastMaximumCliqueSolver(adjacency_list, timeout=10.0)
        standard_solver = MaximumCliqueSolver(adjacency_list, timeout=10.0)
        
        fast_result = fast_solver.solve()
        standard_result = standard_solver.solve()
        
        # Both should find cliques of the same size
        assert len(fast_result) == len(standard_result)
        assert len(fast_result) == 5


class TestPerformance:
    """Performance-related tests."""
    
    def test_performance_on_medium_graph(self):
        """Test performance on medium-sized graph."""
        # Create a 30-vertex graph with embedded clique
        n = 30
        adjacency_list = [[] for _ in range(n)]
        
        # Add a 8-clique
        clique_vertices = list(range(8))
        for i in clique_vertices:
            for j in clique_vertices:
                if i != j:
                    adjacency_list[i].append(j)
        
        # Add some random edges
        import random
        random.seed(42)
        for i in range(n):
            for j in range(i+1, n):
                if random.random() < 0.1:  # 10% edge probability
                    adjacency_list[i].append(j)
                    adjacency_list[j].append(i)
        
        solver = FastMaximumCliqueSolver(adjacency_list, timeout=15.0)
        start_time = time.time()
        clique = solver.solve()
        elapsed = time.time() - start_time
        
        # Should find the embedded clique efficiently
        assert len(clique) >= 8
        assert elapsed < 5.0  # Should be reasonably fast
        
        stats = solver.get_statistics()
        assert stats['calls_per_second'] > 1000  # Should be efficient


if __name__ == "__main__":
    # Run basic tests
    import time
    
    print("Running CliqueAI solver tests...")
    
    # Test BitsetGraph
    print("Testing BitsetGraph...")
    graph_tests = TestBitsetGraph()
    graph_tests.test_triangle_graph()
    graph_tests.test_path_graph()
    graph_tests.test_common_neighbors()
    print("✅ BitsetGraph tests passed")
    
    # Test solvers
    print("Testing MaximumCliqueSolver...")
    solver_tests = TestMaximumCliqueSolver()
    solver_tests.test_triangle_clique()
    solver_tests.test_larger_clique()
    solver_tests.test_empty_graph()
    solver_tests.test_single_vertex()
    solver_tests.test_no_edges()
    print("✅ Solver tests passed")
    
    # Test performance
    print("Testing performance...")
    perf_tests = TestPerformance()
    perf_tests.test_performance_on_medium_graph()
    print("✅ Performance tests passed")
    
    print("\n🎉 All tests passed! Solver is ready for deployment.")