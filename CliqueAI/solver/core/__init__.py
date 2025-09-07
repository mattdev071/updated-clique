"""
Core solver components for maximum clique algorithms.

This module contains the fundamental building blocks:
- BitsetGraph: Efficient graph representation
- DegeneracyOrdering: K-core decomposition 
- BronKerboschSolver: Complete algorithm implementation
"""

from .bitset_graph import BitsetGraph
from .degeneracy_ordering import DegeneracyOrdering
from .bron_kerbosch import BronKerboschSolver, MaximumCliqueSolver

__all__ = [
    'BitsetGraph',
    'DegeneracyOrdering', 
    'BronKerboschSolver',
    'MaximumCliqueSolver'
]