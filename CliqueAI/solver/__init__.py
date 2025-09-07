"""
CliqueAI Maximum Clique Solver Package

High-performance maximum clique solver optimized for CliqueAI subnet.
Provides both standard and Numba-accelerated implementations.
"""

from .optimized.numba_solver import FastMaximumCliqueSolver, NumbaOptimizedCliqueSolver
from .core.bron_kerbosch import MaximumCliqueSolver, BronKerboschSolver

# Default to the fastest implementation
MaximumCliqueSolver = FastMaximumCliqueSolver

__version__ = "1.0.0"
__author__ = "CliqueAI Team"

__all__ = [
    'FastMaximumCliqueSolver',
    'NumbaOptimizedCliqueSolver', 
    'MaximumCliqueSolver',
    'BronKerboschSolver'
]