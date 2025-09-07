"""
Numba-optimized solver implementations for maximum performance.

This module contains high-performance solvers that use Numba JIT compilation
to achieve significant speedups over pure Python implementations.
"""

from .numba_solver import NumbaOptimizedCliqueSolver, FastMaximumCliqueSolver

__all__ = [
    'NumbaOptimizedCliqueSolver',
    'FastMaximumCliqueSolver'
]