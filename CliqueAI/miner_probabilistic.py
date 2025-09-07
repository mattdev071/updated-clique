import time
import typing
import random
import math
import numpy as np

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron


class ProbabilisticMaximumCliqueSolver:
    """
    Probabilistic and Monte Carlo based maximum clique solver.
    Uses statistical sampling and probability-based selection strategies.
    """
    
    def __init__(self, adjacency_list: typing.List[typing.List[int]], timeout: float = 30.0):
        self.adjacency_list = adjacency_list
        self.n = len(adjacency_list)
        self.timeout = timeout
        self.start_time = None
        
        # Build adjacency matrix and compute graph properties
        self.adj_matrix = np.zeros((self.n, self.n), dtype=bool)
        self.degrees = np.zeros(self.n, dtype=int)
        self.clustering_coefficients = np.zeros(self.n, dtype=float)
        
        self._build_graph_representation()
        self._compute_graph_properties()
        
        # Performance tracking
        self.best_clique = []
        self.best_size = 0
        self.samples_generated = 0
        self.algorithm_used = "unknown"
        self.vertex_selection_weights = np.ones(self.n)  # Adaptive weights
    
    def _build_graph_representation(self):
        """Build internal graph representation."""
        for i in range(self.n):
            degree = 0
            for neighbor in self.adjacency_list[i]:
                if 0 <= neighbor < self.n and neighbor != i:
                    self.adj_matrix[i][neighbor] = True
                    degree += 1
            self.degrees[i] = degree
    
    def _compute_graph_properties(self):
        """Compute advanced graph properties for probabilistic selection."""
        # Clustering coefficients
        for i in range(self.n):
            neighbors = [j for j in range(self.n) if self.adj_matrix[i][j]]
            if len(neighbors) < 2:
                self.clustering_coefficients[i] = 0.0
            else:
                possible_edges = len(neighbors) * (len(neighbors) - 1) // 2
                actual_edges = 0
                for u in neighbors:
                    for v in neighbors:
                        if u < v and self.adj_matrix[u][v]:
                            actual_edges += 1
                self.clustering_coefficients[i] = actual_edges / possible_edges if possible_edges > 0 else 0.0
    
    def solve(self) -> typing.List[int]:
        """Main solving function using probabilistic approaches."""
        self.start_time = time.time()
        self.best_clique = []
        self.best_size = 0
        self.samples_generated = 0
        
        # Strategy selection based on graph properties
        density = np.sum(self.adj_matrix) / (self.n * (self.n - 1)) if self.n > 1 else 0
        avg_clustering = np.mean(self.clustering_coefficients)
        
        bt.logging.info(f"Graph density: {density:.3f}, Average clustering: {avg_clustering:.3f}")
        
        if self.n <= 25:
            return self._monte_carlo_sampling()
        elif density > 0.5:
            return self._probabilistic_beam_search()
        else:
            return self._adaptive_random_walk()
    
    def _monte_carlo_sampling(self) -> typing.List[int]:
        """Monte Carlo sampling approach for small graphs."""
        self.algorithm_used = "monte_carlo_sampling"
        bt.logging.info(f"Using Monte Carlo Sampling for {self.n} nodes")
        
        max_samples = 50000
        sample_count = 0
        
        # Initial solution using probabilistic greedy
        self.best_clique = self._probabilistic_greedy_construction()
        self.best_size = len(self.best_clique)
        
        while sample_count < max_samples and not self._is_timeout():
            sample_count += 1
            self.samples_generated += 1
            
            # Generate random sample with bias towards high-degree vertices
            sample = self._biased_random_sample()
            
            # Improve sample using local probabilistic search
            improved_sample = self._probabilistic_local_improvement(sample)
            
            if len(improved_sample) > self.best_size and self._is_valid_clique(improved_sample):
                self.best_clique = improved_sample.copy()
                self.best_size = len(improved_sample)
                
                # Update selection weights based on successful vertices
                self._update_vertex_weights(improved_sample)
            
            # Adaptive sampling frequency
            if sample_count % 1000 == 0:
                bt.logging.debug(f"Processed {sample_count} samples, best size: {self.best_size}")
        
        bt.logging.info(f"Monte Carlo completed {sample_count} samples")
        return self.best_clique
    
    def _probabilistic_beam_search(self) -> typing.List[int]:
        """Probabilistic beam search for dense graphs."""
        self.algorithm_used = "probabilistic_beam_search"
        bt.logging.info(f"Using Probabilistic Beam Search for {self.n} nodes")
        
        beam_width = min(20, max(5, self.n // 5))
        max_depth = min(self.n, 50)
        
        # Initialize beam with multiple starting points
        beam = []
        for _ in range(beam_width):
            starter = self._probabilistic_starting_vertex()
            beam.append([starter])
        
        for depth in range(1, max_depth):
            if self._is_timeout():
                break
            
            new_beam = []
            
            for partial_clique in beam:
                self.samples_generated += 1
                
                # Get candidates with probabilities
                candidates = self._get_probabilistic_candidates(partial_clique)
                
                if not candidates:
                    new_beam.append(partial_clique)
                    continue
                
                # Generate multiple extensions
                extensions = min(3, len(candidates))
                selected_candidates = self._weighted_random_selection(candidates, extensions)
                
                for candidate in selected_candidates:
                    extended_clique = partial_clique + [candidate]
                    if self._is_valid_clique(extended_clique):
                        new_beam.append(extended_clique)
                        
                        if len(extended_clique) > self.best_size:
                            self.best_clique = extended_clique.copy()
                            self.best_size = len(extended_clique)
            
            # Prune beam - keep best solutions with some randomness
            if len(new_beam) > beam_width:
                new_beam.sort(key=len, reverse=True)
                # Keep top solutions + some random ones for diversity
                top_solutions = new_beam[:beam_width//2]
                random_solutions = random.sample(new_beam[beam_width//2:], 
                                               min(beam_width//2, len(new_beam) - beam_width//2))
                beam = top_solutions + random_solutions
            else:
                beam = new_beam
            
            if not beam:
                break
        
        return self.best_clique
    
    def _adaptive_random_walk(self) -> typing.List[int]:
        """Adaptive random walk for sparse graphs."""
        self.algorithm_used = "adaptive_random_walk"
        bt.logging.info(f"Using Adaptive Random Walk for {self.n} nodes")
        
        max_walks = 1000
        walk_length = min(100, self.n * 2)
        
        # Multiple independent random walks
        for walk_id in range(max_walks):
            if self._is_timeout():
                break
            
            # Start from probabilistic vertex
            current_clique = [self._probabilistic_starting_vertex()]
            
            for step in range(walk_length):
                self.samples_generated += 1
                
                if self._is_timeout():
                    break
                
                # Adaptive step: expand, contract, or restart
                action_probs = self._compute_action_probabilities(current_clique)
                action = self._select_action(action_probs)
                
                if action == "expand":
                    candidates = self._get_expansion_candidates(current_clique)
                    if candidates:
                        next_vertex = self._probabilistic_vertex_selection(candidates)
                        test_clique = current_clique + [next_vertex]
                        if self._is_valid_clique(test_clique):
                            current_clique = test_clique
                
                elif action == "contract":
                    if len(current_clique) > 1:
                        to_remove = random.choice(current_clique)
                        current_clique = [v for v in current_clique if v != to_remove]
                
                elif action == "restart":
                    current_clique = [self._probabilistic_starting_vertex()]
                
                # Update best solution
                if len(current_clique) > self.best_size and self._is_valid_clique(current_clique):
                    self.best_clique = current_clique.copy()
                    self.best_size = len(current_clique)
                    
                    # Reinforce successful vertices
                    self._reinforce_vertex_weights(current_clique)
            
            if walk_id % 100 == 0:
                bt.logging.debug(f"Completed {walk_id} walks, best size: {self.best_size}")
        
        return self.best_clique
    
    def _biased_random_sample(self) -> typing.List[int]:
        """Generate biased random sample favoring high-potential vertices."""
        sample_size = random.randint(1, min(20, self.n))
        
        # Compute selection probabilities
        probabilities = self._compute_vertex_probabilities()
        
        # Sample without replacement
        sample = []
        candidates = list(range(self.n))
        candidate_probs = probabilities.copy()
        
        for _ in range(sample_size):
            if not candidates:
                break
            
            # Normalize probabilities
            total_prob = sum(candidate_probs)
            if total_prob == 0:
                selected_idx = random.randint(0, len(candidates) - 1)
            else:
                normalized_probs = [p / total_prob for p in candidate_probs]
                selected_idx = np.random.choice(len(candidates), p=normalized_probs)
            
            selected_vertex = candidates[selected_idx]
            sample.append(selected_vertex)
            
            # Remove selected vertex and update probabilities
            candidates.pop(selected_idx)
            candidate_probs.pop(selected_idx)
        
        return sample
    
    def _compute_vertex_probabilities(self) -> typing.List[float]:
        """Compute selection probabilities for each vertex."""
        if self.n == 0:
            return []
        
        # Combine multiple factors
        degree_factor = self.degrees / (max(self.degrees) + 1e-6)
        clustering_factor = self.clustering_coefficients
        weight_factor = self.vertex_selection_weights / (max(self.vertex_selection_weights) + 1e-6)
        
        # Weighted combination
        probabilities = (0.4 * degree_factor + 
                        0.3 * clustering_factor + 
                        0.3 * weight_factor)
        
        # Add small random component
        probabilities += np.random.uniform(0, 0.1, self.n)
        
        return probabilities.tolist()
    
    def _probabilistic_greedy_construction(self) -> typing.List[int]:
        """Construct initial solution using probabilistic greedy approach."""
        if self.n == 0:
            return []
        
        current_clique = []
        candidates = list(range(self.n))
        
        # First vertex selection
        probabilities = self._compute_vertex_probabilities()
        first_vertex = self._weighted_random_choice(candidates, probabilities)
        current_clique.append(first_vertex)
        
        while True:
            # Get valid candidates
            valid_candidates = []
            for candidate in candidates:
                if candidate not in current_clique:
                    if all(self.adj_matrix[candidate][v] for v in current_clique):
                        valid_candidates.append(candidate)
            
            if not valid_candidates:
                break
            
            # Probabilistic selection from valid candidates
            candidate_probs = [probabilities[c] for c in valid_candidates]
            selected = self._weighted_random_choice(valid_candidates, candidate_probs)
            current_clique.append(selected)
        
        return current_clique
    
    def _probabilistic_local_improvement(self, solution: typing.List[int]) -> typing.List[int]:
        """Improve solution using probabilistic local search."""
        current = solution.copy()
        max_iterations = 50
        
        for _ in range(max_iterations):
            if self._is_timeout():
                break
            
            improved = False
            
            # Try to add vertices probabilistically
            candidates = [v for v in range(self.n) if v not in current]
            if candidates:
                candidate_probs = [self.vertex_selection_weights[v] for v in candidates]
                
                # Try top candidates
                for _ in range(min(5, len(candidates))):
                    if not candidates:
                        break
                    
                    selected = self._weighted_random_choice(candidates, candidate_probs)
                    test_solution = current + [selected]
                    
                    if self._is_valid_clique(test_solution):
                        current = test_solution
                        improved = True
                        break
                    else:
                        # Remove failed candidate
                        idx = candidates.index(selected)
                        candidates.pop(idx)
                        candidate_probs.pop(idx)
            
            if not improved:
                break
        
        return current
    
    def _probabilistic_starting_vertex(self) -> int:
        """Select starting vertex using probabilistic approach."""
        if self.n == 0:
            return 0
        
        probabilities = self._compute_vertex_probabilities()
        return self._weighted_random_choice(list(range(self.n)), probabilities)
    
    def _get_probabilistic_candidates(self, partial_clique: typing.List[int]) -> typing.List[typing.Tuple[int, float]]:
        """Get candidates with their selection probabilities."""
        candidates = []
        
        for v in range(self.n):
            if v not in partial_clique:
                if all(self.adj_matrix[v][u] for u in partial_clique):
                    prob = self.vertex_selection_weights[v] * (1 + 0.1 * len(partial_clique))
                    candidates.append((v, prob))
        
        return candidates
    
    def _weighted_random_selection(self, candidates: typing.List[typing.Tuple[int, float]], k: int) -> typing.List[int]:
        """Select k vertices randomly based on weights."""
        if not candidates:
            return []
        
        vertices, weights = zip(*candidates)
        total_weight = sum(weights)
        
        if total_weight == 0:
            return random.sample(list(vertices), min(k, len(vertices)))
        
        probabilities = [w / total_weight for w in weights]
        selected = np.random.choice(vertices, size=min(k, len(vertices)), replace=False, p=probabilities)
        
        return selected.tolist()
    
    def _weighted_random_choice(self, items: typing.List, weights: typing.List[float]):
        """Select one item randomly based on weights."""
        if not items:
            return None
        
        total_weight = sum(weights)
        if total_weight == 0:
            return random.choice(items)
        
        r = random.uniform(0, total_weight)
        cumulative = 0
        
        for item, weight in zip(items, weights):
            cumulative += weight
            if r <= cumulative:
                return item
        
        return items[-1]
    
    def _compute_action_probabilities(self, current_clique: typing.List[int]) -> typing.Dict[str, float]:
        """Compute probabilities for different actions in random walk."""
        clique_size = len(current_clique)
        
        # Adaptive probabilities based on current state
        if clique_size == 0:
            return {"expand": 1.0, "contract": 0.0, "restart": 0.0}
        elif clique_size < 5:
            return {"expand": 0.7, "contract": 0.1, "restart": 0.2}
        elif clique_size < 15:
            return {"expand": 0.6, "contract": 0.2, "restart": 0.2}
        else:
            return {"expand": 0.5, "contract": 0.3, "restart": 0.2}
    
    def _select_action(self, action_probs: typing.Dict[str, float]) -> str:
        """Select action based on probabilities."""
        actions, probs = zip(*action_probs.items())
        return np.random.choice(actions, p=probs)
    
    def _get_expansion_candidates(self, current_clique: typing.List[int]) -> typing.List[int]:
        """Get candidates for expansion."""
        candidates = []
        
        for v in range(self.n):
            if v not in current_clique:
                if all(self.adj_matrix[v][u] for u in current_clique):
                    candidates.append(v)
        
        return candidates
    
    def _probabilistic_vertex_selection(self, candidates: typing.List[int]) -> int:
        """Select vertex from candidates probabilistically."""
        if not candidates:
            return random.randint(0, self.n - 1)
        
        candidate_weights = [self.vertex_selection_weights[v] for v in candidates]
        return self._weighted_random_choice(candidates, candidate_weights)
    
    def _update_vertex_weights(self, successful_clique: typing.List[int]):
        """Update vertex selection weights based on successful clique."""
        learning_rate = 0.1
        
        for vertex in successful_clique:
            self.vertex_selection_weights[vertex] *= (1 + learning_rate)
        
        # Normalize weights
        max_weight = max(self.vertex_selection_weights)
        if max_weight > 0:
            self.vertex_selection_weights /= max_weight
    
    def _reinforce_vertex_weights(self, clique: typing.List[int]):
        """Reinforce weights for vertices in good clique."""
        reinforcement = 0.05
        
        for vertex in clique:
            self.vertex_selection_weights[vertex] += reinforcement
    
    def _is_valid_clique(self, vertices: typing.List[int]) -> bool:
        """Check if vertices form a valid clique."""
        if not vertices:
            return True
        
        for i in range(len(vertices)):
            for j in range(i + 1, len(vertices)):
                if not self.adj_matrix[vertices[i]][vertices[j]]:
                    return False
        return True
    
    def _is_timeout(self) -> bool:
        """Check if timeout exceeded."""
        if self.start_time is None:
            return False
        return time.time() - self.start_time > self.timeout
    
    def get_statistics(self) -> dict:
        """Get solver statistics."""
        elapsed_time = 0
        if self.start_time:
            elapsed_time = time.time() - self.start_time
        
        return {
            'maximum_clique_size': self.best_size,
            'algorithm_used': self.algorithm_used,
            'samples_generated': self.samples_generated,
            'elapsed_time': elapsed_time,
            'solver_type': 'probabilistic',
            'samples_per_second': self.samples_generated / max(elapsed_time, 0.001)
        }


class Miner(BaseMinerNeuron):
    """
    Probabilistic and Monte Carlo based miner.
    Uses statistical sampling and adaptive learning approaches.
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        self.axon.attach(
            forward_fn=self.forward_graph,
            blacklist_fn=self.backlist_graph,
            priority_fn=self.priority_graph,
        )
        
        # Performance tracking
        self.solver_stats = {
            'total_requests': 0,
            'successful_solves': 0,
            'algorithm_distribution': {},
            'average_solve_time': 0.0,
            'total_solve_time': 0.0,
            'total_samples': 0
        }
        
        bt.logging.info("Probabilistic Miner initialized - using Monte Carlo and statistical methods")

    async def forward_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> MaximumCliqueOfLambdaGraph:
        """
        Process graph using probabilistic algorithms.
        """
        start_time = time.time()
        self.solver_stats['total_requests'] += 1
        
        number_of_nodes = synapse.number_of_nodes
        timeout = synapse.timeout
        
        bt.logging.info(f"========================== Probabilistic Miner ===============================")
        bt.logging.info(f"Received request with {number_of_nodes} nodes, timeout: {timeout}s")
        bt.logging.info(f"Using Monte Carlo sampling and probabilistic beam search")
        bt.logging.info(f"===============================================================================")
        
        maximum_clique = []
        algorithm_used = "unknown"
        
        try:
            # Use probabilistic solver
            solver = ProbabilisticMaximumCliqueSolver(
                synapse.adjacency_list, 
                timeout=timeout - 3  # Leave 3 seconds buffer
            )
            maximum_clique = solver.solve()
            
            # Get solver statistics
            stats = solver.get_statistics()
            algorithm_used = stats.get('algorithm_used', 'probabilistic')
            samples_generated = stats.get('samples_generated', 0)
            
            # Update statistics
            if algorithm_used not in self.solver_stats['algorithm_distribution']:
                self.solver_stats['algorithm_distribution'][algorithm_used] = 0
            self.solver_stats['algorithm_distribution'][algorithm_used] += 1
            self.solver_stats['total_samples'] += samples_generated
            
            # Validate result
            if not self._validate_clique(maximum_clique, synapse.adjacency_list):
                bt.logging.warning("Probabilistic solver returned invalid clique, falling back to NetworkX")
                maximum_clique = self._fallback_networkx(synapse.adjacency_list)
                algorithm_used = "fallback_networkx"
            else:
                self.solver_stats['successful_solves'] += 1
            
            bt.logging.info(f"Probabilistic solver ({algorithm_used}) found clique of size {len(maximum_clique)}")
            bt.logging.info(f"Samples generated: {samples_generated}")
            bt.logging.info(f"Sampling rate: {stats.get('samples_per_second', 0):.0f} samples/sec")
            
        except Exception as e:
            bt.logging.error(f"Probabilistic solver failed: {e}")
            bt.logging.info("Falling back to NetworkX approximation")
            maximum_clique = self._fallback_networkx(synapse.adjacency_list)
            algorithm_used = "fallback_networkx"
        
        # Update performance statistics
        solve_time = time.time() - start_time
        self.solver_stats['total_solve_time'] += solve_time
        self.solver_stats['average_solve_time'] = (
            self.solver_stats['total_solve_time'] / self.solver_stats['total_requests']
        )
        
        bt.logging.info(f"Solved in {solve_time:.3f}s using {algorithm_used}")
        bt.logging.info(f"Maximum clique size: {len(maximum_clique)}")
        bt.logging.info(f"Maximum clique: {maximum_clique}")
        
        # Log performance stats periodically
        if self.solver_stats['total_requests'] % 5 == 0:
            self._log_performance_stats()
        
        # Set result
        synapse.adjacency_list = [[]]  # Clear to reduce response size
        synapse.maximum_clique = maximum_clique
        
        return synapse
    
    def _validate_clique(self, clique: typing.List[int], adjacency_list: typing.List[typing.List[int]]) -> bool:
        """Validate that the returned clique is actually a clique."""
        if not clique:
            return True
        
        try:
            # Check bounds
            n = len(adjacency_list)
            for vertex in clique:
                if not (0 <= vertex < n):
                    return False
            
            # Check all pairs are connected
            for i, u in enumerate(clique):
                for j, v in enumerate(clique):
                    if i != j and v not in adjacency_list[u]:
                        return False
            
            return True
            
        except Exception:
            return False
    
    def _fallback_networkx(self, adjacency_list: typing.List[typing.List[int]]) -> typing.List[int]:
        """NetworkX approximation fallback."""
        try:
            dict_of_lists = {i: adjacency_list[i] for i in range(len(adjacency_list))}
            graph = nx.from_dict_of_lists(dict_of_lists)
            return list(nx.approximation.max_clique(graph))
        except Exception:
            return []
    
    def _log_performance_stats(self):
        """Log current performance statistics."""
        stats = self.solver_stats
        success_rate = (stats['successful_solves'] / max(stats['total_requests'], 1)) * 100
        avg_samples = stats['total_samples'] / max(stats['total_requests'], 1)
        
        bt.logging.info("=== Probabilistic Solver Performance ===")
        bt.logging.info(f"Total requests: {stats['total_requests']}")
        bt.logging.info(f"Successful solves: {stats['successful_solves']} ({success_rate:.1f}%)")
        bt.logging.info(f"Average solve time: {stats['average_solve_time']:.3f}s")
        bt.logging.info(f"Average samples per request: {avg_samples:.0f}")
        bt.logging.info("Algorithm distribution:")
        for alg, count in stats['algorithm_distribution'].items():
            percentage = (count / max(stats['total_requests'], 1)) * 100
            bt.logging.info(f"  {alg}: {count} ({percentage:.1f}%)")
        bt.logging.info("=" * 42)

    async def backlist_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> typing.Tuple[bool, str]:
        """Blacklist function for graph requests."""
        return await self.blacklist(synapse)

    async def priority_graph(self, synapse: MaximumCliqueOfLambdaGraph) -> float:
        """Priority function for graph requests."""
        return await self.priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("Probabilistic Miner has started running with Monte Carlo methods.")
        while True:
            if miner.should_exit:
                bt.logging.info("Probabilistic Miner is exiting.")
                break
            time.sleep(1)
