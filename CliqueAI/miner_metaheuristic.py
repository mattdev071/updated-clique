import time
import typing
import random
import numpy as np

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron


class MetaheuristicMaximumCliqueSolver:
    """
    Metaheuristic-based maximum clique solver using multiple optimization approaches.
    This provides a completely different algorithmic approach from Bron-Kerbosch.
    """
    
    def __init__(self, adjacency_list: typing.List[typing.List[int]], timeout: float = 30.0):
        self.adjacency_list = adjacency_list
        self.n = len(adjacency_list)
        self.timeout = timeout
        self.start_time = None
        
        # Build adjacency matrix for faster lookups
        self.adj_matrix = np.zeros((self.n, self.n), dtype=bool)
        self.degrees = np.zeros(self.n, dtype=int)
        
        for i in range(self.n):
            degree = 0
            for neighbor in adjacency_list[i]:
                if 0 <= neighbor < self.n and neighbor != i:
                    self.adj_matrix[i][neighbor] = True
                    degree += 1
            self.degrees[i] = degree
        
        # Performance tracking
        self.best_clique = []
        self.best_size = 0
        self.iterations_performed = 0
        self.algorithm_used = "unknown"
    
    def solve(self) -> typing.List[int]:
        """
        Main solving function using metaheuristic approaches.
        """
        self.start_time = time.time()
        self.best_clique = []
        self.best_size = 0
        self.iterations_performed = 0
        
        # Strategy selection based on graph size
        if self.n <= 30:
            return self._genetic_algorithm()
        elif self.n <= 100:
            return self._simulated_annealing()
        else:
            return self._multi_strategy_hybrid()
    
    def _genetic_algorithm(self) -> typing.List[int]:
        """
        Genetic Algorithm for maximum clique problem.
        """
        self.algorithm_used = "genetic_algorithm"
        bt.logging.info(f"Using Genetic Algorithm for {self.n} nodes")
        
        # GA Parameters
        population_size = min(100, max(20, self.n))
        generations = 200
        mutation_rate = 0.1
        crossover_rate = 0.8
        elite_size = max(2, population_size // 10)
        
        # Initialize population
        population = self._initialize_population(population_size)
        
        for generation in range(generations):
            if self._is_timeout():
                break
            
            self.iterations_performed += 1
            
            # Evaluate fitness
            fitness_scores = [self._evaluate_fitness(individual) for individual in population]
            
            # Update best solution
            best_idx = np.argmax(fitness_scores)
            if fitness_scores[best_idx] > self.best_size:
                candidate = self._repair_solution(population[best_idx])
                if self._is_valid_clique(candidate):
                    self.best_clique = candidate.copy()
                    self.best_size = len(self.best_clique)
            
            # Selection and reproduction
            elite_indices = np.argsort(fitness_scores)[-elite_size:]
            new_population = [population[i].copy() for i in elite_indices]
            
            # Generate offspring
            while len(new_population) < population_size:
                if self._is_timeout():
                    break
                
                # Tournament selection
                parent1 = self._tournament_selection(population, fitness_scores)
                parent2 = self._tournament_selection(population, fitness_scores)
                
                # Crossover
                if random.random() < crossover_rate:
                    child1, child2 = self._crossover(parent1, parent2)
                else:
                    child1, child2 = parent1.copy(), parent2.copy()
                
                # Mutation
                if random.random() < mutation_rate:
                    child1 = self._mutate(child1)
                if random.random() < mutation_rate:
                    child2 = self._mutate(child2)
                
                new_population.extend([child1, child2])
            
            population = new_population[:population_size]
        
        return self.best_clique
    
    def _simulated_annealing(self) -> typing.List[int]:
        """
        Simulated Annealing for maximum clique problem.
        """
        self.algorithm_used = "simulated_annealing"
        bt.logging.info(f"Using Simulated Annealing for {self.n} nodes")
        
        # SA Parameters
        initial_temp = 100.0
        cooling_rate = 0.99
        min_temp = 0.01
        max_iterations = 10000
        
        # Initialize with greedy solution
        current_solution = self._greedy_initial_solution()
        current_size = len(current_solution)
        
        self.best_clique = current_solution.copy()
        self.best_size = current_size
        
        temperature = initial_temp
        
        for iteration in range(max_iterations):
            if self._is_timeout() or temperature < min_temp:
                break
            
            self.iterations_performed += 1
            
            # Generate neighbor solution
            neighbor = self._generate_neighbor(current_solution)
            neighbor_size = len(neighbor)
            
            # Accept or reject
            delta = neighbor_size - current_size
            
            if delta > 0 or random.random() < np.exp(delta / temperature):
                current_solution = neighbor
                current_size = neighbor_size
                
                if current_size > self.best_size:
                    self.best_clique = current_solution.copy()
                    self.best_size = current_size
            
            # Cool down
            temperature *= cooling_rate
        
        return self.best_clique
    
    def _multi_strategy_hybrid(self) -> typing.List[int]:
        """
        Hybrid approach combining multiple metaheuristic strategies.
        """
        self.algorithm_used = "hybrid_metaheuristic"
        bt.logging.info(f"Using Hybrid Metaheuristic for {self.n} nodes")
        
        time_per_strategy = (self.timeout - 5) / 3  # Reserve 5s for overhead
        
        strategies = [
            ("tabu_search", self._tabu_search),
            ("variable_neighborhood_search", self._variable_neighborhood_search),
            ("grasp", self._grasp_algorithm)
        ]
        
        for strategy_name, strategy_func in strategies:
            if self._is_timeout():
                break
            
            strategy_start = time.time()
            bt.logging.info(f"Applying {strategy_name}")
            
            try:
                result = strategy_func(time_per_strategy)
                if len(result) > self.best_size and self._is_valid_clique(result):
                    self.best_clique = result.copy()
                    self.best_size = len(result)
                    self.algorithm_used = strategy_name
            except Exception as e:
                bt.logging.warning(f"{strategy_name} failed: {e}")
            
            elapsed = time.time() - strategy_start
            bt.logging.info(f"{strategy_name} completed in {elapsed:.2f}s, best size: {self.best_size}")
        
        return self.best_clique
    
    def _initialize_population(self, size: int) -> typing.List[typing.List[int]]:
        """Initialize population for genetic algorithm."""
        population = []
        
        for _ in range(size):
            # Random subset of vertices
            subset_size = random.randint(1, min(20, self.n))
            vertices = random.sample(range(self.n), subset_size)
            
            # Try to repair into valid clique
            repaired = self._repair_solution(vertices)
            population.append(repaired)
        
        return population
    
    def _evaluate_fitness(self, individual: typing.List[int]) -> float:
        """Evaluate fitness of an individual (penalized clique size)."""
        if not individual:
            return 0
        
        valid_clique = self._repair_solution(individual)
        base_score = len(valid_clique)
        
        # Bonus for diversity
        diversity_bonus = len(set(individual)) * 0.1
        
        return base_score + diversity_bonus
    
    def _tournament_selection(self, population: typing.List[typing.List[int]], 
                            fitness_scores: typing.List[float], tournament_size: int = 3) -> typing.List[int]:
        """Tournament selection for genetic algorithm."""
        tournament_indices = random.sample(range(len(population)), 
                                         min(tournament_size, len(population)))
        tournament_fitness = [fitness_scores[i] for i in tournament_indices]
        winner_idx = tournament_indices[np.argmax(tournament_fitness)]
        return population[winner_idx].copy()
    
    def _crossover(self, parent1: typing.List[int], parent2: typing.List[int]) -> typing.Tuple[typing.List[int], typing.List[int]]:
        """Uniform crossover for genetic algorithm."""
        child1, child2 = [], []
        
        all_vertices = list(set(parent1 + parent2))
        
        for vertex in all_vertices:
            if random.random() < 0.5:
                if vertex in parent1:
                    child1.append(vertex)
                if vertex in parent2:
                    child2.append(vertex)
            else:
                if vertex in parent2:
                    child1.append(vertex)
                if vertex in parent1:
                    child2.append(vertex)
        
        return self._repair_solution(child1), self._repair_solution(child2)
    
    def _mutate(self, individual: typing.List[int]) -> typing.List[int]:
        """Mutate an individual."""
        mutated = individual.copy()
        
        if random.random() < 0.5 and mutated:
            # Remove a random vertex
            mutated.remove(random.choice(mutated))
        
        if random.random() < 0.5:
            # Add a random vertex
            candidates = [v for v in range(self.n) if v not in mutated]
            if candidates:
                mutated.append(random.choice(candidates))
        
        return self._repair_solution(mutated)
    
    def _greedy_initial_solution(self) -> typing.List[int]:
        """Generate initial solution using greedy approach."""
        # Start with highest degree vertex
        if self.n == 0:
            return []
        
        current_clique = [np.argmax(self.degrees)]
        candidates = set(range(self.n)) - set(current_clique)
        
        while candidates:
            best_candidate = None
            best_connections = -1
            
            for candidate in candidates:
                connections = sum(1 for v in current_clique if self.adj_matrix[candidate][v])
                if connections == len(current_clique) and connections > best_connections:
                    best_connections = connections
                    best_candidate = candidate
            
            if best_candidate is not None:
                current_clique.append(best_candidate)
                # Update candidates to only those connected to all in clique
                new_candidates = set()
                for candidate in candidates:
                    if candidate != best_candidate and all(self.adj_matrix[candidate][v] for v in current_clique):
                        new_candidates.add(candidate)
                candidates = new_candidates
            else:
                break
        
        return current_clique
    
    def _generate_neighbor(self, solution: typing.List[int]) -> typing.List[int]:
        """Generate neighbor solution for simulated annealing."""
        neighbor = solution.copy()
        
        operation = random.choice(["add", "remove", "swap"])
        
        if operation == "add":
            candidates = [v for v in range(self.n) if v not in neighbor and 
                         all(self.adj_matrix[v][u] for u in neighbor)]
            if candidates:
                neighbor.append(random.choice(candidates))
        
        elif operation == "remove" and neighbor:
            neighbor.remove(random.choice(neighbor))
        
        elif operation == "swap" and neighbor:
            to_remove = random.choice(neighbor)
            neighbor.remove(to_remove)
            candidates = [v for v in range(self.n) if v not in neighbor and 
                         all(self.adj_matrix[v][u] for u in neighbor)]
            if candidates:
                neighbor.append(random.choice(candidates))
        
        return neighbor
    
    def _tabu_search(self, time_budget: float) -> typing.List[int]:
        """Tabu search algorithm."""
        tabu_list = set()
        tabu_tenure = 20
        
        current_solution = self._greedy_initial_solution()
        best_solution = current_solution.copy()
        
        iteration = 0
        search_start = time.time()
        
        while time.time() - search_start < time_budget:
            if self._is_timeout():
                break
            
            iteration += 1
            self.iterations_performed += 1
            
            # Generate candidate moves
            best_move = None
            best_move_value = -float('inf')
            
            # Try adding vertices
            for v in range(self.n):
                if v not in current_solution and v not in tabu_list:
                    test_solution = current_solution + [v]
                    if self._is_valid_clique(test_solution):
                        move_value = len(test_solution)
                        if move_value > best_move_value:
                            best_move_value = move_value
                            best_move = ("add", v, test_solution)
            
            # Try removing vertices
            for v in current_solution:
                if v not in tabu_list:
                    test_solution = [u for u in current_solution if u != v]
                    move_value = len(test_solution) - 1  # Penalty for removal
                    if move_value > best_move_value:
                        best_move_value = move_value
                        best_move = ("remove", v, test_solution)
            
            if best_move:
                _, vertex, new_solution = best_move
                current_solution = new_solution
                
                # Update tabu list
                tabu_list.add(vertex)
                if len(tabu_list) > tabu_tenure:
                    tabu_list.pop()
                
                # Update best solution
                if len(current_solution) > len(best_solution):
                    best_solution = current_solution.copy()
            else:
                # Restart with random solution if no good moves
                current_solution = self._greedy_initial_solution()
                tabu_list.clear()
        
        return best_solution
    
    def _variable_neighborhood_search(self, time_budget: float) -> typing.List[int]:
        """Variable Neighborhood Search algorithm."""
        current_solution = self._greedy_initial_solution()
        best_solution = current_solution.copy()
        
        search_start = time.time()
        k_max = 3  # Number of neighborhood structures
        
        while time.time() - search_start < time_budget:
            if self._is_timeout():
                break
            
            k = 1
            while k <= k_max:
                self.iterations_performed += 1
                
                # Shaking - generate random neighbor in k-th neighborhood
                neighbor = self._shake(current_solution, k)
                
                # Local search
                improved_neighbor = self._local_search(neighbor, 0.5)  # 0.5s budget
                
                if len(improved_neighbor) > len(current_solution):
                    current_solution = improved_neighbor
                    if len(current_solution) > len(best_solution):
                        best_solution = current_solution.copy()
                    k = 1  # Restart from first neighborhood
                else:
                    k += 1
        
        return best_solution
    
    def _shake(self, solution: typing.List[int], k: int) -> typing.List[int]:
        """Shaking procedure for VNS."""
        shaken = solution.copy()
        
        for _ in range(k):
            if random.random() < 0.5 and shaken:
                # Remove random vertex
                shaken.remove(random.choice(shaken))
            else:
                # Add random vertex if possible
                candidates = [v for v in range(self.n) if v not in shaken]
                if candidates:
                    shaken.append(random.choice(candidates))
        
        return self._repair_solution(shaken)
    
    def _local_search(self, solution: typing.List[int], time_budget: float) -> typing.List[int]:
        """Local search improvement."""
        current = solution.copy()
        search_start = time.time()
        
        improved = True
        while improved and time.time() - search_start < time_budget:
            if self._is_timeout():
                break
            
            improved = False
            
            # Try to add vertices
            for v in range(self.n):
                if v not in current and all(self.adj_matrix[v][u] for u in current):
                    current.append(v)
                    improved = True
                    break
        
        return current
    
    def _grasp_algorithm(self, time_budget: float) -> typing.List[int]:
        """GRASP (Greedy Randomized Adaptive Search Procedure) algorithm."""
        best_solution = []
        search_start = time.time()
        
        while time.time() - search_start < time_budget:
            if self._is_timeout():
                break
            
            self.iterations_performed += 1
            
            # Construction phase
            solution = self._grasp_construction()
            
            # Local search phase
            improved_solution = self._local_search(solution, 0.1)  # 0.1s budget
            
            if len(improved_solution) > len(best_solution):
                best_solution = improved_solution.copy()
        
        return best_solution
    
    def _grasp_construction(self, alpha: float = 0.3) -> typing.List[int]:
        """GRASP construction phase."""
        solution = []
        candidates = list(range(self.n))
        
        while candidates:
            # Compute greedy values
            greedy_values = []
            for candidate in candidates:
                value = sum(1 for v in solution if self.adj_matrix[candidate][v])
                greedy_values.append(value)
            
            if not greedy_values:
                break
            
            # Restricted candidate list
            min_value = min(greedy_values)
            max_value = max(greedy_values)
            threshold = min_value + alpha * (max_value - min_value)
            
            rcl = [candidates[i] for i, value in enumerate(greedy_values) if value >= threshold]
            
            if not rcl:
                break
            
            # Random selection from RCL
            selected = random.choice(rcl)
            
            # Check if can be added to clique
            if all(self.adj_matrix[selected][v] for v in solution):
                solution.append(selected)
                # Update candidates
                candidates = [v for v in candidates if v != selected and 
                            all(self.adj_matrix[v][u] for u in solution)]
            else:
                candidates.remove(selected)
        
        return solution
    
    def _repair_solution(self, solution: typing.List[int]) -> typing.List[int]:
        """Repair solution to ensure it's a valid clique."""
        if not solution:
            return []
        
        # Remove duplicates and invalid vertices
        valid_vertices = list(set(v for v in solution if 0 <= v < self.n))
        
        if not valid_vertices:
            return []
        
        # Start with first vertex
        clique = [valid_vertices[0]]
        
        # Add vertices that are connected to all in clique
        for vertex in valid_vertices[1:]:
            if all(self.adj_matrix[vertex][clique_vertex] for clique_vertex in clique):
                clique.append(vertex)
        
        return clique
    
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
            'iterations_performed': self.iterations_performed,
            'elapsed_time': elapsed_time,
            'solver_type': 'metaheuristic'
        }


class Miner(BaseMinerNeuron):
    """
    Metaheuristic-based miner using evolutionary and local search algorithms.
    Completely different algorithmic approach from existing Bron-Kerbosch based miners.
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
            'total_solve_time': 0.0
        }
        
        bt.logging.info("Metaheuristic Miner initialized - using evolutionary algorithms")

    async def forward_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> MaximumCliqueOfLambdaGraph:
        """
        Process graph using metaheuristic algorithms.
        """
        start_time = time.time()
        self.solver_stats['total_requests'] += 1
        
        number_of_nodes = synapse.number_of_nodes
        timeout = synapse.timeout
        
        bt.logging.info(f"========================== Metaheuristic Miner ================================")
        bt.logging.info(f"Received request with {number_of_nodes} nodes, timeout: {timeout}s")
        bt.logging.info(f"Using evolutionary and local search algorithms")
        bt.logging.info(f"================================================================================")
        
        maximum_clique = []
        algorithm_used = "unknown"
        
        try:
            # Use metaheuristic solver
            solver = MetaheuristicMaximumCliqueSolver(
                synapse.adjacency_list, 
                timeout=timeout - 3  # Leave 3 seconds buffer
            )
            maximum_clique = solver.solve()
            
            # Get solver statistics
            stats = solver.get_statistics()
            algorithm_used = stats.get('algorithm_used', 'metaheuristic')
            
            # Update algorithm distribution
            if algorithm_used not in self.solver_stats['algorithm_distribution']:
                self.solver_stats['algorithm_distribution'][algorithm_used] = 0
            self.solver_stats['algorithm_distribution'][algorithm_used] += 1
            
            # Validate result
            if not self._validate_clique(maximum_clique, synapse.adjacency_list):
                bt.logging.warning("Metaheuristic solver returned invalid clique, falling back to greedy")
                maximum_clique = self._fallback_greedy(synapse.adjacency_list)
                algorithm_used = "fallback_greedy"
            else:
                self.solver_stats['successful_solves'] += 1
            
            bt.logging.info(f"Metaheuristic solver ({algorithm_used}) found clique of size {len(maximum_clique)}")
            bt.logging.info(f"Iterations performed: {stats.get('iterations_performed', 0)}")
            
        except Exception as e:
            bt.logging.error(f"Metaheuristic solver failed: {e}")
            bt.logging.info("Falling back to simple greedy algorithm")
            maximum_clique = self._fallback_greedy(synapse.adjacency_list)
            algorithm_used = "fallback_greedy"
        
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
    
    def _fallback_greedy(self, adjacency_list: typing.List[typing.List[int]]) -> typing.List[int]:
        """Simple greedy fallback algorithm."""
        n = len(adjacency_list)
        if n == 0:
            return []
        
        # Compute degrees
        degrees = [len(neighbors) for neighbors in adjacency_list]
        
        # Start with highest degree vertex
        current_clique = [degrees.index(max(degrees))]
        candidates = set(range(n)) - set(current_clique)
        
        while candidates:
            best_candidate = None
            
            for candidate in candidates:
                # Check if connected to all in current clique
                if all(candidate in adjacency_list[v] for v in current_clique):
                    if best_candidate is None or degrees[candidate] > degrees[best_candidate]:
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_clique.append(best_candidate)
                # Update candidates
                candidates = {c for c in candidates 
                            if c != best_candidate and best_candidate in adjacency_list[c]}
            else:
                break
        
        return current_clique
    
    def _log_performance_stats(self):
        """Log current performance statistics."""
        stats = self.solver_stats
        success_rate = (stats['successful_solves'] / max(stats['total_requests'], 1)) * 100
        
        bt.logging.info("=== Metaheuristic Solver Performance ===")
        bt.logging.info(f"Total requests: {stats['total_requests']}")
        bt.logging.info(f"Successful solves: {stats['successful_solves']} ({success_rate:.1f}%)")
        bt.logging.info(f"Average solve time: {stats['average_solve_time']:.3f}s")
        bt.logging.info("Algorithm distribution:")
        for alg, count in stats['algorithm_distribution'].items():
            percentage = (count / max(stats['total_requests'], 1)) * 100
            bt.logging.info(f"  {alg}: {count} ({percentage:.1f}%)")
        bt.logging.info("=" * 45)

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
        bt.logging.info("Metaheuristic Miner has started running with evolutionary algorithms.")
        while True:
            if miner.should_exit:
                bt.logging.info("Metaheuristic Miner is exiting.")
                break
            time.sleep(1)
