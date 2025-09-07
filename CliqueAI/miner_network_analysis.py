import time
import typing
import numpy as np
from collections import defaultdict, deque
import heapq

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron


class NetworkAnalysisMaximumCliqueSolver:
    """
    Network analysis and game theory based maximum clique solver.
    Uses centrality measures, community detection, and coalition game theory.
    """
    
    def __init__(self, adjacency_list: typing.List[typing.List[int]], timeout: float = 30.0):
        self.adjacency_list = adjacency_list
        self.n = len(adjacency_list)
        self.timeout = timeout
        self.start_time = None
        
        # Build graph representation
        self.adj_matrix = np.zeros((self.n, self.n), dtype=bool)
        self.degrees = np.zeros(self.n, dtype=int)
        self._build_adjacency_matrix()
        
        # Network analysis metrics
        self.centrality_measures = {}
        self.community_structure = {}
        self.core_decomposition = {}
        
        # Results tracking
        self.best_clique = []
        self.best_size = 0
        self.algorithm_used = "unknown"
        self.analysis_stages = 0
    
    def _build_adjacency_matrix(self):
        """Build adjacency matrix and compute basic properties."""
        for i in range(self.n):
            degree = 0
            for neighbor in self.adjacency_list[i]:
                if 0 <= neighbor < self.n and neighbor != i:
                    self.adj_matrix[i][neighbor] = True
                    degree += 1
            self.degrees[i] = degree
    
    def solve(self) -> typing.List[int]:
        """Main solving function using network analysis approaches."""
        self.start_time = time.time()
        self.best_clique = []
        self.best_size = 0
        self.analysis_stages = 0
        
        if self.n == 0:
            return []
        
        # Multi-stage analysis approach
        if self.n <= 50:
            return self._centrality_based_analysis()
        elif self.n <= 150:
            return self._community_based_analysis()
        else:
            return self._core_based_analysis()
    
    def _centrality_based_analysis(self) -> typing.List[int]:
        """Centrality-based approach for small to medium graphs."""
        self.algorithm_used = "centrality_analysis"
        bt.logging.info(f"Using Centrality Analysis for {self.n} nodes")
        
        # Stage 1: Compute multiple centrality measures
        self._compute_centrality_measures()
        self.analysis_stages += 1
        
        # Stage 2: Find high-centrality vertices
        candidate_sets = self._identify_central_vertices()
        self.analysis_stages += 1
        
        # Stage 3: Game theoretic clique formation
        for candidate_set in candidate_sets:
            if self._is_timeout():
                break
            
            clique = self._game_theoretic_clique_formation(candidate_set)
            if len(clique) > self.best_size and self._is_valid_clique(clique):
                self.best_clique = clique.copy()
                self.best_size = len(clique)
            self.analysis_stages += 1
        
        # Stage 4: Coalition expansion
        if not self._is_timeout() and self.best_clique:
            expanded_clique = self._coalition_expansion(self.best_clique)
            if len(expanded_clique) > self.best_size:
                self.best_clique = expanded_clique
                self.best_size = len(expanded_clique)
            self.analysis_stages += 1
        
        return self.best_clique
    
    def _community_based_analysis(self) -> typing.List[int]:
        """Community structure-based approach for medium graphs."""
        self.algorithm_used = "community_analysis"
        bt.logging.info(f"Using Community Analysis for {self.n} nodes")
        
        # Stage 1: Detect communities
        communities = self._detect_communities()
        self.analysis_stages += 1
        
        # Stage 2: Analyze each community
        community_cliques = []
        for community in communities:
            if self._is_timeout():
                break
            
            if len(community) >= 3:  # Only consider communities of reasonable size
                clique = self._analyze_community_structure(community)
                if clique and self._is_valid_clique(clique):
                    community_cliques.append(clique)
            self.analysis_stages += 1
        
        # Stage 3: Select best community clique
        if community_cliques:
            self.best_clique = max(community_cliques, key=len)
            self.best_size = len(self.best_clique)
        
        # Stage 4: Cross-community bridge analysis
        if not self._is_timeout():
            bridge_clique = self._cross_community_bridge_analysis(communities)
            if len(bridge_clique) > self.best_size:
                self.best_clique = bridge_clique
                self.best_size = len(bridge_clique)
            self.analysis_stages += 1
        
        return self.best_clique
    
    def _core_based_analysis(self) -> typing.List[int]:
        """Core decomposition-based approach for large graphs."""
        self.algorithm_used = "core_analysis"
        bt.logging.info(f"Using Core Analysis for {self.n} nodes")
        
        # Stage 1: K-core decomposition
        core_numbers = self._k_core_decomposition()
        self.analysis_stages += 1
        
        # Stage 2: Analyze high-core vertices
        max_core = max(core_numbers.values()) if core_numbers else 0
        
        for core_level in range(max_core, max(0, max_core - 5), -1):
            if self._is_timeout():
                break
            
            core_vertices = [v for v, k in core_numbers.items() if k >= core_level]
            
            if len(core_vertices) >= 3:
                clique = self._analyze_core_subgraph(core_vertices, core_level)
                if len(clique) > self.best_size and self._is_valid_clique(clique):
                    self.best_clique = clique.copy()
                    self.best_size = len(clique)
            self.analysis_stages += 1
        
        # Stage 3: Hierarchical core analysis
        if not self._is_timeout():
            hierarchical_clique = self._hierarchical_core_analysis(core_numbers)
            if len(hierarchical_clique) > self.best_size:
                self.best_clique = hierarchical_clique
                self.best_size = len(hierarchical_clique)
            self.analysis_stages += 1
        
        return self.best_clique
    
    def _compute_centrality_measures(self):
        """Compute various centrality measures."""
        self.centrality_measures = {
            'degree': self._degree_centrality(),
            'closeness': self._closeness_centrality(),
            'betweenness': self._betweenness_centrality(),
            'eigenvector': self._eigenvector_centrality(),
            'clustering': self._clustering_coefficient()
        }
    
    def _degree_centrality(self) -> typing.Dict[int, float]:
        """Compute degree centrality."""
        max_degree = max(self.degrees) if self.n > 0 else 1
        return {i: self.degrees[i] / max_degree for i in range(self.n)}
    
    def _closeness_centrality(self) -> typing.Dict[int, float]:
        """Compute closeness centrality using BFS."""
        centrality = {}
        
        for source in range(self.n):
            # BFS from source
            distances = [-1] * self.n
            distances[source] = 0
            queue = deque([source])
            
            while queue:
                vertex = queue.popleft()
                for neighbor in self.adjacency_list[vertex]:
                    if 0 <= neighbor < self.n and distances[neighbor] == -1:
                        distances[neighbor] = distances[vertex] + 1
                        queue.append(neighbor)
            
            # Compute closeness
            reachable_distances = [d for d in distances if d > 0]
            if reachable_distances:
                total_distance = sum(reachable_distances)
                centrality[source] = len(reachable_distances) / total_distance
            else:
                centrality[source] = 0.0
        
        return centrality
    
    def _betweenness_centrality(self) -> typing.Dict[int, float]:
        """Compute betweenness centrality (simplified version)."""
        centrality = {i: 0.0 for i in range(self.n)}
        
        # Sample-based approximation for efficiency
        sample_size = min(20, self.n)
        sampled_vertices = np.random.choice(self.n, sample_size, replace=False)
        
        for source in sampled_vertices:
            if self._is_timeout():
                break
            
            # Single-source shortest paths
            stack = []
            paths = {i: [] for i in range(self.n)}
            paths[source] = [source]
            distances = [-1] * self.n
            distances[source] = 0
            queue = deque([source])
            
            while queue:
                vertex = queue.popleft()
                stack.append(vertex)
                
                for neighbor in self.adjacency_list[vertex]:
                    if 0 <= neighbor < self.n:
                        if distances[neighbor] == -1:
                            distances[neighbor] = distances[vertex] + 1
                            queue.append(neighbor)
                        
                        if distances[neighbor] == distances[vertex] + 1:
                            paths[neighbor].extend(paths[vertex])
            
            # Accumulate betweenness
            dependency = {i: 0.0 for i in range(self.n)}
            
            while stack:
                vertex = stack.pop()
                for pred in paths[vertex]:
                    if pred != vertex:
                        dependency[pred] += (1 + dependency[vertex]) / len(paths[vertex])
                
                if vertex != source:
                    centrality[vertex] += dependency[vertex]
        
        # Normalize
        n = self.n
        norm = 2.0 / ((n - 1) * (n - 2)) if n > 2 else 1.0
        return {i: centrality[i] * norm for i in range(self.n)}
    
    def _eigenvector_centrality(self) -> typing.Dict[int, float]:
        """Compute eigenvector centrality using power iteration."""
        if self.n == 0:
            return {}
        
        # Power iteration
        centrality = np.random.rand(self.n)
        centrality = centrality / np.linalg.norm(centrality)
        
        for _ in range(50):  # Maximum iterations
            new_centrality = np.zeros(self.n)
            
            for i in range(self.n):
                for neighbor in self.adjacency_list[i]:
                    if 0 <= neighbor < self.n:
                        new_centrality[i] += centrality[neighbor]
            
            norm = np.linalg.norm(new_centrality)
            if norm > 0:
                new_centrality = new_centrality / norm
                
                # Check convergence
                if np.allclose(centrality, new_centrality, atol=1e-6):
                    break
                    
                centrality = new_centrality
            else:
                break
        
        return {i: centrality[i] for i in range(self.n)}
    
    def _clustering_coefficient(self) -> typing.Dict[int, float]:
        """Compute local clustering coefficient for each vertex."""
        clustering = {}
        
        for vertex in range(self.n):
            neighbors = [n for n in self.adjacency_list[vertex] if 0 <= n < self.n]
            
            if len(neighbors) < 2:
                clustering[vertex] = 0.0
            else:
                edges_between_neighbors = 0
                for i in range(len(neighbors)):
                    for j in range(i + 1, len(neighbors)):
                        if neighbors[j] in self.adjacency_list[neighbors[i]]:
                            edges_between_neighbors += 1
                
                possible_edges = len(neighbors) * (len(neighbors) - 1) // 2
                clustering[vertex] = edges_between_neighbors / possible_edges
        
        return clustering
    
    def _identify_central_vertices(self) -> typing.List[typing.List[int]]:
        """Identify sets of central vertices using different measures."""
        candidate_sets = []
        
        # Top vertices by each centrality measure
        for measure_name, centrality in self.centrality_measures.items():
            sorted_vertices = sorted(centrality.items(), key=lambda x: x[1], reverse=True)
            top_k = min(10, max(3, self.n // 5))
            top_vertices = [v for v, _ in sorted_vertices[:top_k]]
            candidate_sets.append(top_vertices)
        
        # Combined centrality score
        combined_scores = {}
        for vertex in range(self.n):
            score = sum(centrality[vertex] for centrality in self.centrality_measures.values())
            combined_scores[vertex] = score
        
        sorted_combined = sorted(combined_scores.items(), key=lambda x: x[1], reverse=True)
        top_combined = [v for v, _ in sorted_combined[:min(15, self.n)]]
        candidate_sets.append(top_combined)
        
        return candidate_sets
    
    def _game_theoretic_clique_formation(self, candidates: typing.List[int]) -> typing.List[int]:
        """Form clique using game theoretic approach."""
        if not candidates:
            return []
        
        # Initialize coalition with most central vertex
        current_coalition = [candidates[0]]
        remaining_candidates = set(candidates[1:])
        
        # Iterative coalition formation
        while remaining_candidates:
            best_candidate = None
            best_utility = -float('inf')
            
            for candidate in remaining_candidates:
                utility = self._compute_coalition_utility(current_coalition + [candidate])
                
                if utility > best_utility:
                    # Check if joining is beneficial for both parties
                    current_utility = self._compute_coalition_utility(current_coalition)
                    
                    if utility > current_utility and self._can_join_coalition(candidate, current_coalition):
                        best_utility = utility
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_coalition.append(best_candidate)
                remaining_candidates.remove(best_candidate)
            else:
                break
        
        return current_coalition
    
    def _compute_coalition_utility(self, coalition: typing.List[int]) -> float:
        """Compute utility of a coalition (clique quality measure)."""
        if not coalition:
            return 0.0
        
        # Base utility: coalition size
        utility = len(coalition) ** 2
        
        # Bonus for valid clique
        if self._is_valid_clique(coalition):
            utility *= 2
        
        # Centrality bonus
        centrality_bonus = 0
        for vertex in coalition:
            for centrality in self.centrality_measures.values():
                centrality_bonus += centrality.get(vertex, 0)
        
        utility += centrality_bonus * 0.5
        
        return utility
    
    def _can_join_coalition(self, candidate: int, coalition: typing.List[int]) -> bool:
        """Check if candidate can join coalition (all members connected)."""
        return all(self.adj_matrix[candidate][member] for member in coalition)
    
    def _coalition_expansion(self, initial_coalition: typing.List[int]) -> typing.List[int]:
        """Expand coalition using cooperative game theory principles."""
        current_coalition = initial_coalition.copy()
        
        # Potential new members
        candidates = [v for v in range(self.n) if v not in current_coalition]
        
        improved = True
        while improved and candidates:
            improved = False
            best_candidate = None
            best_improvement = 0
            
            for candidate in candidates:
                if self._can_join_coalition(candidate, current_coalition):
                    current_utility = self._compute_coalition_utility(current_coalition)
                    new_utility = self._compute_coalition_utility(current_coalition + [candidate])
                    improvement = new_utility - current_utility
                    
                    if improvement > best_improvement:
                        best_improvement = improvement
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_coalition.append(best_candidate)
                candidates.remove(best_candidate)
                improved = True
        
        return current_coalition
    
    def _detect_communities(self) -> typing.List[typing.List[int]]:
        """Detect communities using a simple modularity-based approach."""
        communities = []
        visited = set()
        
        for vertex in range(self.n):
            if vertex not in visited:
                community = self._expand_community(vertex, visited)
                if len(community) >= 2:
                    communities.append(community)
        
        return communities
    
    def _expand_community(self, seed: int, visited: set) -> typing.List[int]:
        """Expand community from seed vertex using local modularity."""
        community = [seed]
        visited.add(seed)
        
        candidates = set(self.adjacency_list[seed]) - visited
        
        while candidates:
            best_candidate = None
            best_modularity_gain = 0
            
            for candidate in candidates:
                if candidate < self.n and candidate >= 0:
                    modularity_gain = self._compute_modularity_gain(community, candidate)
                    
                    if modularity_gain > best_modularity_gain:
                        best_modularity_gain = modularity_gain
                        best_candidate = candidate
            
            if best_candidate is not None and best_modularity_gain > 0:
                community.append(best_candidate)
                visited.add(best_candidate)
                
                # Add new candidates
                new_candidates = set(self.adjacency_list[best_candidate]) - visited
                candidates = (candidates | new_candidates) - {best_candidate}
            else:
                break
        
        return community
    
    def _compute_modularity_gain(self, community: typing.List[int], candidate: int) -> float:
        """Compute modularity gain from adding candidate to community."""
        internal_edges = 0
        external_edges = 0
        
        for member in community:
            if self.adj_matrix[candidate][member]:
                internal_edges += 1
        
        for neighbor in self.adjacency_list[candidate]:
            if 0 <= neighbor < self.n and neighbor not in community:
                external_edges += 1
        
        # Simple modularity approximation
        return internal_edges - 0.5 * external_edges
    
    def _analyze_community_structure(self, community: typing.List[int]) -> typing.List[int]:
        """Analyze internal structure of community to find cliques."""
        if len(community) <= 2:
            return community if self._is_valid_clique(community) else []
        
        # Build subgraph adjacency
        subgraph_adj = {}
        for i, vertex in enumerate(community):
            subgraph_adj[vertex] = []
            for j, other in enumerate(community):
                if i != j and self.adj_matrix[vertex][other]:
                    subgraph_adj[vertex].append(other)
        
        # Find densest subregion
        best_clique = []
        
        # Try different starting points within community
        for start_vertex in community:
            current_clique = [start_vertex]
            candidates = set(subgraph_adj[start_vertex])
            
            while candidates:
                # Select vertex with most connections to current clique
                best_candidate = None
                best_connections = -1
                
                for candidate in candidates:
                    connections = sum(1 for v in current_clique if candidate in subgraph_adj[v])
                    if connections == len(current_clique) and connections > best_connections:
                        best_connections = connections
                        best_candidate = candidate
                
                if best_candidate is not None:
                    current_clique.append(best_candidate)
                    # Update candidates
                    candidates = candidates & set(subgraph_adj[best_candidate])
                else:
                    break
            
            if len(current_clique) > len(best_clique) and self._is_valid_clique(current_clique):
                best_clique = current_clique
        
        return best_clique
    
    def _cross_community_bridge_analysis(self, communities: typing.List[typing.List[int]]) -> typing.List[int]:
        """Analyze bridges between communities for cross-community cliques."""
        best_bridge_clique = []
        
        # Look for vertices that bridge multiple communities
        for i, comm1 in enumerate(communities):
            for j, comm2 in enumerate(communities[i+1:], i+1):
                if self._is_timeout():
                    break
                
                # Find bridges between comm1 and comm2
                bridge_vertices = []
                for v1 in comm1:
                    for v2 in comm2:
                        if self.adj_matrix[v1][v2]:
                            if v1 not in bridge_vertices:
                                bridge_vertices.append(v1)
                            if v2 not in bridge_vertices:
                                bridge_vertices.append(v2)
                
                # Try to form clique from bridge vertices
                if len(bridge_vertices) >= 3:
                    bridge_clique = self._form_clique_from_candidates(bridge_vertices)
                    if len(bridge_clique) > len(best_bridge_clique):
                        best_bridge_clique = bridge_clique
        
        return best_bridge_clique
    
    def _k_core_decomposition(self) -> typing.Dict[int, int]:
        """Perform k-core decomposition of the graph."""
        core_numbers = {}
        
        # Initialize with degrees
        remaining_vertices = set(range(self.n))
        current_degrees = self.degrees.copy()
        
        k = 0
        while remaining_vertices:
            # Find vertices with degree <= k
            to_remove = [v for v in remaining_vertices if current_degrees[v] <= k]
            
            if not to_remove:
                k += 1
                continue
            
            # Remove vertices and update degrees
            for vertex in to_remove:
                core_numbers[vertex] = k
                remaining_vertices.remove(vertex)
                
                # Update degrees of neighbors
                for neighbor in self.adjacency_list[vertex]:
                    if neighbor in remaining_vertices:
                        current_degrees[neighbor] -= 1
        
        return core_numbers
    
    def _analyze_core_subgraph(self, core_vertices: typing.List[int], core_level: int) -> typing.List[int]:
        """Analyze k-core subgraph to find cliques."""
        if len(core_vertices) <= core_level:
            return core_vertices if self._is_valid_clique(core_vertices) else []
        
        # Use core property: vertices in k-core have degree >= k
        # Start with highest degree vertex in core
        degrees_in_core = {}
        for vertex in core_vertices:
            degree = sum(1 for neighbor in self.adjacency_list[vertex] 
                        if neighbor in core_vertices)
            degrees_in_core[vertex] = degree
        
        sorted_by_degree = sorted(degrees_in_core.items(), key=lambda x: x[1], reverse=True)
        
        best_clique = []
        for start_vertex, _ in sorted_by_degree[:min(5, len(sorted_by_degree))]:
            clique = self._grow_clique_from_core(start_vertex, core_vertices)
            if len(clique) > len(best_clique):
                best_clique = clique
        
        return best_clique
    
    def _grow_clique_from_core(self, start_vertex: int, core_vertices: typing.List[int]) -> typing.List[int]:
        """Grow clique starting from vertex within core."""
        current_clique = [start_vertex]
        candidates = [v for v in core_vertices if v != start_vertex]
        
        while candidates:
            best_candidate = None
            best_score = -1
            
            for candidate in candidates:
                if all(self.adj_matrix[candidate][v] for v in current_clique):
                    # Score based on connections within remaining candidates
                    score = sum(1 for v in candidates if v != candidate and self.adj_matrix[candidate][v])
                    if score > best_score:
                        best_score = score
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_clique.append(best_candidate)
                candidates.remove(best_candidate)
                # Filter candidates to those connected to all in clique
                candidates = [v for v in candidates 
                             if all(self.adj_matrix[v][u] for u in current_clique)]
            else:
                break
        
        return current_clique
    
    def _hierarchical_core_analysis(self, core_numbers: typing.Dict[int, int]) -> typing.List[int]:
        """Hierarchical analysis of core structure."""
        max_core = max(core_numbers.values()) if core_numbers else 0
        
        best_clique = []
        for k in range(max_core, 0, -1):
            k_core_vertices = [v for v, core_num in core_numbers.items() if core_num >= k]
            
            if len(k_core_vertices) >= k and len(k_core_vertices) >= len(best_clique):
                clique = self._analyze_core_subgraph(k_core_vertices, k)
                if len(clique) > len(best_clique):
                    best_clique = clique
        
        return best_clique
    
    def _form_clique_from_candidates(self, candidates: typing.List[int]) -> typing.List[int]:
        """Form maximum clique from given candidates using greedy approach."""
        if not candidates:
            return []
        
        # Start with vertex having most connections within candidates
        connection_counts = {}
        for vertex in candidates:
            count = sum(1 for other in candidates 
                       if vertex != other and self.adj_matrix[vertex][other])
            connection_counts[vertex] = count
        
        start_vertex = max(connection_counts.items(), key=lambda x: x[1])[0]
        current_clique = [start_vertex]
        remaining = [v for v in candidates if v != start_vertex]
        
        while remaining:
            best_candidate = None
            
            for candidate in remaining:
                if all(self.adj_matrix[candidate][v] for v in current_clique):
                    if best_candidate is None or connection_counts[candidate] > connection_counts[best_candidate]:
                        best_candidate = candidate
            
            if best_candidate is not None:
                current_clique.append(best_candidate)
                remaining.remove(best_candidate)
            else:
                break
        
        return current_clique
    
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
            'analysis_stages': self.analysis_stages,
            'elapsed_time': elapsed_time,
            'solver_type': 'network_analysis',
            'centrality_measures_computed': len(self.centrality_measures)
        }


class Miner(BaseMinerNeuron):
    """
    Network analysis and game theory based miner.
    Uses centrality measures, community detection, and coalition formation.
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
            'total_analysis_stages': 0
        }
        
        bt.logging.info("Network Analysis Miner initialized - using centrality and game theory")

    async def forward_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> MaximumCliqueOfLambdaGraph:
        """
        Process graph using network analysis approaches.
        """
        start_time = time.time()
        self.solver_stats['total_requests'] += 1
        
        number_of_nodes = synapse.number_of_nodes
        timeout = synapse.timeout
        
        bt.logging.info(f"======================== Network Analysis Miner ==============================")
        bt.logging.info(f"Received request with {number_of_nodes} nodes, timeout: {timeout}s")
        bt.logging.info(f"Using centrality analysis and coalition game theory")
        bt.logging.info(f"===============================================================================")
        
        maximum_clique = []
        algorithm_used = "unknown"
        
        try:
            # Use network analysis solver
            solver = NetworkAnalysisMaximumCliqueSolver(
                synapse.adjacency_list, 
                timeout=timeout - 3  # Leave 3 seconds buffer
            )
            maximum_clique = solver.solve()
            
            # Get solver statistics
            stats = solver.get_statistics()
            algorithm_used = stats.get('algorithm_used', 'network_analysis')
            analysis_stages = stats.get('analysis_stages', 0)
            
            # Update statistics
            if algorithm_used not in self.solver_stats['algorithm_distribution']:
                self.solver_stats['algorithm_distribution'][algorithm_used] = 0
            self.solver_stats['algorithm_distribution'][algorithm_used] += 1
            self.solver_stats['total_analysis_stages'] += analysis_stages
            
            # Validate result
            if not self._validate_clique(maximum_clique, synapse.adjacency_list):
                bt.logging.warning("Network analysis solver returned invalid clique, falling back")
                maximum_clique = self._fallback_degree_based(synapse.adjacency_list)
                algorithm_used = "fallback_degree"
            else:
                self.solver_stats['successful_solves'] += 1
            
            bt.logging.info(f"Network analysis solver ({algorithm_used}) found clique of size {len(maximum_clique)}")
            bt.logging.info(f"Analysis stages completed: {analysis_stages}")
            bt.logging.info(f"Centrality measures: {stats.get('centrality_measures_computed', 0)}")
            
        except Exception as e:
            bt.logging.error(f"Network analysis solver failed: {e}")
            bt.logging.info("Falling back to degree-based heuristic")
            maximum_clique = self._fallback_degree_based(synapse.adjacency_list)
            algorithm_used = "fallback_degree"
        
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
    
    def _fallback_degree_based(self, adjacency_list: typing.List[typing.List[int]]) -> typing.List[int]:
        """Degree-based fallback algorithm."""
        n = len(adjacency_list)
        if n == 0:
            return []
        
        # Compute degrees and sort
        degrees = [(len(neighbors), i) for i, neighbors in enumerate(adjacency_list)]
        degrees.sort(reverse=True)
        
        # Build adjacency matrix
        adj_matrix = [[False] * n for _ in range(n)]
        for i in range(n):
            for neighbor in adjacency_list[i]:
                if 0 <= neighbor < n:
                    adj_matrix[i][neighbor] = True
        
        # Greedy clique construction
        current_clique = []
        
        for _, vertex in degrees:
            # Check if vertex can be added
            can_add = True
            for existing in current_clique:
                if not adj_matrix[vertex][existing]:
                    can_add = False
                    break
            
            if can_add:
                current_clique.append(vertex)
        
        return current_clique
    
    def _log_performance_stats(self):
        """Log current performance statistics."""
        stats = self.solver_stats
        success_rate = (stats['successful_solves'] / max(stats['total_requests'], 1)) * 100
        avg_stages = stats['total_analysis_stages'] / max(stats['total_requests'], 1)
        
        bt.logging.info("=== Network Analysis Solver Performance ===")
        bt.logging.info(f"Total requests: {stats['total_requests']}")
        bt.logging.info(f"Successful solves: {stats['successful_solves']} ({success_rate:.1f}%)")
        bt.logging.info(f"Average solve time: {stats['average_solve_time']:.3f}s")
        bt.logging.info(f"Average analysis stages: {avg_stages:.1f}")
        bt.logging.info("Algorithm distribution:")
        for alg, count in stats['algorithm_distribution'].items():
            percentage = (count / max(stats['total_requests'], 1)) * 100
            bt.logging.info(f"  {alg}: {count} ({percentage:.1f}%)")
        bt.logging.info("=" * 46)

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
        bt.logging.info("Network Analysis Miner has started running with centrality analysis.")
        while True:
            if miner.should_exit:
                bt.logging.info("Network Analysis Miner is exiting.")
                break
            time.sleep(1)
