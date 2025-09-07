import time
import typing

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron


class Miner(BaseMinerNeuron):
    """
    Your miner neuron class. You should use this class to define your miner's behavior. In particular, you should replace the forward function with your own logic. You may also want to override the blacklist and priority functions according to your needs.

    This class inherits from the BaseMinerNeuron class, which in turn inherits from BaseNeuron. The BaseNeuron class takes care of routine tasks such as setting up wallet, subtensor, metagraph, logging directory, parsing config, etc. You can override any of the methods in BaseNeuron if you need to customize the behavior.

    This class provides reasonable default behavior for a miner such as blacklisting unrecognized hotkeys, prioritizing requests based on stake, and forwarding requests to the forward function. If you need to define custom
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        self.axon.attach(
            forward_fn=self.forward_graph,
            blacklist_fn=self.backlist_graph,
            priority_fn=self.priority_graph,
        )

    async def forward_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> MaximumCliqueOfLambdaGraph:
        # Log problem details
        number_of_nodes = synapse.number_of_nodes
        timeout = synapse.timeout
        bt.logging.info(f"Received graph with {number_of_nodes} nodes, timeout: {timeout}s")
        
        start_time = time.time()
        adjacency_list = synapse.adjacency_list
        dict_of_lists = {i: adjacency_list[i] for i in range(number_of_nodes)}
        graph = nx.from_dict_of_lists(dict_of_lists)
        
        # Run both algorithms and return the better result
        maximum_clique = self.compare_algorithms(graph, number_of_nodes, timeout, start_time)
        
        end_time = time.time()
        
        bt.logging.info(f"Maximum clique size: {len(maximum_clique)}")
        bt.logging.info(f"Time taken: {end_time - start_time:.2f}s")
        bt.logging.info(f"Maximum clique: {maximum_clique}")
        
        synapse.adjacency_list = [[]]  # Clear up the adjacency list to reduce response size.
        synapse.maximum_clique = maximum_clique
        return synapse

    def compare_algorithms(self, graph, num_nodes, timeout, start_time):
        """
        Run both original and advanced algorithms, return the better result
        """
        time_budget = timeout - 3  # Reserve 3 seconds safety margin
        half_time = time_budget / 2  # Split time between algorithms
        
        bt.logging.info(f"Comparing algorithms: {half_time:.1f}s each for {num_nodes} nodes")
        
        # Algorithm 1: Original NetworkX approximation (fast baseline)
        original_start = time.time()
        try:
            original_clique = list(nx.approximation.max_clique(graph))
            original_time = time.time() - original_start
            bt.logging.info(f"Original algorithm: size {len(original_clique)} in {original_time:.2f}s")
        except Exception as e:
            bt.logging.error(f"Original algorithm failed: {e}")
            original_clique = []
            original_time = 0
        
        # Algorithm 2: Our advanced algorithm (with remaining time)
        remaining_time = time_budget - original_time
        advanced_start = time.time()
        try:
            advanced_clique = self.find_maximum_clique(graph, num_nodes, remaining_time, advanced_start)
            advanced_time = time.time() - advanced_start
            bt.logging.info(f"Advanced algorithm: size {len(advanced_clique)} in {advanced_time:.2f}s")
        except Exception as e:
            bt.logging.error(f"Advanced algorithm failed: {e}")
            advanced_clique = []
            advanced_time = 0
        
        # Compare results and return the better one
        if len(advanced_clique) > len(original_clique):
            bt.logging.info(f"✅ Advanced wins: {len(advanced_clique)} vs {len(original_clique)}")
            return advanced_clique
        elif len(original_clique) > len(advanced_clique):
            bt.logging.info(f"⚠️ Original wins: {len(original_clique)} vs {len(advanced_clique)}")
            return original_clique
        else:
            bt.logging.info(f"🤝 Tie: both found size {len(original_clique)}, using advanced (for diversity)")
            return advanced_clique if advanced_clique else original_clique

    def find_maximum_clique(self, graph, num_nodes, timeout, start_time):
        """
        Multi-algorithm approach for finding maximum clique
        """
        time_budget = timeout - 2  # Reserve 2 seconds safety margin
        
        bt.logging.info(f"Selecting algorithm for {num_nodes} nodes with {time_budget}s budget")
        
        try:
            # Strategy 1: Exact algorithm for small graphs (≤ 150 nodes)
            if num_nodes <= 50:
                bt.logging.info("Using exact Bron-Kerbosch algorithm")
                return self.exact_maximum_clique(graph, start_time, time_budget)
            
            # Strategy 2: Advanced heuristics for medium graphs (150-350 nodes)
            elif num_nodes <= 350:
                bt.logging.info("Using advanced heuristics")
                return self.heuristic_maximum_clique(graph, start_time, time_budget)
            
            # Strategy 3: Fast greedy for large graphs (350+ nodes)
            else:
                bt.logging.info("Using fast greedy algorithm")
                return self.greedy_maximum_clique(graph, start_time, time_budget)
                
        except Exception as e:
            bt.logging.warning(f"Algorithm failed: {e}, falling back to NetworkX approximation")
            return self.fallback_algorithm(graph)

    def exact_maximum_clique(self, graph, start_time, time_budget):
        """
        Find exact maximum clique using Bron-Kerbosch algorithm
        """
        try:
            # Find all maximal cliques
            cliques = list(nx.find_cliques(graph))
            
            # Check if we're running out of time
            if time.time() - start_time > time_budget * 0.8:
                bt.logging.warning("Time budget exceeded, returning best clique found so far")
                return max(cliques, key=len) if cliques else []
            
            # Return the maximum clique
            maximum_clique = max(cliques, key=len)
            bt.logging.info(f"Found {len(cliques)} maximal cliques, maximum size: {len(maximum_clique)}")
            return list(maximum_clique)
            
        except Exception as e:
            bt.logging.error(f"Exact algorithm failed: {e}")
            return self.fallback_algorithm(graph)

    def heuristic_maximum_clique(self, graph, start_time, time_budget):
        """
        Advanced heuristic approach for medium-sized graphs
        """
        best_clique = []
        
        try:
            # Method 1: Greedy with highest degree first
            greedy_clique = self.greedy_clique_by_degree(graph)
            if len(greedy_clique) > len(best_clique):
                best_clique = greedy_clique
            
            # Check time remaining
            elapsed = time.time() - start_time
            if elapsed > time_budget * 0.6:
                return best_clique
            
            # Method 2: Try multiple random starting points
            for _ in range(3):
                if time.time() - start_time > time_budget * 0.8:
                    break
                random_clique = self.greedy_clique_random_start(graph)
                if len(random_clique) > len(best_clique):
                    best_clique = random_clique
            
            # Method 3: Local improvement if time allows
            if time.time() - start_time < time_budget * 0.9:
                improved_clique = self.improve_clique(graph, best_clique)
                if len(improved_clique) > len(best_clique):
                    best_clique = improved_clique
            
            return best_clique
            
        except Exception as e:
            bt.logging.error(f"Heuristic algorithm failed: {e}")
            return self.fallback_algorithm(graph)

    def greedy_maximum_clique(self, graph, start_time, time_budget):
        """
        Fast greedy algorithm for large graphs
        """
        try:
            return self.greedy_clique_by_degree(graph)
        except Exception as e:
            bt.logging.error(f"Greedy algorithm failed: {e}")
            return self.fallback_algorithm(graph)

    def greedy_clique_by_degree(self, graph):
        """
        Greedy clique construction starting with highest degree nodes
        """
        nodes = list(graph.nodes())
        # Sort nodes by degree (descending)
        nodes.sort(key=lambda x: graph.degree(x), reverse=True)
        
        clique = []
        for node in nodes:
            # Check if node is connected to all nodes in current clique
            if all(graph.has_edge(node, clique_node) for clique_node in clique):
                clique.append(node)
        
        return clique

    def greedy_clique_random_start(self, graph):
        """
        Greedy clique construction with random starting node
        """
        import random
        nodes = list(graph.nodes())
        random.shuffle(nodes)
        
        clique = []
        for node in nodes:
            # Check if node is connected to all nodes in current clique
            if all(graph.has_edge(node, clique_node) for clique_node in clique):
                clique.append(node)
        
        return clique

    def improve_clique(self, graph, initial_clique):
        """
        Try to improve existing clique by local search
        """
        current_clique = initial_clique.copy()
        improved = True
        
        while improved:
            improved = False
            # Try to add any node that's connected to all current clique nodes
            for node in graph.nodes():
                if node not in current_clique:
                    if all(graph.has_edge(node, clique_node) for clique_node in current_clique):
                        current_clique.append(node)
                        improved = True
                        break
        
        return current_clique

    def fallback_algorithm(self, graph):
        """
        Fallback to original NetworkX approximation
        """
        bt.logging.info("Using NetworkX approximation as fallback")
        return list(nx.approximation.max_clique(graph))

    async def backlist_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> typing.Tuple[bool, str]:
        return await self.blacklist(synapse)

    async def priority_graph(self, synapse: MaximumCliqueOfLambdaGraph) -> float:
        return await self.priority(synapse)


if __name__ == "__main__":
    with Miner() as miner:
        bt.logging.info("Miner has started running.")
        while True:
            if miner.should_exit:
                bt.logging.info("Miner is exiting.")
                break
            time.sleep(1)
