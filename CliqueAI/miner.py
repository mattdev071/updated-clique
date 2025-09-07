import time
import typing

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron

# NEW: Import the optimized solver
try:
    from CliqueAI.solver import FastMaximumCliqueSolver
    OPTIMIZED_SOLVER_AVAILABLE = True
    bt.logging.info("Optimized solver loaded successfully")
except ImportError as e:
    bt.logging.warning(f"Failed to load optimized solver: {e}")
    bt.logging.warning("Falling back to NetworkX approximation")
    OPTIMIZED_SOLVER_AVAILABLE = False


class Miner(BaseMinerNeuron):
    """
    Enhanced miner with high-performance maximum clique solver.
    """

    def __init__(self, config=None):
        super(Miner, self).__init__(config=config)
        
        # Attach handlers
        self.axon.attach(
            forward_fn=self.forward_graph,
            blacklist_fn=self.backlist_graph,
            priority_fn=self.priority_graph,
        )
        
        # Performance tracking
        self.solver_stats = {
            'total_requests': 0,
            'successful_solves': 0,
            'fallback_uses': 0,
            'average_solve_time': 0.0,
            'total_solve_time': 0.0
        }
        
        bt.logging.info("Miner initialized with optimized solver support")

    async def forward_graph(
        self, synapse: MaximumCliqueOfLambdaGraph
    ) -> MaximumCliqueOfLambdaGraph:
        """
        Enhanced forward function with optimized solver.
        """
        start_time = time.time()
        self.solver_stats['total_requests'] += 1
        
        maximum_clique = []
        solver_used = "unknown"
        timeout = synapse.timeout

        bt.logging.info(f"==========================  Received Request ========================================")
        bt.logging.info(f"received request with {synapse.number_of_nodes} nodes with timeout {timeout}s")
        bt.logging.info(f"====================================================================================")
        
        try:
            if OPTIMIZED_SOLVER_AVAILABLE:
                # Use optimized solver
                bt.logging.debug(f"Using optimized solver for graph with {synapse.number_of_nodes} nodes")
                
                solver = FastMaximumCliqueSolver(
                    synapse.adjacency_list, 
                    timeout=timeout - 3  # Leave 3 seconds buffer for network operations
                )
                maximum_clique = solver.solve()
                solver_used = "optimized"
                
                # Get and log solver statistics
                stats = solver.get_statistics()
                bt.logging.debug(f"Solver stats: {stats}")
                
                # Validate result
                if not self._validate_clique(maximum_clique, synapse.adjacency_list):
                    bt.logging.warning("Optimized solver returned invalid clique, falling back to NetworkX")
                    raise ValueError("Invalid clique from optimized solver")
                
                self.solver_stats['successful_solves'] += 1
                bt.logging.info(f"Optimized solver found clique of size {len(maximum_clique)}")
                
            else:
                raise ImportError("Optimized solver not available")
                
        except Exception as e:
            # Fallback to NetworkX approximation
            bt.logging.warning(f"Optimized solver failed: {e}")
            bt.logging.info("Falling back to NetworkX approximation")
            
            try:
                dict_of_lists = {i: synapse.adjacency_list[i] for i in range(synapse.number_of_nodes)}
                graph = nx.from_dict_of_lists(dict_of_lists)
                maximum_clique = list(nx.approximation.max_clique(graph))
                solver_used = "networkx"
                self.solver_stats['fallback_uses'] += 1
                
                bt.logging.info(f"NetworkX approximation found clique of size {len(maximum_clique)}")
                
            except Exception as nx_error:
                bt.logging.error(f"NetworkX also failed: {nx_error}")
                maximum_clique = []
                solver_used = "failed"
        
        # Update performance statistics
        solve_time = time.time() - start_time
        self.solver_stats['total_solve_time'] += solve_time
        self.solver_stats['average_solve_time'] = (
            self.solver_stats['total_solve_time'] / self.solver_stats['total_requests']
        )
        
        bt.logging.info(
            f"Solved in {solve_time:.3f}s using {solver_used}, "
            f"found clique of size {len(maximum_clique)}"
        )
        
        # Log performance stats periodically
        if self.solver_stats['total_requests'] % 10 == 0:
            self._log_performance_stats()
        
        # Clear adjacency list to reduce response size and set result
        synapse.adjacency_list = [[]]
        synapse.maximum_clique = maximum_clique

        end_time = time.time()
        bt.logging.info(f"Maximum clique size: {len(synapse.maximum_clique)}")
        bt.logging.info(f"Time taken: {end_time - start_time:.2f}s")
        bt.logging.info(f"Maximum clique: {synapse.maximum_clique}")
        
        return synapse
    
    def _validate_clique(self, clique: typing.List[int], adjacency_list: typing.List[typing.List[int]]) -> bool:
        """
        Validate that the returned clique is actually a clique.
        
        Args:
            clique: List of vertex indices
            adjacency_list: Original graph adjacency list
            
        Returns:
            bool: True if valid clique, False otherwise
        """
        if not clique:
            return True  # Empty clique is valid
        
        try:
            # Check bounds
            n = len(adjacency_list)
            for vertex in clique:
                if not (0 <= vertex < n):
                    bt.logging.error(f"Clique contains out-of-bounds vertex: {vertex}")
                    return False
            
            # Check all pairs are connected
            for i, u in enumerate(clique):
                for j, v in enumerate(clique):
                    if i != j and v not in adjacency_list[u]:
                        bt.logging.error(f"Clique vertices {u} and {v} are not connected")
                        return False
            
            return True
            
        except Exception as e:
            bt.logging.error(f"Clique validation failed: {e}")
            return False
    
    def _log_performance_stats(self):
        """Log current performance statistics."""
        stats = self.solver_stats
        success_rate = (stats['successful_solves'] / max(stats['total_requests'], 1)) * 100
        fallback_rate = (stats['fallback_uses'] / max(stats['total_requests'], 1)) * 100
        
        bt.logging.info("=== Solver Performance Stats ===")
        bt.logging.info(f"Total requests: {stats['total_requests']}")
        bt.logging.info(f"Successful optimized solves: {stats['successful_solves']} ({success_rate:.1f}%)")
        bt.logging.info(f"NetworkX fallbacks: {stats['fallback_uses']} ({fallback_rate:.1f}%)")
        bt.logging.info(f"Average solve time: {stats['average_solve_time']:.3f}s")
        bt.logging.info("=" * 35)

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
        bt.logging.info("Enhanced Miner has started running with optimized solver.")
        while True:
            if miner.should_exit:
                bt.logging.info("Miner is exiting.")
                break
            time.sleep(1)