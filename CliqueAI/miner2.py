import time
import typing

import bittensor as bt
import networkx as nx
from CliqueAI.protocol import MaximumCliqueOfLambdaGraph
from common.base.miner import BaseMinerNeuron
from CliqueAI.solver_utils import FastMaximumCliqueSolver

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
        start_time = time.time()
        

        number_of_nodes = synapse.number_of_nodes
        adjacency_list = synapse.adjacency_list
        dict_of_lists = {i: adjacency_list[i] for i in range(number_of_nodes)}

        bt.logging.info(f"==========================  Received Request ========================================")
        bt.logging.info(f"received request with {number_of_nodes} nodes")
        bt.logging.info(f"====================================================================================")

        graph = nx.from_dict_of_lists(dict_of_lists)
        original_clique = list(nx.approximation.max_clique(graph))  # Convert set to list
        #bt.logging.info(
        #     f"Maximum clique found: {maximum_clique} with size {len(maximum_clique)}"
        # )
        # synapse.adjacency_list = [[]]  # Clear up the adjacency list to reduce response size.
        # synapse.maximum_clique = maximum_clique 
       
        solver = FastMaximumCliqueSolver(
            synapse.adjacency_list, 
            timeout=23.0  # Leave 5s buffer
        )
        advanced_clique = solver.solve()
        end_time = time.time()
        # Validate solutions before comparing
        original_valid = self.is_valid_clique(adjacency_list, original_clique, number_of_nodes)
        advanced_valid = self.is_valid_clique(adjacency_list, advanced_clique, number_of_nodes)
        
        bt.logging.info(f"Validation: Original({len(original_clique)})={original_valid}, Advanced({len(advanced_clique)})={advanced_valid}")
        
        # Return best valid solution
        if advanced_valid and original_valid:
            if len(advanced_clique) > len(original_clique):
                bt.logging.info(f"✅ Advanced wins: {len(advanced_clique)} vs {len(original_clique)} (both valid)")
                synapse.maximum_clique = advanced_clique
            elif len(original_clique) > len(advanced_clique):
                bt.logging.info(f"⚠️ Original wins: {len(original_clique)} vs {len(advanced_clique)} (both valid)")
                synapse.maximum_clique = original_clique
            else:
                bt.logging.info(f"🤝 Tie: both found size {len(original_clique)}, using advanced (for diversity)")
                synapse.maximum_clique = advanced_clique
        elif advanced_valid and not original_valid:
            bt.logging.info(f"✅ Advanced wins: {len(advanced_clique)} vs {len(original_clique)} (only advanced valid)")
            synapse.maximum_clique = advanced_clique
        elif original_valid and not advanced_valid:
            bt.logging.info(f"⚠️ Original wins: {len(original_clique)} vs {len(advanced_clique)} (only original valid)")
            synapse.maximum_clique = original_clique
        else:
            bt.logging.error(f"❌ Both solutions invalid! Returning original as fallback")
            synapse.maximum_clique = original_clique  # Return something rather than crash

        
        #synapse.adjacency_list = [[]]  # Clear to reduce response
        #synapse.maximum_clique = maximum_clique
        
        bt.logging.info(f"Maximum clique size: {len(synapse.maximum_clique)}")
        bt.logging.info(f"Time taken: {end_time - start_time:.2f}s")
        bt.logging.info(f"Maximum clique: {synapse.maximum_clique}")
        
        return synapse

    def is_valid_clique(self, adjacency_list, nodes, number_of_nodes):
        """
        Validate if the given nodes form a valid clique (but not necessarily maximum)
        Based on the validator's validation logic but without the maximality check
        """
        try:
            if not nodes:
                return False
            
            # Convert to list if it's a set or other iterable
            nodes_list = list(nodes)
            node_set = set(nodes_list)
        
            # 1. Check for duplicates or out-of-range nodes
            if len(node_set) != len(nodes_list):
                bt.logging.warning(f"Invalid clique: contains duplicates")
                return False
            if not node_set.issubset(range(number_of_nodes)):
                bt.logging.warning(f"Invalid clique: nodes out of range")
                return False

            # 2. Check if all pairs of nodes are connected (i.e., form a clique)
            for i in range(len(nodes_list)):
                for j in range(i + 1, len(nodes_list)):
                    if nodes_list[j] not in adjacency_list[nodes_list[i]]:
                        bt.logging.warning(f"Invalid clique: nodes {nodes_list[i]} and {nodes_list[j]} not connected")
                        return False

            # Note: We don't check maximality here - just validity as a clique
            return True
            
        except Exception as e:
            bt.logging.error(f"Error validating clique: {e}")
            return False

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