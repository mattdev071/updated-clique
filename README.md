# CliqueAI

CliqueAI - AI-Powered Maximum Clique Solver Network

## Maximum Clique Mechanism
Four-stage autonomous mechanism for distributed problem solving

### Problem Selection
Advanced AI algorithms curate complex graph problems from our distributed database. The system intelligently categorizes challenges by difficulty, graph structure, and computational requirements.

### Miner Selection
Smart allocation engine matches problems to miners based on experience levels and historical performance. Stake-weighted distribution ensures optimal resource utilization across the network.

### Scoring
Dual-metric evaluation system assesses both solution optimality and algorithmic diversity. This approach rewards accuracy while encouraging innovative problem-solving methodologies.

### Weight Setting
Exponential moving average algorithms continuously adjust miner reputation scores. Historical performance data influences future problem allocation and reward distribution.


## Mining Algorithms

This repository now includes **6 different maximum clique solving algorithms** for maximum diversity:

### 🔬 **Algorithm Categories**

| **Algorithm Type** | **File** | **Approach** | **Best For** |
|-------------------|----------|--------------|-------------|
| **Exact Optimization** | `miner.py` | Bron-Kerbosch + Numba JIT | Small-medium graphs |
| **Multi-Strategy** | `miner1.py` | Algorithm comparison | All graph sizes |
| **Hybrid Optimization** | `miner2.py` | FastMaximumClique direct | Performance critical |
| **🧬 Metaheuristic** | `miner_metaheuristic.py` | Genetic Algorithm, Simulated Annealing, GRASP | Evolutionary optimization |
| **🎲 Probabilistic** | `miner_probabilistic.py` | Monte Carlo, Beam Search, Random Walk | Statistical sampling |
| **🕸️ Network Analysis** | `miner_network_analysis.py` | Centrality, Community Detection, Game Theory | Network structure |

### 🚀 **Quick Start**

#### Option 1: High-Performance Exact Solver (Recommended for first miner)
```bash
python -m CliqueAI.miner --wallet.name <coldkey> --wallet.hotkey <hotkey> --subtensor.network finney --netuid 83
```

#### Option 2: Evolutionary Metaheuristic Solver (Great diversity)
```bash
python -m CliqueAI.miner_metaheuristic --wallet.name <coldkey> --wallet.hotkey <hotkey> --subtensor.network finney --netuid 83
```

#### Option 3: Probabilistic Monte Carlo Solver (Unique approach)
```bash
python -m CliqueAI.miner_probabilistic --wallet.name <coldkey> --wallet.hotkey <hotkey> --subtensor.network finney --netuid 83
```

#### Option 4: Network Analysis Solver (Game theory)
```bash
python -m CliqueAI.miner_network_analysis --wallet.name <coldkey> --wallet.hotkey <hotkey> --subtensor.network finney --netuid 83
```

### 🎯 **Diversity Strategy**

**For maximum scoring diversity, run different algorithm types on different miners:**

1. **Miner 1**: Use `miner.py` (Bron-Kerbosch exact)
2. **Miner 2**: Use `miner_metaheuristic.py` (Evolutionary)  
3. **Miner 3**: Use `miner_probabilistic.py` (Monte Carlo)
4. **Miner 4**: Use `miner_network_analysis.py` (Centrality/Game theory)

### ⚡ **Performance Optimizations**

- **Numba JIT Compilation**: 10-100x speed improvement
- **Bitwise Operations**: Memory-efficient graph representation
- **Adaptive Algorithms**: Graph-size-based strategy selection
- **Parallel Heuristics**: Multiple concurrent approaches
- **Statistical Sampling**: Monte Carlo methods for large graphs

### 🔧 **Installation**

```bash
# Basic requirements
pip install -r requirements.txt

# High-performance solver requirements
pip install -r requirements_solver.txt
```

### Validator
```
./start_validator.sh --wallet.name <coldkey-name> --wallet.hotkey <hotkey-name> --subtensor.network finney --netuid 83 --logging.info --axon.ip <your-validator-ip> --axon.port <your-validator-port>
```