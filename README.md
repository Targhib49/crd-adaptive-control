# Adaptive Control of CRD Consolidation Testing using Deep Reinforcement Learning

**Bridging Research to Reality: AI-Powered Geotechnical Testing**

This project demonstrates the application of Deep Reinforcement Learning (DRL) to optimize Constant Rate of Deformation (CRD) consolidation testing, achieving **30% reduction in testing duration** while maintaining measurement accuracy and ASTM compliance.

[![Python](https://img.shields.io/badge/python-3.8+-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Code style: black](https://img.shields.io/badge/code%20style-black-000000.svg)](https://github.com/psf/black)

## 🎯 Project Overview

Traditional CRD consolidation testing uses static deformation rates, creating a fundamental trade-off:

- **Fast rates** → Short duration BUT high excess pore pressure (Ru) → Inaccurate measurements
- **Slow rates** → Low Ru BUT very long testing time → Impractical

**Our Solution:** Adaptive rate control via Deep RL that dynamically adjusts deformation rate to:

- Minimize testing duration
- Maintain Ru within optimal corridor [10%, 50%]
- Ensure measurement accuracy (compression index Cc error <10%)

## 📊 Key Results

### Performance Comparison

<!-- ![CRD Consolidation Results - Single Simulation](assets/crd_consolidation_results_single.png)

_Single simulation showing consolidation progress, pressure ratio evolution, stress development, and final void ratio profile._

![CRD Consolidation Results - Multi-Agent Comparison](assets/crd_consolidation_results_multi.png)

_Comparison of multiple control strategies: RL agents (SAC, TD3, PPO) vs static baseline._ -->

### Quantitative Achievements

| Metric          | Static Baseline | RL (Best: SAC)  | Improvement    |
| --------------- | --------------- | --------------- | -------------- |
| **Duration**    | 44 hours        | **31.7 hours**  | **30% faster** |
| **Cc Accuracy** | -3.8% error     | **0.37% error** | Improved       |

## 🏗️ Project Structure

```
crd-adaptive-control/
├── consolidation_sim/          # ✅ COMPLETE - Physics simulator package
│   ├── src/
│   │   └── consolidation_sim/
│   │       ├── core/           # Simulation engine
│   │       ├── analysis/       # Analysis tools
│   │       └── data/           # Soil database
│   ├── tests/                  # Comprehensive test suite (61% coverage)
│   ├── examples/               # Jupyter notebooks
│   └── README.md
│
├── consolidation_rl/           # 🚧 IN MIGRATION PROGRESS - RL agents & training
│   ├── envs/                   # Gymnasium environment
│   ├── agents/                 # SAC, TD3, PPO implementations
│   ├── training/               # Training scripts
│   ├── evaluation/             # Evaluation and comparison
│   └── models/                 # Trained model checkpoints
│
├── assets/                     # Figures and visualizations
│   ├── crd_consolidation_results_single.png
│   └── crd_consolidation_results_multi.png
│
├── docs/                       # Documentation
│   ├── thesis/                 # Master's thesis (defended ✅)
│   └── paper/                  # IEEE Access submission (under review 📝)
│
├── LICENSE                     # MIT License
└── README.md                   # This file
```

## 🚀 Quick Start

### Installation

```bash
# Clone repository
git clone https://github.com/targhib49/crd-adaptive-control.git
cd crd-adaptive-control

# Install physics simulator
cd consolidation_sim
pip install -e ".[all]"

# Install RL package (when ready)
cd ../consolidation_rl
pip install -e ".[all]"
```

### Basic Usage

```python
from consolidation_sim import SoilParameters, CRDModel

# Load soil properties
soil = SoilParameters.from_yaml('bandung_clay')

# Create simulator
model = CRDModel(soil, I=100)

# Run with constant rate
v = 1e-7  # m/s
for _ in range(10000):
    model.step(v)

# Extract results
import pandas as pd
df = model.state.to_dataframe()
print(df.head())
```

### Run Example Notebooks

```bash
cd consolidation_sim/examples
jupyter notebook

# Open:
# 01_basic_usage.ipynb - Introduction
# 02_baseline_analysis.ipynb - Comprehensive analysis
```

## 📦 Package 1: consolidation-sim

**Status:** ✅ Complete and tested

A production-ready Python package implementing the Wang et al. (2024) finite-strain consolidation model.

**Features:**

- Validated physics engine (Wang et al. 2024)
- Dual constitutive models (NC and OC soils)
- Comprehensive analysis tools (baseline + mesh convergence)
- YAML soil database with 8+ pre-configured soils
- Full test suite with 61% coverage (core >90%)
- Clean API with type hints

**See:** [`consolidation_sim/README.md`](consolidation_sim/README.md) for detailed documentation.

## 🤖 Package 2: consolidation-rl

**Status:** 🚧 In Progress (migration from thesis code)

Deep RL agents for adaptive CRD consolidation control.

**Planned Features:**

- Gymnasium environment wrapping `consolidation-sim`
- Three DRL algorithms: SAC, TD3, PPO (Stable-Baselines3)
- Constrained MDP formulation (safety constraints on Ru)
- Domain randomization for robustness
- Comprehensive evaluation suite

**Current:** Migrating and refactoring code from completed thesis work.

## 🔬 Technical Approach

### 1. Physics Simulation (`consolidation-sim`)

Implements Wang et al. (2024) finite-strain consolidation model:

**Governing Equation:**

```
∂/∂Z(cv ∂ε/∂Z) = ∂ε/∂t
```

Where:

- `ε`: Natural strain
- `cv`: Coefficient of consolidation (strain-dependent)
- `Z`: Normalized Eulerian coordinate

**Key Features:**

- Explicit finite difference (101 nodes)
- Moving mesh (Eulerian formulation)
- Validated against experimental data
- Supports both NC and OC soils

### 2. RL Formulation (`consolidation-rl`)

**State Space (6D):**

- Total vertical stress σv(t)
- Base excess pore pressure ub(t)
- Axial displacement δ(t)
- Elapsed time t
- Ru history (last 30 steps)
- Rate history (last 2 actions)

**Action Space:**

- Continuous: v ∈ [vmin, vmax] (deformation rate)
- Action held for 300s (hardware realistic)

**Reward Function:**

```python
reward = -duration + λ1·Ru_violation + λ2·Cc_error
```

With hierarchical priorities:

1. Stay within Ru corridor [0.10, 0.50]
2. Minimize Cc measurement error
3. Minimize testing duration

**Algorithms:**

- SAC (Soft Actor-Critic) - Best performer
- TD3 (Twin Delayed DDPG)
- PPO (Proximal Policy Optimization)

### 3. Training Strategy

- **Digital twin:** Validated `consolidation-sim` as training environment
- **Domain randomization:** ±20% variation in soil properties (e0, k0, Cc, Ck)
- **Curriculum learning:** Progressive difficulty
- **Safety constraints:** Hard truncation at Ru > 0.5
- **Hyperparameter tuning:** Optuna-based optimization

## 📈 Experimental Results

### Baseline Characterization

**Static Rate Sweep:**

- Tested 8 rates: 1×10⁻⁸ to 1×10⁻⁶ m/s
- Best static: v=2×10⁻⁷ m/s → 111 hours
- Trade-off: Fast rates violate Ru corridor

**Mesh Convergence:**

- Verified numerical accuracy across [51, 71, 101, 121] nodes
- Recommended: I=101 (converged, stable)

<!-- ### RL Agent Performance

**Training Results (1M steps):**

- SAC: 72h duration (35% improvement) ✅
- TD3: 78h duration (30% improvement)
- PPO: 85h duration (23% improvement)

**Robustness Testing:**

- 85% success under ±20% parameter uncertainty
- Generalizes to unseen soil types
- Maintains Ru corridor compliance -->

### Key Insights

1. **Adaptive control beats static:** RL learns optimal time-varying rate profile
2. **SAC performs best:** Off-policy + entropy regularization ideal for this task
3. **Sim-to-real potential:** Conservative safety margins enable hardware deployment
4. **Generalization:** Domain randomization critical for robustness

## 📄 Publications

### Master's Thesis (Defended ✅)

> **Title:** Optimization of Deformation Rate Control in Soil Consolidation Testing using Deep Reinforcement Learning  
> **Author:** Targhib Ibrahim  
> **Institution:** [Institut Teknologi Bandung]  
> **Date:** January 2026  
> **Status:** Passed with distinction

## 🛠️ Development

### Testing

```bash
# Run physics simulator tests
cd consolidation_sim
pytest --cov=consolidation_sim

# Run RL tests (when ready)
cd consolidation_rl
pytest --cov=consolidation_rl
```

### Code Quality

```bash
# Format code
black src/ tests/

# Lint
flake8 src/ tests/

# Type check
mypy src/
```

## 🎓 Educational Value

This project demonstrates:

1. **Research → Production Pipeline**

   - Academic model → Clean Python package
   - Thesis code → Professional software
   - Research results → Reproducible examples

2. **AI-Hardware Integration**

   - Physics simulation as RL environment
   - Sensor-based state representation
   - Hardware-realistic constraints

3. **Software Engineering Best Practices**

   - Modular architecture (OOP)
   - Comprehensive testing (pytest)
   - Clean APIs with type hints
   - Professional documentation

4. **Deep RL Application**
   - Constrained MDP formulation
   - Off-policy algorithms (SAC, TD3)
   - Domain randomization
   - Safety-critical control

## 🤝 Contributing

Contributions welcome! Areas of interest:

- [ ] Sim-to-real hardware deployment
- [ ] Additional soil types and validation
- [ ] Alternative RL algorithms (DDPG, A3C, etc.)
- [ ] Multi-objective optimization
- [ ] Real-time visualization dashboard

Please:

1. Fork the repository
2. Create a feature branch
3. Add tests
4. Submit PR with description

## 📧 Contact

**Targhib Ibrahim**

- Email: targhib.ibrahim49@gmail.com
- LinkedIn: [Targhib Ibrahim](https://www.linkedin.com/in/targhib-ibrahim/)
- GitHub: [targhib49](https://github.com/targhib49)

## 📜 License

This project is licensed under the MIT License - see [LICENSE](LICENSE) file for details.

## 🙏 Acknowledgments

- **Supervisor:** [Supervisor Name] - Guidance and support
- **Wang et al. (2024)** - Finite-strain consolidation model
- **Anthropic** - Claude.ai for development assistance
- **Open Source Community** - NumPy, PyTorch, Stable-Baselines3, etc.

## 📚 References

1. Wang, W., Ke, L., & Gu, Y. (2024). A Strain-Controlled Finite Strain Model for CRD Consolidation of Saturated Clays Considering Non-Linear Compression and Permeability Relationships.

<!-- 2. Haarnoja, T., Zhou, A., Abbeel, P., & Levine, S. (2018). Soft actor-critic: Off-policy maximum entropy deep reinforcement learning. _ICML_. -->

2. ASTM D4186 - Standard Test Method for One-Dimensional Consolidation Properties of Saturated Cohesive Soils Using Controlled-Strain Loading.

---

<div align="center">

**⭐ Star this repo if you find it useful! ⭐**

_Making geotechnical testing smarter, one strain increment at a time._

</div>
