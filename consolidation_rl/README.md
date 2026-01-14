# Consolidation RL

Deep Reinforcement Learning for adaptive control of Constant Rate of Deformation (CRD) consolidation testing.

## Overview

This package provides trained RL agents and training infrastructure for adaptive rate control in CRD consolidation testing. The agents learn to dynamically adjust deformation rates to:

- ✅ Maintain excess pore pressure ratio (Ru) within constraints
- ⚡ Minimize test duration
- 🎯 Preserve measurement accuracy (compression index Cc)

## Key Results

| Agent | Duration (h) | Cc Error (%) | Success Rate | Ru Violations |
| ----- | ------------ | ------------ | ------------ | ------------- |
| SAC   | 31.1         | 0.10         | 85%\*        | 0%            |
| TD3   | 32.5         | 0.37         | 78%\*        | 0%            |
| PPO   | 28.9         | 5.28         | 73%\*        | 3%            |

\*Success rate under ±20% parameter uncertainty

## Installation

```bash
# Install both packages
pip install -e ../consolidation_sim
pip install -e .
```

### Development Installation

```bash
pip install -e ".[dev,viz,full]"
```

## Quick Start

### Use Pre-trained Agent

```python
from consolidation_rl import load_agent
from consolidation_sim import SoilMaterial, CRDModel

# Load best SAC policy
agent = load_agent('trained_models/sac_bbc_best.zip')

# Setup simulation
soil = SoilMaterial.from_database('Boston Blue Clay')
model = CRDModel(soil=soil, H0=0.02)

# Run adaptive control
state = model.reset()
done = False

while not done:
    action = agent.predict(state, deterministic=True)
    state, done, info = model.step(v=action, duration=300)

print(f"Test completed in {state['time']/3600:.1f} hours")
print(f"Final Cc: {info['Cc']:.3f}")
```

### Train Your Own Agent

```python
from consolidation_rl import CRDEnvironment, SAC
from consolidation_sim import SoilMaterial

# Create environment
soil = SoilMaterial.from_database('Boston Blue Clay')
env = CRDEnvironment(
    soil=soil,
    target_strain=0.4,
    Ru_bounds=(0.1, 0.5),
    reward_type='hierarchical'
)

# Initialize agent
agent = SAC(
    env=env,
    learning_rate=3e-4,
    buffer_size=100000,
    batch_size=256
)

# Train
agent.train(
    total_timesteps=100000,
    log_dir='./logs/sac_training'
)

# Save trained policy
agent.save('my_sac_policy.zip')
```

### Evaluate Robustness

```python
from consolidation_rl import RobustnessEvaluator

evaluator = RobustnessEvaluator(
    agent_path='trained_models/sac_bbc_best.zip',
    base_soil=soil
)

# Test under parameter uncertainty
results = evaluator.test_parameter_uncertainty(
    parameters=['Cc', 'Ck', 'cv'],
    uncertainty_ranges={
        'Cc': (0.3, 0.4),
        'Ck': (0.4, 0.6),
        'cv': (8e-8, 1.2e-7)
    },
    n_trials=100
)

print(f"Success rate: {results.success_rate:.1%}")
print(f"Avg duration: {results.avg_duration/3600:.1f} hours")

# Visualize
evaluator.plot_robustness_curves()
evaluator.export_robustness_report('robustness_report.pdf')
```

### Compare Multiple Agents

```python
from consolidation_rl import TrainingManager

manager = TrainingManager(env=env, output_dir='./experiments')

# Compare pre-trained agents
manager.compare_agents(
    agent_paths=[
        'trained_models/sac_bbc_best.zip',
        'trained_models/td3_bbc_best.zip',
        'trained_models/ppo_bbc_best.zip'
    ],
    n_episodes=50
)

# Generate comparison plots
manager.plot_agent_comparison()
manager.generate_comparison_report()
```

## Core Classes

### `CRDEnvironment`

Gymnasium-compatible environment wrapping the physics simulator.

**Features:**

- Constrained MDP formulation (CMDP)
- Hierarchical reward with constraint penalties
- Domain randomization support
- Observation: [σv, ub, δ, t, Ru_history, v_history]
- Action: Continuous deformation rate v ∈ [vmin, vmax]

**Methods:**

```python
env.reset(seed=42)
env.step(action)
env.set_soil(new_soil)
env.enable_domain_randomization(params)
```

### `SAC` / `TD3` / `PPO`

Actor-critic RL agents for continuous control.

**Algorithms:**

- **SAC**: Soft Actor-Critic (entropy-regularized, best for exploration)
- **TD3**: Twin Delayed DDPG (deterministic, robust)
- **PPO**: Proximal Policy Optimization (stable, sample-efficient)

**Methods:**

```python
agent.train(total_timesteps, callback, log_dir)
agent.predict(state, deterministic=True)
agent.evaluate(env, n_episodes)
agent.save(path)
agent.load(path)
```

### `TrainingManager`

Orchestrates multi-agent training and comparison.

**Methods:**

```python
manager.train_all_agents(['SAC', 'TD3', 'PPO'], timesteps=100000)
manager.hyperparameter_search(param_grid, n_trials=50)
manager.compare_agents(agent_paths, n_episodes=50)
```

### `RobustnessEvaluator`

Systematic testing under uncertainty and perturbations.

**Test Types:**

- Parameter uncertainty (Cc, Ck, cv variations)
- Sensor noise (Gaussian, uniform)
- Actuator delays (time lags)
- Out-of-distribution soils

**Methods:**

```python
evaluator.test_parameter_uncertainty(parameters, ranges, n_trials)
evaluator.test_sensor_noise(noise_levels)
evaluator.plot_robustness_curves()
```

### `PolicyAnalyzer`

Policy interpretability and visualization.

**Methods:**

```python
analyzer.visualize_policy_2d(state_vars=['Ru', 'strain'])
analyzer.extract_decision_rules()
analyzer.identify_critical_states()
```

## Pre-trained Models

The package includes three pre-trained policies:

| Model              | Soil Type        | Training Steps | Success Rate |
| ------------------ | ---------------- | -------------- | ------------ |
| `sac_bbc_best.zip` | Boston Blue Clay | 100k           | 85%          |
| `td3_bbc_best.zip` | Boston Blue Clay | 100k           | 78%          |
| `ppo_bbc_best.zip` | Boston Blue Clay | 100k           | 73%          |

See `trained_models/model_cards/` for detailed documentation.

## Configuration

Training configurations are stored in `configs/`:

- `sac_default.yaml`: SAC hyperparameters
- `td3_default.yaml`: TD3 hyperparameters
- `ppo_default.yaml`: PPO hyperparameters
- `environment.yaml`: Environment settings

Example:

```yaml
# configs/sac_default.yaml
learning_rate: 3.0e-4
buffer_size: 100000
batch_size: 256
gamma: 0.99
tau: 0.005
ent_coef: 0.2
target_update_interval: 1
```

Load config:

```python
from consolidation_rl.utils.config import load_config

config = load_config('configs/sac_default.yaml')
agent = SAC(env=env, **config)
```

## Examples

- `examples/01_train_sac.py`: Train SAC from scratch
- `examples/02_evaluate_agent.py`: Evaluate pre-trained agent
- `examples/03_robustness_test.py`: Full robustness evaluation
- `examples/04_compare_agents.py`: Compare SAC/TD3/PPO
- `examples/05_deploy_agent.py`: Production deployment example

## Problem Formulation

### Constrained MDP (CMDP)

**State Space** (6-dimensional):

```
s_t = [σ_v(t), u_b(t), δ(t), t, R_u^hist, v^hist]
```

**Action Space** (continuous):

```
a ∈ [v_min, v_max] = [2×10⁻⁸, 1×10⁻⁷] m/s
```

**Reward Function** (hierarchical):

```
r = r_barrier + r_smooth + r_terminal
```

**Constraint Function**:

```
C(s) = max(0, R_u - R_u_upper) + max(0, R_u_lower - R_u)
```

**Objective**:

```
max π E[Σ γ^t r_t]  subject to  E[Σ γ^t C(s_t)] ≤ d
```

## Domain Randomization

Training includes parameter uncertainty to improve robustness:

- Cc ~ Uniform(0.315, 0.385)
- Ck ~ Uniform(0.45, 0.55)
- cv ~ Uniform(9e-8, 1.1e-7)

Enable/disable:

```python
env.enable_domain_randomization({
    'Cc': {'type': 'uniform', 'bounds': (0.3, 0.4)},
    'Ck': {'type': 'uniform', 'bounds': (0.4, 0.6)}
})
```

## Testing

```bash
# Run tests
pytest

# With coverage
pytest --cov=consolidation_rl --cov-report=html

# Specific test
pytest tests/test_environment.py -v
```

## Citation

```bibtex
@mastersthesis{ibrahim2024adaptive,
  title={Optimization of Deformation Rate Control in Soil Consolidation Testing using Deep Reinforcement Learning},
  author={Ibrahim, Targhib},
  year={2026},
  school={Institut Teknologi Bandung}
}
```

## License

MIT License - see LICENSE file for details.
