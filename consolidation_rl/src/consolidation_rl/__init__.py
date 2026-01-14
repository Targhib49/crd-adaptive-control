__version__ = "0.1.0"
__author__ = "Targhib Ibrahim"
__email__ = "targhib.ibrahim49@gmail.com"

# Environment
from .environment.crd_env import CRDEnvironment
from .environment.domain_randomization import DomainRandomizer

# Agents
from .agents.sac import SAC
from .agents.td3 import TD3
from .agents.ppo import PPO

# Training
from .training.trainer import TrainingManager

# Evaluation
from .evaluation.robustness import RobustnessEvaluator
from .evaluation.policy_analysis import PolicyAnalyzer

# Utilities
from .utils.io import load_agent, save_agent
from .utils.logger import DataLogger
from .visualization.visualizer import Visualizer

__all__ = [
    # Environment
    "CRDEnvironment",
    "DomainRandomizer",
    # Agents
    "SAC",
    "TD3",
    "PPO",
    # Training
    "TrainingManager",
    # Evaluation
    "RobustnessEvaluator",
    "PolicyAnalyzer",
    # Utils
    "load_agent",
    "save_agent",
    "DataLogger",
    "Visualizer",
    # Version
    "__version__",
]


def get_version():
    """Return the version string."""
    return __version__


def list_pretrained_models():
    """List all available pre-trained models."""
    import os
    from pathlib import Path
    
    models_dir = Path(__file__).parent / "trained_models"
    if not models_dir.exists():
        return []
    
    models = []
    for model_file in models_dir.glob("*.zip"):
        model_info = {
            'name': model_file.stem,
            'path': str(model_file),
            'size_mb': model_file.stat().st_size / (1024 * 1024)
        }
        
        # Check for model card
        card_path = models_dir / "model_cards" / f"{model_file.stem}.md"
        if card_path.exists():
            model_info['has_card'] = True
            model_info['card_path'] = str(card_path)
        else:
            model_info['has_card'] = False
        
        models.append(model_info)
    
    return models


def quick_demo():
    """Run a quick demonstration of the pre-trained SAC agent."""
    print("Loading pre-trained SAC agent...")
    agent = load_agent('trained_models/sac_bbc_best.zip')
    
    from consolidation_sim import SoilMaterial, CRDModel
    
    print("Setting up simulation...")
    soil = SoilMaterial.from_database('Boston Blue Clay')
    model = CRDModel(soil=soil, H0=0.02)
    
    print("Running adaptive control...")
    state = model.reset()
    done = False
    step_count = 0
    
    while not done and step_count < 1000:
        action = agent.predict(state, deterministic=True)
        state, done, info = model.step(v=action, duration=300)
        step_count += 1
        
        if step_count % 10 == 0:
            print(f"  Step {step_count}: Ru = {state['Ru']:.3f}, v = {action:.2e} m/s")
    
    print(f"\n✓ Test completed in {state['time']/3600:.1f} hours")
    print(f"✓ Final Cc: {info['Cc']:.3f}")
    print(f"✓ Max Ru: {info['max_Ru']:.3f}")
    
    return state, info