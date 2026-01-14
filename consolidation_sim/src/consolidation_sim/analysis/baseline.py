"""
Static Baseline Analysis
========================

This module provides functions for evaluating static (constant deformation rate)
control strategies. Used to establish baseline performance for comparison with
adaptive RL controllers.

Key Functions:
    run_static_baseline: Run single static rate simulation
    run_baseline_sweep: Test multiple static rates
    analyze_baseline_results: Generate summary statistics
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from dataclasses import dataclass


@dataclass
class BaselineResult:
    """Container for static baseline simulation results."""
    v_static: float                 # Constant deformation rate (m/s)
    duration_hours: float           # Test duration (hours)
    n_steps: int                    # Number of simulation steps
    alpha_final: float              # Final consolidation degree
    pr_max: float                   # Maximum pressure ratio
    pr_mean: float                  # Mean pressure ratio
    pr_std: float                   # Std dev of pressure ratio
    ub_final: float                 # Final base excess pore pressure (kPa)
    sigma_prime_final: float        # Final effective stress (kPa)
    is_success: bool                # Whether target was reached
    error_message: str              # Error description (if failed)
    trajectory: pd.DataFrame        # Full time series data


def run_static_baseline(
    model,
    v_static: float,
    target_alpha: float = 0.4,
    max_steps: int = 5000000,
    verbose: bool = True
) -> BaselineResult:
    """
    Run a single static baseline simulation with constant deformation rate.
    
    This is PURE PHYSICS - no truncation, no safety limits. The simulation
    runs until target_alpha is reached or an error occurs.
    
    Parameters
    ----------
    model : CRDModel
        Fresh CRD model instance (will be modified)
    v_static : float
        Constant deformation rate (m/s)
    target_alpha : float, optional
        Target consolidation degree (default: 0.4)
    max_steps : int, optional
        Maximum steps before aborting (default: 1000000)
    verbose : bool, optional
        Print progress (default: True)
        
    Returns
    -------
    BaselineResult
        Complete results including trajectory data
        
    Example
    -------
    >>> from consolidation_sim import CRDModel, SoilMaterial
    >>> from consolidation_sim.analysis.baseline import run_static_baseline
    >>> 
    >>> soil = SoilMaterial.from_database('Boston Blue Clay')
    >>> model = CRDModel(soil, I=100)
    >>> result = run_static_baseline(model, v_static=1e-7)
    >>> print(f"Duration: {result.duration_hours:.1f} hours")
    """
    if verbose:
        print(f"Testing v = {v_static:.2e} m/s...", end=' ')
    
    # Initialize tracking
    trajectory_data = {
        'step': [],
        'alpha': [],
        'ub': [],
        'sigma_prime': [],
        'pressure_ratio': [],
        'time_hours': [],
        'v': [],
    }
    
    step = 0
    max_pressure_ratio = 0.0
    simulation_error = False
    error_message = "none"
    
    # Run simulation until target reached
    try:
        while model.state.alpha < target_alpha and step < max_steps:
            # Step the physics
            model.step(v_static)
            step += 1
            
            # Extract state
            alpha = model.state.alpha
            ub = model.state.ub[-1] if len(model.state.ub) > 0 else 0.0
            sigma_prime = model.state.sigma_prime_top[-1]
            pressure_ratio = ub / sigma_prime if sigma_prime > 0 else 0.0
            time_hours = model.state.time / 3600.0
            
            # Track maximum pressure ratio
            max_pressure_ratio = max(max_pressure_ratio, pressure_ratio)
            
            # Record trajectory
            trajectory_data['step'].append(step)
            trajectory_data['alpha'].append(alpha)
            trajectory_data['ub'].append(ub)
            trajectory_data['sigma_prime'].append(sigma_prime)
            trajectory_data['pressure_ratio'].append(pressure_ratio)
            trajectory_data['time_hours'].append(time_hours)
            trajectory_data['v'].append(v_static)
            
            # Check for numerical instability
            if np.isnan(alpha) or np.isinf(alpha):
                simulation_error = True
                error_message = "numerical_instability"
                break
                
    except (RuntimeWarning, FloatingPointError, ValueError) as e:
        simulation_error = True
        error_message = f"simulation_error: {str(e)}"
        if verbose:
            print(f"Error: {e}", end=' ')
    
    # Extract final state
    duration_hours = model.state.time / 3600.0
    alpha_final = model.state.alpha
    
    # Check if we hit timeout
    if step >= max_steps and alpha_final < target_alpha:
        simulation_error = True
        error_message = f"timeout_max_steps_reached"
    
    is_success = (alpha_final >= target_alpha) and not simulation_error
    
    # Calculate statistics
    if len(trajectory_data['pressure_ratio']) > 0:
        pr_mean = np.mean(trajectory_data['pressure_ratio'])
        pr_std = np.std(trajectory_data['pressure_ratio'])
        ub_final = trajectory_data['ub'][-1]
        sigma_final = trajectory_data['sigma_prime'][-1]
    else:
        pr_mean = pr_std = ub_final = sigma_final = 0.0
    
    # Create result object
    result = BaselineResult(
        v_static=v_static,
        duration_hours=duration_hours,
        n_steps=step,
        alpha_final=alpha_final,
        pr_max=max_pressure_ratio,
        pr_mean=pr_mean,
        pr_std=pr_std,
        ub_final=ub_final,
        sigma_prime_final=sigma_final,
        is_success=is_success,
        error_message=error_message,
        trajectory=pd.DataFrame(trajectory_data)
    )
    
    # Print summary
    if verbose:
        status = "✓ SUCCESS" if is_success else f"✗ ERROR ({error_message})"
        print(f"{status} | T: {duration_hours:.1f}h | α: {alpha_final:.4f} | "
              f"PR_max: {max_pressure_ratio:.3f} | Steps: {step}")
    
    return result


def run_baseline_sweep(
    model_factory,
    v_values: Optional[List[float]] = None,
    target_alpha: float = 0.4,
    save_dir: Optional[Path] = None,
    verbose: bool = True
) -> Tuple[List[BaselineResult], pd.DataFrame]:
    """
    Run static baseline analysis across multiple deformation rates.
    
    Parameters
    ----------
    model_factory : callable
        Function that returns fresh CRDModel instances
        Example: lambda: CRDModel(soil, I=100)
    v_values : list of float, optional
        Deformation rates to test (default: logarithmic range)
    target_alpha : float, optional
        Target consolidation degree (default: 0.4)
    save_dir : Path, optional
        Directory to save results (default: None, don't save)
    verbose : bool, optional
        Print progress (default: True)
        
    Returns
    -------
    results : list of BaselineResult
        Individual results for each v value
    summary : pd.DataFrame
        Summary statistics table
        
    Example
    -------
    >>> from consolidation_sim import CRDModel, SoilMaterial
    >>> from consolidation_sim.analysis.baseline import run_baseline_sweep
    >>> 
    >>> soil = SoilMaterial.from_database('Boston Blue Clay')
    >>> model_factory = lambda: CRDModel(soil, I=100)
    >>> 
    >>> results, summary = run_baseline_sweep(
    ...     model_factory,
    ...     save_dir=Path('./results/baseline')
    ... )
    >>> print(summary)
    """
    # Default v values (logarithmic sweep)
    if v_values is None:
        v_values = [1e-8, 2e-8, 5e-8, 1e-7, 2e-7, 5e-7, 8e-7, 1e-6]
    
    if verbose:
        print("\n" + "="*70)
        print("Running Static Deformation Rate Baselines")
        print("="*70 + "\n")
    
    # Create save directory if specified
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    # Run simulations
    results = []
    for v_static in v_values:
        # Create fresh model
        model = model_factory()
        
        # Run simulation
        result = run_static_baseline(
            model, v_static, target_alpha, verbose=verbose
        )
        results.append(result)
        
        # Save individual trajectory
        if save_dir is not None:
            trajectory_file = save_dir / f'trajectory_v{v_static:.2e}.csv'
            result.trajectory.to_csv(trajectory_file, index=False)
    
    # Create summary DataFrame
    summary = create_summary_table(results)
    
    # Save summary
    if save_dir is not None:
        summary_file = save_dir / 'baseline_summary.csv'
        summary.to_csv(summary_file, index=False)
        if verbose:
            print(f"\n✓ Saved {len(v_values)} trajectories to: {save_dir}")
            print(f"✓ Saved summary to: {summary_file}")
    
    # Print summary
    if verbose:
        print(f"\n{'='*70}")
        print("Static Baseline Summary (Pure Physics - No Limits):")
        print(f"{'='*70}")
        print(summary.to_string(index=False))
        print(f"{'='*70}\n")
    
    return results, summary


def create_summary_table(results: List[BaselineResult]) -> pd.DataFrame:
    """Convert list of BaselineResults to summary DataFrame."""
    summary_data = []
    for r in results:
        summary_data.append({
            'v_static': r.v_static,
            'length': r.n_steps,
            'time_hours': r.duration_hours,
            'alpha_final': r.alpha_final,
            'pr_max': r.pr_max,
            'pr_mean': r.pr_mean,
            'pr_std': r.pr_std,
            'ub_final': r.ub_final,
            'sigma_prime_final': r.sigma_prime_final,
            'is_success': r.is_success,
            'error_message': r.error_message,
        })
    return pd.DataFrame(summary_data)


def analyze_baseline_results(
    results: List[BaselineResult],
    summary: pd.DataFrame,
    target_alpha: float = 0.4,
    verbose: bool = True
) -> Dict:
    """
    Analyze baseline results and identify best performing configuration.
    
    Parameters
    ----------
    results : list of BaselineResult
        Results from run_baseline_sweep
    summary : pd.DataFrame
        Summary table from run_baseline_sweep
    target_alpha : float, optional
        Target consolidation degree (default: 0.4)
    verbose : bool, optional
        Print analysis (default: True)
        
    Returns
    -------
    analysis : dict
        Analysis results with keys:
        - best_result: BaselineResult for optimal configuration
        - best_v: Optimal deformation rate
        - best_duration: Duration for optimal config
        - n_successful: Number of successful runs
        - n_failed: Number of failed runs
        
    Example
    -------
    >>> results, summary = run_baseline_sweep(model_factory)
    >>> analysis = analyze_baseline_results(results, summary)
    >>> print(f"Best v: {analysis['best_v']:.2e} m/s")
    """
    # Filter successful runs
    successful = summary[summary['is_success']]
    
    analysis = {
        'n_successful': len(successful),
        'n_failed': len(summary) - len(successful),
        'best_result': None,
        'best_v': None,
        'best_duration': None,
    }
    
    if len(successful) == 0:
        if verbose:
            print("⚠️  No successful static baselines found!")
            print("   All v values caused simulation errors.")
        return analysis
    
    # Find best (fastest) successful baseline
    best_idx = successful['time_hours'].idxmin()
    best_row = summary.loc[best_idx]
    best_result = results[best_idx]
    
    analysis['best_result'] = best_result
    analysis['best_v'] = best_row['v_static']
    analysis['best_duration'] = best_row['time_hours']
    
    if verbose:
        print(f"🏆 Best Static Baseline (Pure Physics):")
        print(f"  v = {best_row['v_static']:.2e} m/s")
        print(f"  Time: {best_row['time_hours']:.2f} hours")
        print(f"  Alpha: {best_row['alpha_final']:.4f} (target: {target_alpha})")
        print(f"  PR_max: {best_row['pr_max']:.3f}")
        print(f"  PR_mean: {best_row['pr_mean']:.3f} ± {best_row['pr_std']:.3f}")
        print(f"  Steps: {best_row['length']}")
        
        # Classify pressure ratio regime
        print(f"\n  Pressure Ratio Analysis:")
        print(f"  - This v achieved PR_max = {best_row['pr_max']:.3f}")
        if best_row['pr_max'] < 0.15:
            print(f"    → ASTM compliant (excellent)")
        elif best_row['pr_max'] < 0.30:
            print(f"    → Standard compliant (good)")
        elif best_row['pr_max'] < 0.40:
            print(f"    → Marginal (acceptable)")
        elif best_row['pr_max'] < 0.50:
            print(f"    → High PR (risky but works)")
        else:
            print(f"    → Very high PR (exceeds RL safety limit)")
            print(f"    → RL agent with PR<0.5 must find smarter strategy!")
    
    return analysis


def plot_baseline_comparison(
    results: List[BaselineResult],
    save_path: Optional[Path] = None
):
    """
    Create visualization comparing different static rates.
    
    Parameters
    ----------
    results : list of BaselineResult
        Results from run_baseline_sweep
    save_path : Path, optional
        Where to save figure (default: None, just show)
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Static Baseline Comparison', fontsize=14, fontweight='bold')
    
    # Plot 1: Pressure ratio evolution
    ax1 = axes[0, 0]
    for result in results:
        if result.is_success:
            df = result.trajectory
            ax1.plot(df['time_hours'], df['pressure_ratio'], 
                    label=f'v={result.v_static:.2e}', alpha=0.7)
    ax1.axhline(y=0.15, color='k', linestyle='--', alpha=0.3, label='ASTM upper')
    ax1.axhline(y=0.03, color='k', linestyle='--', alpha=0.3, label='ASTM lower')
    ax1.set_xlabel('Time (hours)')
    ax1.set_ylabel('Pressure Ratio Ru')
    ax1.set_title('Pressure Ratio Evolution')
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)
    
    # Plot 2: Duration vs v
    ax2 = axes[0, 1]
    successful = [r for r in results if r.is_success]
    v_vals = [r.v_static for r in successful]
    durations = [r.duration_hours for r in successful]
    ax2.semilogx(v_vals, durations, 'o-', linewidth=2, markersize=8)
    ax2.set_xlabel('Deformation Rate v (m/s)')
    ax2.set_ylabel('Duration (hours)')
    ax2.set_title('Test Duration vs Deformation Rate')
    ax2.grid(True, alpha=0.3)
    
    # Plot 3: PR_max vs v
    ax3 = axes[1, 0]
    pr_max_vals = [r.pr_max for r in successful]
    ax3.semilogx(v_vals, pr_max_vals, 'o-', linewidth=2, markersize=8, color='red')
    ax3.axhline(y=0.5, color='k', linestyle='--', alpha=0.5, label='RL safety limit')
    ax3.set_xlabel('Deformation Rate v (m/s)')
    ax3.set_ylabel('Maximum Pressure Ratio')
    ax3.set_title('Peak Pressure Ratio vs Deformation Rate')
    ax3.legend()
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Alpha progression
    ax4 = axes[1, 1]
    for result in results:
        if result.is_success:
            df = result.trajectory
            ax4.plot(df['time_hours'], df['alpha'], 
                    label=f'v={result.v_static:.2e}', alpha=0.7)
    ax4.set_xlabel('Time (hours)')
    ax4.set_ylabel('Consolidation Degree α')
    ax4.set_title('Consolidation Progress')
    ax4.legend(fontsize=8)
    ax4.grid(True, alpha=0.3)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved figure to: {save_path}")
    
    plt.show()