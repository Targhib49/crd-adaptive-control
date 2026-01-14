"""
Mesh Convergence Analysis
==========================

This module provides functions for mesh convergence testing to verify numerical
accuracy of the consolidation simulator.

Key Functions:
    run_mesh_convergence_test: Test multiple mesh resolutions
    analyze_convergence_results: Analyze convergence behavior
    plot_convergence_curves: Visualize convergence
"""

import numpy as np
import pandas as pd
from pathlib import Path
from typing import Dict, List, Optional, Tuple
import time
from dataclasses import dataclass


@dataclass
class MeshConvergenceResult:
    """Container for mesh convergence test results."""
    I_nodes: int                    # Number of mesh intervals
    compute_time_s: float          # Computational time (seconds)
    final_epsilon_Na: float        # Final natural strain
    final_Ru_pct: float           # Final pressure ratio (%)
    max_Ru_pct: float             # Maximum pressure ratio (%)
    trajectory: pd.DataFrame      # Full trajectory data
    is_stable: bool               # Whether simulation completed successfully


def run_mesh_convergence_test(
    model_factory,
    I_values: Optional[List[int]] = None,
    v_test: float = 1.67e-8,
    target_alpha: float = 0.4,
    save_dir: Optional[Path] = None,
    verbose: bool = True
) -> Tuple[List[MeshConvergenceResult], pd.DataFrame]:
    """
    Run mesh convergence study across multiple mesh resolutions.
    
    Tests different mesh discretizations to verify numerical accuracy and
    identify optimal mesh size balancing accuracy and computational cost.
    
    Parameters
    ----------
    model_factory : callable
        Function that returns fresh CRDModel instances with specified mesh size.
        Example: lambda I: CRDModel(soil, I=I)
    I_values : list of int, optional
        Mesh resolutions to test (number of intervals).
        Default: [51, 71, 101, 121]
    v_test : float, optional
        Representative deformation rate for testing (m/s).
        Default: 1.67e-8 m/s (moderate rate)
    target_alpha : float, optional
        Target consolidation degree (default: 0.4)
    save_dir : Path, optional
        Directory to save trajectory files (default: None, don't save)
    verbose : bool, optional
        Print progress (default: True)
        
    Returns
    -------
    results : list of MeshConvergenceResult
        Individual results for each mesh resolution
    summary : pd.DataFrame
        Summary table with convergence metrics
        
    Example
    -------
    >>> from consolidation_sim import CRDModel, SoilParameters
    >>> from consolidation_sim.analysis.convergence import run_mesh_convergence_test
    >>> 
    >>> soil = SoilParameters.from_yaml('bandung_clay')
    >>> model_factory = lambda I: CRDModel(soil, I=I)
    >>> 
    >>> results, summary = run_mesh_convergence_test(
    ...     model_factory,
    ...     save_dir=Path('./results/convergence')
    ... )
    >>> print(summary)
    """
    # Default mesh values
    if I_values is None:
        I_values = [51, 71, 101, 121]
    
    if verbose:
        print("\n" + "="*70)
        print("Mesh Convergence Study")
        print("="*70)
        print(f"Testing mesh resolutions: {I_values}")
        print(f"Representative rate: v = {v_test:.2e} m/s")
        print(f"Target alpha: {target_alpha}")
        print("="*70 + "\n")
    
    # Create save directory if specified
    if save_dir is not None:
        save_dir = Path(save_dir)
        save_dir.mkdir(parents=True, exist_ok=True)
    
    results = []
    
    for I in I_values:
        if verbose:
            print(f"Testing mesh I = {I} nodes with v = {v_test:.2e} m/s...", end=' ')
        
        # Create model with specific mesh size
        model = model_factory(I)
        
        # Track trajectory
        trajectory_data = {
            'step': [],
            'alpha': [],
            'ub': [],
            'sigma_prime': [],
            'pressure_ratio': [],
            'time_hours': [],
        }
        
        step = 0
        max_pressure_ratio = 0.0
        simulation_error = False
        
        # Time the computation
        t_start = time.time()
        
        try:
            while model.state.alpha < target_alpha:
                model.step(v_test)
                step += 1
                
                # Get current state
                alpha = model.state.alpha
                ub = model.state.ub[-1] if len(model.state.ub) > 0 else 0.0
                sigma_prime = model.state.sigma_prime_top[-1]
                pressure_ratio = ub / sigma_prime if sigma_prime > 0 else 0.0
                time_hours = model.state.time / 3600.0
                
                # Track max pressure ratio
                if pressure_ratio > max_pressure_ratio:
                    max_pressure_ratio = pressure_ratio
                
                # Store trajectory
                trajectory_data['step'].append(step)
                trajectory_data['alpha'].append(alpha)
                trajectory_data['ub'].append(ub)
                trajectory_data['sigma_prime'].append(sigma_prime)
                trajectory_data['pressure_ratio'].append(pressure_ratio)
                trajectory_data['time_hours'].append(time_hours)
                
                # Check for numerical instabilities
                if np.isnan(alpha) or np.isinf(alpha):
                    simulation_error = True
                    break
                    
        except (RuntimeWarning, FloatingPointError, ValueError) as e:
            simulation_error = True
            if verbose:
                print(f"Error: {e}", end=' ')
        
        # Stop timer
        compute_time = time.time() - t_start
        
        # Get final values
        final_alpha = model.state.alpha
        final_ub = trajectory_data['ub'][-1] if len(trajectory_data['ub']) > 0 else 0.0
        final_sigma_prime = trajectory_data['sigma_prime'][-1] if len(trajectory_data['sigma_prime']) > 0 else 0.0
        final_Ru_pct = (final_ub / final_sigma_prime * 100) if final_sigma_prime > 0 else 0.0
        max_Ru_pct = max_pressure_ratio * 100
        
        # Create trajectory DataFrame
        df_trajectory = pd.DataFrame(trajectory_data)
        
        # Store result
        result = MeshConvergenceResult(
            I_nodes=I,
            compute_time_s=compute_time,
            final_epsilon_Na=final_alpha,
            final_Ru_pct=final_Ru_pct,
            max_Ru_pct=max_Ru_pct,
            trajectory=df_trajectory,
            is_stable=not simulation_error
        )
        results.append(result)
        
        # Save trajectory if directory specified
        if save_dir is not None:
            trajectory_file = save_dir / f'mesh_trajectory_I{I}.csv'
            df_trajectory.to_csv(trajectory_file, index=False)
        
        # Print status
        if verbose:
            status = "✓" if not simulation_error else "✗ UNSTABLE"
            print(f"{status} Time: {compute_time:.2f}s | α: {final_alpha:.4f} | "
                  f"Ru_final: {final_Ru_pct:.2f}% | Ru_max: {max_Ru_pct:.2f}%")
    
    # Create summary DataFrame
    summary = create_convergence_summary(results)
    
    # Save summary if directory specified
    if save_dir is not None:
        summary_file = save_dir / 'mesh_convergence.csv'
        summary.to_csv(summary_file, index=False)
        if verbose:
            print(f"\n✓ Saved {len(I_values)} mesh trajectory files to: {save_dir}")
            print(f"✓ Saved convergence summary to: {summary_file}")
    
    # Display summary
    if verbose:
        print(f"\n{'='*70}")
        print("Mesh Convergence Results:")
        print(f"{'='*70}")
        print(summary.to_string(index=False))
        print(f"{'='*70}\n")
    
    return results, summary


def create_convergence_summary(results: List[MeshConvergenceResult]) -> pd.DataFrame:
    """Convert list of MeshConvergenceResults to summary DataFrame."""
    summary_data = []
    for r in results:
        summary_data.append({
            'I_nodes': r.I_nodes,
            'compute_time_s': r.compute_time_s,
            'final_epsilon_Na': r.final_epsilon_Na,
            'final_Ru_pct': r.final_Ru_pct,
            'max_Ru_pct': r.max_Ru_pct,
            'is_stable': r.is_stable,
        })
    return pd.DataFrame(summary_data)


def analyze_convergence_results(
    results: List[MeshConvergenceResult],
    summary: pd.DataFrame,
    convergence_threshold: float = 0.01,
    verbose: bool = True
) -> Dict:
    """
    Analyze mesh convergence and recommend optimal mesh size.
    
    Parameters
    ----------
    results : list of MeshConvergenceResult
        Results from run_mesh_convergence_test
    summary : pd.DataFrame
        Summary table from run_mesh_convergence_test
    convergence_threshold : float, optional
        Maximum relative change in final_Ru for convergence (default: 1%)
    verbose : bool, optional
        Print analysis (default: True)
        
    Returns
    -------
    analysis : dict
        Analysis results with keys:
        - recommended_mesh: Optimal mesh size
        - is_converged: Whether solution is converged
        - convergence_rate: Rate of convergence
        - stable_meshes: List of stable mesh sizes
        - unstable_meshes: List of unstable mesh sizes
        
    Example
    -------
    >>> results, summary = run_mesh_convergence_test(model_factory)
    >>> analysis = analyze_convergence_results(results, summary)
    >>> print(f"Recommended mesh: I = {analysis['recommended_mesh']}")
    """
    # Filter stable results
    stable_results = [r for r in results if r.is_stable]
    unstable_results = [r for r in results if not r.is_stable]
    
    analysis = {
        'recommended_mesh': None,
        'is_converged': False,
        'convergence_rate': None,
        'stable_meshes': [r.I_nodes for r in stable_results],
        'unstable_meshes': [r.I_nodes for r in unstable_results],
        'n_stable': len(stable_results),
        'n_unstable': len(unstable_results),
    }
    
    if len(stable_results) < 2:
        if verbose:
            print("⚠️  Insufficient stable meshes for convergence analysis")
        return analysis
    
    # Sort by mesh size
    stable_results.sort(key=lambda r: r.I_nodes)
    
    # Check convergence by comparing final Ru values
    Ru_values = [r.final_Ru_pct for r in stable_results]
    I_sizes = [r.I_nodes for r in stable_results]
    
    # Calculate relative changes
    relative_changes = []
    for i in range(1, len(Ru_values)):
        rel_change = abs(Ru_values[i] - Ru_values[i-1]) / max(abs(Ru_values[i]), 1e-10)
        relative_changes.append(rel_change)
    
    # Find first mesh where change is below threshold
    converged_idx = None
    for i, rel_change in enumerate(relative_changes):
        if rel_change < convergence_threshold:
            converged_idx = i + 1  # Index in stable_results
            break
    
    if converged_idx is not None:
        analysis['is_converged'] = True
        analysis['recommended_mesh'] = stable_results[converged_idx].I_nodes
        analysis['convergence_rate'] = relative_changes[converged_idx - 1]
    else:
        # If not converged, recommend finest stable mesh
        analysis['recommended_mesh'] = stable_results[-1].I_nodes
        analysis['convergence_rate'] = relative_changes[-1] if relative_changes else None
    
    if verbose:
        print(f"🔍 Convergence Analysis:")
        print(f"  Stable meshes: {analysis['stable_meshes']}")
        if analysis['unstable_meshes']:
            print(f"  ⚠️  Unstable meshes: {analysis['unstable_meshes']}")
        
        print(f"\n  Final Ru comparison:")
        for i, (I, Ru) in enumerate(zip(I_sizes, Ru_values)):
            status = "✓" if I in analysis['stable_meshes'] else "✗"
            print(f"    {status} I = {I:3d}: Ru = {Ru:.3f}%", end='')
            if i > 0:
                change_pct = relative_changes[i-1] * 100
                print(f"  (Δ = {change_pct:.2f}%)")
            else:
                print()
        
        print(f"\n  {'='*60}")
        if analysis['is_converged']:
            print(f"  ✓ Solution converged!")
            print(f"  Recommended mesh: I = {analysis['recommended_mesh']}")
            print(f"  Convergence rate: {analysis['convergence_rate']*100:.3f}%")
        else:
            print(f"  ⚠️  Solution not fully converged")
            print(f"  Recommended mesh: I = {analysis['recommended_mesh']} (finest stable)")
            if analysis['convergence_rate']:
                print(f"  Last change: {analysis['convergence_rate']*100:.3f}%")
        print(f"  {'='*60}\n")
    
    return analysis


def plot_convergence_curves(
    results: List[MeshConvergenceResult],
    summary: pd.DataFrame,
    save_path: Optional[Path] = None
):
    """
    Create comprehensive visualization of mesh convergence.
    
    Parameters
    ----------
    results : list of MeshConvergenceResult
        Results from run_mesh_convergence_test
    summary : pd.DataFrame
        Summary table from run_mesh_convergence_test
    save_path : Path, optional
        Where to save figure (default: None, just show)
        
    Example
    -------
    >>> results, summary = run_mesh_convergence_test(model_factory)
    >>> plot_convergence_curves(results, summary, Path('./mesh_convergence.png'))
    """
    import matplotlib.pyplot as plt
    
    fig, axes = plt.subplots(2, 2, figsize=(14, 10))
    fig.suptitle('Mesh Convergence Analysis', fontsize=14, fontweight='bold')
    
    # Filter stable results
    stable_results = [r for r in results if r.is_stable]
    stable_results.sort(key=lambda r: r.I_nodes)
    
    # Plot 1: Final Ru vs Mesh Size (Convergence Check)
    ax1 = axes[0, 0]
    I_sizes = [r.I_nodes for r in stable_results]
    final_Ru = [r.final_Ru_pct for r in stable_results]
    ax1.plot(I_sizes, final_Ru, 'o-', linewidth=2, markersize=8, color='blue')
    ax1.set_xlabel('Number of Mesh Intervals (I)')
    ax1.set_ylabel('Final Ru (%)')
    ax1.set_title('Convergence of Final Pressure Ratio')
    ax1.grid(True, alpha=0.3)
    ax1.set_xticks(I_sizes)
    
    # Plot 2: Compute Time vs Mesh Size (Efficiency)
    ax2 = axes[0, 1]
    compute_times = [r.compute_time_s for r in stable_results]
    ax2.plot(I_sizes, compute_times, 's-', linewidth=2, markersize=8, color='green')
    ax2.set_xlabel('Number of Mesh Intervals (I)')
    ax2.set_ylabel('Computation Time (seconds)')
    ax2.set_title('Computational Cost vs Mesh Resolution')
    ax2.grid(True, alpha=0.3)
    ax2.set_xticks(I_sizes)
    
    # Plot 3: Ru Trajectories Overlay
    ax3 = axes[1, 0]
    colors = plt.cm.viridis(np.linspace(0, 1, len(stable_results)))
    for i, (result, color) in enumerate(zip(stable_results, colors)):
        df = result.trajectory
        ax3.plot(df['time_hours'], df['pressure_ratio'], 
                label=f'I = {result.I_nodes}', alpha=0.7, linewidth=2, color=color)
    ax3.set_xlabel('Time (hours)')
    ax3.set_ylabel('Pressure Ratio Ru')
    ax3.set_title('Ru Evolution for Different Mesh Sizes')
    ax3.legend(fontsize=9)
    ax3.grid(True, alpha=0.3)
    
    # Plot 4: Relative Change (Convergence Rate)
    ax4 = axes[1, 1]
    if len(final_Ru) > 1:
        relative_changes = []
        I_pairs = []
        for i in range(1, len(final_Ru)):
            rel_change = abs(final_Ru[i] - final_Ru[i-1]) / max(abs(final_Ru[i]), 1e-10) * 100
            relative_changes.append(rel_change)
            I_pairs.append(f"{I_sizes[i-1]}→{I_sizes[i]}")
        
        bars = ax4.bar(range(len(relative_changes)), relative_changes, color='orange', alpha=0.7)
        ax4.set_xlabel('Mesh Refinement')
        ax4.set_ylabel('Relative Change in Ru (%)')
        ax4.set_title('Convergence Rate Between Meshes')
        ax4.set_xticks(range(len(I_pairs)))
        ax4.set_xticklabels(I_pairs, rotation=0)
        ax4.axhline(y=1.0, color='r', linestyle='--', alpha=0.5, label='1% threshold')
        ax4.legend()
        ax4.grid(True, alpha=0.3, axis='y')
        
        # Add value labels on bars
        for bar in bars:
            height = bar.get_height()
            ax4.text(bar.get_x() + bar.get_width()/2., height,
                    f'{height:.2f}%',
                    ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
        print(f"✓ Saved figure to: {save_path}")
    
    plt.show()