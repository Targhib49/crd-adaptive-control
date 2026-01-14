# src/consolidation_sim/analysis/__init__.py

from .baseline import (
    run_baseline_sweep,
    analyze_baseline_results,
    plot_baseline_comparison,
    BaselineResult,
)

from .convergence import (
    run_mesh_convergence_test,
    analyze_convergence_results,
    plot_convergence_curves,
    MeshConvergenceResult,
)

__all__ = [
    # Baseline
    "run_baseline_sweep",
    "analyze_baseline_results",
    "plot_baseline_comparison",
    "BaselineResult",
    # Convergence
    "run_mesh_convergence_test",
    "analyze_convergence_results",
    "plot_convergence_curves",
    "MeshConvergenceResult",
]