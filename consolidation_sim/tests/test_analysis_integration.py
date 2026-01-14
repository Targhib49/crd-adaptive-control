"""
Integration tests for analysis modules.

These tests actually run the analysis functions to boost coverage.
"""

import pytest
import numpy as np
import pandas as pd
from pathlib import Path
from consolidation_sim.core.materials import SoilParameters
from consolidation_sim.core.model import CRDModel
from consolidation_sim.analysis.baseline import (
    run_static_baseline,
    run_baseline_sweep,
    analyze_baseline_results,
    plot_baseline_comparison,
    BaselineResult,
)
from consolidation_sim.analysis.convergence import (
    run_mesh_convergence_test,
    analyze_convergence_results,
    plot_convergence_curves,
    MeshConvergenceResult,
    create_convergence_summary,
)


# ============================================================
# Fixtures
# ============================================================

@pytest.fixture
def test_soil():
    """Quick test soil for fast simulations."""
    return SoilParameters.from_kPa(
        name='Test Clay',
        e0=1.5,
        sigma0_kPa=20.0,
        k0=5.0e-9,  # Higher permeability = faster
        Cc=0.4,
        Ck=1.5,
        H0=0.02
    )


@pytest.fixture
def model_factory(test_soil):
    """Factory for creating fresh models."""
    return lambda: CRDModel(test_soil, I=51)  # Smaller mesh = faster


# ============================================================
# Baseline Analysis Tests
# ============================================================

class TestBaselineAnalysis:
    """Integration tests for baseline analysis."""
    
    def test_run_static_baseline_success(self, test_soil):
        """Should complete a single baseline simulation."""
        model = CRDModel(test_soil, I=51)
        
        result = run_static_baseline(
            model,
            v_static=1e-6,  # Very fast rate
            target_alpha=0.05,  # Lower target for speed
            max_steps=1500000,  # Enough steps now
            verbose=False
        )
        
        assert isinstance(result, BaselineResult)
        assert result.v_static == 1e-6
        assert result.is_success
        assert result.alpha_final >= 0.05
        assert result.duration_hours > 0
        assert result.n_steps > 0
        assert len(result.trajectory) > 0
    
    def test_run_static_baseline_timeout(self, test_soil):
        """Should handle timeout gracefully."""
        model = CRDModel(test_soil, I=51)
        
        result = run_static_baseline(
            model,
            v_static=1e-8,  # Very slow rate
            target_alpha=0.4,  # High target
            max_steps=1000,  # Too few steps
            verbose=False
        )
        
        assert isinstance(result, BaselineResult)
        assert not result.is_success
        assert "timeout" in result.error_message
    
    def test_run_baseline_sweep(self, model_factory, tmp_path):
        """Should run sweep across multiple rates."""
        v_values = [5e-7, 1e-6]  # Only fast rates
        
        results, summary = run_baseline_sweep(
            model_factory=model_factory,
            v_values=v_values,
            target_alpha=0.05,  # Very low target for speed
            save_dir=tmp_path,
            verbose=False
        )
        
        assert len(results) == 2
        assert len(summary) == 2
        assert isinstance(summary, pd.DataFrame)
        assert 'v_static' in summary.columns
        assert 'time_hours' in summary.columns
        
        # Check files saved
        assert (tmp_path / 'baseline_summary.csv').exists()
    
    def test_analyze_baseline_results(self, model_factory):
        """Should analyze baseline results."""
        # Run quick sweep
        v_values = [1e-6]  # Just one very fast rate
        results, summary = run_baseline_sweep(
            model_factory=model_factory,
            v_values=v_values,
            target_alpha=0.05,  # Low target
            verbose=False
        )
        
        # Analyze
        analysis = analyze_baseline_results(
            results=results,
            summary=summary,
            target_alpha=0.05,
            verbose=False
        )
        
        assert 'best_v' in analysis
        assert 'best_duration' in analysis
        assert 'n_successful' in analysis
        assert analysis['n_successful'] >= 1
    
    def test_plot_baseline_comparison(self, model_factory, tmp_path):
        """Should create baseline comparison plots."""
        # Run quick sweep
        v_values = [1e-6]  # Just one very fast rate
        results, summary = run_baseline_sweep(
            model_factory=model_factory,
            v_values=v_values,
            target_alpha=0.05,  # Low target
            verbose=False
        )
        
        # Plot (save to temp file to test without showing)
        save_path = tmp_path / 'baseline_plot.png'
        plot_baseline_comparison(
            results=results,
            save_path=save_path
        )
        
        # Check file created
        assert save_path.exists()


# ============================================================
# Mesh Convergence Tests
# ============================================================

class TestMeshConvergence:
    """Integration tests for mesh convergence."""
    
    def test_run_mesh_convergence_test(self, test_soil, tmp_path):
        """Should run mesh convergence study."""
        model_factory = lambda I: CRDModel(test_soil, I=I)
        
        results, summary = run_mesh_convergence_test(
            model_factory=model_factory,
            I_values=[21, 51],  # Small meshes for speed
            v_test=5e-7,  # Fast rate
            target_alpha=0.1,  # Low target
            save_dir=tmp_path,
            verbose=False
        )
        
        assert len(results) == 2
        assert len(summary) == 2
        assert isinstance(summary, pd.DataFrame)
        assert 'I_nodes' in summary.columns
        assert 'compute_time_s' in summary.columns
        
        # Check files saved
        assert (tmp_path / 'mesh_convergence.csv').exists()
    
    def test_create_convergence_summary(self, test_soil):
        """Should create summary from results."""
        # Create mock results
        results = [
            MeshConvergenceResult(
                I_nodes=51,
                compute_time_s=1.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=15.0,
                max_Ru_pct=20.0,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
            MeshConvergenceResult(
                I_nodes=101,
                compute_time_s=2.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=14.8,
                max_Ru_pct=19.5,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
        ]
        
        summary = create_convergence_summary(results)
        
        assert len(summary) == 2
        assert 'I_nodes' in summary.columns
        assert summary['I_nodes'].tolist() == [51, 101]
    
    def test_analyze_convergence_results(self, test_soil):
        """Should analyze convergence behavior."""
        # Create mock results with converged solution
        results = [
            MeshConvergenceResult(
                I_nodes=51,
                compute_time_s=1.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=15.0,
                max_Ru_pct=20.0,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
            MeshConvergenceResult(
                I_nodes=101,
                compute_time_s=2.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=15.0,  # Same as 51 = converged
                max_Ru_pct=20.0,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
        ]
        
        summary = create_convergence_summary(results)
        
        analysis = analyze_convergence_results(
            results=results,
            summary=summary,
            convergence_threshold=0.01,
            verbose=False
        )
        
        assert 'recommended_mesh' in analysis
        assert 'is_converged' in analysis
        assert 'stable_meshes' in analysis
        assert len(analysis['stable_meshes']) == 2
    
    def test_analyze_convergence_with_unstable_mesh(self, test_soil):
        """Should handle unstable meshes."""
        results = [
            MeshConvergenceResult(
                I_nodes=51,
                compute_time_s=1.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=15.0,
                max_Ru_pct=20.0,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
            MeshConvergenceResult(
                I_nodes=201,
                compute_time_s=10.0,
                final_epsilon_Na=0.05,  # Didn't converge
                final_Ru_pct=50.0,  # Unstable
                max_Ru_pct=80.0,
                trajectory=pd.DataFrame({'step': [1], 'alpha': [0.05]}),
                is_stable=False  # Unstable!
            ),
        ]
        
        summary = create_convergence_summary(results)
        
        analysis = analyze_convergence_results(
            results=results,
            summary=summary,
            verbose=False
        )
        
        assert len(analysis['stable_meshes']) == 1
        assert len(analysis['unstable_meshes']) == 1
        assert 201 in analysis['unstable_meshes']
    
    def test_plot_convergence_curves(self, test_soil, tmp_path):
        """Should create convergence plots."""
        # Run quick convergence test
        model_factory = lambda I: CRDModel(test_soil, I=I)
        
        results, summary = run_mesh_convergence_test(
            model_factory=model_factory,
            I_values=[21, 51],
            v_test=5e-7,
            target_alpha=0.1,
            verbose=False
        )
        
        # Plot (save to temp file)
        save_path = tmp_path / 'convergence_plot.png'
        plot_convergence_curves(
            results=results,
            summary=summary,
            save_path=save_path
        )
        
        # Check file created
        assert save_path.exists()


# ============================================================
# Edge Cases and Error Handling
# ============================================================

class TestAnalysisEdgeCases:
    """Test edge cases and error handling."""
    
    def test_baseline_with_no_successful_runs(self, test_soil):
        """Should handle case where run fails."""
        model = CRDModel(test_soil, I=51)
        
        # This will timeout
        result = run_static_baseline(
            model,
            v_static=1e-8,  # Very slow rate
            target_alpha=0.4,  # High target
            max_steps=1000,  # Too few steps - will fail
            verbose=False
        )
        
        # Should fail
        assert not result.is_success
        assert "timeout" in result.error_message
    
    def test_convergence_with_insufficient_meshes(self):
        """Should handle case with too few meshes."""
        # Only one mesh
        results = [
            MeshConvergenceResult(
                I_nodes=51,
                compute_time_s=1.0,
                final_epsilon_Na=0.1,
                final_Ru_pct=15.0,
                max_Ru_pct=20.0,
                trajectory=pd.DataFrame({'step': [1, 2], 'alpha': [0.05, 0.1]}),
                is_stable=True
            ),
        ]
        
        summary = create_convergence_summary(results)
        
        analysis = analyze_convergence_results(
            results=results,
            summary=summary,
            verbose=False
        )
        
        # Should recognize insufficient data
        # With only 1 mesh, can't determine convergence
        assert analysis['n_stable'] == 1
        assert not analysis['is_converged']  # Can't determine convergence