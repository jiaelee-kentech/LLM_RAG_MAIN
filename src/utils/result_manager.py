"""
result_manager.py

Manages experiment results with timestamped directories and organized structure.
"""

import os
import json
import shutil
from datetime import datetime
from typing import Dict, Any, Optional, List
import pandas as pd


class ResultManager:
    """Manages experiment results with timestamped directories."""
    
    def __init__(self, base_dir: str = "experiments"):
        """
        Initialize ResultManager.
        
        Args:
            base_dir: Base directory for all experiments
        """
        self.base_dir = base_dir
        self.current_experiment_dir = None
        os.makedirs(base_dir, exist_ok=True)
    
    def create_experiment_dir(self, experiment_name: str, description: str = "") -> str:
        """
        Create a timestamped directory for the current experiment.
        
        Args:
            experiment_name: Name of the experiment
            description: Optional description
            
        Returns:
            Path to the created directory
        """
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        dir_name = f"{timestamp}_{experiment_name}"
        experiment_path = os.path.join(self.base_dir, dir_name)
        
        os.makedirs(experiment_path, exist_ok=True)
        os.makedirs(os.path.join(experiment_path, "logs"), exist_ok=True)
        os.makedirs(os.path.join(experiment_path, "visualizations"), exist_ok=True)
        os.makedirs(os.path.join(experiment_path, "models"), exist_ok=True)
        os.makedirs(os.path.join(experiment_path, "data"), exist_ok=True)
        
        # Save experiment metadata
        metadata = {
            "experiment_name": experiment_name,
            "timestamp": timestamp,
            "description": description,
            "created_at": datetime.now().isoformat()
        }
        
        with open(os.path.join(experiment_path, "metadata.json"), 'w') as f:
            json.dump(metadata, f, indent=2)
        
        self.current_experiment_dir = experiment_path
        return experiment_path
    
    def save_results(self, results: Dict[str, Any], filename: str = "results.json"):
        """
        Save experiment results to the current experiment directory.
        
        Args:
            results: Dictionary containing results
            filename: Name of the results file
        """
        if not self.current_experiment_dir:
            raise ValueError("No experiment directory created. Call create_experiment_dir first.")
        
        filepath = os.path.join(self.current_experiment_dir, filename)
        
        # Add timestamp to results
        results["saved_at"] = datetime.now().isoformat()
        
        with open(filepath, 'w') as f:
            json.dump(results, f, indent=2)
    
    def save_dataframe(self, df: pd.DataFrame, filename: str):
        """
        Save a pandas DataFrame to the data directory.
        
        Args:
            df: DataFrame to save
            filename: Name of the file (without extension)
        """
        if not self.current_experiment_dir:
            raise ValueError("No experiment directory created. Call create_experiment_dir first.")
        
        data_path = os.path.join(self.current_experiment_dir, "data")
        
        # Save as both CSV and parquet for flexibility
        df.to_csv(os.path.join(data_path, f"{filename}.csv"), index=False)
        df.to_parquet(os.path.join(data_path, f"{filename}.parquet"), index=False)
    
    def save_figure(self, fig, filename: str):
        """
        Save a matplotlib figure to the visualizations directory.
        
        Args:
            fig: Matplotlib figure object
            filename: Name of the file (without extension)
        """
        if not self.current_experiment_dir:
            raise ValueError("No experiment directory created. Call create_experiment_dir first.")
        
        viz_path = os.path.join(self.current_experiment_dir, "visualizations")
        filepath = os.path.join(viz_path, f"{filename}.png")
        
        fig.savefig(filepath, dpi=300, bbox_inches='tight')
        
        # Also save as PDF for publication
        filepath_pdf = os.path.join(viz_path, f"{filename}.pdf")
        fig.savefig(filepath_pdf, bbox_inches='tight')
    
    def save_model_artifact(self, artifact, filename: str):
        """
        Save a model artifact (weights, index, etc.) to the models directory.
        
        Args:
            artifact: Model artifact to save
            filename: Name of the file
        """
        if not self.current_experiment_dir:
            raise ValueError("No experiment directory created. Call create_experiment_dir first.")
        
        model_path = os.path.join(self.current_experiment_dir, "models")
        filepath = os.path.join(model_path, filename)
        
        # Handle different types of artifacts
        if hasattr(artifact, 'save'):
            artifact.save(filepath)
        elif hasattr(artifact, 'to_pickle'):
            artifact.to_pickle(filepath)
        else:
            import pickle
            with open(filepath, 'wb') as f:
                pickle.dump(artifact, f)
    
    def create_summary_report(self, results: Dict[str, Any], template: Optional[str] = None):
        """
        Create a markdown summary report.
        
        Args:
            results: Results dictionary
            template: Optional template string
        """
        if not self.current_experiment_dir:
            raise ValueError("No experiment directory created. Call create_experiment_dir first.")
        
        report_path = os.path.join(self.current_experiment_dir, "report.md")
        
        if template:
            report_content = template.format(**results)
        else:
            # Default template
            report_content = f"""# Experiment Report

## Metadata
- **Experiment**: {results.get('experiment_name', 'Unknown')}
- **Date**: {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}
- **Description**: {results.get('description', 'N/A')}

## Results Summary
{self._format_results_summary(results)}

## Detailed Results
{json.dumps(results, indent=2)}
"""
        
        with open(report_path, 'w') as f:
            f.write(report_content)
    
    def _format_results_summary(self, results: Dict[str, Any]) -> str:
        """Format results for the summary section."""
        summary_lines = []
        
        # Extract key metrics
        if 'metrics' in results:
            summary_lines.append("### Metrics")
            for metric, value in results['metrics'].items():
                if isinstance(value, float):
                    summary_lines.append(f"- **{metric}**: {value:.4f}")
                else:
                    summary_lines.append(f"- **{metric}**: {value}")
        
        return "\n".join(summary_lines)
    
    def get_latest_experiment(self) -> Optional[str]:
        """Get the path to the latest experiment directory."""
        experiments = sorted([d for d in os.listdir(self.base_dir) 
                            if os.path.isdir(os.path.join(self.base_dir, d))])
        
        if experiments:
            return os.path.join(self.base_dir, experiments[-1])
        return None
    
    def list_experiments(self) -> List[Dict[str, Any]]:
        """List all experiments with their metadata."""
        experiments = []
        
        for exp_dir in sorted(os.listdir(self.base_dir)):
            exp_path = os.path.join(self.base_dir, exp_dir)
            if os.path.isdir(exp_path):
                metadata_path = os.path.join(exp_path, "metadata.json")
                if os.path.exists(metadata_path):
                    with open(metadata_path, 'r') as f:
                        metadata = json.load(f)
                        metadata['path'] = exp_path
                        experiments.append(metadata)
        
        return experiments
    
    def cleanup_old_experiments(self, keep_latest: int = 10):
        """
        Remove old experiment directories, keeping only the latest N.
        
        Args:
            keep_latest: Number of latest experiments to keep
        """
        experiments = sorted([d for d in os.listdir(self.base_dir) 
                            if os.path.isdir(os.path.join(self.base_dir, d))])
        
        if len(experiments) > keep_latest:
            to_remove = experiments[:-keep_latest]
            for exp_dir in to_remove:
                exp_path = os.path.join(self.base_dir, exp_dir)
                print(f"Removing old experiment: {exp_dir}")
                shutil.rmtree(exp_path) 