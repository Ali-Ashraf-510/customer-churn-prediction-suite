# model_evaluator.py
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Any
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    confusion_matrix, classification_report, roc_curve, auc,
    precision_recall_curve, roc_auc_score
)
import joblib

logger = logging.getLogger(__name__)

class ModelEvaluator:
    """
    Comprehensive model evaluation class with advanced metrics and visualizations.
    """
    
    def __init__(self, save_dir: str = "evaluation_results"):
        """
        Initialize the evaluator.
        
        Args:
            save_dir: Directory to save evaluation results
        """
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        logger.info(f"ModelEvaluator initialized. Results will be saved to: {self.save_dir}")
    
    def evaluate_classification_model(self, model, X_test, y_test, 
                                    model_name: str = "Model") -> Dict[str, float]:
        """
        Comprehensive evaluation for classification models.
        
        Args:
            model: Trained model
            X_test: Test features
            y_test: Test targets
            model_name: Name of the model
            
        Returns:
            Dictionary of evaluation metrics
        """
        logger.info(f"Evaluating classification model: {model_name}")
        
        # Predictions
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Calculate metrics
        metrics = {
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred, average='weighted'),
            'recall': recall_score(y_test, y_pred, average='weighted'),
            'f1_score': f1_score(y_test, y_pred, average='weighted'),
        }
        
        if y_prob is not None:
            metrics['roc_auc'] = roc_auc_score(y_test, y_prob)
        
        logger.info(f"Evaluation completed for {model_name}")
        return metrics
    
    def plot_confusion_matrix(self, y_true, y_pred, model_name: str = "Model",
                            save_plot: bool = True):
        """
        Plot and save confusion matrix.
        """
        logger.info(f"Plotting confusion matrix for {model_name}")
        
        cm = confusion_matrix(y_true, y_pred)
        
        plt.figure(figsize=(8, 6))
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=['Not Churned', 'Churned'],
                   yticklabels=['Not Churned', 'Churned'])
        plt.title(f'Confusion Matrix - {model_name}', fontsize=14, weight='bold')
        plt.xlabel('Predicted', fontsize=12)
        plt.ylabel('Actual', fontsize=12)
        
        if save_plot:
            plot_path = self.save_dir / f"confusion_matrix_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Confusion matrix saved to: {plot_path}")
        
        plt.show()
    
    def plot_roc_curve(self, y_true, y_prob, model_name: str = "Model",
                      save_plot: bool = True):
        """
        Plot ROC curve.
        """
        if y_prob is None:
            logger.warning(f"No probabilities available for {model_name}. Skipping ROC curve.")
            return
        
        logger.info(f"Plotting ROC curve for {model_name}")
        
        fpr, tpr, _ = roc_curve(y_true, y_prob)
        roc_auc = auc(fpr, tpr)
        
        plt.figure(figsize=(8, 6))
        plt.plot(fpr, tpr, color='darkorange', lw=2, 
                label=f'ROC curve (AUC = {roc_auc:.3f})')
        plt.plot([0, 1], [0, 1], color='navy', lw=2, linestyle='--')
        plt.xlim([0.0, 1.0])
        plt.ylim([0.0, 1.05])
        plt.xlabel('False Positive Rate', fontsize=12)
        plt.ylabel('True Positive Rate', fontsize=12)
        plt.title(f'ROC Curve - {model_name}', fontsize=14, weight='bold')
        plt.legend(loc="lower right")
        plt.grid(True, alpha=0.3)
        
        if save_plot:
            plot_path = self.save_dir / f"roc_curve_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"ROC curve saved to: {plot_path}")
        
        plt.show()
    
    def plot_feature_importance(self, model, feature_names: List[str], 
                              model_name: str = "Model", top_n: int = 15,
                              save_plot: bool = True):
        """
        Plot feature importance for tree-based models.
        """
        if not hasattr(model, 'feature_importances_'):
            logger.warning(f"Model {model_name} doesn't have feature_importances_")
            return
        
        logger.info(f"Plotting feature importance for {model_name}")
        
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'importance': model.feature_importances_
        }).sort_values('importance', ascending=False).head(top_n)
        
        plt.figure(figsize=(10, 8))
        sns.barplot(data=importance_df, x='importance', y='feature', palette='viridis')
        plt.title(f'Top {top_n} Feature Importance - {model_name}', 
                 fontsize=14, weight='bold')
        plt.xlabel('Importance', fontsize=12)
        plt.ylabel('Features', fontsize=12)
        
        if save_plot:
            plot_path = self.save_dir / f"feature_importance_{model_name.replace(' ', '_').lower()}.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Feature importance plot saved to: {plot_path}")
        
        plt.show()
        
        return importance_df
    
    def compare_models(self, models_metrics: Dict[str, Dict[str, float]], 
                      save_plot: bool = True) -> pd.DataFrame:
        """
        Compare multiple models using their metrics.
        
        Args:
            models_metrics: Dictionary with model names as keys and metrics as values
            
        Returns:
            Comparison DataFrame
        """
        logger.info("Comparing multiple models...")
        
        comparison_df = pd.DataFrame(models_metrics).T
        comparison_df = comparison_df.round(4)
        
        # Plot comparison
        fig, axes = plt.subplots(2, 2, figsize=(15, 10))
        fig.suptitle('Model Performance Comparison', fontsize=16, weight='bold')
        
        metrics_to_plot = ['accuracy', 'precision', 'recall', 'f1_score']
        
        for i, metric in enumerate(metrics_to_plot):
            if metric in comparison_df.columns:
                ax = axes[i//2, i%2]
                comparison_df[metric].plot(kind='bar', ax=ax, color='skyblue')
                ax.set_title(f'{metric.replace("_", " ").title()}', fontsize=12)
                ax.set_ylabel('Score', fontsize=10)
                ax.tick_params(axis='x', rotation=45)
                ax.grid(True, alpha=0.3)
        
        plt.tight_layout()
        
        if save_plot:
            plot_path = self.save_dir / "models_comparison.png"
            plt.savefig(plot_path, dpi=300, bbox_inches='tight')
            logger.info(f"Models comparison plot saved to: {plot_path}")
        
        plt.show()
        
        return comparison_df
    
    def generate_evaluation_report(self, model, X_test, y_test, feature_names: List[str],
                                 model_name: str = "Model") -> Dict[str, Any]:
        """
        Generate a comprehensive evaluation report.
        """
        logger.info(f"Generating comprehensive evaluation report for {model_name}")
        
        # Basic evaluation
        metrics = self.evaluate_classification_model(model, X_test, y_test, model_name)
        
        # Predictions for visualizations
        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None
        
        # Generate plots
        self.plot_confusion_matrix(y_test, y_pred, model_name)
        if y_prob is not None:
            self.plot_roc_curve(y_test, y_prob, model_name)
        
        importance_df = self.plot_feature_importance(model, feature_names, model_name)
        
        # Classification report
        class_report = classification_report(y_test, y_pred, output_dict=True)
        
        report = {
            'model_name': model_name,
            'metrics': metrics,
            'classification_report': class_report,
            'feature_importance': importance_df.to_dict() if importance_df is not None else None
        }
        
        # Save report
        import json
        report_path = self.save_dir / f"evaluation_report_{model_name.replace(' ', '_').lower()}.json"
        
        # Convert numpy types to native Python types for JSON serialization
        json_report = self._convert_for_json(report)
        
        with open(report_path, 'w') as f:
            json.dump(json_report, f, indent=2)
        
        logger.info(f"Evaluation report saved to: {report_path}")
        
        return report
    
    def _convert_for_json(self, obj):
        """Convert numpy types to Python native types for JSON serialization."""
        if isinstance(obj, dict):
            return {key: self._convert_for_json(value) for key, value in obj.items()}
        elif isinstance(obj, list):
            return [self._convert_for_json(item) for item in obj]
        elif isinstance(obj, np.integer):
            return int(obj)
        elif isinstance(obj, np.floating):
            return float(obj)
        elif isinstance(obj, np.ndarray):
            return obj.tolist()
        else:
            return obj

