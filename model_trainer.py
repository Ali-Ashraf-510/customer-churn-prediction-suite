# model_trainer.py
import logging
import joblib
import pandas as pd
import numpy as np
from pathlib import Path
from typing import Dict, Any, Optional, Union, Tuple, Literal

from sklearn.model_selection import train_test_split, cross_val_score, RandomizedSearchCV
from sklearn.linear_model import LogisticRegression, LinearRegression
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import accuracy_score, classification_report, roc_auc_score, r2_score, mean_squared_error
from xgboost import XGBClassifier, XGBRegressor
from imblearn.over_sampling import SMOTE

logger = logging.getLogger(__name__)

class ModelTrainer:
    """
    Enhanced ML model trainer with comprehensive error handling, logging,
    and support for both classification and regression tasks.
    """
    
    def __init__(self, X: pd.DataFrame, y: pd.Series, 
                 task_type: Literal['classification', 'regression'] = 'classification', 
                 test_size: float = 0.2, random_state: int = 42, 
                 model_save_dir: str = "models"):
        """
        Initialize the ModelTrainer with improved validation and logging.
        
        Args:
            X: Feature matrix
            y: Target variable
            task_type: 'classification' or 'regression'
            test_size: Proportion of test set
            random_state: Random seed for reproducibility
            model_save_dir: Directory to save trained models
        """
        # Validation
        if task_type not in ['classification', 'regression']:
            raise ValueError("task_type must be 'classification' or 'regression'")
        
        if not 0 < test_size < 1:
            raise ValueError("test_size must be between 0 and 1")
            
        self.X = X
        self.y = y
        self.task_type = task_type
        self.random_state = random_state
        self.model_save_dir = Path(model_save_dir)
        self.model_save_dir.mkdir(exist_ok=True)
        
        # Initialize models and parameter grids
        self.models = self._get_models()
        self.param_grids = self._get_param_grids()
        self.trained_models = {}
        
        # Split data with proper stratification
        stratify = y if task_type == 'classification' else None
        self.X_train, self.X_test, self.y_train, self.y_test = train_test_split(
            self.X, self.y, test_size=test_size, random_state=random_state, 
            stratify=stratify
        )
        
        logger.info(f"ModelTrainer initialized for {task_type}")
        logger.info(f"Train shape: {self.X_train.shape}, Test shape: {self.X_test.shape}")

    def _get_models(self) -> Dict[str, Any]:
        """Get models based on task type with better configurations."""
        if self.task_type == 'classification':
            return {
                'Logistic Regression': LogisticRegression(
                    max_iter=1000, random_state=self.random_state, class_weight='balanced'
                ),
                'Random Forest': RandomForestClassifier(
                    random_state=self.random_state, class_weight='balanced'
                ),
                'XGBoost': XGBClassifier(
                    use_label_encoder=False, eval_metric='logloss', 
                    random_state=self.random_state
                )
            }
        else:  # regression
            return {
                'Linear Regression': LinearRegression(),
                'Random Forest': RandomForestRegressor(random_state=self.random_state),
                'XGBoost': XGBRegressor(random_state=self.random_state)
            }

    def _get_param_grids(self) -> Dict[str, Dict[str, Any]]:
        """Enhanced parameter grids with better ranges."""
        if self.task_type == 'classification':
            return {
                'Logistic Regression': {
                    'C': [0.001, 0.01, 0.1, 1, 10, 100],
                    'solver': ['liblinear', 'saga'],
                    'penalty': ['l1', 'l2']
                },
                'Random Forest': {
                    'n_estimators': [100, 200, 300, 500],
                    'max_depth': [10, 20, 30, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4],
                    'max_features': ['sqrt', 'log2', None]
                },
                'XGBoost': {
                    'n_estimators': [100, 200, 300],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 6, 10],
                    'subsample': [0.8, 0.9, 1.0],
                    'colsample_bytree': [0.8, 0.9, 1.0],
                    'reg_alpha': [0, 0.1, 1],
                    'reg_lambda': [1, 1.5, 2]
                }
            }
        else:  # regression
            return {
                'Linear Regression': {},
                'Random Forest': {
                    'n_estimators': [100, 200, 300],
                    'max_depth': [10, 20, None],
                    'min_samples_split': [2, 5, 10],
                    'min_samples_leaf': [1, 2, 4]
                },
                'XGBoost': {
                    'n_estimators': [100, 200, 300],
                    'learning_rate': [0.01, 0.1, 0.2],
                    'max_depth': [3, 6, 10],
                    'subsample': [0.8, 1.0],
                    'colsample_bytree': [0.8, 1.0]
                }
            }

    def _get_scoring_metric(self) -> str:
        """Get appropriate scoring metric based on task type."""
        if self.task_type == 'classification':
            n_classes = len(np.unique(self.y))
            return 'roc_auc' if n_classes == 2 else 'f1_macro'
        else:
            return 'neg_mean_squared_error'

    def _evaluate_model(self, model, X_test, y_test) -> Dict[str, float]:
        """Comprehensive model evaluation with multiple metrics."""
        predictions = model.predict(X_test)
        
        if self.task_type == 'classification':
            metrics = {
                'accuracy': accuracy_score(y_test, predictions),
                'f1_score': classification_report(y_test, predictions, output_dict=True)['macro avg']['f1-score']
            }
            
            if len(np.unique(y_test)) == 2:
                probabilities = model.predict_proba(X_test)[:, 1]
                metrics['roc_auc'] = roc_auc_score(y_test, probabilities)
                
        else:  # regression
            metrics = {
                'r2_score': r2_score(y_test, predictions),
                'rmse': np.sqrt(mean_squared_error(y_test, predictions)),
                'mae': np.mean(np.abs(y_test - predictions))
            }
            
        return metrics

    def run_experiment(self, use_smote: bool = False, cv_folds: int = 5) -> pd.DataFrame:
        """Enhanced baseline experiment with cross-validation."""
        logger.info(f"Running baseline experiment (SMOTE: {use_smote}, CV: {cv_folds})")
        
        X_train_to_use, y_train_to_use = self.X_train, self.y_train
        
        if use_smote and self.task_type == 'classification':
            logger.info("Applying SMOTE to training data...")
            smote = SMOTE(random_state=self.random_state)
            X_train_to_use, y_train_to_use = smote.fit_resample(self.X_train, self.y_train)
            logger.info(f"Training set shape after SMOTE: {X_train_to_use.shape}")
            
        results = []
        scoring_metric = self._get_scoring_metric()
        
        for name, model in self.models.items():
            try:
                cv_scores = cross_val_score(
                    model, X_train_to_use, y_train_to_use, 
                    cv=cv_folds, scoring=scoring_metric
                )
                
                model.fit(X_train_to_use, y_train_to_use)
                test_metrics = self._evaluate_model(model, self.X_test, self.y_test)
                
                self.trained_models[name] = model
                
                result = {
                    'Model': name,
                    'CV_Score_Mean': cv_scores.mean(),
                    'CV_Score_Std': cv_scores.std(),
                    **{f'Test_{k}': v for k, v in test_metrics.items()}
                }
                results.append(result)
                
                logger.info(f"{name} - CV Score: {cv_scores.mean():.4f} (±{cv_scores.std():.4f})")
                
            except Exception as e:
                logger.error(f"Error training {name}: {str(e)}")
                continue
        
        results_df = pd.DataFrame(results)
        if not results_df.empty:
            main_metric = 'CV_Score_Mean'
            ascending = False if self.task_type == 'classification' else True
            results_df = results_df.sort_values(by=main_metric, ascending=ascending)
            
        logger.info("Baseline experiment completed")
        return results_df

    def tune_model(self, model_name: str, n_iter: int = 50, cv: int = 5, 
                   use_smote: bool = False, save_model: bool = True) -> Tuple[Any, Dict[str, float]]:
        """Enhanced hyperparameter tuning."""
        if model_name not in self.models:
            raise ValueError(f"Model '{model_name}' not found. Available: {list(self.models.keys())}")
            
        logger.info(f"Tuning {model_name} (SMOTE: {use_smote}, iterations: {n_iter})")
        
        X_train_to_use, y_train_to_use = self.X_train, self.y_train
        
        if use_smote and self.task_type == 'classification':
            smote = SMOTE(random_state=self.random_state)
            X_train_to_use, y_train_to_use = smote.fit_resample(self.X_train, self.y_train)
            
        model = self.models[model_name]
        param_dist = self.param_grids[model_name]
        
        if not param_dist:
            logger.warning(f"No parameters to tune for {model_name}")
            model.fit(X_train_to_use, y_train_to_use)
            test_metrics = self._evaluate_model(model, self.X_test, self.y_test)
            return model, test_metrics
        
        try:
            random_search = RandomizedSearchCV(
                estimator=model, param_distributions=param_dist, n_iter=n_iter,
                cv=cv, verbose=1, random_state=self.random_state, n_jobs=-1,
                scoring=self._get_scoring_metric()
            )
            
            random_search.fit(X_train_to_use, y_train_to_use)
            
            best_model = random_search.best_estimator_
            test_metrics = self._evaluate_model(best_model, self.X_test, self.y_test)
            
            logger.info(f"Best parameters for {model_name}: {random_search.best_params_}")
            logger.info(f"Best CV score: {random_search.best_score_:.4f}")
            
            if save_model:
                model_path = self.model_save_dir / f"best_{model_name.replace(' ', '_').lower()}.joblib"
                joblib.dump(best_model, model_path)
                logger.info(f"Model saved to {model_path}")
            
            return best_model, test_metrics
            
        except Exception as e:
            logger.error(f"Error during hyperparameter tuning for {model_name}: {str(e)}")
            raise

    def load_model(self, model_path: Union[str, Path]) -> Any:
        """Load a previously saved model."""
        try:
            model = joblib.load(model_path)
            logger.info(f"Model loaded from {model_path}")
            return model
        except Exception as e:
            logger.error(f"Error loading model from {model_path}: {str(e)}")
            raise

    def compare_models(self, metric: Optional[str] = None) -> pd.DataFrame:
        """Compare all trained models using specified metric."""
        if not self.trained_models:
            raise ValueError("No models have been trained yet. Run run_experiment() first.")
            
        if metric is None:
            metric = 'roc_auc' if self.task_type == 'classification' else 'r2_score'
            
        results = []
        for name, model in self.trained_models.items():
            test_metrics = self._evaluate_model(model, self.X_test, self.y_test)
            if metric in test_metrics:
                results.append({'Model': name, metric: test_metrics[metric]})
                
        comparison_df = pd.DataFrame(results)
        if not comparison_df.empty:
            comparison_df = comparison_df.sort_values(by=metric, ascending=False)
            
        return comparison_df