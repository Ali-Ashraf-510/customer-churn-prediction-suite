
# config_manager.py
import logging
import json
import yaml
from pathlib import Path
from typing import Dict, Any, Optional
from dataclasses import dataclass, asdict

logger = logging.getLogger(__name__)

@dataclass
class ModelConfig:
    """Configuration for model training."""
    task_type: str = 'classification'
    test_size: float = 0.2
    random_state: int = 42
    cv_folds: int = 5
    use_smote: bool = True
    hyperparameter_tuning: bool = True
    n_iter: int = 50

@dataclass
class PreprocessingConfig:
    """Configuration for data preprocessing."""
    outlier_method: str = 'iqr'
    outlier_factor: float = 1.5
    scaling_method: str = 'standard'
    skew_threshold: float = 0.5
    missing_strategy_num: str = 'median'
    missing_strategy_cat: str = 'most_frequent'

@dataclass
class VisualizationConfig:
    """Configuration for visualization."""
    figsize: tuple = (12, 6)
    style: str = 'whitegrid'
    palette: str = 'muted'
    save_plots: bool = True
    plot_format: str = 'png'
    dpi: int = 300

@dataclass
class ProjectConfig:
    """Main project configuration."""
    project_name: str = 'Customer Churn Prediction'
    data_path: str = 'data/dataset.csv'
    results_dir: str = 'results'
    models_dir: str = 'models'
    logs_dir: str = 'logs'
    target_column: str = 'Exited'
    drop_columns: list = None
    
    def __post_init__(self):
        if self.drop_columns is None:
            self.drop_columns = ['RowNumber', 'Surname', 'CustomerId']

class ConfigManager:
    """
    Centralized configuration management for the ML project.
    """
    
    def __init__(self, config_path: Optional[str] = None):
        """
        Initialize configuration manager.
        
        Args:
            config_path: Path to configuration file
        """
        self.config_path = Path(config_path) if config_path else Path("config.yaml")
        self.project_config = ProjectConfig()
        self.model_config = ModelConfig()
        self.preprocessing_config = PreprocessingConfig()
        self.visualization_config = VisualizationConfig()
        
        # Load configuration if file exists
        if self.config_path.exists():
            self.load_config()
        else:
            logger.info("No configuration file found. Using default settings.")
            self.save_config()  # Save default configuration
        
        # Create necessary directories
        self._create_directories()
        
        logger.info(f"ConfigManager initialized with config: {self.config_path}")
    
    def load_config(self):
        """Load configuration from file."""
        try:
            if self.config_path.suffix.lower() == '.json':
                with open(self.config_path, 'r') as f:
                    config_data = json.load(f)
            else:  # yaml
                with open(self.config_path, 'r') as f:
                    config_data = yaml.safe_load(f)
            
            # Update configurations
            if 'project' in config_data:
                self.project_config = ProjectConfig(**config_data['project'])
            if 'model' in config_data:
                self.model_config = ModelConfig(**config_data['model'])
            if 'preprocessing' in config_data:
                self.preprocessing_config = PreprocessingConfig(**config_data['preprocessing'])
            if 'visualization' in config_data:
                self.visualization_config = VisualizationConfig(**config_data['visualization'])
            
            logger.info(f"Configuration loaded from {self.config_path}")
            
        except Exception as e:
            logger.error(f"Error loading configuration: {str(e)}")
            logger.info("Using default configuration")
    
    def save_config(self):
        """Save current configuration to file."""
        try:
            config_data = {
                'project': asdict(self.project_config),
                'model': asdict(self.model_config),
                'preprocessing': asdict(self.preprocessing_config),
                'visualization': asdict(self.visualization_config)
            }
            
            if self.config_path.suffix.lower() == '.json':
                with open(self.config_path, 'w') as f:
                    json.dump(config_data, f, indent=2)
            else:  # yaml
                with open(self.config_path, 'w') as f:
                    yaml.dump(config_data, f, default_flow_style=False, indent=2)
            
            logger.info(f"Configuration saved to {self.config_path}")
            
        except Exception as e:
            logger.error(f"Error saving configuration: {str(e)}")
    
    def _create_directories(self):
        """Create necessary project directories."""
        directories = [
            self.project_config.results_dir,
            self.project_config.models_dir,
            self.project_config.logs_dir
        ]
        
        for dir_path in directories:
            Path(dir_path).mkdir(exist_ok=True)
        
        logger.info("Project directories created/verified")
    
    def get_config_summary(self) -> Dict[str, Any]:
        """Get a summary of current configuration."""
        return {
            'project': asdict(self.project_config),
            'model': asdict(self.model_config),
            'preprocessing': asdict(self.preprocessing_config),
            'visualization': asdict(self.visualization_config)
        }
    
    def update_config(self, section: str, **kwargs):
        """
        Update configuration parameters.
        
        Args:
            section: Configuration section ('project', 'model', 'preprocessing', 'visualization')
            **kwargs: Parameters to update
        """
        try:
            if section == 'project':
                for key, value in kwargs.items():
                    if hasattr(self.project_config, key):
                        setattr(self.project_config, key, value)
            elif section == 'model':
                for key, value in kwargs.items():
                    if hasattr(self.model_config, key):
                        setattr(self.model_config, key, value)
            elif section == 'preprocessing':
                for key, value in kwargs.items():
                    if hasattr(self.preprocessing_config, key):
                        setattr(self.preprocessing_config, key, value)
            elif section == 'visualization':
                for key, value in kwargs.items():
                    if hasattr(self.visualization_config, key):
                        setattr(self.visualization_config, key, value)
            else:
                raise ValueError(f"Unknown configuration section: {section}")
            
            logger.info(f"Configuration updated for section: {section}")
            
        except Exception as e:
            logger.error(f"Error updating configuration: {str(e)}")
    
    def setup_logging(self):
        """Setup logging configuration."""
        log_dir = Path(self.project_config.logs_dir)
        log_dir.mkdir(exist_ok=True)
        
        log_file = log_dir / f"{self.project_config.project_name.replace(' ', '_').lower()}.log"
        
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(name)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(log_file),
                logging.StreamHandler()
            ]
        )
        
        logger.info(f"Logging setup completed. Log file: {log_file}")
