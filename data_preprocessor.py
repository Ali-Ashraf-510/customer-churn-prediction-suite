# data_preprocessor.py
import logging
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler, RobustScaler
from typing import List, Literal

logger = logging.getLogger(__name__)

class DataPreprocessor:
    """
    Enhanced preprocessing class with better error handling and flexibility.
    """
    def __init__(self, dataframe: pd.DataFrame, target_column: str, test_size: float = 0.2):
        """
        Initialize with validation and logging.
        
        Args:
            dataframe: Input pandas DataFrame
            target_column: Name of the target variable column
            test_size: Proportion for test set (not used in preprocessing but kept for compatibility)
        """
        if dataframe.empty:
            raise ValueError("DataFrame cannot be empty")
        if target_column not in dataframe.columns:
            raise ValueError(f"Target column '{target_column}' not found")
            
        self.df = dataframe.copy()
        self.target_column = target_column
        self.test_size = test_size
        self.preprocessing_steps = []
        
        logger.info(f"DataPreprocessor initialized. Shape: {self.df.shape}")
        logger.info(f"Target column: {target_column}")

    def _get_feature_columns(self, dtype) -> List[str]:
        """Enhanced helper with better type handling."""
        try:
            cols = self.df.select_dtypes(include=dtype).columns.tolist()
            if self.target_column in cols:
                cols.remove(self.target_column)
            return cols
        except Exception as e:
            logger.error(f"Error getting feature columns: {str(e)}")
            return []

    def remove_duplicates(self):
        """Enhanced duplicate removal with logging."""
        initial_rows = len(self.df)
        self.df.drop_duplicates(inplace=True)
        removed = initial_rows - len(self.df)
        
        if removed > 0:
            logger.info(f"Removed {removed} duplicate rows")
            self.preprocessing_steps.append(f"Removed {removed} duplicates")
        else:
            logger.info("No duplicate rows found")
            
        return self

    def handle_missing_values(self, num_strategy: Literal['median', 'mean'] = 'median', 
                            cat_strategy: str = 'most_frequent'):
        """Enhanced missing value handling with detailed logging."""
        num_cols = self._get_feature_columns(np.number)
        cat_cols = self._get_feature_columns(['object', 'category'])
        
        missing_info = []
        
        for col in num_cols:
            missing_count = self.df[col].isnull().sum()
            if missing_count > 0:
                filler = self.df[col].median() if num_strategy == 'median' else self.df[col].mean()
                self.df[col].fillna(filler, inplace=True)
                missing_info.append(f"{col}: {missing_count} values filled with {num_strategy}")
                
        for col in cat_cols:
            missing_count = self.df[col].isnull().sum()
            if missing_count > 0:
                filler = self.df[col].mode()[0] if not self.df[col].mode().empty else 'Unknown'
                self.df[col].fillna(filler, inplace=True)
                missing_info.append(f"{col}: {missing_count} values filled with mode")
        
        if missing_info:
            logger.info("Missing values handled: " + "; ".join(missing_info))
            self.preprocessing_steps.extend(missing_info)
        else:
            logger.info("No missing values found in features")
            
        return self

    def handle_outliers(self, method: Literal['iqr', 'zscore'] = 'iqr', factor: float = 1.5):
        """Enhanced outlier handling with multiple methods."""
        num_cols = self._get_feature_columns(np.number)
        outlier_info = []
        
        for col in num_cols:
            if method == 'iqr':
                Q1, Q3 = self.df[col].quantile(0.25), self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower, upper = Q1 - factor * IQR, Q3 + factor * IQR
            elif method == 'zscore':
                mean, std = self.df[col].mean(), self.df[col].std()
                lower, upper = mean - factor * std, mean + factor * std
            
            outliers_count = ((self.df[col] < lower) | (self.df[col] > upper)).sum()
            if outliers_count > 0:
                self.df[col] = self.df[col].clip(lower=lower, upper=upper)
                outlier_info.append(f"{col}: {outliers_count} outliers clipped")
        
        if outlier_info:
            logger.info("Outliers handled: " + "; ".join(outlier_info))
            self.preprocessing_steps.extend(outlier_info)
        
        return self

    def encode_categorical_columns(self):
        """Encode categorical columns using one-hot encoding."""
        cat_cols = self._get_feature_columns(['object', 'category'])
        if cat_cols:
            self.df = pd.get_dummies(self.df, columns=cat_cols, drop_first=True)
            logger.info(f"Encoded {len(cat_cols)} categorical features")
            self.preprocessing_steps.append(f"Encoded {len(cat_cols)} categorical columns")
        return self

    def correct_skewness(self, skew_threshold: float = 0.5):
        """Correct skewness using log transformation."""
        num_cols = self._get_feature_columns(np.number)
        skewed_cols = self.df[num_cols].skew()[abs(self.df[num_cols].skew()) > skew_threshold].index
        
        for col in skewed_cols:
            self.df[col] = np.log1p(self.df[col])
            
        if not skewed_cols.empty:
            logger.info(f"Corrected skewness for: {skewed_cols.tolist()}")
            self.preprocessing_steps.append(f"Corrected skewness for {len(skewed_cols)} columns")
        return self

    def scale_features(self, method: Literal['standard', 'robust'] = 'standard'):
        """Enhanced scaling with multiple methods."""
        num_cols = self._get_feature_columns(np.number)
        
        if not num_cols:
            logger.info("No numerical features to scale")
            return self
            
        if method == 'standard':
            scaler = StandardScaler()
        elif method == 'robust':
            scaler = RobustScaler()
        else:
            raise ValueError("method must be 'standard' or 'robust'")
            
        self.df[num_cols] = scaler.fit_transform(self.df[num_cols])
        logger.info(f"Scaled {len(num_cols)} numerical features using {method} scaler")
        self.preprocessing_steps.append(f"Scaled features using {method} scaling")
        
        return self

    def run_pipeline(self, outlier_method: Literal['iqr', 'zscore'] = 'iqr', 
                    scaling_method: Literal['standard', 'robust'] = 'standard'):
        """Enhanced pipeline with configurable methods."""
        try:
            self.remove_duplicates()
            self.handle_missing_values()
            self.handle_outliers(method=outlier_method)
            self.encode_categorical_columns()
            self.correct_skewness()
            self.scale_features(method=scaling_method)
            
            logger.info(f"Preprocessing pipeline completed. Final shape: {self.df.shape}")
            self.get_preprocessing_summary()
            
            return self.df
            
        except Exception as e:
            logger.error(f"Error in preprocessing pipeline: {str(e)}")
            raise

    def get_preprocessing_summary(self) -> List[str]:
        """Get summary of all preprocessing steps."""
        logger.info("Preprocessing Summary:")
        for i, step in enumerate(self.preprocessing_steps, 1):
            logger.info(f"{i}. {step}")
        return self.preprocessing_steps

