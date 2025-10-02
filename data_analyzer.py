# data_analyzer.py
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path
from typing import Dict, List, Optional, Tuple
from scipy import stats
from scipy.stats import chi2_contingency

logger = logging.getLogger(__name__)

class DataAnalyzer:
    """
    Advanced data analysis class for comprehensive data insights.
    """
    
    def __init__(self, dataframe: pd.DataFrame, save_dir: str = "analysis_results"):
        """
        Initialize the analyzer.
        
        Args:
            dataframe: Input DataFrame
            save_dir: Directory to save analysis results
        """
        self.df = dataframe.copy()
        self.save_dir = Path(save_dir)
        self.save_dir.mkdir(exist_ok=True)
        logger.info(f"DataAnalyzer initialized with {self.df.shape[0]} rows and {self.df.shape[1]} columns")
    
    def analyze_missing_data(self) -> pd.DataFrame:
        """
        Comprehensive missing data analysis.
        """
        logger.info("Analyzing missing data patterns...")
        
        missing_stats = pd.DataFrame({
            'Column': self.df.columns,
            'Missing_Count': self.df.isnull().sum(),
            'Missing_Percentage': (self.df.isnull().sum() / len(self.df)) * 100,
            'Data_Type': self.df.dtypes
        })
        
        missing_stats = missing_stats[missing_stats['Missing_Count'] > 0].sort_values(
            'Missing_Percentage', ascending=False
        )
        
        if not missing_stats.empty:
            logger.warning(f"Found missing data in {len(missing_stats)} columns")
            
            # Visualize missing data
            plt.figure(figsize=(12, 6))
            sns.barplot(data=missing_stats, x='Missing_Percentage', y='Column', palette='Reds')
            plt.title('Missing Data Analysis', fontsize=14, weight='bold')
            plt.xlabel('Missing Percentage (%)', fontsize=12)
            plt.savefig(self.save_dir / "missing_data_analysis.png", dpi=300, bbox_inches='tight')
            plt.show()
        else:
            logger.info("No missing data found")
        
        return missing_stats
    
    def analyze_numerical_distributions(self, columns: Optional[List[str]] = None) -> Dict:
        """
        Analyze distributions of numerical columns.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        logger.info(f"Analyzing distributions for {len(columns)} numerical columns")
        
        analysis_results = {}
        
        for col in columns:
            if col in self.df.columns:
                stats_dict = {
                    'count': self.df[col].count(),
                    'mean': self.df[col].mean(),
                    'median': self.df[col].median(),
                    'std': self.df[col].std(),
                    'skewness': stats.skew(self.df[col].dropna()),
                    'kurtosis': stats.kurtosis(self.df[col].dropna()),
                    'min': self.df[col].min(),
                    'max': self.df[col].max(),
                    'q25': self.df[col].quantile(0.25),
                    'q75': self.df[col].quantile(0.75),
                    'outliers_count': self._count_outliers(self.df[col])
                }
                analysis_results[col] = stats_dict
        
        # Create summary DataFrame
        summary_df = pd.DataFrame(analysis_results).T
        summary_df.to_csv(self.save_dir / "numerical_distributions_summary.csv")
        
        return analysis_results
    
    def analyze_categorical_distributions(self, columns: Optional[List[str]] = None) -> Dict:
        """
        Analyze categorical columns distributions.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=['object', 'category']).columns.tolist()
        
        logger.info(f"Analyzing distributions for {len(columns)} categorical columns")
        
        analysis_results = {}
        
        for col in columns:
            if col in self.df.columns:
                value_counts = self.df[col].value_counts()
                stats_dict = {
                    'unique_count': self.df[col].nunique(),
                    'most_frequent': value_counts.index[0] if not value_counts.empty else None,
                    'most_frequent_count': value_counts.iloc[0] if not value_counts.empty else 0,
                    'least_frequent': value_counts.index[-1] if not value_counts.empty else None,
                    'least_frequent_count': value_counts.iloc[-1] if not value_counts.empty else 0,
                    'distribution': value_counts.to_dict()
                }
                analysis_results[col] = stats_dict
        
        return analysis_results
    
    def analyze_correlations(self, method: str = 'pearson', threshold: float = 0.5) -> pd.DataFrame:
        """
        Analyze correlations between numerical variables.
        """
        logger.info(f"Analyzing correlations using {method} method")
        
        numerical_cols = self.df.select_dtypes(include=[np.number]).columns
        corr_matrix = self.df[numerical_cols].corr(method=method)
        
        # Find high correlations
        high_corr_pairs = []
        for i in range(len(corr_matrix.columns)):
            for j in range(i+1, len(corr_matrix.columns)):
                corr_value = corr_matrix.iloc[i, j]
                if abs(corr_value) >= threshold:
                    high_corr_pairs.append({
                        'Variable_1': corr_matrix.columns[i],
                        'Variable_2': corr_matrix.columns[j],
                        'Correlation': corr_value
                    })
        
        high_corr_df = pd.DataFrame(high_corr_pairs)
        
        if not high_corr_df.empty:
            high_corr_df = high_corr_df.sort_values('Correlation', key=abs, ascending=False)
            logger.info(f"Found {len(high_corr_df)} high correlation pairs (>= {threshold})")
        
        return high_corr_df
    
    def test_independence(self, cat_col1: str, cat_col2: str, alpha: float = 0.05) -> Dict:
        """
        Test independence between two categorical variables using Chi-square test.
        """
        logger.info(f"Testing independence between {cat_col1} and {cat_col2}")
        
        contingency_table = pd.crosstab(self.df[cat_col1], self.df[cat_col2])
        chi2, p_value, dof, expected = chi2_contingency(contingency_table)
        
        result = {
            'chi2_statistic': chi2,
            'p_value': p_value,
            'degrees_of_freedom': dof,
            'is_independent': p_value > alpha,
            'significance_level': alpha
        }
        
        logger.info(f"Chi-square test result: p-value = {p_value:.6f}")
        
        return result
    
    def detect_anomalies(self, columns: Optional[List[str]] = None, 
                        method: str = 'iqr') -> pd.DataFrame:
        """
        Detect anomalies in numerical columns.
        """
        if columns is None:
            columns = self.df.select_dtypes(include=[np.number]).columns.tolist()
        
        logger.info(f"Detecting anomalies in {len(columns)} columns using {method} method")
        
        anomalies_summary = []
        
        for col in columns:
            if method == 'iqr':
                Q1 = self.df[col].quantile(0.25)
                Q3 = self.df[col].quantile(0.75)
                IQR = Q3 - Q1
                lower_bound = Q1 - 1.5 * IQR
                upper_bound = Q3 + 1.5 * IQR
                anomalies = self.df[(self.df[col] < lower_bound) | (self.df[col] > upper_bound)]
            
            elif method == 'zscore':
                z_scores = np.abs(stats.zscore(self.df[col].dropna()))
                anomalies = self.df[z_scores > 3]
            
            anomalies_summary.append({
                'column': col,
                'anomalies_count': len(anomalies),
                'anomalies_percentage': (len(anomalies) / len(self.df)) * 100,
                'method': method
            })
        
        return pd.DataFrame(anomalies_summary)
    
    def generate_data_quality_report(self) -> Dict:
        """
        Generate a comprehensive data quality report.
        """
        logger.info("Generating comprehensive data quality report...")
        
        report = {
            'dataset_overview': {
                'total_rows': len(self.df),
                'total_columns': len(self.df.columns),
                'memory_usage_mb': self.df.memory_usage(deep=True).sum() / 1024**2,
                'numerical_columns': len(self.df.select_dtypes(include=[np.number]).columns),
                'categorical_columns': len(self.df.select_dtypes(include=['object', 'category']).columns)
            },
            'missing_data': self.analyze_missing_data().to_dict(),
            'numerical_analysis': self.analyze_numerical_distributions(),
            'categorical_analysis': self.analyze_categorical_distributions(),
            'high_correlations': self.analyze_correlations().to_dict(),
            'anomalies': self.detect_anomalies().to_dict()
        }
        
        # Save report
        import json
        report_path = self.save_dir / "data_quality_report.json"
        
        with open(report_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        logger.info(f"Data quality report saved to: {report_path}")
        
        return report
    
    def _count_outliers(self, series: pd.Series, method: str = 'iqr') -> int:
        """Count outliers in a series."""
        if method == 'iqr':
            Q1 = series.quantile(0.25)
            Q3 = series.quantile(0.75)
            IQR = Q3 - Q1
            lower_bound = Q1 - 1.5 * IQR
            upper_bound = Q3 + 1.5 * IQR
            outliers = series[(series < lower_bound) | (series > upper_bound)]
        else:  # zscore
            z_scores = np.abs(stats.zscore(series.dropna()))
            outliers = series[z_scores > 3]
        
        return len(outliers)

