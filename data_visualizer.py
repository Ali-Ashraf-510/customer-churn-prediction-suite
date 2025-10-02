"""
Advanced Data Visualization Module for ML Projects

Copyright (c) 2025 Ali Ashraf Ali. All rights reserved.

This module contains proprietary code developed for advanced machine learning projects.
Unauthorized copying, distribution, or modification is prohibited without explicit 
written permission from the author.

License: Proprietary - All Rights Reserved
Author: Ali Ashraf Ali
Email: aliabofooda1234@gmail.com
Date: 2025
Version: 1.0.0
"""

# data_visualizer.py
import logging
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from typing import Optional

logger = logging.getLogger(__name__)

class DataVisualizer:
    """
    Enhanced data visualization class with better error handling and flexibility.
    """
    def __init__(self, dataframe: pd.DataFrame, figsize: tuple = (12, 6), style: str = "whitegrid"):
        """
        Initialize visualizer with configurable parameters.
        
        Args:
            dataframe: Input pandas DataFrame
            figsize: Figure size for plots
            style: Seaborn style theme
        """
        if dataframe.empty:
            raise ValueError("DataFrame cannot be empty")
            
        self.df = dataframe
        self.figsize = figsize
        sns.set_theme(style=style, palette="muted")
        logger.info("DataVisualizer initialized successfully")

    def plot_numerical_distribution(self, column: str, title: Optional[str] = None, 
                                   bins: int = 30, kde: bool = True):
        """Enhanced numerical distribution plot with validation."""
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found in DataFrame")
        
        if not pd.api.types.is_numeric_dtype(self.df[column]):
            raise ValueError(f"Column '{column}' is not numerical")
            
        title = title or f"Distribution of {column}"
        
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
            
            # Histogram with KDE
            sns.histplot(self.df[column], kde=kde, bins=bins, ax=ax1)
            ax1.set_title(f"{title} - Histogram", fontsize=14, weight='bold')
            ax1.set_xlabel(column, fontsize=12)
            ax1.set_ylabel('Frequency', fontsize=12)
            
            # Box plot for outlier detection
            sns.boxplot(y=self.df[column], ax=ax2)
            ax2.set_title(f"{title} - Box Plot", fontsize=14, weight='bold')
            ax2.set_ylabel(column, fontsize=12)
            
            plt.tight_layout()
            plt.show()
            
            # Log statistics
            logger.info(f"Statistics for {column}: Mean={self.df[column].mean():.2f}, "
                       f"Std={self.df[column].std():.2f}, Skew={self.df[column].skew():.2f}")
                       
        except Exception as e:
            logger.error(f"Error plotting {column}: {str(e)}")
            raise

    def plot_categorical_distribution(self, column: str, title: Optional[str] = None, 
                                    max_categories: int = 20):
        """Enhanced categorical distribution with category limit."""
        if column not in self.df.columns:
            raise ValueError(f"Column '{column}' not found")
            
        title = title or f"Distribution of {column}"
        
        # Check number of unique categories
        n_unique = self.df[column].nunique()
        if n_unique > max_categories:
            logger.warning(f"Column '{column}' has {n_unique} categories. Showing top {max_categories}")
            top_categories = self.df[column].value_counts().head(max_categories).index
            plot_data = self.df[self.df[column].isin(top_categories)]
        else:
            plot_data = self.df
            
        plt.figure(figsize=self.figsize)
        order = plot_data[column].value_counts().index
        
        ax = sns.countplot(data=plot_data, y=column, order=order)
        plt.title(title, fontsize=16, weight='bold')
        plt.xlabel('Count', fontsize=12)
        plt.ylabel(column, fontsize=12)
        
        # Add percentage labels
        total = len(plot_data)
        for p in ax.patches:
            percentage = f'{100*p.get_width()/total:.1f}%'
            ax.annotate(percentage, (p.get_width(), p.get_y() + p.get_height()/2),
                       ha='left', va='center', fontsize=10)
        
        plt.tight_layout()
        plt.show()

    def plot_numeric_vs_numeric(self, col_x: str, col_y: str, title: str):
        """Scatter plot for two numerical columns."""
        logger.info(f"Plotting scatter plot for {col_x} vs {col_y}")
        plt.figure(figsize=(12, 7))
        sns.scatterplot(x=col_x, y=col_y, data=self.df, alpha=0.6)
        plt.title(title, fontsize=16, weight='bold')
        plt.xlabel(col_x, fontsize=12)
        plt.ylabel(col_y, fontsize=12)
        plt.show()

    def plot_categorical_vs_numeric(self, cat_col: str, num_col: str, title: str):
        """Box plot for categorical vs numerical columns."""
        logger.info(f"Plotting box plot for {cat_col} vs {num_col}")
        plt.figure(figsize=(12, 7))
        sns.boxplot(x=cat_col, y=num_col, data=self.df)
        plt.title(title, fontsize=16, weight='bold')
        plt.xlabel(cat_col, fontsize=12)
        plt.ylabel(num_col, fontsize=12)
        plt.xticks(rotation=45)
        plt.show()

    def plot_categorical_vs_categorical(self, cat_col1: str, cat_col2: str, title: str):
        """Heatmap for two categorical columns."""
        logger.info(f"Plotting heatmap for {cat_col1} vs {cat_col2}")
        contingency_table = pd.crosstab(self.df[cat_col1], self.df[cat_col2])
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(contingency_table, annot=True, fmt='d', cmap='YlGnBu')
        plt.title(title, fontsize=16, weight='bold')
        plt.xlabel(cat_col2, fontsize=12)
        plt.ylabel(cat_col1, fontsize=12)
        plt.show()

    def plot_correlation_matrix(self, title: str = "Overall Numeric Correlation Matrix"):
        """Correlation matrix for numerical columns."""
        logger.info("Plotting correlation matrix...")
        plt.figure(figsize=(14, 10))
        numeric_df = self.df.select_dtypes(include=['number'])
        corr_matrix = numeric_df.corr()
        sns.heatmap(corr_matrix, annot=True, fmt='.2f', cmap='coolwarm', linewidths=.5)
        plt.title(title, fontsize=18, weight='bold')
        plt.show()

