"""
Healthcare Cost Prediction - Data Exploration & Preprocessing
Dataset: Medical Cost Personal Insurance Dataset
Author: Portfolio Project
"""

import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # For non-GUI backend
import matplotlib.pyplot as plt
import seaborn as sns
from scipy import stats
import warnings
import sys
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (12, 6)

# Local dataset path
DATASET_PATH = "insurance.csv"   # Change path if needed


class DataExplorer:
    def __init__(self, data_path):
        self.data_path = data_path
        self.df = None
        
    def load_data(self):
        """Load dataset from local CSV file"""
        print("📥 Loading dataset...")
        try:
            self.df = pd.read_csv(self.data_path)
            print(f"✅ Dataset loaded: {self.df.shape[0]} rows, {self.df.shape[1]} columns")
            return self.df
        except FileNotFoundError:
            print("❌ File not found!")
            print("Please make sure 'insurance.csv' exists in the current directory.")
            sys.exit(1)
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            sys.exit(1)
    
    def basic_info(self):
        """Display basic dataset information"""
        print("\n" + "="*60)
        print("DATASET OVERVIEW")
        print("="*60)
        print("\nFirst 5 rows:")
        print(self.df.head())
        
        print("\n\nDataset Info:")
        print(self.df.info())
        
        print("\n\nStatistical Summary:")
        print(self.df.describe())
        
        print("\n\nMissing Values:")
        missing = self.df.isnull().sum()
        print(missing)
        if missing.sum() == 0:
            print("✅ No missing values found!")
        
        print("\n\nData Types:")
        print(self.df.dtypes)
        
        print("\n\nValue Counts for Categorical Variables:")
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        for col in categorical_cols:
            print(f"\n{col}:")
            print(self.df[col].value_counts())
        
    def analyze_target(self):
        """Analyze target variable (charges)"""
        print("\n" + "="*60)
        print("TARGET VARIABLE ANALYSIS (Medical Charges)")
        print("="*60)
        
        print(f"\nCharges Statistics:")
        print(f"Mean: ${self.df['charges'].mean():,.2f}")
        print(f"Median: ${self.df['charges'].median():,.2f}")
        print(f"Std Dev: ${self.df['charges'].std():,.2f}")
        print(f"Min: ${self.df['charges'].min():,.2f}")
        print(f"Max: ${self.df['charges'].max():,.2f}")
        
        try:
            fig, axes = plt.subplots(1, 2, figsize=(14, 5))
            
            axes[0].hist(self.df['charges'], bins=50, edgecolor='black', alpha=0.7)
            axes[0].set_title('Distribution of Medical Charges')
            axes[0].axvline(self.df['charges'].mean(), color='red', linestyle='--')
            
            axes[1].hist(np.log1p(self.df['charges']), bins=50, edgecolor='black', alpha=0.7)
            axes[1].set_title('Log-Transformed Distribution')
            
            plt.tight_layout()
            plt.savefig('target_distribution.png', dpi=300)
            plt.close()
            print("✅ Saved: target_distribution.png")
        except Exception as e:
            print(f"⚠️ Plot error: {e}")
        
    def analyze_features(self):
        """Analyze features"""
        print("\n" + "="*60)
        print("FEATURE ANALYSIS")
        print("="*60)
        
        categorical_cols = self.df.select_dtypes(include=['object']).columns
        numerical_cols = self.df.select_dtypes(include=['int64', 'float64']).columns.drop('charges')
        
        print("\nCategorical Features:", list(categorical_cols))
        print("\nNumerical Features:", list(numerical_cols))
        
        print("\nCorrelation with Charges:")
        print(self.df[numerical_cols.tolist() + ['charges']].corr()['charges'])
    
    def visualize_relationships(self):
        """Create plots"""
        print("\n📊 Creating visualization plots...")
        try:
            plt.figure(figsize=(10, 8))
            sns.heatmap(self.df.corr(), annot=True, cmap='coolwarm')
            plt.title('Correlation Heatmap')
            plt.savefig('correlation_heatmap.png', dpi=300)
            plt.close()
            print("✅ Saved: correlation_heatmap.png")
        except Exception as e:
            print(f"⚠️ Plot error: {e}")
    
    def detect_outliers(self):
        """Outlier detection using IQR"""
        print("\n" + "="*60)
        print("OUTLIER DETECTION")
        print("="*60)
        
        for col in ['age', 'bmi', 'children', 'charges']:
            Q1 = self.df[col].quantile(0.25)
            Q3 = self.df[col].quantile(0.75)
            IQR = Q3 - Q1
            outliers = self.df[(self.df[col] < Q1 - 1.5 * IQR) |
                               (self.df[col] > Q3 + 1.5 * IQR)]
            print(f"{col}: {len(outliers)} outliers")
    
    def save_clean_data(self):
        """Save dataset"""
        self.df.to_csv('insurance_cleaned.csv', index=False)
        print("\n✅ Cleaned dataset saved: insurance_cleaned.csv")


# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - DATA EXPLORATION")
    print("="*60)
    
    explorer = DataExplorer(DATASET_PATH)
    explorer.load_data()
    explorer.basic_info()
    explorer.analyze_target()
    explorer.analyze_features()
    explorer.visualize_relationships()
    explorer.detect_outliers()
    explorer.save_clean_data()
    
    print("\n✅ DATA EXPLORATION COMPLETE!")
