"""
Healthcare Cost Prediction - Feature Engineering
Creates new features and prepares data for modeling
"""

import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import warnings
import sys
import os
warnings.filterwarnings('ignore')

class FeatureEngineer:
    def __init__(self, data_path='insurance_cleaned.csv'):
        if not os.path.exists(data_path):
            print(f"❌ Error: {data_path} not found!")
            print("Please run 1_data_exploration.py first.")
            sys.exit(1)
        
        self.df = pd.read_csv(data_path)
        self.scaler = StandardScaler()
        
    def create_features(self):
        """Create new engineered features"""
        print("\n" + "="*60)
        print("FEATURE ENGINEERING")
        print("="*60)
        
        print("\n📊 Creating new features...")
        
        # 1. Age groups
        self.df['age_group'] = pd.cut(self.df['age'], 
                                       bins=[0, 25, 35, 50, 100],
                                       labels=['young', 'middle', 'senior', 'elderly'])
        
        # 2. BMI categories (WHO classification)
        self.df['bmi_category'] = pd.cut(self.df['bmi'],
                                          bins=[0, 18.5, 25, 30, 100],
                                          labels=['underweight', 'normal', 'overweight', 'obese'])
        
        # 3. Interaction features
        self.df['age_bmi_interaction'] = self.df['age'] * self.df['bmi']
        self.df['smoker_bmi_interaction'] = (self.df['smoker'] == 'yes').astype(int) * self.df['bmi']
        
        # 4. Polynomial features
        self.df['age_squared'] = self.df['age'] ** 2
        self.df['bmi_squared'] = self.df['bmi'] ** 2
        
        # 5. Health risk score (custom feature)
        risk_score = 0
        risk_score += (self.df['smoker'] == 'yes').astype(int) * 3
        risk_score += (self.df['bmi'] > 30).astype(int) * 2
        risk_score += (self.df['age'] > 50).astype(int) * 1
        risk_score += self.df['children'] * 0.5
        self.df['health_risk_score'] = risk_score
        
        # 6. Binary features
        self.df['is_smoker'] = (self.df['smoker'] == 'yes').astype(int)
        self.df['is_obese'] = (self.df['bmi'] > 30).astype(int)
        self.df['has_children'] = (self.df['children'] > 0).astype(int)
        self.df['is_male'] = (self.df['sex'] == 'male').astype(int)
        
        # 7. Regional encoding with target mean
        region_means = self.df.groupby('region')['charges'].mean().to_dict()
        self.df['region_avg_cost'] = self.df['region'].map(region_means)
        
        print(f"✅ Created {len(self.df.columns) - 7} new features")
        print(f"Total features now: {len(self.df.columns)}")
        
        return self.df
    
    def encode_categorical(self):
        """Encode categorical variables"""
        print("\n🔢 Encoding categorical variables...")
        
        # One-hot encoding for nominal variables
        categorical_cols = ['sex', 'region', 'age_group', 'bmi_category']
        
        for col in categorical_cols:
            if col in self.df.columns:
                dummies = pd.get_dummies(self.df[col], prefix=col, drop_first=True)
                self.df = pd.concat([self.df, dummies], axis=1)
        
        # Drop original categorical columns
        cols_to_drop = ['smoker', 'sex', 'region', 'age_group', 'bmi_category']
        self.df = self.df.drop([col for col in cols_to_drop if col in self.df.columns], axis=1)
        
        print(f"✅ Encoding complete. Total features: {len(self.df.columns)}")
        
        return self.df
    
    def create_target_classes(self):
        """Create classification targets based on charges"""
        print("\n🎯 Creating classification targets...")
        
        # 1. Binary classification: High vs Low cost
        median_charge = self.df['charges'].median()
        self.df['high_cost'] = (self.df['charges'] > median_charge).astype(int)
        
        # 2. Multi-class classification: Cost categories
        self.df['cost_category'] = pd.cut(self.df['charges'],
                                           bins=[0, 5000, 15000, 100000],
                                           labels=[0, 1, 2]).astype(int)
        
        print(f"✅ Classification targets created")
        print(f"\nHigh Cost Distribution:")
        print(self.df['high_cost'].value_counts())
        print(f"\nCost Category Distribution:")
        print(self.df['cost_category'].value_counts())
        
        return self.df
    
    def split_data(self):
        """Split data into train, validation, and test sets"""
        print("\n✂️ Splitting data...")
        
        # Separate features and targets
        feature_cols = [col for col in self.df.columns 
                       if col not in ['charges', 'high_cost', 'cost_category']]
        
        X = self.df[feature_cols]
        y_regression = self.df['charges']
        y_binary = self.df['high_cost']
        y_multiclass = self.df['cost_category']
        
        # Split: 70% train, 15% validation, 15% test
        X_temp, X_test, y_reg_temp, y_reg_test = train_test_split(
            X, y_regression, test_size=0.15, random_state=42
        )
        
        X_train, X_val, y_reg_train, y_reg_val = train_test_split(
            X_temp, y_reg_temp, test_size=0.176, random_state=42
        )
        
        # Binary classification splits
        _, _, y_bin_temp, y_bin_test = train_test_split(
            X, y_binary, test_size=0.15, random_state=42
        )
        _, _, y_bin_train, y_bin_val = train_test_split(
            X_temp, y_bin_temp, test_size=0.176, random_state=42
        )
        
        # Multiclass classification splits
        _, _, y_multi_temp, y_multi_test = train_test_split(
            X, y_multiclass, test_size=0.15, random_state=42
        )
        _, _, y_multi_train, y_multi_val = train_test_split(
            X_temp, y_multi_temp, test_size=0.176, random_state=42
        )
        
        print(f"✅ Data split complete:")
        print(f"   Training set: {len(X_train)} samples ({len(X_train)/len(X)*100:.1f}%)")
        print(f"   Validation set: {len(X_val)} samples ({len(X_val)/len(X)*100:.1f}%)")
        print(f"   Test set: {len(X_test)} samples ({len(X_test)/len(X)*100:.1f}%)")
        
        return {
            'X_train': X_train, 'X_val': X_val, 'X_test': X_test,
            'y_reg_train': y_reg_train, 'y_reg_val': y_reg_val, 'y_reg_test': y_reg_test,
            'y_bin_train': y_bin_train, 'y_bin_val': y_bin_val, 'y_bin_test': y_bin_test,
            'y_multi_train': y_multi_train, 'y_multi_val': y_multi_val, 'y_multi_test': y_multi_test
        }
    
    def scale_features(self, splits):
        """Scale numerical features"""
        print("\n📏 Scaling features...")
        
        # Fit scaler on training data only
        self.scaler.fit(splits['X_train'])
        
        # Transform all sets
        splits['X_train_scaled'] = pd.DataFrame(
            self.scaler.transform(splits['X_train']),
            columns=splits['X_train'].columns,
            index=splits['X_train'].index
        )
        
        splits['X_val_scaled'] = pd.DataFrame(
            self.scaler.transform(splits['X_val']),
            columns=splits['X_val'].columns,
            index=splits['X_val'].index
        )
        
        splits['X_test_scaled'] = pd.DataFrame(
            self.scaler.transform(splits['X_test']),
            columns=splits['X_test'].columns,
            index=splits['X_test'].index
        )
        
        print("✅ Feature scaling complete")
        
        return splits
    
    def save_processed_data(self, splits):
        """Save all processed data"""
        print("\n💾 Saving processed data...")
        
        try:
            # Save feature-engineered dataset
            self.df.to_csv('insurance_featured.csv', index=False)
            
            # Save splits
            for key, value in splits.items():
                if isinstance(value, (pd.DataFrame, pd.Series)):
                    value.to_csv(f'{key}.csv', index=False)
            
            # Save scaler
            joblib.dump(self.scaler, 'scaler.pkl')
            
            # Save feature names
            feature_names = splits['X_train'].columns.tolist()
            pd.DataFrame({'features': feature_names}).to_csv('feature_names.csv', index=False)
            
            print("✅ All processed data saved successfully!")
            print("\nSaved files:")
            print("  - insurance_featured.csv")
            print("  - X_train.csv, X_val.csv, X_test.csv")
            print("  - X_train_scaled.csv, X_val_scaled.csv, X_test_scaled.csv")
            print("  - y_reg_train.csv, y_reg_val.csv, y_reg_test.csv")
            print("  - y_bin_train.csv, y_bin_val.csv, y_bin_test.csv")
            print("  - y_multi_train.csv, y_multi_val.csv, y_multi_test.csv")
            print("  - scaler.pkl")
            print("  - feature_names.csv")
        except Exception as e:
            print(f"❌ Error saving processed data: {e}")
            sys.exit(1)

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - FEATURE ENGINEERING")
    print("="*60)
    
    try:
        # Initialize engineer
        engineer = FeatureEngineer('insurance_cleaned.csv')
        
        # Create features
        df = engineer.create_features()
        
        # Encode categorical variables
        df = engineer.encode_categorical()
        
        # Create classification targets
        df = engineer.create_target_classes()
        
        # Split data
        splits = engineer.split_data()
        
        # Scale features
        splits = engineer.scale_features(splits)
        
        # Save everything
        engineer.save_processed_data(splits)
        
        print("\n" + "="*60)
        print("✅ FEATURE ENGINEERING COMPLETE!")
        print("="*60)
        print("\nNext Step: Run 'python 3_regression_models.py'")
        
    except Exception as e:
        print(f"\n❌ FATAL ERROR: {e}")
        import traceback
        traceback.print_exc()
        sys.exit(1)
