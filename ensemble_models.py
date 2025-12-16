"""
Healthcare Cost Prediction - Advanced Ensemble Models
XGBoost, LightGBM, and Stacking Ensembles
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.ensemble import VotingRegressor, StackingRegressor
from sklearn.linear_model import Ridge
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import xgboost as xgb
import lightgbm as lgb
import joblib
import warnings
warnings.filterwarnings('ignore')

class EnsembleModels:
    def __init__(self):
        self.models = {}
        self.results = {}
        self.load_data()
        
    def load_data(self):
        """Load preprocessed data"""
        print("📥 Loading preprocessed data...")
        
        self.X_train = pd.read_csv('X_train_scaled.csv')
        self.X_val = pd.read_csv('X_val_scaled.csv')
        self.X_test = pd.read_csv('X_test_scaled.csv')
        
        self.y_train = pd.read_csv('y_reg_train.csv').values.ravel()
        self.y_val = pd.read_csv('y_reg_val.csv').values.ravel()
        self.y_test = pd.read_csv('y_reg_test.csv').values.ravel()
        
        print(f"✅ Data loaded successfully")
    
    def train_xgboost(self):
        """Train XGBoost model"""
        print("\n" + "="*60)
        print("XGBOOST REGRESSOR")
        print("="*60)
        
        print("\n⏳ Training XGBoost...")
        
        # Define model
        xgb_model = xgb.XGBRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            min_child_weight=1,
            subsample=0.8,
            colsample_bytree=0.8,
            gamma=0,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1
        )
        
        # Train
        xgb_model.fit(
            self.X_train, 
            self.y_train,
            eval_set=[(self.X_val, self.y_val)],
            verbose=False
        )
        
        # Predictions
        train_pred = xgb_model.predict(self.X_train)
        val_pred = xgb_model.predict(self.X_val)
        test_pred = xgb_model.predict(self.X_test)
        
        # Metrics
        results = {
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
            'train_mae': mean_absolute_error(self.y_train, train_pred),
            'train_r2': r2_score(self.y_train, train_pred),
            'val_rmse': np.sqrt(mean_squared_error(self.y_val, val_pred)),
            'val_mae': mean_absolute_error(self.y_val, val_pred),
            'val_r2': r2_score(self.y_val, val_pred),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, test_pred)),
            'test_mae': mean_absolute_error(self.y_test, test_pred),
            'test_r2': r2_score(self.y_test, test_pred)
        }
        
        print("✅ XGBoost training complete!")
        print(f"\n📊 Results:")
        print(f"   Test RMSE: ${results['test_rmse']:,.2f}")
        print(f"   Test MAE:  ${results['test_mae']:,.2f}")
        print(f"   Test R²:   {results['test_r2']:.4f}")
        
        self.models['XGBoost'] = xgb_model
        self.results['XGBoost'] = results
        
        return xgb_model, results
    
    def train_lightgbm(self):
        """Train LightGBM model"""
        print("\n" + "="*60)
        print("LIGHTGBM REGRESSOR")
        print("="*60)
        
        print("\n⏳ Training LightGBM...")
        
        # Define model
        lgb_model = lgb.LGBMRegressor(
            n_estimators=200,
            learning_rate=0.1,
            max_depth=6,
            num_leaves=31,
            min_child_samples=20,
            subsample=0.8,
            colsample_bytree=0.8,
            reg_alpha=0.1,
            reg_lambda=1,
            random_state=42,
            n_jobs=-1,
            verbose=-1
        )
        
        # Train
        lgb_model.fit(
            self.X_train,
            self.y_train,
            eval_set=[(self.X_val, self.y_val)],
            callbacks=[lgb.early_stopping(stopping_rounds=20, verbose=False)]
        )
        
        # Predictions
        train_pred = lgb_model.predict(self.X_train)
        val_pred = lgb_model.predict(self.X_val)
        test_pred = lgb_model.predict(self.X_test)
        
        # Metrics
        results = {
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
            'train_mae': mean_absolute_error(self.y_train, train_pred),
            'train_r2': r2_score(self.y_train, train_pred),
            'val_rmse': np.sqrt(mean_squared_error(self.y_val, val_pred)),
            'val_mae': mean_absolute_error(self.y_val, val_pred),
            'val_r2': r2_score(self.y_val, val_pred),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, test_pred)),
            'test_mae': mean_absolute_error(self.y_test, test_pred),
            'test_r2': r2_score(self.y_test, test_pred)
        }
        
        print("✅ LightGBM training complete!")
        print(f"\n📊 Results:")
        print(f"   Test RMSE: ${results['test_rmse']:,.2f}")
        print(f"   Test MAE:  ${results['test_mae']:,.2f}")
        print(f"   Test R²:   {results['test_r2']:.4f}")
        
        self.models['LightGBM'] = lgb_model
        self.results['LightGBM'] = results
        
        return lgb_model, results
    
    def train_voting_ensemble(self):
        """Train Voting Regressor ensemble"""
        print("\n" + "="*60)
        print("VOTING ENSEMBLE")
        print("="*60)
        
        print("\n⏳ Training Voting Ensemble...")
        
        # Load previously trained models
        rf = joblib.load('model_regression_random_forest.pkl')
        gb = joblib.load('model_regression_gradient_boosting.pkl')
        
        # Create voting ensemble
        voting = VotingRegressor(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('xgb', self.models['XGBoost']),
                ('lgb', self.models['LightGBM'])
            ],
            weights=[1, 1, 2, 2]  # Give more weight to XGBoost and LightGBM
        )
        
        # Train
        voting.fit(self.X_train, self.y_train)
        
        # Predictions
        train_pred = voting.predict(self.X_train)
        val_pred = voting.predict(self.X_val)
        test_pred = voting.predict(self.X_test)
        
        # Metrics
        results = {
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
            'train_mae': mean_absolute_error(self.y_train, train_pred),
            'train_r2': r2_score(self.y_train, train_pred),
            'val_rmse': np.sqrt(mean_squared_error(self.y_val, val_pred)),
            'val_mae': mean_absolute_error(self.y_val, val_pred),
            'val_r2': r2_score(self.y_val, val_pred),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, test_pred)),
            'test_mae': mean_absolute_error(self.y_test, test_pred),
            'test_r2': r2_score(self.y_test, test_pred)
        }
        
        print("✅ Voting Ensemble training complete!")
        print(f"\n📊 Results:")
        print(f"   Test RMSE: ${results['test_rmse']:,.2f}")
        print(f"   Test MAE:  ${results['test_mae']:,.2f}")
        print(f"   Test R²:   {results['test_r2']:.4f}")
        
        self.models['Voting Ensemble'] = voting
        self.results['Voting Ensemble'] = results
        
        return voting, results
    
    def train_stacking_ensemble(self):
        """Train Stacking Regressor ensemble"""
        print("\n" + "="*60)
        print("STACKING ENSEMBLE")
        print("="*60)
        
        print("\n⏳ Training Stacking Ensemble...")
        
        # Load previously trained models
        rf = joblib.load('model_regression_random_forest.pkl')
        gb = joblib.load('model_regression_gradient_boosting.pkl')
        
        # Create stacking ensemble
        stacking = StackingRegressor(
            estimators=[
                ('rf', rf),
                ('gb', gb),
                ('xgb', self.models['XGBoost']),
                ('lgb', self.models['LightGBM'])
            ],
            final_estimator=Ridge(alpha=1.0),
            cv=5
        )
        
        # Train
        stacking.fit(self.X_train, self.y_train)
        
        # Predictions
        train_pred = stacking.predict(self.X_train)
        val_pred = stacking.predict(self.X_val)
        test_pred = stacking.predict(self.X_test)
        
        # Metrics
        results = {
            'train_rmse': np.sqrt(mean_squared_error(self.y_train, train_pred)),
            'train_mae': mean_absolute_error(self.y_train, train_pred),
            'train_r2': r2_score(self.y_train, train_pred),
            'val_rmse': np.sqrt(mean_squared_error(self.y_val, val_pred)),
            'val_mae': mean_absolute_error(self.y_val, val_pred),
            'val_r2': r2_score(self.y_val, val_pred),
            'test_rmse': np.sqrt(mean_squared_error(self.y_test, test_pred)),
            'test_mae': mean_absolute_error(self.y_test, test_pred),
            'test_r2': r2_score(self.y_test, test_pred)
        }
        
        print("✅ Stacking Ensemble training complete!")
        print(f"\n📊 Results:")
        print(f"   Test RMSE: ${results['test_rmse']:,.2f}")
        print(f"   Test MAE:  ${results['test_mae']:,.2f}")
        print(f"   Test R²:   {results['test_r2']:.4f}")
        
        self.models['Stacking Ensemble'] = stacking
        self.results['Stacking Ensemble'] = results
        
        return stacking, results
    
    def compare_all_models(self):
        """Compare ensemble models with previous results"""
        print("\n" + "="*60)
        print("COMPREHENSIVE MODEL COMPARISON")
        print("="*60)
        
        # Load previous results
        previous_results = pd.read_csv('regression_comparison.csv', index_col=0)
        
        # Combine with ensemble results
        ensemble_df = pd.DataFrame(self.results).T
        all_results = pd.concat([previous_results, ensemble_df])
        all_results = all_results.sort_values('test_r2', ascending=False)
        
        print("\n📊 All Models Performance (sorted by Test R²):")
        print(all_results[['test_rmse', 'test_mae', 'test_r2']])
        
        # Save combined results
        all_results.to_csv('all_models_comparison.csv')
        print("\n✅ Saved: all_models_comparison.csv")
        
        # Visualize top 10 models
        top_10 = all_results.head(10)
        
        fig, axes = plt.subplots(1, 3, figsize=(18, 5))
        
        models = top_10.index.tolist()
        
        # RMSE
        axes[0].barh(models, top_10['test_rmse'], color='steelblue')
        axes[0].set_xlabel('RMSE ($)')
        axes[0].set_title('Top 10 Models: Test RMSE')
        axes[0].invert_yaxis()
        
        # MAE
        axes[1].barh(models, top_10['test_mae'], color='coral')
        axes[1].set_xlabel('MAE ($)')
        axes[1].set_title('Top 10 Models: Test MAE')
        axes[1].invert_yaxis()
        
        # R²
        axes[2].barh(models, top_10['test_r2'], color='green')
        axes[2].set_xlabel('R² Score')
        axes[2].set_title('Top 10 Models: Test R²')
        axes[2].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('all_models_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: all_models_comparison.png")
        plt.close()
        
        return all_results
    
    def feature_importance(self):
        """Analyze feature importance from tree-based models"""
        print("\n📊 Analyzing feature importance...")
        
        feature_names = self.X_train.columns
        
        # Get importance from XGBoost and LightGBM
        xgb_importance = self.models['XGBoost'].feature_importances_
        lgb_importance = self.models['LightGBM'].feature_importances_
        
        # Create DataFrame
        importance_df = pd.DataFrame({
            'feature': feature_names,
            'xgboost_importance': xgb_importance,
            'lightgbm_importance': lgb_importance
        })
        
        importance_df['avg_importance'] = (importance_df['xgboost_importance'] + 
                                           importance_df['lightgbm_importance']) / 2
        importance_df = importance_df.sort_values('avg_importance', ascending=False)
        
        print("\nTop 15 Most Important Features:")
        print(importance_df.head(15))
        
        # Save
        importance_df.to_csv('feature_importance.csv', index=False)
        print("\n✅ Saved: feature_importance.csv")
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(14, 6))
        
        top_features = importance_df.head(15)
        
        # XGBoost importance
        axes[0].barh(top_features['feature'], top_features['xgboost_importance'], 
                     color='steelblue')
        axes[0].set_xlabel('Importance')
        axes[0].set_title('XGBoost: Top 15 Feature Importance')
        axes[0].invert_yaxis()
        
        # LightGBM importance
        axes[1].barh(top_features['feature'], top_features['lightgbm_importance'], 
                     color='green')
        axes[1].set_xlabel('Importance')
        axes[1].set_title('LightGBM: Top 15 Feature Importance')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('feature_importance.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: feature_importance.png")
        plt.close()
    
    def save_models(self):
        """Save all ensemble models"""
        print("\n💾 Saving ensemble models...")
        
        for name, model in self.models.items():
            filename = f"model_ensemble_{name.replace(' ', '_').lower()}.pkl"
            joblib.dump(model, filename)
        
        print("✅ All ensemble models saved!")
    
    def get_final_best_model(self):
        """Determine and save the final best model"""
        all_results = pd.read_csv('all_models_comparison.csv', index_col=0)
        best_model_name = all_results['test_r2'].idxmax()
        
        print(f"\n🏆 FINAL BEST MODEL: {best_model_name}")
        print(f"   Test R²: {all_results.loc[best_model_name, 'test_r2']:.4f}")
        print(f"   Test RMSE: ${all_results.loc[best_model_name, 'test_rmse']:,.2f}")
        print(f"   Test MAE: ${all_results.loc[best_model_name, 'test_mae']:,.2f}")
        
        # Save final best model info
        pd.DataFrame({
            'model_name': [best_model_name],
            'test_r2': [all_results.loc[best_model_name, 'test_r2']],
            'test_rmse': [all_results.loc[best_model_name, 'test_rmse']],
            'test_mae': [all_results.loc[best_model_name, 'test_mae']]
        }).to_csv('final_best_model.csv', index=False)

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - ENSEMBLE MODELS")
    print("="*60)
    
    # Initialize
    ensemble = EnsembleModels()
    
    # Train advanced models
    ensemble.train_xgboost()
    ensemble.train_lightgbm()
    
    # Train ensemble combinations
    ensemble.train_voting_ensemble()
    ensemble.train_stacking_ensemble()
    
    # Compare all models
    all_results = ensemble.compare_all_models()
    
    # Feature importance
    ensemble.feature_importance()
    
    # Get final best model
    ensemble.get_final_best_model()
    
    # Save models
    ensemble.save_models()
    
    print("\n" + "="*60)
    print("✅ ENSEMBLE MODELING COMPLETE!")
    print("="*60)
    print("\nNext Step: Run 7_model_evaluation.py")
