"""
Healthcare Cost Prediction - Model Evaluation & Interpretation
Comprehensive model analysis and business insights
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import joblib
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
import warnings
warnings.filterwarnings('ignore')

class ModelEvaluator:
    def __init__(self):
        self.load_data()
        self.load_models()
        
    def load_data(self):
        """Load test data"""
        print("📥 Loading test data...")
        
        self.X_test = pd.read_csv('X_test_scaled.csv')
        self.y_test = pd.read_csv('y_reg_test.csv').values.ravel()
        
        print(f"✅ Test data loaded: {len(self.X_test)} samples")
    
    def load_models(self):
        """Load best models"""
        print("\n🤖 Loading best models...")
        
        # Get model names
        final_model_info = pd.read_csv('final_best_model.csv')
        self.best_model_name = final_model_info['model_name'].values[0]
        
        print(f"   Best Model: {self.best_model_name}")
        
        # Load appropriate model file
        if 'XGBoost' in self.best_model_name:
            self.best_model = joblib.load('model_ensemble_xgboost.pkl')
        elif 'LightGBM' in self.best_model_name:
            self.best_model = joblib.load('model_ensemble_lightgbm.pkl')
        elif 'Stacking' in self.best_model_name:
            self.best_model = joblib.load('model_ensemble_stacking_ensemble.pkl')
        elif 'Voting' in self.best_model_name:
            self.best_model = joblib.load('model_ensemble_voting_ensemble.pkl')
        else:
            # For sklearn models
            model_file = f"model_regression_{self.best_model_name.replace(' ', '_').lower()}.pkl"
            self.best_model = joblib.load(model_file)
        
        print("✅ Model loaded successfully")
    
    def detailed_evaluation(self):
        """Perform detailed evaluation"""
        print("\n" + "="*60)
        print("DETAILED MODEL EVALUATION")
        print("="*60)
        
        # Predictions
        y_pred = self.best_model.predict(self.X_test)
        
        # Metrics
        rmse = np.sqrt(mean_squared_error(self.y_test, y_pred))
        mae = mean_absolute_error(self.y_test, y_pred)
        r2 = r2_score(self.y_test, y_pred)
        mape = np.mean(np.abs((self.y_test - y_pred) / self.y_test)) * 100
        
        print(f"\n📊 Model: {self.best_model_name}")
        print(f"\nTest Set Metrics:")
        print(f"  RMSE: ${rmse:,.2f}")
        print(f"  MAE:  ${mae:,.2f}")
        print(f"  R² Score: {r2:.4f}")
        print(f"  MAPE: {mape:.2f}%")
        
        # Error analysis
        errors = y_pred - self.y_test
        print(f"\nError Statistics:")
        print(f"  Mean Error: ${np.mean(errors):,.2f}")
        print(f"  Median Error: ${np.median(errors):,.2f}")
        print(f"  Std Error: ${np.std(errors):,.2f}")
        print(f"  Max Overestimation: ${np.max(errors):,.2f}")
        print(f"  Max Underestimation: ${np.min(errors):,.2f}")
        
        # Percentage within thresholds
        within_1k = np.sum(np.abs(errors) <= 1000) / len(errors) * 100
        within_2k = np.sum(np.abs(errors) <= 2000) / len(errors) * 100
        within_5k = np.sum(np.abs(errors) <= 5000) / len(errors) * 100
        
        print(f"\nPrediction Accuracy:")
        print(f"  Within $1,000: {within_1k:.1f}%")
        print(f"  Within $2,000: {within_2k:.1f}%")
        print(f"  Within $5,000: {within_5k:.1f}%")
        
        # Save evaluation report
        report = {
            'model': [self.best_model_name],
            'rmse': [rmse],
            'mae': [mae],
            'r2': [r2],
            'mape': [mape],
            'mean_error': [np.mean(errors)],
            'within_1k_pct': [within_1k],
            'within_2k_pct': [within_2k],
            'within_5k_pct': [within_5k]
        }
        
        pd.DataFrame(report).to_csv('evaluation_report.csv', index=False)
        print("\n✅ Saved: evaluation_report.csv")
        
        return y_pred, errors
    
    def create_visualizations(self, y_pred, errors):
        """Create comprehensive visualizations"""
        print("\n📊 Creating evaluation visualizations...")
        
        fig = plt.figure(figsize=(16, 10))
        gs = fig.add_gridspec(3, 3, hspace=0.3, wspace=0.3)
        
        # 1. Actual vs Predicted
        ax1 = fig.add_subplot(gs[0, 0])
        ax1.scatter(self.y_test, y_pred, alpha=0.5, s=20)
        ax1.plot([self.y_test.min(), self.y_test.max()], 
                 [self.y_test.min(), self.y_test.max()], 
                 'r--', lw=2)
        ax1.set_xlabel('Actual Charges ($)')
        ax1.set_ylabel('Predicted Charges ($)')
        ax1.set_title('Actual vs Predicted')
        ax1.grid(True, alpha=0.3)
        
        # 2. Residual Plot
        ax2 = fig.add_subplot(gs[0, 1])
        ax2.scatter(y_pred, errors, alpha=0.5, s=20)
        ax2.axhline(y=0, color='r', linestyle='--', lw=2)
        ax2.set_xlabel('Predicted Charges ($)')
        ax2.set_ylabel('Residuals ($)')
        ax2.set_title('Residual Plot')
        ax2.grid(True, alpha=0.3)
        
        # 3. Error Distribution
        ax3 = fig.add_subplot(gs[0, 2])
        ax3.hist(errors, bins=50, edgecolor='black', alpha=0.7)
        ax3.axvline(x=0, color='r', linestyle='--', lw=2)
        ax3.set_xlabel('Prediction Error ($)')
        ax3.set_ylabel('Frequency')
        ax3.set_title('Error Distribution')
        
        # 4. Absolute Error Distribution
        ax4 = fig.add_subplot(gs[1, 0])
        abs_errors = np.abs(errors)
        ax4.hist(abs_errors, bins=50, edgecolor='black', alpha=0.7, color='orange')
        ax4.axvline(x=np.median(abs_errors), color='r', 
                   linestyle='--', label=f'Median: ${np.median(abs_errors):,.0f}')
        ax4.set_xlabel('Absolute Error ($)')
        ax4.set_ylabel('Frequency')
        ax4.set_title('Absolute Error Distribution')
        ax4.legend()
        
        # 5. Error vs Actual
        ax5 = fig.add_subplot(gs[1, 1])
        ax5.scatter(self.y_test, abs_errors, alpha=0.5, s=20, color='green')
        ax5.set_xlabel('Actual Charges ($)')
        ax5.set_ylabel('Absolute Error ($)')
        ax5.set_title('Error vs Actual Charges')
        ax5.grid(True, alpha=0.3)
        
        # 6. Percentage Error
        ax6 = fig.add_subplot(gs[1, 2])
        pct_errors = (errors / self.y_test) * 100
        ax6.hist(pct_errors, bins=50, edgecolor='black', alpha=0.7, color='purple')
        ax6.axvline(x=0, color='r', linestyle='--', lw=2)
        ax6.set_xlabel('Percentage Error (%)')
        ax6.set_ylabel('Frequency')
        ax6.set_title('Percentage Error Distribution')
        
        # 7. Q-Q Plot
        ax7 = fig.add_subplot(gs[2, 0])
        from scipy import stats
        stats.probplot(errors, dist="norm", plot=ax7)
        ax7.set_title('Q-Q Plot (Residuals)')
        
        # 8. Error by Prediction Range
        ax8 = fig.add_subplot(gs[2, 1])
        pred_ranges = pd.cut(y_pred, bins=5)
        error_by_range = pd.DataFrame({
            'range': pred_ranges,
            'abs_error': abs_errors
        })
        error_by_range.boxplot(column='abs_error', by='range', ax=ax8)
        ax8.set_xlabel('Predicted Charge Range')
        ax8.set_ylabel('Absolute Error ($)')
        ax8.set_title('Error by Prediction Range')
        plt.sca(ax8)
        plt.xticks(rotation=45, ha='right')
        
        # 9. Prediction Accuracy
        ax9 = fig.add_subplot(gs[2, 2])
        thresholds = [1000, 2000, 3000, 5000, 10000]
        accuracies = [np.sum(abs_errors <= t) / len(abs_errors) * 100 for t in thresholds]
        ax9.bar(range(len(thresholds)), accuracies, alpha=0.7, color='teal')
        ax9.set_xticks(range(len(thresholds)))
        ax9.set_xticklabels([f'${t/1000:.0f}k' for t in thresholds])
        ax9.set_xlabel('Error Threshold')
        ax9.set_ylabel('% of Predictions')
        ax9.set_title('Prediction Accuracy by Threshold')
        ax9.grid(axis='y', alpha=0.3)
        
        plt.suptitle(f'Model Evaluation: {self.best_model_name}', 
                    fontsize=16, fontweight='bold', y=0.995)
        
        plt.savefig('comprehensive_evaluation.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: comprehensive_evaluation.png")
        plt.close()
    
    def business_insights(self, y_pred, errors):
        """Generate business insights"""
        print("\n" + "="*60)
        print("BUSINESS INSIGHTS")
        print("="*60)
        
        # Cost categories
        low_cost = self.y_test <= 5000
        medium_cost = (self.y_test > 5000) & (self.y_test <= 15000)
        high_cost = self.y_test > 15000
        
        print("\n📊 Performance by Cost Category:")
        print(f"\nLow Cost (<$5k): {np.sum(low_cost)} patients")
        print(f"  RMSE: ${np.sqrt(mean_squared_error(self.y_test[low_cost], y_pred[low_cost])):,.2f}")
        print(f"  MAE: ${mean_absolute_error(self.y_test[low_cost], y_pred[low_cost]):,.2f}")
        
        print(f"\nMedium Cost ($5k-$15k): {np.sum(medium_cost)} patients")
        print(f"  RMSE: ${np.sqrt(mean_squared_error(self.y_test[medium_cost], y_pred[medium_cost])):,.2f}")
        print(f"  MAE: ${mean_absolute_error(self.y_test[medium_cost], y_pred[medium_cost]):,.2f}")
        
        print(f"\nHigh Cost (>$15k): {np.sum(high_cost)} patients")
        print(f"  RMSE: ${np.sqrt(mean_squared_error(self.y_test[high_cost], y_pred[high_cost])):,.2f}")
        print(f"  MAE: ${mean_absolute_error(self.y_test[high_cost], y_pred[high_cost]):,.2f}")
        
        # Financial impact
        total_actual = np.sum(self.y_test)
        total_predicted = np.sum(y_pred)
        total_error = total_predicted - total_actual
        
        print(f"\n💰 Financial Impact:")
        print(f"  Total Actual Costs: ${total_actual:,.2f}")
        print(f"  Total Predicted Costs: ${total_predicted:,.2f}")
        print(f"  Total Error: ${total_error:,.2f} ({total_error/total_actual*100:.2f}%)")
        
        # Risk categories
        print(f"\n⚠️ High-Error Predictions (>$5k error):")
        high_errors = np.abs(errors) > 5000
        print(f"  Count: {np.sum(high_errors)} ({np.sum(high_errors)/len(errors)*100:.1f}%)")
        print(f"  Average Error: ${np.mean(np.abs(errors[high_errors])):,.2f}")
        
        # Create business insights report
        insights = {
            'category': ['Low Cost', 'Medium Cost', 'High Cost', 'Overall'],
            'count': [np.sum(low_cost), np.sum(medium_cost), np.sum(high_cost), len(self.y_test)],
            'rmse': [
                np.sqrt(mean_squared_error(self.y_test[low_cost], y_pred[low_cost])),
                np.sqrt(mean_squared_error(self.y_test[medium_cost], y_pred[medium_cost])),
                np.sqrt(mean_squared_error(self.y_test[high_cost], y_pred[high_cost])),
                np.sqrt(mean_squared_error(self.y_test, y_pred))
            ],
            'mae': [
                mean_absolute_error(self.y_test[low_cost], y_pred[low_cost]),
                mean_absolute_error(self.y_test[medium_cost], y_pred[medium_cost]),
                mean_absolute_error(self.y_test[high_cost], y_pred[high_cost]),
                mean_absolute_error(self.y_test, y_pred)
            ]
        }
        
        pd.DataFrame(insights).to_csv('business_insights.csv', index=False)
        print("\n✅ Saved: business_insights.csv")
    
    def generate_final_report(self):
        """Generate final comprehensive report"""
        print("\n" + "="*60)
        print("GENERATING FINAL REPORT")
        print("="*60)
        
        report_text = f"""
{'='*70}
HEALTHCARE COST PREDICTION - FINAL REPORT
{'='*70}

PROJECT SUMMARY
---------------
This project implements a comprehensive machine learning system for 
predicting healthcare costs using insurance claims data. The system 
includes regression, classification, clustering, and ensemble methods.

BEST MODEL
----------
Model: {self.best_model_name}
Test R² Score: {pd.read_csv('final_best_model.csv')['test_r2'].values[0]:.4f}
Test RMSE: ${pd.read_csv('final_best_model.csv')['test_rmse'].values[0]:,.2f}
Test MAE: ${pd.read_csv('final_best_model.csv')['test_mae'].values[0]:,.2f}

KEY ACHIEVEMENTS
----------------
✓ Implemented 15+ machine learning algorithms
✓ Achieved {pd.read_csv('final_best_model.csv')['test_r2'].values[0]:.1%} prediction accuracy (R²)
✓ Average prediction error: ${pd.read_csv('final_best_model.csv')['test_mae'].values[0]:,.0f}
✓ Identified key cost drivers through feature importance
✓ Segmented patients into risk clusters
✓ Production-ready deployment with interactive dashboard

BUSINESS VALUE
--------------
• Accurate cost prediction for resource allocation
• Risk stratification for preventive care
• Budget forecasting and planning
• Patient segment identification
• Claims fraud detection potential

TECHNICAL HIGHLIGHTS
--------------------
• End-to-end ML pipeline implementation
• Comprehensive feature engineering
• Multiple algorithm comparison
• Advanced ensemble methods (XGBoost, LightGBM, Stacking)
• Model interpretability analysis
• Unsupervised learning for segmentation

FILES GENERATED
---------------
- All trained models (.pkl files)
- Performance comparisons (CSV files)
- Visualizations (PNG files)
- Feature importance analysis
- Clustering results
- Evaluation reports

NEXT STEPS
----------
1. Deploy model using Streamlit dashboard (run 8_deployment_app.py)
2. Monitor model performance over time
3. Retrain with new data periodically
4. Integrate with healthcare systems
5. Expand feature set with additional data sources

{'='*70}
        """
        
        with open('FINAL_REPORT.txt', 'w') as f:
            f.write(report_text)
        
        print("✅ Saved: FINAL_REPORT.txt")
        print("\n" + report_text)

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - MODEL EVALUATION")
    print("="*60)
    
    # Initialize evaluator
    evaluator = ModelEvaluator()
    
    # Detailed evaluation
    y_pred, errors = evaluator.detailed_evaluation()
    
    # Create visualizations
    evaluator.create_visualizations(y_pred, errors)
    
    # Business insights
    evaluator.business_insights(y_pred, errors)
    
    # Generate final report
    evaluator.generate_final_report()
    
    print("\n" + "="*60)
    print("✅ MODEL EVALUATION COMPLETE!")
    print("="*60)
    print("\nNext Step: Run 8_deployment_app.py to launch interactive dashboard")
