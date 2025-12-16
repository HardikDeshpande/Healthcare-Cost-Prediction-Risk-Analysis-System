"""
Healthcare Cost Prediction - Classification Models
Binary and Multi-class classification for cost categories
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, precision_score, recall_score, 
                             f1_score, roc_auc_score, confusion_matrix, 
                             classification_report, roc_curve)
import joblib
import warnings
warnings.filterwarnings('ignore')

class ClassificationModels:
    def __init__(self):
        self.binary_models = {}
        self.multi_models = {}
        self.binary_results = {}
        self.multi_results = {}
        self.load_data()
        
    def load_data(self):
        """Load preprocessed data"""
        print("📥 Loading preprocessed data...")
        
        self.X_train = pd.read_csv('X_train_scaled.csv')
        self.X_val = pd.read_csv('X_val_scaled.csv')
        self.X_test = pd.read_csv('X_test_scaled.csv')
        
        # Binary classification targets
        self.y_bin_train = pd.read_csv('y_bin_train.csv').values.ravel()
        self.y_bin_val = pd.read_csv('y_bin_val.csv').values.ravel()
        self.y_bin_test = pd.read_csv('y_bin_test.csv').values.ravel()
        
        # Multi-class classification targets
        self.y_multi_train = pd.read_csv('y_multi_train.csv').values.ravel()
        self.y_multi_val = pd.read_csv('y_multi_val.csv').values.ravel()
        self.y_multi_test = pd.read_csv('y_multi_test.csv').values.ravel()
        
        print(f"✅ Data loaded successfully")
        print(f"\nBinary classification distribution (test set):")
        print(pd.Series(self.y_bin_test).value_counts())
        print(f"\nMulti-class distribution (test set):")
        print(pd.Series(self.y_multi_test).value_counts())
    
    def initialize_models(self):
        """Initialize all classification models"""
        print("\n🤖 Initializing classification models...")
        
        # Binary classification models
        self.binary_models = {
            'Logistic Regression': LogisticRegression(max_iter=1000, random_state=42),
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'Naive Bayes': GaussianNB(),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        
        # Multi-class classification models
        self.multi_models = {
            'Logistic Regression': LogisticRegression(
                max_iter=1000, 
                random_state=42
            ),
            'Decision Tree': DecisionTreeClassifier(max_depth=10, random_state=42),
            'Random Forest': RandomForestClassifier(
                n_estimators=100,
                max_depth=15,
                random_state=42,
                n_jobs=-1
            ),
            'Gradient Boosting': GradientBoostingClassifier(
                n_estimators=100,
                learning_rate=0.1,
                max_depth=5,
                random_state=42
            ),
            'SVM': SVC(kernel='rbf', probability=True, random_state=42),
            'Naive Bayes': GaussianNB(),
            'KNN': KNeighborsClassifier(n_neighbors=5)
        }
        
        print(f"✅ Initialized {len(self.binary_models)} models for each task")
    
    def train_binary_model(self, name, model):
        """Train and evaluate binary classification model"""
        print(f"\n{'='*60}")
        print(f"Binary Classification: {name}")
        print(f"{'='*60}")
        
        # Train
        print("⏳ Training...")
        model.fit(self.X_train, self.y_bin_train)
        
        # Predictions
        test_pred = model.predict(self.X_test)
        test_pred_proba = model.predict_proba(self.X_test)[:, 1]
        
        # Metrics
        results = {
            'accuracy': accuracy_score(self.y_bin_test, test_pred),
            'precision': precision_score(self.y_bin_test, test_pred),
            'recall': recall_score(self.y_bin_test, test_pred),
            'f1': f1_score(self.y_bin_test, test_pred),
            'roc_auc': roc_auc_score(self.y_bin_test, test_pred_proba)
        }
        
        print("✅ Training complete!")
        print(f"\n📊 Test Results:")
        print(f"   Accuracy:  {results['accuracy']:.4f}")
        print(f"   Precision: {results['precision']:.4f}")
        print(f"   Recall:    {results['recall']:.4f}")
        print(f"   F1-Score:  {results['f1']:.4f}")
        print(f"   ROC-AUC:   {results['roc_auc']:.4f}")
        
        return model, results
    
    def train_multi_model(self, name, model):
        """Train and evaluate multi-class classification model"""
        print(f"\n{'='*60}")
        print(f"Multi-Class Classification: {name}")
        print(f"{'='*60}")
        
        # Train
        print("⏳ Training...")
        model.fit(self.X_train, self.y_multi_train)
        
        # Predictions
        test_pred = model.predict(self.X_test)
        
        # Metrics
        results = {
            'accuracy': accuracy_score(self.y_multi_test, test_pred),
            'precision': precision_score(self.y_multi_test, test_pred, average='weighted'),
            'recall': recall_score(self.y_multi_test, test_pred, average='weighted'),
            'f1': f1_score(self.y_multi_test, test_pred, average='weighted')
        }
        
        print("✅ Training complete!")
        print(f"\n📊 Test Results:")
        print(f"   Accuracy:  {results['accuracy']:.4f}")
        print(f"   Precision: {results['precision']:.4f}")
        print(f"   Recall:    {results['recall']:.4f}")
        print(f"   F1-Score:  {results['f1']:.4f}")
        
        return model, results
    
    def train_all_binary(self):
        """Train all binary classification models"""
        print("\n" + "="*60)
        print("TRAINING BINARY CLASSIFICATION MODELS")
        print("="*60)
        
        for name, model in self.binary_models.items():
            trained_model, results = self.train_binary_model(name, model)
            self.binary_models[name] = trained_model
            self.binary_results[name] = results
    
    def train_all_multi(self):
        """Train all multi-class classification models"""
        print("\n" + "="*60)
        print("TRAINING MULTI-CLASS CLASSIFICATION MODELS")
        print("="*60)
        
        for name, model in self.multi_models.items():
            trained_model, results = self.train_multi_model(name, model)
            self.multi_models[name] = trained_model
            self.multi_results[name] = results
    
    def compare_binary_models(self):
        """Compare binary classification models"""
        print("\n" + "="*60)
        print("BINARY CLASSIFICATION COMPARISON")
        print("="*60)
        
        comparison = pd.DataFrame(self.binary_results).T
        comparison = comparison.sort_values('f1', ascending=False)
        
        print("\n📊 Test Performance (sorted by F1-Score):")
        print(comparison)
        
        comparison.to_csv('binary_classification_comparison.csv')
        print("\n✅ Saved: binary_classification_comparison.csv")
        
        # Visualize
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        models = comparison.index.tolist()
        
        # F1 and Accuracy
        x = np.arange(len(models))
        width = 0.35
        
        axes[0].bar(x - width/2, comparison['accuracy'], width, label='Accuracy', alpha=0.8)
        axes[0].bar(x + width/2, comparison['f1'], width, label='F1-Score', alpha=0.8)
        axes[0].set_xlabel('Models')
        axes[0].set_ylabel('Score')
        axes[0].set_title('Binary Classification: Accuracy vs F1-Score')
        axes[0].set_xticks(x)
        axes[0].set_xticklabels(models, rotation=45, ha='right')
        axes[0].legend()
        axes[0].grid(axis='y', alpha=0.3)
        
        # ROC-AUC
        axes[1].barh(models, comparison['roc_auc'], color='green')
        axes[1].set_xlabel('ROC-AUC Score')
        axes[1].set_title('Binary Classification: ROC-AUC')
        axes[1].invert_yaxis()
        
        plt.tight_layout()
        plt.savefig('binary_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: binary_comparison.png")
        plt.close()
        
        return comparison
    
    def compare_multi_models(self):
        """Compare multi-class classification models"""
        print("\n" + "="*60)
        print("MULTI-CLASS CLASSIFICATION COMPARISON")
        print("="*60)
        
        comparison = pd.DataFrame(self.multi_results).T
        comparison = comparison.sort_values('f1', ascending=False)
        
        print("\n📊 Test Performance (sorted by F1-Score):")
        print(comparison)
        
        comparison.to_csv('multiclass_classification_comparison.csv')
        print("\n✅ Saved: multiclass_classification_comparison.csv")
        
        # Visualize
        fig, ax = plt.subplots(figsize=(12, 6))
        
        models = comparison.index.tolist()
        x = np.arange(len(models))
        width = 0.2
        
        ax.bar(x - 1.5*width, comparison['accuracy'], width, label='Accuracy', alpha=0.8)
        ax.bar(x - 0.5*width, comparison['precision'], width, label='Precision', alpha=0.8)
        ax.bar(x + 0.5*width, comparison['recall'], width, label='Recall', alpha=0.8)
        ax.bar(x + 1.5*width, comparison['f1'], width, label='F1-Score', alpha=0.8)
        
        ax.set_xlabel('Models')
        ax.set_ylabel('Score')
        ax.set_title('Multi-Class Classification: Performance Metrics')
        ax.set_xticks(x)
        ax.set_xticklabels(models, rotation=45, ha='right')
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('multiclass_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: multiclass_comparison.png")
        plt.close()
        
        return comparison
    
    def plot_confusion_matrices(self):
        """Plot confusion matrices for best models"""
        print("\n📊 Creating confusion matrices...")
        
        # Get best models
        best_binary_name = max(self.binary_results, key=lambda x: self.binary_results[x]['f1'])
        best_multi_name = max(self.multi_results, key=lambda x: self.multi_results[x]['f1'])
        
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Binary confusion matrix
        binary_pred = self.binary_models[best_binary_name].predict(self.X_test)
        cm_binary = confusion_matrix(self.y_bin_test, binary_pred)
        sns.heatmap(cm_binary, annot=True, fmt='d', cmap='Blues', ax=axes[0])
        axes[0].set_title(f'Binary Classification\n{best_binary_name}')
        axes[0].set_xlabel('Predicted')
        axes[0].set_ylabel('Actual')
        
        # Multi-class confusion matrix
        multi_pred = self.multi_models[best_multi_name].predict(self.X_test)
        cm_multi = confusion_matrix(self.y_multi_test, multi_pred)
        sns.heatmap(cm_multi, annot=True, fmt='d', cmap='Greens', ax=axes[1])
        axes[1].set_title(f'Multi-Class Classification\n{best_multi_name}')
        axes[1].set_xlabel('Predicted')
        axes[1].set_ylabel('Actual')
        
        plt.tight_layout()
        plt.savefig('confusion_matrices.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: confusion_matrices.png")
        plt.close()
    
    def save_models(self):
        """Save all trained models"""
        print("\n💾 Saving models...")
        
        for name, model in self.binary_models.items():
            filename = f"model_binary_{name.replace(' ', '_').lower()}.pkl"
            joblib.dump(model, filename)
        
        for name, model in self.multi_models.items():
            filename = f"model_multi_{name.replace(' ', '_').lower()}.pkl"
            joblib.dump(model, filename)
        
        print("✅ All classification models saved!")
    
    def get_best_models(self):
        """Return best models"""
        best_binary_name = max(self.binary_results, key=lambda x: self.binary_results[x]['f1'])
        best_multi_name = max(self.multi_results, key=lambda x: self.multi_results[x]['f1'])
        
        print(f"\n🏆 Best Binary Model: {best_binary_name}")
        print(f"   F1-Score: {self.binary_results[best_binary_name]['f1']:.4f}")
        
        print(f"\n🏆 Best Multi-Class Model: {best_multi_name}")
        print(f"   F1-Score: {self.multi_results[best_multi_name]['f1']:.4f}")
        
        # Save best models
        joblib.dump(self.binary_models[best_binary_name], 'best_binary_model.pkl')
        joblib.dump(self.multi_models[best_multi_name], 'best_multi_model.pkl')

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - CLASSIFICATION MODELS")
    print("="*60)
    
    # Initialize
    clf = ClassificationModels()
    
    # Initialize models
    clf.initialize_models()
    
    # Train binary models
    clf.train_all_binary()
    
    # Train multi-class models
    clf.train_all_multi()
    
    # Compare models
    clf.compare_binary_models()
    clf.compare_multi_models()
    
    # Plot confusion matrices
    clf.plot_confusion_matrices()
    
    # Get best models
    clf.get_best_models()
    
    # Save models
    clf.save_models()
    
    print("\n" + "="*60)
    print("✅ CLASSIFICATION MODELING COMPLETE!")
    print("="*60)
    print("\nNext Step: Run 5_clustering_analysis.py")
