"""
Healthcare Cost Prediction - Clustering Analysis
Unsupervised learning to identify patient segments
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.cluster import KMeans, DBSCAN, AgglomerativeClustering
from sklearn.mixture import GaussianMixture
from sklearn.metrics import silhouette_score, davies_bouldin_score, calinski_harabasz_score
from sklearn.decomposition import PCA
import joblib
import warnings
warnings.filterwarnings('ignore')

class ClusteringAnalysis:
    def __init__(self):
        self.load_data()
        self.clusters = {}
        
    def load_data(self):
        """Load preprocessed data"""
        print("📥 Loading data for clustering...")
        
        # Use scaled features for clustering
        self.X_train = pd.read_csv('X_train_scaled.csv')
        self.y_train = pd.read_csv('y_reg_train.csv').values.ravel()
        
        # Also load original featured data for interpretation
        self.df_original = pd.read_csv('insurance_featured.csv')
        
        print(f"✅ Data loaded: {self.X_train.shape[0]} samples, {self.X_train.shape[1]} features")
    
    def find_optimal_k(self, max_k=10):
        """Find optimal number of clusters using elbow method"""
        print("\n" + "="*60)
        print("FINDING OPTIMAL NUMBER OF CLUSTERS")
        print("="*60)
        
        inertias = []
        silhouette_scores = []
        k_range = range(2, max_k + 1)
        
        print("\n⏳ Testing different values of k...")
        
        for k in k_range:
            kmeans = KMeans(n_clusters=k, random_state=42, n_init=10)
            kmeans.fit(self.X_train)
            
            inertias.append(kmeans.inertia_)
            silhouette_scores.append(silhouette_score(self.X_train, kmeans.labels_))
            
            print(f"k={k}: Inertia={kmeans.inertia_:.2f}, Silhouette={silhouette_scores[-1]:.4f}")
        
        # Plot elbow curve
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        axes[0].plot(k_range, inertias, 'bo-', linewidth=2, markersize=8)
        axes[0].set_xlabel('Number of Clusters (k)')
        axes[0].set_ylabel('Inertia')
        axes[0].set_title('Elbow Method')
        axes[0].grid(True, alpha=0.3)
        
        axes[1].plot(k_range, silhouette_scores, 'go-', linewidth=2, markersize=8)
        axes[1].set_xlabel('Number of Clusters (k)')
        axes[1].set_ylabel('Silhouette Score')
        axes[1].set_title('Silhouette Score Method')
        axes[1].grid(True, alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('optimal_clusters.png', dpi=300, bbox_inches='tight')
        print("\n✅ Saved: optimal_clusters.png")
        plt.close()
        
        # Recommend optimal k
        optimal_k = k_range[np.argmax(silhouette_scores)]
        print(f"\n💡 Recommended k: {optimal_k} (based on silhouette score)")
        
        return optimal_k
    
    def perform_kmeans(self, n_clusters=4):
        """Perform K-Means clustering"""
        print("\n" + "="*60)
        print(f"K-MEANS CLUSTERING (k={n_clusters})")
        print("="*60)
        
        print("\n⏳ Training K-Means...")
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        labels = kmeans.fit_predict(self.X_train)
        
        # Evaluation metrics
        silhouette = silhouette_score(self.X_train, labels)
        davies_bouldin = davies_bouldin_score(self.X_train, labels)
        calinski = calinski_harabasz_score(self.X_train, labels)
        
        print("✅ K-Means complete!")
        print(f"\n📊 Clustering Metrics:")
        print(f"   Silhouette Score: {silhouette:.4f}")
        print(f"   Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"   Calinski-Harabasz Score: {calinski:.2f}")
        
        self.clusters['kmeans'] = {
            'model': kmeans,
            'labels': labels,
            'metrics': {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski': calinski
            }
        }
        
        return kmeans, labels
    
    def perform_gmm(self, n_components=4):
        """Perform Gaussian Mixture Model clustering"""
        print("\n" + "="*60)
        print(f"GAUSSIAN MIXTURE MODEL (components={n_components})")
        print("="*60)
        
        print("\n⏳ Training GMM...")
        gmm = GaussianMixture(n_components=n_components, random_state=42)
        labels = gmm.fit_predict(self.X_train)
        
        # Evaluation metrics
        silhouette = silhouette_score(self.X_train, labels)
        davies_bouldin = davies_bouldin_score(self.X_train, labels)
        calinski = calinski_harabasz_score(self.X_train, labels)
        
        print("✅ GMM complete!")
        print(f"\n📊 Clustering Metrics:")
        print(f"   Silhouette Score: {silhouette:.4f}")
        print(f"   Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"   Calinski-Harabasz Score: {calinski:.2f}")
        print(f"   BIC: {gmm.bic(self.X_train):.2f}")
        print(f"   AIC: {gmm.aic(self.X_train):.2f}")
        
        self.clusters['gmm'] = {
            'model': gmm,
            'labels': labels,
            'metrics': {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski': calinski,
                'bic': gmm.bic(self.X_train),
                'aic': gmm.aic(self.X_train)
            }
        }
        
        return gmm, labels
    
    def perform_hierarchical(self, n_clusters=4):
        """Perform Hierarchical clustering"""
        print("\n" + "="*60)
        print(f"HIERARCHICAL CLUSTERING (clusters={n_clusters})")
        print("="*60)
        
        print("\n⏳ Training Hierarchical clustering...")
        hierarchical = AgglomerativeClustering(n_clusters=n_clusters)
        labels = hierarchical.fit_predict(self.X_train)
        
        # Evaluation metrics
        silhouette = silhouette_score(self.X_train, labels)
        davies_bouldin = davies_bouldin_score(self.X_train, labels)
        calinski = calinski_harabasz_score(self.X_train, labels)
        
        print("✅ Hierarchical clustering complete!")
        print(f"\n📊 Clustering Metrics:")
        print(f"   Silhouette Score: {silhouette:.4f}")
        print(f"   Davies-Bouldin Index: {davies_bouldin:.4f}")
        print(f"   Calinski-Harabasz Score: {calinski:.2f}")
        
        self.clusters['hierarchical'] = {
            'model': hierarchical,
            'labels': labels,
            'metrics': {
                'silhouette': silhouette,
                'davies_bouldin': davies_bouldin,
                'calinski': calinski
            }
        }
        
        return hierarchical, labels
    
    def visualize_clusters(self, method='kmeans'):
        """Visualize clusters using PCA"""
        print(f"\n📊 Visualizing {method.upper()} clusters...")
        
        labels = self.clusters[method]['labels']
        
        # PCA for visualization
        pca = PCA(n_components=2, random_state=42)
        X_pca = pca.fit_transform(self.X_train)
        
        # Create visualization
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        
        # Cluster visualization
        scatter = axes[0].scatter(X_pca[:, 0], X_pca[:, 1], 
                                  c=labels, cmap='viridis', 
                                  alpha=0.6, edgecolors='black', linewidth=0.5)
        axes[0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
        axes[0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
        axes[0].set_title(f'{method.upper()}: Cluster Visualization (PCA)')
        plt.colorbar(scatter, ax=axes[0], label='Cluster')
        
        # Cost distribution by cluster
        cluster_df = pd.DataFrame({
            'cluster': labels,
            'charges': self.y_train
        })
        
        cluster_df.boxplot(column='charges', by='cluster', ax=axes[1])
        axes[1].set_xlabel('Cluster')
        axes[1].set_ylabel('Medical Charges ($)')
        axes[1].set_title(f'{method.upper()}: Cost Distribution by Cluster')
        
        plt.suptitle('')
        plt.tight_layout()
        plt.savefig(f'clusters_{method}.png', dpi=300, bbox_inches='tight')
        print(f"✅ Saved: clusters_{method}.png")
        plt.close()
    
    def analyze_cluster_profiles(self, method='kmeans'):
        """Analyze characteristics of each cluster"""
        print(f"\n" + "="*60)
        print(f"CLUSTER PROFILE ANALYSIS ({method.upper()})")
        print("="*60)
        
        labels = self.clusters[method]['labels']
        
        # Create dataframe with clusters and original data
        cluster_df = self.X_train.copy()
        cluster_df['cluster'] = labels
        cluster_df['charges'] = self.y_train
        
        # Statistical summary by cluster
        print("\n📊 Cluster Statistics:")
        
        for cluster_id in sorted(cluster_df['cluster'].unique()):
            cluster_data = cluster_df[cluster_df['cluster'] == cluster_id]
            
            print(f"\n{'='*50}")
            print(f"CLUSTER {cluster_id}")
            print(f"{'='*50}")
            print(f"Size: {len(cluster_data)} patients ({len(cluster_data)/len(cluster_df)*100:.1f}%)")
            print(f"\nMedical Charges:")
            print(f"  Mean: ${cluster_data['charges'].mean():,.2f}")
            print(f"  Median: ${cluster_data['charges'].median():,.2f}")
            print(f"  Std: ${cluster_data['charges'].std():,.2f}")
            print(f"  Min: ${cluster_data['charges'].min():,.2f}")
            print(f"  Max: ${cluster_data['charges'].max():,.2f}")
        
        # Save cluster profiles
        profiles = cluster_df.groupby('cluster').agg({
            'charges': ['count', 'mean', 'median', 'std', 'min', 'max']
        }).round(2)
        
        profiles.to_csv(f'cluster_profiles_{method}.csv')
        print(f"\n✅ Saved: cluster_profiles_{method}.csv")
        
        return profiles
    
    def compare_clustering_methods(self):
        """Compare all clustering methods"""
        print("\n" + "="*60)
        print("CLUSTERING METHODS COMPARISON")
        print("="*60)
        
        comparison = pd.DataFrame({
            method: self.clusters[method]['metrics']
            for method in self.clusters.keys()
        }).T
        
        print("\n📊 Comparison Metrics:")
        print(comparison)
        
        comparison.to_csv('clustering_comparison.csv')
        print("\n✅ Saved: clustering_comparison.csv")
        
        # Visualize comparison
        fig, ax = plt.subplots(figsize=(10, 6))
        
        methods = list(self.clusters.keys())
        x = np.arange(len(methods))
        width = 0.25
        
        ax.bar(x - width, comparison['silhouette'], width, 
               label='Silhouette', alpha=0.8)
        ax.bar(x, comparison['davies_bouldin'], width, 
               label='Davies-Bouldin', alpha=0.8)
        ax.bar(x + width, comparison['calinski']/1000, width, 
               label='Calinski-Harabasz (÷1000)', alpha=0.8)
        
        ax.set_xlabel('Clustering Method')
        ax.set_ylabel('Score')
        ax.set_title('Clustering Methods Comparison')
        ax.set_xticks(x)
        ax.set_xticklabels([m.upper() for m in methods])
        ax.legend()
        ax.grid(axis='y', alpha=0.3)
        
        plt.tight_layout()
        plt.savefig('clustering_methods_comparison.png', dpi=300, bbox_inches='tight')
        print("✅ Saved: clustering_methods_comparison.png")
        plt.close()
    
    def save_models(self):
        """Save clustering models"""
        print("\n💾 Saving clustering models...")
        
        for method, data in self.clusters.items():
            joblib.dump(data['model'], f'clustering_{method}.pkl')
            
            # Save labels
            labels_df = pd.DataFrame({
                'cluster': data['labels']
            })
            labels_df.to_csv(f'cluster_labels_{method}.csv', index=False)
        
        print("✅ All clustering models saved!")

# Main execution
if __name__ == "__main__":
    print("\n" + "="*60)
    print("HEALTHCARE COST PREDICTION - CLUSTERING ANALYSIS")
    print("="*60)
    
    # Initialize
    clustering = ClusteringAnalysis()
    
    # Find optimal k
    optimal_k = clustering.find_optimal_k(max_k=10)
    
    # Perform clustering with different methods
    clustering.perform_kmeans(n_clusters=optimal_k)
    clustering.perform_gmm(n_components=optimal_k)
    clustering.perform_hierarchical(n_clusters=optimal_k)
    
    # Visualize clusters
    for method in ['kmeans', 'gmm', 'hierarchical']:
        clustering.visualize_clusters(method=method)
        clustering.analyze_cluster_profiles(method=method)
    
    # Compare methods
    clustering.compare_clustering_methods()
    
    # Save models
    clustering.save_models()
    
    print("\n" + "="*60)
    print("✅ CLUSTERING ANALYSIS COMPLETE!")
    print("="*60)
    print("\nNext Step: Run 6_ensemble_models.py")
