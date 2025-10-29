"""
Modular Clustering Analysis Pipeline

A comprehensive clustering analysis system implementing multiple unsupervised learning
algorithms with proper data preprocessing, evaluation metrics, and visualization
capabilities. Designed for production use with robust error handling and modular
architecture.

Author: Data Science Team
Date: September 2025
"""

import logging
import warnings
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union, Any

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from scipy.cluster.hierarchy import dendrogram, linkage
from scipy.spatial.distance import pdist
from sklearn.cluster import DBSCAN, KMeans, AgglomerativeClustering
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import silhouette_score, calinski_harabasz_score
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.impute import SimpleImputer

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Suppress warnings for cleaner output
warnings.filterwarnings('ignore', category=FutureWarning)
warnings.filterwarnings('ignore', category=UserWarning)


class DataLoader:
    """Handles data loading and initial validation."""

    @staticmethod
    def load_data(file_path: Union[str, Path]) -> pd.DataFrame:
        """
        Load data from various file formats with comprehensive error handling.

        Args:
            file_path: Path to the data file

        Returns:
            Loaded DataFrame

        Raises:
            FileNotFoundError: If file doesn't exist
            ValueError: If file format is unsupported or data is invalid
            pd.errors.EmptyDataError: If file is empty
        """
        file_path = Path(file_path)
        
        if not file_path.exists():
            raise FileNotFoundError(f"Data file not found: {file_path}")
        
        if file_path.stat().st_size == 0:
            raise pd.errors.EmptyDataError("The data file is empty")
        
        try:
            file_extension = file_path.suffix.lower()
            
            if file_extension == '.csv':
                df = pd.read_csv(file_path)
            elif file_extension in ['.xlsx', '.xls']:
                df = pd.read_excel(file_path)
            elif file_extension == '.json':
                df = pd.read_json(file_path)
            elif file_extension == '.parquet':
                df = pd.read_parquet(file_path)
            else:
                raise ValueError(f"Unsupported file format: {file_extension}")
            
            if df.empty:
                raise pd.errors.EmptyDataError("The loaded DataFrame is empty")
            
            logger.info(f"Successfully loaded data: {df.shape[0]} rows, {df.shape[1]} columns")
            return df
            
        except Exception as e:
            logger.error(f"Error loading data from {file_path}: {str(e)}")
            raise


class DataPreprocessor:
    """Handles data preprocessing and feature engineering."""

    def __init__(self, scaling_method: str = 'standard'):
        """
        Initialize the preprocessor.

        Args:
            scaling_method: Scaling method ('standard', 'robust', 'minmax')
        """
        self.scaling_method = scaling_method
        self.scaler = None
        self.imputer = None
        self.feature_names = None
        
        if scaling_method == 'standard':
            self.scaler = StandardScaler()
        elif scaling_method == 'robust':
            self.scaler = RobustScaler()
        else:
            raise ValueError(f"Unsupported scaling method: {scaling_method}")

    def preprocess_data(
        self, 
        df: pd.DataFrame,
        target_columns: Optional[List[str]] = None,
        handle_missing: str = 'median'
    ) -> Tuple[np.ndarray, List[str]]:
        """
        Preprocess data for clustering analysis.

        Args:
            df: Input DataFrame
            target_columns: Specific columns to use for clustering
            handle_missing: Strategy for handling missing values

        Returns:
            Tuple of (processed_data, feature_names)

        Raises:
            ValueError: If invalid parameters or data issues
        """
        if df.empty:
            raise ValueError("Input DataFrame is empty")
        
        # Select numeric columns or specified columns
        if target_columns:
            numeric_df = df[target_columns].select_dtypes(include=[np.number])
            if numeric_df.empty:
                raise ValueError("No numeric columns found in target_columns")
        else:
            numeric_df = df.select_dtypes(include=[np.number])
            if numeric_df.empty:
                raise ValueError("No numeric columns found in the dataset")
        
        self.feature_names = numeric_df.columns.tolist()
        logger.info(f"Using {len(self.feature_names)} features: {self.feature_names}")
        
        # Handle missing values
        if numeric_df.isnull().sum().sum() > 0:
            logger.warning(f"Found {numeric_df.isnull().sum().sum()} missing values")
            self.imputer = SimpleImputer(strategy=handle_missing)
            numeric_data = self.imputer.fit_transform(numeric_df)
        else:
            numeric_data = numeric_df.values
        
        # Scale the data
        scaled_data = self.scaler.fit_transform(numeric_data)
        
        logger.info(f"Data preprocessing completed: {scaled_data.shape}")
        return scaled_data, self.feature_names


class ClusteringModels:
    """Implements various clustering algorithms."""

    def __init__(self):
        """Initialize clustering models."""
        self.models = {}
        self.model_results = {}

    def kmeans_clustering(
        self, 
        data: np.ndarray, 
        n_clusters: int = 3,
        random_state: int = 42
    ) -> Tuple[np.ndarray, KMeans]:
        """
        Perform K-Means clustering.

        Args:
            data: Preprocessed data
            n_clusters: Number of clusters
            random_state: Random state for reproducibility

        Returns:
            Tuple of (cluster_labels, fitted_model)
        """
        try:
            model = KMeans(
                n_clusters=n_clusters,
                random_state=random_state,
                n_init=10,
                max_iter=300
            )
            labels = model.fit_predict(data)
            
            self.models['kmeans'] = model
            self.model_results['kmeans'] = {
                'labels': labels,
                'n_clusters': n_clusters,
                'inertia': model.inertia_
            }
            
            logger.info(f"K-Means clustering completed with {n_clusters} clusters")
            return labels, model
            
        except Exception as e:
            logger.error(f"Error in K-Means clustering: {str(e)}")
            raise

    def dbscan_clustering(
        self, 
        data: np.ndarray, 
        eps: float = 0.5,
        min_samples: int = 5
    ) -> Tuple[np.ndarray, DBSCAN]:
        """
        Perform DBSCAN clustering.

        Args:
            data: Preprocessed data
            eps: Maximum distance between two samples
            min_samples: Minimum number of samples in a neighborhood

        Returns:
            Tuple of (cluster_labels, fitted_model)
        """
        try:
            model = DBSCAN(eps=eps, min_samples=min_samples)
            labels = model.fit_predict(data)
            
            n_clusters = len(set(labels)) - (1 if -1 in labels else 0)
            n_noise = list(labels).count(-1)
            
            self.models['dbscan'] = model
            self.model_results['dbscan'] = {
                'labels': labels,
                'n_clusters': n_clusters,
                'n_noise': n_noise,
                'eps': eps,
                'min_samples': min_samples
            }
            
            logger.info(f"DBSCAN clustering completed: {n_clusters} clusters, {n_noise} noise points")
            return labels, model
            
        except Exception as e:
            logger.error(f"Error in DBSCAN clustering: {str(e)}")
            raise

    def hierarchical_clustering(
        self, 
        data: np.ndarray, 
        n_clusters: int = 3,
        linkage_method: str = 'ward'
    ) -> Tuple[np.ndarray, AgglomerativeClustering]:
        """
        Perform Hierarchical clustering.

        Args:
            data: Preprocessed data
            n_clusters: Number of clusters
            linkage_method: Linkage criterion

        Returns:
            Tuple of (cluster_labels, fitted_model)
        """
        try:
            model = AgglomerativeClustering(
                n_clusters=n_clusters,
                linkage=linkage_method
            )
            labels = model.fit_predict(data)
            
            self.models['hierarchical'] = model
            self.model_results['hierarchical'] = {
                'labels': labels,
                'n_clusters': n_clusters,
                'linkage': linkage_method
            }
            
            logger.info(f"Hierarchical clustering completed with {n_clusters} clusters")
            return labels, model
            
        except Exception as e:
            logger.error(f"Error in Hierarchical clustering: {str(e)}")
            raise


class ClusteringEvaluator:
    """Evaluates clustering results using various metrics."""

    @staticmethod
    def evaluate_clustering(
        data: np.ndarray, 
        labels: np.ndarray, 
        algorithm_name: str
    ) -> Dict[str, float]:
        """
        Evaluate clustering results using multiple metrics.

        Args:
            data: Original data
            labels: Cluster labels
            algorithm_name: Name of the clustering algorithm

        Returns:
            Dictionary of evaluation metrics
        """
        metrics = {}
        
        try:
            # Check if we have valid clusters (more than 1 unique label, excluding noise)
            unique_labels = set(labels)
            if -1 in unique_labels:
                unique_labels.remove(-1)  # Remove noise label for DBSCAN
            
            if len(unique_labels) > 1:
                # Silhouette Score
                if len(unique_labels) < len(labels):  # Avoid silhouette score if all points are in one cluster
                    metrics['silhouette_score'] = silhouette_score(data, labels)
                else:
                    metrics['silhouette_score'] = -1  # Invalid score
                
                # Calinski-Harabasz Score
                metrics['calinski_harabasz_score'] = calinski_harabasz_score(data, labels)
                
                # Number of clusters
                metrics['n_clusters'] = len(unique_labels)
                
                # Cluster distribution
                unique, counts = np.unique(labels, return_counts=True)
                metrics['cluster_sizes'] = dict(zip(unique, counts))
                
            else:
                logger.warning(f"Only one cluster found for {algorithm_name}")
                metrics['silhouette_score'] = -1
                metrics['calinski_harabasz_score'] = -1
                metrics['n_clusters'] = len(unique_labels)
                metrics['cluster_sizes'] = {0: len(labels)}
            
            logger.info(f"Evaluation completed for {algorithm_name}")
            return metrics
            
        except Exception as e:
            logger.error(f"Error evaluating {algorithm_name}: {str(e)}")
            return {
                'silhouette_score': -1,
                'calinski_harabasz_score': -1,
                'n_clusters': -1,
                'error': str(e)
            }

    @staticmethod
    def elbow_method(
        data: np.ndarray, 
        max_clusters: int = 10,
        random_state: int = 42
    ) -> Tuple[List[int], List[float]]:
        """
        Perform elbow method analysis for optimal K.

        Args:
            data: Preprocessed data
            max_clusters: Maximum number of clusters to test
            random_state: Random state for reproducibility

        Returns:
            Tuple of (k_values, inertias)
        """
        try:
            k_values = range(2, min(max_clusters + 1, len(data)))
            inertias = []
            
            for k in k_values:
                kmeans = KMeans(
                    n_clusters=k, 
                    random_state=random_state,
                    n_init=10
                )
                kmeans.fit(data)
                inertias.append(kmeans.inertia_)
            
            logger.info(f"Elbow method analysis completed for k=2 to k={max(k_values)}")
            return list(k_values), inertias
            
        except Exception as e:
            logger.error(f"Error in elbow method: {str(e)}")
            raise


class ClusteringVisualizer:
    """Handles all visualization tasks for clustering analysis."""

    def __init__(self, figsize: Tuple[int, int] = (15, 10)):
        """
        Initialize the visualizer.

        Args:
            figsize: Default figure size for plots
        """
        self.figsize = figsize
        plt.style.use('seaborn-v0_8')
        sns.set_palette("husl")

    def plot_clusters_2d(
        self, 
        data: np.ndarray,
        labels: np.ndarray,
        method: str = 'pca',
        algorithm_name: str = 'Clustering',
        feature_names: Optional[List[str]] = None
    ) -> plt.Figure:
        """
        Visualize clusters in 2D using dimensionality reduction.

        Args:
            data: Original data
            labels: Cluster labels
            method: Dimensionality reduction method ('pca' or 'tsne')
            algorithm_name: Name of clustering algorithm
            feature_names: Names of features

        Returns:
            Matplotlib figure object
        """
        try:
            fig, (ax1, ax2) = plt.subplots(1, 2, figsize=self.figsize)
            
            # Apply dimensionality reduction
            if method.lower() == 'pca':
                reducer = PCA(n_components=2, random_state=42)
                reduced_data = reducer.fit_transform(data)
                method_name = 'PCA'
                explained_var = reducer.explained_variance_ratio_
                ax1.set_xlabel(f'PC1 ({explained_var[0]:.2%} variance)')
                ax1.set_ylabel(f'PC2 ({explained_var[1]:.2%} variance)')
            elif method.lower() == 'tsne':
                reducer = TSNE(n_components=2, random_state=42, perplexity=30)
                reduced_data = reducer.fit_transform(data)
                method_name = 't-SNE'
                ax1.set_xlabel('t-SNE 1')
                ax1.set_ylabel('t-SNE 2')
            else:
                raise ValueError(f"Unsupported dimensionality reduction method: {method}")
            
            # Plot clusters
            unique_labels = set(labels)
            colors = plt.cm.Set3(np.linspace(0, 1, len(unique_labels)))
            
            for label, color in zip(unique_labels, colors):
                if label == -1:  # Noise points (DBSCAN)
                    mask = labels == label
                    ax1.scatter(
                        reduced_data[mask, 0], 
                        reduced_data[mask, 1],
                        c='black', 
                        marker='x', 
                        s=50, 
                        alpha=0.6,
                        label='Noise'
                    )
                else:
                    mask = labels == label
                    ax1.scatter(
                        reduced_data[mask, 0], 
                        reduced_data[mask, 1],
                        c=[color], 
                        s=50, 
                        alpha=0.7,
                        label=f'Cluster {label}'
                    )
            
            ax1.set_title(f'{algorithm_name} - {method_name} Visualization')
            ax1.legend()
            ax1.grid(True, alpha=0.3)
            
            # Cluster size distribution
            unique, counts = np.unique(labels, return_counts=True)
            bars = ax2.bar(range(len(unique)), counts, 
                          color=colors[:len(unique)], alpha=0.7)
            ax2.set_xlabel('Cluster ID')
            ax2.set_ylabel('Number of Points')
            ax2.set_title('Cluster Size Distribution')
            ax2.set_xticks(range(len(unique)))
            ax2.set_xticklabels([f'{label}' if label != -1 else 'Noise' 
                                for label in unique])
            
            # Add value labels on bars
            for bar, count in zip(bars, counts):
                ax2.text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.5,
                        str(count), ha='center', va='bottom')
            
            ax2.grid(True, alpha=0.3)
            plt.tight_layout()
            
            logger.info(f"2D cluster visualization created using {method_name}")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating 2D cluster plot: {str(e)}")
            raise

    def plot_elbow_curve(
        self, 
        k_values: List[int], 
        inertias: List[float]
    ) -> plt.Figure:
        """
        Plot the elbow curve for K-means clustering.

        Args:
            k_values: List of K values
            inertias: List of corresponding inertias

        Returns:
            Matplotlib figure object
        """
        try:
            fig, ax = plt.subplots(figsize=(10, 6))
            
            ax.plot(k_values, inertias, 'bo-', linewidth=2, markersize=8)
            ax.set_xlabel('Number of Clusters (k)')
            ax.set_ylabel('Within-Cluster Sum of Squares (WCSS)')
            ax.set_title('Elbow Method for Optimal k')
            ax.grid(True, alpha=0.3)
            
            # Add value annotations
            for k, inertia in zip(k_values, inertias):
                ax.annotate(f'{inertia:.0f}', 
                           (k, inertia), 
                           textcoords="offset points", 
                           xytext=(0,10), 
                           ha='center')
            
            plt.tight_layout()
            logger.info("Elbow curve plot created")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating elbow curve: {str(e)}")
            raise

    def plot_dendrogram(
        self, 
        data: np.ndarray, 
        max_samples: int = 1000
    ) -> plt.Figure:
        """
        Plot dendrogram for hierarchical clustering.

        Args:
            data: Data for clustering
            max_samples: Maximum samples to use (for performance)

        Returns:
            Matplotlib figure object
        """
        try:
            # Sample data if too large
            if len(data) > max_samples:
                indices = np.random.choice(len(data), max_samples, replace=False)
                sample_data = data[indices]
                logger.info(f"Sampling {max_samples} points for dendrogram")
            else:
                sample_data = data
            
            fig, ax = plt.subplots(figsize=(12, 8))
            
            # Compute linkage matrix
            linkage_matrix = linkage(sample_data, method='ward')
            
            # Plot dendrogram
            dendrogram(
                linkage_matrix,
                ax=ax,
                truncate_mode='lastp',
                p=30,
                show_leaf_counts=True,
                leaf_font_size=10
            )
            
            ax.set_title('Hierarchical Clustering Dendrogram')
            ax.set_xlabel('Sample Index or (Cluster Size)')
            ax.set_ylabel('Distance')
            
            plt.tight_layout()
            logger.info("Dendrogram plot created")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating dendrogram: {str(e)}")
            raise

    def plot_evaluation_comparison(
        self, 
        evaluation_results: Dict[str, Dict[str, float]]
    ) -> plt.Figure:
        """
        Compare evaluation metrics across algorithms.

        Args:
            evaluation_results: Dictionary of algorithm results

        Returns:
            Matplotlib figure object
        """
        try:
            fig, axes = plt.subplots(1, 3, figsize=(18, 6))
            
            algorithms = list(evaluation_results.keys())
            
            # Silhouette scores
            silhouette_scores = [
                evaluation_results[alg].get('silhouette_score', 0) 
                for alg in algorithms
            ]
            bars1 = axes[0].bar(algorithms, silhouette_scores, alpha=0.7, color='skyblue')
            axes[0].set_title('Silhouette Score Comparison')
            axes[0].set_ylabel('Silhouette Score')
            axes[0].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, score in zip(bars1, silhouette_scores):
                if score > 0:
                    axes[0].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.01,
                               f'{score:.3f}', ha='center', va='bottom')
            
            # Calinski-Harabasz scores
            ch_scores = [
                evaluation_results[alg].get('calinski_harabasz_score', 0) 
                for alg in algorithms
            ]
            bars2 = axes[1].bar(algorithms, ch_scores, alpha=0.7, color='lightcoral')
            axes[1].set_title('Calinski-Harabasz Score Comparison')
            axes[1].set_ylabel('CH Score')
            axes[1].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, score in zip(bars2, ch_scores):
                if score > 0:
                    axes[1].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 5,
                               f'{score:.1f}', ha='center', va='bottom')
            
            # Number of clusters
            n_clusters = [
                evaluation_results[alg].get('n_clusters', 0) 
                for alg in algorithms
            ]
            bars3 = axes[2].bar(algorithms, n_clusters, alpha=0.7, color='lightgreen')
            axes[2].set_title('Number of Clusters')
            axes[2].set_ylabel('Count')
            axes[2].tick_params(axis='x', rotation=45)
            
            # Add value labels
            for bar, count in zip(bars3, n_clusters):
                axes[2].text(bar.get_x() + bar.get_width()/2, bar.get_height() + 0.1,
                           str(count), ha='center', va='bottom')
            
            plt.tight_layout()
            logger.info("Evaluation comparison plot created")
            return fig
            
        except Exception as e:
            logger.error(f"Error creating evaluation comparison: {str(e)}")
            raise


class ClusteringPipeline:
    """Main pipeline orchestrating the entire clustering analysis."""

    def __init__(self, output_dir: str = "clustering_results"):
        """
        Initialize the clustering pipeline.

        Args:
            output_dir: Directory to save results
        """
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(exist_ok=True)
        
        self.data_loader = DataLoader()
        self.preprocessor = DataPreprocessor()
        self.clustering_models = ClusteringModels()
        self.evaluator = ClusteringEvaluator()
        self.visualizer = ClusteringVisualizer()
        
        self.raw_data = None
        self.processed_data = None
        self.feature_names = None
        self.results = {}

    def run_analysis(
        self,
        data_path: Union[str, Path],
        algorithms: List[str] = ['kmeans', 'dbscan', 'hierarchical'],
        k_range: Tuple[int, int] = (2, 8),
        target_columns: Optional[List[str]] = None
    ) -> Dict[str, Any]:
        """
        Run the complete clustering analysis pipeline.

        Args:
            data_path: Path to the data file
            algorithms: List of algorithms to use
            k_range: Range of k values for elbow method
            target_columns: Specific columns to use for clustering

        Returns:
            Dictionary containing all analysis results
        """
        try:
            logger.info("Starting clustering analysis pipeline")
            
            # Step 1: Load data
            logger.info("Step 1: Loading data...")
            self.raw_data = self.data_loader.load_data(data_path)
            
            # Step 2: Preprocess data
            logger.info("Step 2: Preprocessing data...")
            self.processed_data, self.feature_names = self.preprocessor.preprocess_data(
                self.raw_data, target_columns
            )
            
            # Step 3: Elbow method analysis
            logger.info("Step 3: Performing elbow method analysis...")
            k_values, inertias = self.evaluator.elbow_method(
                self.processed_data, 
                max_clusters=k_range[1]
            )
            
            # Step 4: Run clustering algorithms
            logger.info("Step 4: Running clustering algorithms...")
            
            if 'kmeans' in algorithms:
                optimal_k = self._find_optimal_k(k_values, inertias)
                kmeans_labels, kmeans_model = self.clustering_models.kmeans_clustering(
                    self.processed_data, n_clusters=optimal_k
                )
                
            if 'dbscan' in algorithms:
                dbscan_labels, dbscan_model = self.clustering_models.dbscan_clustering(
                    self.processed_data, eps=0.5, min_samples=5
                )
                
            if 'hierarchical' in algorithms:
                optimal_k = optimal_k if 'kmeans' in algorithms else 3
                hier_labels, hier_model = self.clustering_models.hierarchical_clustering(
                    self.processed_data, n_clusters=optimal_k
                )
            
            # Step 5: Evaluate results
            logger.info("Step 5: Evaluating clustering results...")
            evaluation_results = {}
            
            for algorithm in algorithms:
                if algorithm in self.clustering_models.model_results:
                    labels = self.clustering_models.model_results[algorithm]['labels']
                    evaluation_results[algorithm] = self.evaluator.evaluate_clustering(
                        self.processed_data, labels, algorithm
                    )
            
            # Step 6: Generate visualizations
            logger.info("Step 6: Generating visualizations...")
            self._create_visualizations(algorithms, k_values, inertias, evaluation_results)
            
            # Step 7: Compile results
            self.results = {
                'data_info': {
                    'n_samples': self.processed_data.shape[0],
                    'n_features': self.processed_data.shape[1],
                    'feature_names': self.feature_names
                },
                'preprocessing': {
                    'scaling_method': self.preprocessor.scaling_method,
                    'missing_values_handled': self.preprocessor.imputer is not None
                },
                'elbow_analysis': {
                    'k_values': k_values,
                    'inertias': inertias
                },
                'model_results': self.clustering_models.model_results,
                'evaluation_results': evaluation_results
            }
            
            # Save results summary
            self._save_results_summary()
            
            logger.info("Clustering analysis pipeline completed successfully")
            return self.results
            
        except Exception as e:
            logger.error(f"Error in clustering pipeline: {str(e)}")
            raise

    def _find_optimal_k(self, k_values: List[int], inertias: List[float]) -> int:
        """Find optimal k using a simple elbow detection method."""
        if len(inertias) < 3:
            return k_values[0] if k_values else 3
        
        # Calculate the rate of change
        deltas = np.diff(inertias)
        delta_deltas = np.diff(deltas)
        
        # Find the point with maximum second derivative (elbow)
        elbow_index = np.argmax(delta_deltas) + 2  # +2 because of double diff
        
        if elbow_index < len(k_values):
            return k_values[elbow_index]
        else:
            return k_values[len(k_values) // 2]  # Default to middle value

    def _create_visualizations(
        self, 
        algorithms: List[str], 
        k_values: List[int], 
        inertias: List[float],
        evaluation_results: Dict[str, Dict[str, float]]
    ) -> None:
        """Create and save all visualizations."""
        
        # Elbow curve
        elbow_fig = self.visualizer.plot_elbow_curve(k_values, inertias)
        elbow_fig.savefig(self.output_dir / 'elbow_curve.png', dpi=300, bbox_inches='tight')
        plt.close(elbow_fig)
        
        # Dendrogram
        if 'hierarchical' in algorithms:
            dendro_fig = self.visualizer.plot_dendrogram(self.processed_data)
            dendro_fig.savefig(self.output_dir / 'dendrogram.png', dpi=300, bbox_inches='tight')
            plt.close(dendro_fig)
        
        # Cluster visualizations
        for algorithm in algorithms:
            if algorithm in self.clustering_models.model_results:
                labels = self.clustering_models.model_results[algorithm]['labels']
                
                # PCA visualization
                pca_fig = self.visualizer.plot_clusters_2d(
                    self.processed_data, labels, method='pca', 
                    algorithm_name=algorithm.upper(), feature_names=self.feature_names
                )
                pca_fig.savefig(
                    self.output_dir / f'{algorithm}_pca_clusters.png', 
                    dpi=300, bbox_inches='tight'
                )
                plt.close(pca_fig)
                
                # t-SNE visualization
                tsne_fig = self.visualizer.plot_clusters_2d(
                    self.processed_data, labels, method='tsne', 
                    algorithm_name=algorithm.upper(), feature_names=self.feature_names
                )
                tsne_fig.savefig(
                    self.output_dir / f'{algorithm}_tsne_clusters.png', 
                    dpi=300, bbox_inches='tight'
                )
                plt.close(tsne_fig)
        
        # Evaluation comparison
        if evaluation_results:
            eval_fig = self.visualizer.plot_evaluation_comparison(evaluation_results)
            eval_fig.savefig(
                self.output_dir / 'evaluation_comparison.png', 
                dpi=300, bbox_inches='tight'
            )
            plt.close(eval_fig)

    def _save_results_summary(self) -> None:
        """Save a comprehensive results summary."""
        summary_path = self.output_dir / 'clustering_analysis_summary.txt'
        
        with open(summary_path, 'w') as f:
            f.write("CLUSTERING ANALYSIS SUMMARY\n")
            f.write("=" * 50 + "\n\n")
            
            # Data information
            f.write("DATA INFORMATION:\n")
            f.write(f"Number of samples: {self.results['data_info']['n_samples']}\n")
            f.write(f"Number of features: {self.results['data_info']['n_features']}\n")
            f.write(f"Features used: {', '.join(self.results['data_info']['feature_names'])}\n\n")
            
            # Preprocessing information
            f.write("PREPROCESSING:\n")
            f.write(f"Scaling method: {self.results['preprocessing']['scaling_method']}\n")
            f.write(f"Missing values handled: {self.results['preprocessing']['missing_values_handled']}\n\n")
            
            # Model results
            f.write("CLUSTERING RESULTS:\n")
            for algorithm, results in self.results['model_results'].items():
                f.write(f"\n{algorithm.upper()}:\n")
                f.write(f"  Number of clusters: {results['n_clusters']}\n")
                if 'inertia' in results:
                    f.write(f"  Inertia: {results['inertia']:.2f}\n")
                if 'n_noise' in results:
                    f.write(f"  Noise points: {results['n_noise']}\n")
            
            # Evaluation results
            f.write("\nEVALUATION METRICS:\n")
            for algorithm, metrics in self.results['evaluation_results'].items():
                f.write(f"\n{algorithm.upper()}:\n")
                f.write(f"  Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}\n")
                f.write(f"  Calinski-Harabasz Score: {metrics.get('calinski_harabasz_score', 'N/A'):.2f}\n")
                if 'cluster_sizes' in metrics:
                    f.write(f"  Cluster sizes: {metrics['cluster_sizes']}\n")
        
        logger.info(f"Results summary saved to {summary_path}")


def main():
    """Main function to run the clustering analysis."""
    
    # Configuration
    DATA_PATH = "CC GENERAL.csv"
    OUTPUT_DIR = "clustering_results"
    
    # Initialize and run pipeline
    pipeline = ClusteringPipeline(output_dir=OUTPUT_DIR)
    
    try:
        results = pipeline.run_analysis(
            data_path=DATA_PATH,
            algorithms=['kmeans', 'dbscan', 'hierarchical'],
            k_range=(2, 10),
            target_columns=None  # Use all numeric columns
        )
        
        print("\n" + "="*60)
        print("CLUSTERING ANALYSIS COMPLETED SUCCESSFULLY")
        print("="*60)
        print(f"Results saved in: {OUTPUT_DIR}/")
        print("\nKey Findings:")
        
        for algorithm, metrics in results['evaluation_results'].items():
            print(f"\n{algorithm.upper()}:")
            print(f"  - Clusters: {metrics.get('n_clusters', 'N/A')}")
            print(f"  - Silhouette Score: {metrics.get('silhouette_score', 'N/A'):.3f}")
            print(f"  - CH Score: {metrics.get('calinski_harabasz_score', 'N/A'):.2f}")
        
        return results
        
    except Exception as e:
        logger.error(f"Pipeline execution failed: {str(e)}")
        raise


if __name__ == "__main__":
    main()