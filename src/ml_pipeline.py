"""
Advanced ML Pipeline for User Behavior Analysis
===============================================
Simplified, robust implementation for reliability
"""

import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, IsolationForest
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score, silhouette_score
from sklearn.decomposition import PCA
import matplotlib.pyplot as plt
import seaborn as sns
import pickle
import json
import os
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')


class MLPipeline:
    """Simplified ML pipeline for user behavior analysis"""
    
    def __init__(self, df, output_dir='outputs/ml_results'):
        self.df = df.copy()
        self.feature_df = None
        self.models = {}
        self.metrics = {}
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)
        os.makedirs(f'{output_dir}/models', exist_ok=True)
        os.makedirs(f'{output_dir}/plots', exist_ok=True)
        os.makedirs(f'{output_dir}/reports', exist_ok=True)
        
    def advanced_feature_engineering(self):
        """Create advanced behavioral features for ML models"""
        print("  → Advanced Feature Engineering")
        
        df = self.df.copy()
        
        # Simple time-based features
        df['is_weekend'] = df['day_of_week'].isin(['Saturday', 'Sunday']).astype(int)
        df['is_peak_hour'] = ((df['hour'] >= 9) & (df['hour'] <= 18)).astype(int)
        
        # Simple interaction features
        df['pages_per_minute'] = df['pages_visited'] / (df['session_duration_mins'] + 0.1)
        df['premium_device'] = ((df['is_premium'] == True) & (df['device_type'] == 'desktop')).astype(int)
        
        # Encode categorical variables
        categorical_cols = ['device_type', 'location', 'feature_used', 'age_group', 'day_of_week']
        for col in categorical_cols:
            le = LabelEncoder()
            df[f'{col}_encoded'] = le.fit_transform(df[col].astype(str))
        
        # Select features for ML
        feature_cols = [
            'hour', 'is_weekend', 'is_peak_hour', 'pages_per_minute', 'premium_device',
            'device_type_encoded', 'location_encoded', 'feature_used_encoded', 
            'age_group_encoded', 'day_of_week_encoded', 'is_premium'
        ]
        
        self.feature_df = df[feature_cols + ['session_duration_mins']].copy()
        
        # Handle any NaN values
        for col in self.feature_df.columns:
            if self.feature_df[col].isna().any():
                self.feature_df[col] = self.feature_df[col].fillna(self.feature_df[col].median())
        
        print(f"    ✓ Created {len(feature_cols)} engineered features")
        
        return self.feature_df
    
    def predictive_modeling(self):
        """Train Random Forest model to predict session duration"""
        print("  → Predictive Modeling (Random Forest)")
        
        if self.feature_df is None:
            self.advanced_feature_engineering()
        
        # Prepare data
        feature_cols = [col for col in self.feature_df.columns if col != 'session_duration_mins']
        X = self.feature_df[feature_cols]
        y = self.feature_df['session_duration_mins']
        
        # Split data
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
        
        # Scale features
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)
        X_test_scaled = scaler.transform(X_test)
        
        # Train Random Forest
        rf_model = RandomForestRegressor(
            n_estimators=50,
            max_depth=10,
            min_samples_split=10,
            random_state=42,
            n_jobs=-1
        )
        
        rf_model.fit(X_train_scaled, y_train)
        
        # Predictions
        y_pred = rf_model.predict(X_test_scaled)
        
        # Metrics
        mae = mean_absolute_error(y_test, y_pred)
        rmse = np.sqrt(mean_squared_error(y_test, y_pred))
        r2 = r2_score(y_test, y_pred)
        
        # Cross-validation
        cv_scores = cross_val_score(rf_model, X_train_scaled, y_train, cv=3, scoring='r2')
        
        self.models['random_forest'] = rf_model
        self.models['scaler'] = scaler
        self.metrics['predictive'] = {
            'MAE': mae,
            'RMSE': rmse,
            'R2': r2,
            'CV_R2_Mean': cv_scores.mean(),
            'CV_R2_Std': cv_scores.std()
        }
        
        print(f"    ✓ Model trained: MAE={mae:.3f}, RMSE={rmse:.3f}, R²={r2:.3f}")
        print(f"    ✓ Cross-validation R²: {cv_scores.mean():.3f} ± {cv_scores.std():.3f}")
        
        return rf_model, self.metrics['predictive']
    
    def user_clustering(self, n_clusters=4):
        """Perform K-Means clustering on user behavior patterns"""
        print("  → User Clustering (K-Means)")
        
        if self.feature_df is None:
            self.advanced_feature_engineering()
        
        # Prepare data for clustering
        feature_cols = [col for col in self.feature_df.columns if col != 'session_duration_mins']
        X = self.feature_df[feature_cols].copy()
        
        # Handle NaN values
        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].median())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Perform clustering
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        cluster_labels = kmeans.fit_predict(X_scaled)
        
        # Calculate silhouette score
        silhouette_avg = silhouette_score(X_scaled, cluster_labels)
        
        self.models['kmeans'] = kmeans
        self.metrics['clustering'] = {
            'n_clusters': n_clusters,
            'silhouette_score': silhouette_avg
        }
        
        print(f"    ✓ {n_clusters} clusters created")
        print(f"    ✓ Silhouette score: {silhouette_avg:.3f}")
        
        return kmeans, self.metrics['clustering']
    
    def anomaly_detection(self, contamination=0.05):
        """Detect anomalous user behavior using Isolation Forest"""
        print("  → Anomaly Detection (Isolation Forest)")
        
        if self.feature_df is None:
            self.advanced_feature_engineering()
        
        # Prepare data
        feature_cols = [col for col in self.feature_df.columns if col != 'session_duration_mins']
        X = self.feature_df[feature_cols].copy()
        
        # Handle NaN values
        for col in X.columns:
            if X[col].isna().any():
                X[col] = X[col].fillna(X[col].median())
        
        # Scale features
        scaler = StandardScaler()
        X_scaled = scaler.fit_transform(X)
        
        # Train Isolation Forest
        iso_forest = IsolationForest(
            contamination=contamination,
            random_state=42,
            n_estimators=50
        )
        
        anomaly_labels = iso_forest.fit_predict(X_scaled)
        
        # Calculate anomaly statistics
        n_anomalies = (anomaly_labels == -1).sum()
        anomaly_rate = n_anomalies / len(anomaly_labels) * 100
        
        self.models['isolation_forest'] = iso_forest
        self.metrics['anomaly_detection'] = {
            'n_anomalies': n_anomalies,
            'anomaly_rate': anomaly_rate
        }
        
        print(f"    ✓ Detected {n_anomalies} anomalies ({anomaly_rate:.2f}%)")
        
        return iso_forest, self.metrics['anomaly_detection']
    
    def model_explainability(self):
        """Generate feature importance for model interpretability using sklearn"""
        print("  → Model Explainability (sklearn Feature Importance)")
        
        if 'random_forest' not in self.models:
            self.predictive_modeling()
        
        if self.feature_df is None:
            self.advanced_feature_engineering()
        
        # Get feature importance from Random Forest
        feature_cols = [col for col in self.feature_df.columns if col != 'session_duration_mins']
        importances = self.models['random_forest'].feature_importances_
        
        feature_importance_df = pd.DataFrame({
            'feature': feature_cols,
            'importance': importances
        }).sort_values('importance', ascending=False)
        
        self.metrics['explainability'] = {
            'feature_importance': feature_importance_df
        }
        
        print(f"    ✓ Top feature: {feature_importance_df.iloc[0]['feature']}")
        
        return feature_importance_df
    
    def save_ml_artifacts(self):
        """Save trained models and artifacts"""
        print("  → Saving ML Artifacts")
        
        # Save models
        for model_name, model in self.models.items():
            if model_name != 'scaler':  # Skip scaler as it's saved with RF
                model_path = f'{self.output_dir}/models/{model_name}.pkl'
                with open(model_path, 'wb') as f:
                    pickle.dump(model, f)
                print(f"    ✓ Saved {model_name} to {model_path}")
        
        # Save scaler separately
        if 'scaler' in self.models:
            scaler_path = f'{self.output_dir}/models/scaler.pkl'
            with open(scaler_path, 'wb') as f:
                pickle.dump(self.models['scaler'], f)
            print(f"    ✓ Saved scaler to {scaler_path}")
        
        # Save feature importance
        if 'explainability' in self.metrics and 'feature_importance' in self.metrics['explainability']:
            fi_path = f'{self.output_dir}/reports/feature_importance.csv'
            self.metrics['explainability']['feature_importance'].to_csv(fi_path, index=False)
            print(f"    ✓ Saved feature importance to {fi_path}")
    
    def create_ml_visualizations(self):
        """Create ML-specific visualizations"""
        print("  → Creating ML Visualizations")
        
        # Feature Importance Plot
        if 'explainability' in self.metrics:
            plt.figure(figsize=(10, 6))
            fi_df = self.metrics['explainability']['feature_importance'].head(10)
            sns.barplot(x='importance', y='feature', data=fi_df, palette='viridis')
            plt.title('Top 10 Feature Importance - Random Forest Model')
            plt.xlabel('Importance Score')
            plt.ylabel('Features')
            plt.tight_layout()
            fi_plot_path = f'{self.output_dir}/plots/feature_importance.png'
            plt.savefig(fi_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved feature importance plot to {fi_plot_path}")
        
        # Cluster Visualization (if clustering was performed)
        if 'kmeans' in self.models and self.feature_df is not None:
            # Create a 2D visualization using PCA for dimensionality reduction
            feature_cols = [col for col in self.feature_df.columns if col != 'session_duration_mins']
            X = self.feature_df[feature_cols].copy()
            
            # Handle NaN values
            for col in X.columns:
                if X[col].isna().any():
                    X[col] = X[col].fillna(X[col].median())
            
            # Scale and apply PCA
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)
            pca = PCA(n_components=2)
            X_pca = pca.fit_transform(X_scaled)
            
            # Get cluster labels
            kmeans = self.models['kmeans']
            cluster_labels = kmeans.predict(X_scaled)
            
            # Plot clusters
            plt.figure(figsize=(10, 8))
            scatter = plt.scatter(X_pca[:, 0], X_pca[:, 1], c=cluster_labels, cmap='viridis', alpha=0.6)
            plt.colorbar(scatter, label='Cluster')
            plt.title('User Behavior Clusters (PCA Visualization)')
            plt.xlabel('Principal Component 1')
            plt.ylabel('Principal Component 2')
            plt.tight_layout()
            cluster_plot_path = f'{self.output_dir}/plots/cluster_visualization.png'
            plt.savefig(cluster_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved cluster visualization to {cluster_plot_path}")
        
        # Model Performance Metrics Plot
        if 'predictive' in self.metrics:
            fig, axes = plt.subplots(1, 3, figsize=(15, 4))
            
            metrics_data = self.metrics['predictive']
            metrics_names = ['MAE', 'RMSE', 'R²']
            metrics_values = [metrics_data['MAE'], metrics_data['RMSE'], metrics_data['R2']]
            
            for i, (name, value) in enumerate(zip(metrics_names, metrics_values)):
                axes[i].bar(name, value, color=['#ff6b6b', '#4ecdc4', '#45b7d1'][i])
                axes[i].set_title(f'{name}: {value:.3f}')
                axes[i].set_ylim(0, max(metrics_values) * 1.2)
            
            plt.suptitle('Random Forest Model Performance Metrics', fontsize=14, fontweight='bold')
            plt.tight_layout()
            metrics_plot_path = f'{self.output_dir}/plots/model_performance.png'
            plt.savefig(metrics_plot_path, dpi=300, bbox_inches='tight')
            plt.close()
            print(f"    ✓ Saved model performance plot to {metrics_plot_path}")
    
    def generate_ml_report(self):
        """Generate comprehensive ML report in JSON and Markdown"""
        print("  → Generating ML Report")
        
        # Prepare report data
        report_data = {
            'timestamp': datetime.now().isoformat(),
            'pipeline_info': {
                'total_samples': len(self.df),
                'features_engineered': len([col for col in self.feature_df.columns if col != 'session_duration_mins']) if self.feature_df is not None else 0
            },
            'predictive_model': {
                'model_type': 'Random Forest Regressor',
                'target_variable': 'session_duration_mins',
                'metrics': self.metrics.get('predictive', {})
            },
            'clustering': {
                'algorithm': 'K-Means',
                'results': self.metrics.get('clustering', {})
            },
            'anomaly_detection': {
                'algorithm': 'Isolation Forest',
                'results': self.metrics.get('anomaly_detection', {})
            },
            'feature_importance': self.metrics.get('explainability', {}).get('feature_importance', pd.DataFrame()).to_dict('records') if 'explainability' in self.metrics and 'feature_importance' in self.metrics['explainability'] else []
        }
        
        # Save JSON report
        json_path = f'{self.output_dir}/reports/ml_report.json'
        with open(json_path, 'w') as f:
            json.dump(report_data, f, indent=2, default=str)
        print(f"    ✓ Saved JSON report to {json_path}")
        
        # Generate Markdown report
        md_report = f"""# ML Pipeline Report

**Generated:** {datetime.now().strftime('%Y-%m-%d %H:%M:%S')}

## Pipeline Overview

- **Total Samples:** {report_data['pipeline_info']['total_samples']:,}
- **Features Engineered:** {report_data['pipeline_info']['features_engineered']}

## Predictive Modeling (Random Forest)

**Target Variable:** session_duration_mins

### Performance Metrics
- **MAE:** {report_data['predictive_model']['metrics'].get('MAE', 'N/A'):.3f}
- **RMSE:** {report_data['predictive_model']['metrics'].get('RMSE', 'N/A'):.3f}
- **R²:** {report_data['predictive_model']['metrics'].get('R2', 'N/A'):.3f}
- **Cross-Validation R²:** {report_data['predictive_model']['metrics'].get('CV_R2_Mean', 'N/A'):.3f} ± {report_data['predictive_model']['metrics'].get('CV_R2_Std', 'N/A'):.3f}

## User Clustering (K-Means)

### Results
- **Number of Clusters:** {report_data['clustering']['results'].get('n_clusters', 'N/A')}
- **Silhouette Score:** {report_data['clustering']['results'].get('silhouette_score', 'N/A'):.3f}

## Anomaly Detection (Isolation Forest)

### Results
- **Anomalies Detected:** {report_data['anomaly_detection']['results'].get('n_anomalies', 'N/A')}
- **Anomaly Rate:** {report_data['anomaly_detection']['results'].get('anomaly_rate', 'N/A'):.2f}%

## Feature Importance (Top 10)

"""
        
        if report_data['feature_importance']:
            top_features = sorted(report_data['feature_importance'], key=lambda x: x['importance'], reverse=True)[:10]
            for i, feat in enumerate(top_features, 1):
                md_report += f"{i}. **{feat['feature']}:** {feat['importance']:.4f}\n"
        else:
            md_report += "No feature importance data available.\n"
        
        md_report += """
*Note: Feature importance calculated using sklearn's built-in feature_importances_ attribute based on Gini impurity*
        
        md_report += f"""
## Files Generated

### Models
- `models/random_forest.pkl` - Trained Random Forest model
- `models/kmeans.pkl` - Trained K-Means clustering model
- `models/isolation_forest.pkl` - Trained Isolation Forest model
- `models/scaler.pkl` - Fitted StandardScaler

### Visualizations
- `plots/feature_importance.png` - Feature importance bar chart
- `plots/cluster_visualization.png` - PCA cluster visualization
- `plots/model_performance.png` - Model performance metrics

### Reports
- `reports/ml_report.json` - Detailed JSON report
- `reports/feature_importance.csv` - Feature importance data

## Technical Details

### Feature Engineering
- Time-based features: is_weekend, is_peak_hour
- Interaction features: pages_per_minute, premium_device
- Encoded categorical variables: device_type, location, feature_used, age_group, day_of_week

### Model Configuration
- **Random Forest:** 50 estimators, max_depth=10, min_samples_split=10
- **K-Means:** 4 clusters, 10 iterations
- **Isolation Forest:** 50 estimators, 5% contamination

### Evaluation Strategy
- 80/20 train-test split
- 3-fold cross-validation
- Multiple evaluation metrics (MAE, RMSE, R², Silhouette Score)

---
*Report generated by ML Pipeline - User Behavior Analysis*
"""
        
        md_path = f'{self.output_dir}/reports/ml_report.md'
        with open(md_path, 'w') as f:
            f.write(md_report)
        print(f"    ✓ Saved Markdown report to {md_path}")
    
    def run_full_pipeline(self):
        """Execute the complete ML pipeline"""
        print("\n" + "="*50)
        print("  ML PIPELINE INITIATED")
        print("="*50)
        
        # Execute all components
        self.advanced_feature_engineering()
        self.predictive_modeling()
        self.user_clustering()
        self.anomaly_detection()
        self.model_explainability()
        
        # Save artifacts and generate reports
        self.save_ml_artifacts()
        self.create_ml_visualizations()
        self.generate_ml_report()
        
        print("\n" + "="*50)
        print("  ML PIPELINE COMPLETED")
        print("="*50)
        print(f"  All ML artifacts saved to: {self.output_dir}/")
        
        # Print summary
        self.print_ml_summary()
        
        return self.models, self.metrics
    
    def print_ml_summary(self):
        """Print comprehensive ML pipeline summary"""
        print("\n" + "="*50)
        print("  ML PIPELINE SUMMARY")
        print("="*50)
        
        # Predictive Model Summary
        if 'predictive' in self.metrics:
            print("\n  📊 Predictive Model Performance:")
            print(f"     • MAE: {self.metrics['predictive']['MAE']:.3f}")
            print(f"     • RMSE: {self.metrics['predictive']['RMSE']:.3f}")
            print(f"     • R²: {self.metrics['predictive']['R2']:.3f}")
            print(f"     • CV-R²: {self.metrics['predictive']['CV_R2_Mean']:.3f} ± {self.metrics['predictive']['CV_R2_Std']:.3f}")
        
        # Clustering Summary
        if 'clustering' in self.metrics:
            print("\n  🎯 User Clustering Results:")
            print(f"     • Clusters: {self.metrics['clustering']['n_clusters']}")
            print(f"     • Silhouette Score: {self.metrics['clustering']['silhouette_score']:.3f}")
        
        # Anomaly Detection Summary
        if 'anomaly_detection' in self.metrics:
            print("\n  🔍 Anomaly Detection Results:")
            print(f"     • Anomalies: {self.metrics['anomaly_detection']['n_anomalies']}")
            print(f"     • Anomaly Rate: {self.metrics['anomaly_detection']['anomaly_rate']:.2f}%")
        
        # Feature Importance Summary
        if 'explainability' in self.metrics:
            print("\n  🔬 Top 5 Important Features:")
            top_features = self.metrics['explainability']['feature_importance'].head(5)
            for idx, row in top_features.iterrows():
                print(f"     • {row['feature']}: {row['importance']:.4f}")
        
        print("\n" + "="*50)


def run_ml_pipeline(df):
    """Convenience function to run the complete ML pipeline"""
    pipeline = MLPipeline(df)
    models, metrics = pipeline.run_full_pipeline()
    return pipeline, models, metrics


if __name__ == "__main__":
    # Test the pipeline
    from src.data_loader import load_clean_data
    
    df = load_clean_data()
    pipeline, models, metrics = run_ml_pipeline(df)
    
    print("\n✅ ML Pipeline test completed successfully!")