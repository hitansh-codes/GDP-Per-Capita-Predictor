import pandas as pd
import numpy as np
import pickle
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import warnings
warnings.filterwarnings('ignore')

def load_data():
    """Load training data"""
    df = pd.read_csv('train_data.csv')
    X = df.drop('gdp_per_capita', axis=1)
    y = df['gdp_per_capita']
    return X, y, df

def train_models(X, y):
    """Train multiple models and select best"""
    # Split for validation
    X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)
    
    # Scale features
    scaler = StandardScaler()
    X_train_scaled = scaler.fit_transform(X_train)
    X_val_scaled = scaler.transform(X_val)
    
    # Models to try
    models = {
        'Linear Regression': LinearRegression(),
        'Random Forest': RandomForestRegressor(n_estimators=100, random_state=42),
        'Gradient Boosting': GradientBoostingRegressor(n_estimators=100, random_state=42)
    }
    
    results = {}
    best_model = None
    best_score = -np.inf
    
    print("🤖 Training Models...\n")
    
    for name, model in models.items():
        # Train
        if name == 'Linear Regression':
            model.fit(X_train_scaled, y_train)
            y_pred = model.predict(X_val_scaled)
        else:
            model.fit(X_train, y_train)
            y_pred = model.predict(X_val)
        
        # Metrics
        mae = mean_absolute_error(y_val, y_pred)
        mse = mean_squared_error(y_val, y_pred)
        rmse = np.sqrt(mse)
        r2 = r2_score(y_val, y_pred)
        
        results[name] = {
            'model': model,
            'mae': mae,
            'rmse': rmse,
            'r2': r2
        }
        
        print(f"📈 {name}:")
        print(f"   R² Score: {r2:.4f}")
        print(f"   MAE: ${mae:,.0f}")
        print(f"   RMSE: ${rmse:,.0f}\n")
        
        if r2 > best_score:
            best_score = r2
            best_model = model
            best_model_name = name
    
    print(f"🏆 Best Model: {best_model_name} (R²: {best_score:.4f})")
    
    return best_model, scaler, results

def save_model(model, scaler):
    """Save trained model and scaler"""
    with open('gdp_model.pkl', 'wb') as f:
        pickle.dump(model, f)
    
    with open('scaler.pkl', 'wb') as f:
        pickle.dump(scaler, f)
    
    print("\n✅ Model saved as 'gdp_model.pkl'")
    print("✅ Scaler saved as 'scaler.pkl'")

def evaluate_on_test():
    """Evaluate best model on test data"""
    # Load test data
    test_df = pd.read_csv('test_data.csv')
    X_test = test_df.drop('gdp_per_capita', axis=1)
    y_test = test_df['gdp_per_capita']
    
    # Load model
    with open('gdp_model.pkl', 'rb') as f:
        model = pickle.load(f)
    
    # Predict
    y_pred = model.predict(X_test)
    
    # Metrics
    r2 = r2_score(y_test, y_pred)
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    
    print("\n📊 Test Set Performance:")
    print(f"   R² Score: {r2:.4f}")
    print(f"   MAE: ${mae:,.0f}")
    print(f"   RMSE: ${rmse:,.0f}")
    
    return r2, mae

if __name__ == "__main__":
    print("="*50)
    print("GDP PER CAPITA PREDICTION - MODEL TRAINING")
    print("="*50)
    
    # Load and train
    X, y, df = load_data()
    best_model, scaler, results = train_models(X, y)
    save_model(best_model, scaler)
    evaluate_on_test()
    
    # Feature importance (for tree-based models)
    if hasattr(best_model, 'feature_importances_'):
        print("\n🌟 Feature Importances:")
        features = X.columns
        importances = best_model.feature_importances_
        for feat, imp in sorted(zip(features, importances), key=lambda x: x[1], reverse=True):
            print(f"{feat}: {imp:.3f}")