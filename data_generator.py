import pandas as pd
import numpy as np
from sklearn.datasets import make_regression

def generate_gdp_data(n_samples=1000):
    """Generate synthetic GDP per capita dataset"""
    np.random.seed(42)
    
    # Base features with realistic correlations
    literacy_rate = np.random.uniform(40, 100, n_samples)
    education_expenditure = np.random.uniform(1, 8, n_samples)
    internet_penetration = np.random.uniform(5, 95, n_samples)
    life_expectancy = np.random.uniform(55, 85, n_samples)
    unemployment_rate = np.random.uniform(2, 25, n_samples)
    population_growth = np.random.uniform(-0.5, 3.5, n_samples)
    
    # GDP per capita formula (with realistic relationships)
    gdp_per_capita = (
        2000 * (literacy_rate / 100) ** 2 +
        1500 * (education_expenditure / 5) +
        3000 * (internet_penetration / 100) ** 1.5 +
        500 * (life_expectancy - 50) -
        200 * unemployment_rate -
        300 * population_growth +
        np.random.normal(0, 2000, n_samples)
    )
    
    # Ensure positive values
    gdp_per_capita = np.maximum(gdp_per_capita, 500)
    
    # Create DataFrame
    df = pd.DataFrame({
        'literacy_rate': np.round(literacy_rate, 2),
        'education_expenditure': np.round(education_expenditure, 2),
        'internet_penetration': np.round(internet_penetration, 2),
        'life_expectancy': np.round(life_expectancy, 1),
        'unemployment_rate': np.round(unemployment_rate, 2),
        'population_growth': np.round(population_growth, 2),
        'gdp_per_capita': np.round(gdp_per_capita, 2)
    })
    
    return df

def save_data():
    """Generate and save train/test datasets"""
    # Generate full dataset
    df = generate_gdp_data(2000)
    
    # Split into train (70%) and test (30%)
    train_df = df.sample(frac=0.7, random_state=42)
    test_df = df.drop(train_df.index)
    
    # Save to CSV
    train_df.to_csv('train_data.csv', index=False)
    test_df.to_csv('test_data.csv', index=False)
    
    print(f"✅ Data generated successfully!")
    print(f"   Training samples: {len(train_df)}")
    print(f"   Testing samples: {len(test_df)}")
    print(f"\n📊 Features: {list(df.columns[:-1])}")
    print(f"🎯 Target: gdp_per_capita")
    print(f"\n💰 GDP Range: ${df['gdp_per_capita'].min():,.0f} - ${df['gdp_per_capita'].max():,.0f}")
    
    return train_df, test_df

if __name__ == "__main__":
    save_data()