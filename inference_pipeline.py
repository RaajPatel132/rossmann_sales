import pandas as pd
import numpy as np
from xgboost import XGBRegressor
from sklearn.metrics import mean_squared_error

# --- FILE PATHS ---
TRAIN_PATH = "data/train.csv"
TEST_PATH = "data/test.csv"
STORE_PATH = "data/store.csv"

def preprocess_data(df, df_store, is_train=True):
    """Unified preprocessing for Train and Test sets."""
    # 1. Date Engineering
    df["Date"] = pd.to_datetime(df["Date"])
    df["week_of_year"] = df["Date"].dt.isocalendar().week.astype(int)
    df["month"] = df["Date"].dt.month
    df["year"] = df["Date"].dt.year
    df["day"] = df["Date"].dt.day
    
    # 2. StateHoliday Encoding
    df["isStateHolidayA"] = (df["StateHoliday"] == "a").astype(int)
    df["isStateHolidayB"] = (df["StateHoliday"] == "b").astype(int)
    df["isStateHolidayC"] = (df["StateHoliday"] == "c").astype(int)
    
    # 3. Store Metadata Cleaning
    store_c = df_store.copy()
    store_c.Assortment = store_c.Assortment.map({"a": 1, "b": 2, "c": 3})
    store_c["Promo2SinceWeek"] = store_c["Promo2SinceWeek"].fillna(0)
    store_c["Promo2SinceYear"] = store_c["Promo2SinceYear"].fillna(0)
    store_c["PromoInterval"] = store_c["PromoInterval"].map({
        "Jan,Apr,Jul,Oct": 1, "Feb,May,Aug,Nov": 2, "Mar,Jun,Sept,Dec": 3, np.nan: 0
    })
    
    # Handle Competition NaNs
    max_dist = store_c['CompetitionDistance'].max()
    store_c['CompetitionDistance'] = store_c['CompetitionDistance'].fillna(max_dist * 2)
    store_c['CompetitionOpenSinceMonth'] = store_c['CompetitionOpenSinceMonth'].fillna(0)
    store_c['CompetitionOpenSinceYear'] = store_c['CompetitionOpenSinceYear'].fillna(1900)
    
    # StoreType One-Hot
    store_c = pd.concat([store_c, pd.get_dummies(store_c["StoreType"], prefix="StoreType")], axis=1)
    store_c.drop("StoreType", axis=1, inplace=True)
    
    # 4. Merge
    df_merged = df.merge(store_c, on="Store", how="left")
    return df_merged

def run_training_pipeline():
    """Method 1: Trains and Validates using a Chronological Split."""
    print("--- Running Training & Validation ---")
    df_train_raw = pd.read_csv(TRAIN_PATH, low_memory=False)
    df_store = pd.read_csv(STORE_PATH)
    
    df = preprocess_data(df_train_raw, df_store)
    
    # Target Encoding: Store 'Personality'
    # We calculate this on the whole train set to give the model a baseline
    store_means = df.groupby('Store')['Sales'].mean().to_dict()
    df['Store_Mean_Sales'] = df['Store'].map(store_means)
    
    # Chronological Split
    df = df.sort_values('Date')
    split_idx = int(len(df) * 0.8)
    
    # Select features (Excluding Customers and Date)
    features = [c for c in df.columns if c not in ['Sales', 'Customers', 'Date', 'StateHoliday']]
    
    X_train, y_train = df.iloc[:split_idx][features], df.iloc[:split_idx]['Sales']
    X_test, y_test = df.iloc[split_idx:][features], df.iloc[split_idx:]['Sales']
    
    model = XGBRegressor(n_estimators=150, learning_rate=0.1, max_depth=8)
    model.fit(X_train, y_train)
    
    # Evaluation
    preds = model.predict(X_test)
    preds[X_test['Open'] == 0] = 0 # Forced zero for closed stores
    
    rmse = mean_squared_error(y_test, preds) ** 0.5
    non_zero = y_test != 0
    mape = np.mean(np.abs((y_test[non_zero] - preds[non_zero]) / y_test[non_zero])) * 100
    
    print(f"Validation RMSE: {rmse:.2f} | Validation MAPE: {mape:.2f}%")
    return model, features, store_means

def generate_result_csv(model, features, store_means):
    """Method 2: Generates result.csv for the competition."""
    print("--- Generating result.csv ---")
    df_test_raw = pd.read_csv(TEST_PATH)
    df_store = pd.read_csv(STORE_PATH)
    
    df_test = preprocess_data(df_test_raw, df_store)
    
    # Apply the Store Personality from Training
    df_test['Store_Mean_Sales'] = df_test['Store'].map(store_means)
    
    # Predict
    preds = model.predict(df_test[features])
    preds[df_test['Open'] == 0] = 0
    
    output = pd.DataFrame({"Id": df_test_raw["Id"], "Sales": preds})
    output.to_csv("result.csv", index=False)
    print("Inference complete! result.csv created.")

if __name__ == "__main__":
    # --- Execute Training ---
    xgb_model, feature_list, mean_dict = run_training_pipeline()
    
    # --- Execute Result Generation (Uncomment to run) ---
    # generate_result_csv(xgb_model, feature_list, mean_dict)