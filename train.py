import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler, LabelEncoder
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.metrics import mean_squared_error, classification_report, confusion_matrix
import joblib
import os
import warnings
warnings.filterwarnings('ignore')

class FlightDelayPredictor:
    def __init__(self):
        self.delay_regressor = None
        self.delay_classifier = None
        self.scaler = StandardScaler()
        self.label_encoders = {}
        self.feature_columns = None
        
    def load_and_preprocess_data(self, csv_path):
        """Load and preprocess flight data"""
        print(f"Loading data from {csv_path}...")
        
        # Try to load the CSV file
        try:
            df = pd.read_csv(csv_path)
        except Exception as e:
            print(f"Error loading data: {e}")
            # Create sample data if file not found
            df = self.create_sample_data()
        
        print(f"Dataset shape: {df.shape}")
        print(f"Columns: {df.columns.tolist()}")
        
        # Your dataset column mapping
        column_mapping = {
            'dep_delay': 'departure_delay',
            'arr_delay': 'arrival_delay', 
            'dep_time': 'departure_time',
            'sched_dep_time': 'scheduled_departure_time',
            'arr_time': 'arrival_time',
            'sched_arr_time': 'scheduled_arrival_time',
            'origin': 'origin_airport',
            'dest': 'destination_airport',
            'carrier': 'airline',
            'distance': 'flight_distance',
            'month': 'month',
            'day': 'day_of_month',
            'year': 'year',
            'hour': 'departure_hour',
            'minute': 'departure_minute',
            'air_time': 'air_time',
            'flight': 'flight_number',
            'tailnum': 'tail_number',
            'name': 'airline_name'
        }
        
        # Rename columns if they exist
        for old_name, new_name in column_mapping.items():
            if old_name in df.columns:
                df = df.rename(columns={old_name: new_name})
        
        return self.preprocess_features(df)
    
    def create_sample_data(self):
        """Create sample flight data matching your dataset structure"""
        print("Creating sample flight data...")
        np.random.seed(42)
        n_samples = 10000
        
        carriers = ['9E', 'AA', 'AS', 'B6', 'DL', 'EV', 'F9', 'FL', 'HA', 'MQ', 'OO', 'UA', 'US', 'VX', 'WN', 'YV']
        origins = ['JFK', 'LGA', 'EWR']  # NYC airports from your dataset
        dests = ['LAX', 'ORD', 'DFW', 'DEN', 'SFO', 'SEA', 'LAS', 'PHX', 'IAH', 'CLT', 'MIA', 'BOS', 'MSP', 'FLL', 'DTW']
        
        # Generate base times
        hours = np.random.randint(5, 24, n_samples)
        minutes = np.random.randint(0, 60, n_samples)
        dep_times = hours * 100 + minutes
        
        data = {
            'id': range(1, n_samples + 1),
            'year': np.random.choice([2013, 2014, 2015], n_samples),
            'month': np.random.randint(1, 13, n_samples),
            'day': np.random.randint(1, 29, n_samples),  # Avoid month-end issues
            'dep_time': dep_times,
            'sched_dep_time': dep_times - np.random.randint(-30, 60, n_samples),  # Some variance from scheduled
            'dep_delay': np.random.normal(10, 20, n_samples),
            'arr_time': dep_times + np.random.randint(60, 400, n_samples),  # Flight duration
            'sched_arr_time': dep_times + np.random.randint(60, 400, n_samples),
            'arr_delay': np.random.normal(8, 25, n_samples),
            'carrier': np.random.choice(carriers, n_samples),
            'flight': np.random.randint(1, 9999, n_samples),
            'tailnum': ['N' + str(np.random.randint(100, 999)) + 'AA' for _ in range(n_samples)],
            'origin': np.random.choice(origins, n_samples),
            'dest': np.random.choice(dests, n_samples),
            'air_time': np.random.randint(30, 350, n_samples),
            'distance': np.random.randint(200, 3000, n_samples),
            'hour': hours,
            'minute': minutes,
            'time_hour': [f"2013-01-01 {h:02d}:00:00" for h in hours],
            'name': np.random.choice(['American Airlines Inc.', 'Delta Air Lines Inc.', 'United Air Lines Inc.', 
                                    'Southwest Airlines Co.', 'US Airways Inc.', 'JetBlue Airways'], n_samples)
        }
        
        return pd.DataFrame(data)
    
    def preprocess_features(self, df):
        """Preprocess features for training"""
        print("Preprocessing features...")
        
        # Handle missing values
        numeric_columns = ['departure_delay', 'arrival_delay', 'departure_time', 'scheduled_departure_time', 
                          'air_time', 'flight_distance', 'departure_hour', 'departure_minute']
        for col in numeric_columns:
            if col in df.columns:
                df[col] = pd.to_numeric(df[col], errors='coerce').fillna(0)
        
        # Fill categorical missing values
        categorical_columns = ['airline', 'origin_airport', 'destination_airport', 'tail_number', 'airline_name']
        for col in categorical_columns:
            if col in df.columns:
                df[col] = df[col].fillna('Unknown')
        
        # Ensure we have target variables
        if 'departure_delay' not in df.columns:
            df['departure_delay'] = np.random.normal(10, 20, len(df))
        if 'arrival_delay' not in df.columns:
            df['arrival_delay'] = np.random.normal(8, 25, len(df))
        
        # Create departure hour and minute if not available
        if 'departure_hour' not in df.columns and 'departure_time' in df.columns:
            df['departure_hour'] = (df['departure_time'] // 100) % 24
        if 'departure_minute' not in df.columns and 'departure_time' in df.columns:
            df['departure_minute'] = df['departure_time'] % 100
        
        # Create day of week from year, month, day
        if all(col in df.columns for col in ['year', 'month', 'day_of_month']):
            try:
                df['date'] = pd.to_datetime(df[['year', 'month', 'day_of_month']], errors='coerce')
                df['day_of_week'] = df['date'].dt.dayofweek + 1  # 1-7 (Monday=1)
            except:
                df['day_of_week'] = np.random.randint(1, 8, len(df))
        else:
            df['day_of_week'] = np.random.randint(1, 8, len(df))
        
        # Create delay categories for classification
        df['delay_category'] = pd.cut(df['arrival_delay'], 
                                    bins=[-float('inf'), 0, 15, 60, float('inf')],
                                    labels=['No Delay', 'Short Delay', 'Medium Delay', 'Long Delay'])
        
        # Add seasonal features
        df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
        df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
        df['is_weekend'] = df['day_of_week'].isin([6, 7]).astype(int)
        
        # Add time of day categories
        if 'departure_hour' in df.columns:
            df['time_of_day'] = pd.cut(df['departure_hour'],
                                     bins=[0, 6, 12, 18, 24],
                                     labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                                     include_lowest=True)
        else:
            df['time_of_day'] = 'Morning'
        
        # Add scheduled vs actual departure difference
        if 'scheduled_departure_time' in df.columns and 'departure_time' in df.columns:
            df['schedule_deviation'] = df['departure_time'] - df['scheduled_departure_time']
        else:
            df['schedule_deviation'] = 0
        
        # Add flight duration efficiency (air_time vs distance ratio)
        if 'air_time' in df.columns and 'flight_distance' in df.columns:
            df['flight_efficiency'] = df['air_time'] / (df['flight_distance'] + 1)  # +1 to avoid division by zero
        else:
            df['flight_efficiency'] = 1.0
        
        return df
    
    def encode_categorical_features(self, df, fit=True):
        """Encode categorical features"""
        categorical_columns = ['airline', 'origin_airport', 'destination_airport', 
                             'delay_category', 'time_of_day']
        
        for col in categorical_columns:
            if col in df.columns:
                if fit:
                    self.label_encoders[col] = LabelEncoder()
                    df[col + '_encoded'] = self.label_encoders[col].fit_transform(df[col].astype(str))
                else:
                    if col in self.label_encoders:
                        # Handle unseen categories
                        unique_values = set(self.label_encoders[col].classes_)
                        df[col] = df[col].astype(str).apply(
                            lambda x: x if x in unique_values else self.label_encoders[col].classes_[0]
                        )
                        df[col + '_encoded'] = self.label_encoders[col].transform(df[col])
                    else:
                        df[col + '_encoded'] = 0
        
        return df
    
    def prepare_features(self, df):
        """Prepare feature matrix for training"""
        feature_columns = [
            'month', 'day_of_month', 'day_of_week', 'departure_hour', 'departure_minute',
            'flight_distance', 'air_time', 'is_winter', 'is_summer', 'is_weekend',
            'schedule_deviation', 'flight_efficiency'
        ]
        
        # Add encoded categorical features
        categorical_encoded = ['airline_encoded', 'origin_airport_encoded', 
                             'destination_airport_encoded', 'time_of_day_encoded']
        
        for col in categorical_encoded:
            if col in df.columns:
                feature_columns.append(col)
        
        # Add year if available (to capture year-over-year trends)
        if 'year' in df.columns:
            feature_columns.append('year')
        
        # Filter existing columns
        available_columns = [col for col in feature_columns if col in df.columns]
        self.feature_columns = available_columns
        
        print(f"Selected features: {available_columns}")
        
        return df[available_columns]
    
    def train_models(self, csv_path='uploads/flights.csv'):
        """Train both regression and classification models"""
        print("Starting model training...")
        
        # Load and preprocess data
        df = self.load_and_preprocess_data(csv_path)
        df = self.encode_categorical_features(df, fit=True)
        
        # Prepare features
        X = self.prepare_features(df)
        
        # Prepare targets
        y_regression = df['arrival_delay']  # For regression
        y_classification = df['delay_category']
        
        print(f"Feature matrix shape: {X.shape}")
        print(f"Features used: {X.columns.tolist()}")
        
        # Split data
        X_train, X_test, y_reg_train, y_reg_test, y_clf_train, y_clf_test = train_test_split(
            X, y_regression, y_classification, test_size=0.2, random_state=42
        )
        
        # Scale features
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Train regression model (predict actual delay minutes)
        print("Training regression model...")
        self.delay_regressor = RandomForestRegressor(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1
        )
        self.delay_regressor.fit(X_train_scaled, y_reg_train)
        
        # Train classification model (predict delay category)
        print("Training classification model...")
        self.delay_classifier = RandomForestClassifier(
            n_estimators=100, 
            random_state=42, 
            n_jobs=-1
        )
        self.delay_classifier.fit(X_train_scaled, y_clf_train)
        
        # Evaluate models
        self.evaluate_models(X_test_scaled, y_reg_test, y_clf_test)
        
        # Save models
        self.save_models()
        
        print("Training completed successfully!")
    
    def evaluate_models(self, X_test, y_reg_test, y_clf_test):
        """Evaluate trained models"""
        print("\n" + "="*50)
        print("MODEL EVALUATION")
        print("="*50)
        
        # Regression evaluation
        reg_predictions = self.delay_regressor.predict(X_test)
        reg_rmse = np.sqrt(mean_squared_error(y_reg_test, reg_predictions))
        reg_mae = np.mean(np.abs(y_reg_test - reg_predictions))
        
        print(f"\nRegression Model (Delay Minutes):")
        print(f"RMSE: {reg_rmse:.2f} minutes")
        print(f"MAE: {reg_mae:.2f} minutes")
        
        # Classification evaluation
        clf_predictions = self.delay_classifier.predict(X_test)
        print(f"\nClassification Model (Delay Category):")
        print(classification_report(y_clf_test, clf_predictions))
        
        # Feature importance
        feature_importance = pd.DataFrame({
            'feature': self.feature_columns,
            'importance': self.delay_regressor.feature_importances_
        }).sort_values('importance', ascending=False)
        
        print(f"\nTop 10 Most Important Features:")
        print(feature_importance.head(10).to_string(index=False))
    
    def save_models(self):
        """Save trained models and preprocessors"""
        model_dir = 'models'
        os.makedirs(model_dir, exist_ok=True)
        
        joblib.dump(self.delay_regressor, f'{model_dir}/delay_regressor.pkl')
        joblib.dump(self.delay_classifier, f'{model_dir}/delay_classifier.pkl')
        joblib.dump(self.scaler, f'{model_dir}/scaler.pkl')
        joblib.dump(self.label_encoders, f'{model_dir}/label_encoders.pkl')
        joblib.dump(self.feature_columns, f'{model_dir}/feature_columns.pkl')
        
        print(f"\nModels saved to {model_dir}/ directory")

def main():
    """Main training function"""
    predictor = FlightDelayPredictor()
    
    # Try different possible CSV file paths
    possible_paths = [
        'uploads/flights.csv',
        'uploads/flight_data.csv',
        'datasets/flights.csv',
        'flights.csv'
    ]
    
    csv_path = None
    for path in possible_paths:
        if os.path.exists(path):
            csv_path = path
            break
    
    if csv_path:
        print(f"Found dataset at: {csv_path}")
        predictor.train_models(csv_path)
    else:
        print("No flight dataset found. Training with sample data...")
        predictor.train_models()

if __name__ == "__main__":
    main()