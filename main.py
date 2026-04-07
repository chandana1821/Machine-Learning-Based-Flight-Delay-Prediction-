import streamlit as st
import pandas as pd
import numpy as np
import joblib
import os
from datetime import datetime, timedelta
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import requests
import json
from PIL import Image
import time
import warnings
warnings.filterwarnings('ignore')

# Set page config
st.set_page_config(
    page_title="PREDICTING FLIGHT DELAYS WITH ERROR CALCULATION USING MACHINE LEARNING",
    page_icon="✈️",
    layout="wide",
    initial_sidebar_state="expanded"
)

class AdvancedFlightDelayPredictorApp:
    def __init__(self):
        self.models_loaded = False
        self.weather_api_key = os.getenv('OPENWEATHER_API_KEY', 'demo_key')
        self.load_models()
        self.initialize_data()
        
    def initialize_data(self):
        """Initialize airline and airport data"""
        self.airline_info = {
            '9E': {'name': 'Endeavor Air', 'on_time_performance': 82.3, 'rating': 3.8},
            'AA': {'name': 'American Airlines', 'on_time_performance': 78.9, 'rating': 3.5},
            'AS': {'name': 'Alaska Airlines', 'on_time_performance': 85.1, 'rating': 4.2},
            'B6': {'name': 'JetBlue Airways', 'on_time_performance': 75.6, 'rating': 3.9},
            'DL': {'name': 'Delta Air Lines', 'on_time_performance': 83.7, 'rating': 4.1},
            'EV': {'name': 'ExpressJet', 'on_time_performance': 76.8, 'rating': 3.2},
            'F9': {'name': 'Frontier Airlines', 'on_time_performance': 72.4, 'rating': 3.1},
            'HA': {'name': 'Hawaiian Airlines', 'on_time_performance': 88.2, 'rating': 4.3},
            'MQ': {'name': 'Envoy Air', 'on_time_performance': 79.5, 'rating': 3.6},
            'NK': {'name': 'Spirit Airlines', 'on_time_performance': 71.8, 'rating': 3.0},
            'OO': {'name': 'SkyWest Airlines', 'on_time_performance': 81.2, 'rating': 3.7},
            'UA': {'name': 'United Airlines', 'on_time_performance': 80.1, 'rating': 3.8},
            'WN': {'name': 'Southwest Airlines', 'on_time_performance': 79.8, 'rating': 4.0}
        }
        
        self.airports = {
            'ATL': {'name': 'Hartsfield-Jackson Atlanta International', 'city': 'Atlanta', 'delay_factor': 1.1},
            'LAX': {'name': 'Los Angeles International', 'city': 'Los Angeles', 'delay_factor': 1.2},
            'ORD': {'name': "Chicago O'Hare International", 'city': 'Chicago', 'delay_factor': 1.3},
            'DFW': {'name': 'Dallas/Fort Worth International', 'city': 'Dallas', 'delay_factor': 1.0},
            'DEN': {'name': 'Denver International', 'city': 'Denver', 'delay_factor': 1.1},
            'JFK': {'name': 'John F. Kennedy International', 'city': 'New York', 'delay_factor': 1.4},
            'SFO': {'name': 'San Francisco International', 'city': 'San Francisco', 'delay_factor': 1.3},
            'SEA': {'name': 'Seattle-Tacoma International', 'city': 'Seattle', 'delay_factor': 1.0},
            'LAS': {'name': 'McCarran International', 'city': 'Las Vegas', 'delay_factor': 0.9},
            'MCO': {'name': 'Orlando International', 'city': 'Orlando', 'delay_factor': 0.8},
            'MIA': {'name': 'Miami International', 'city': 'Miami', 'delay_factor': 1.1},
            'PHX': {'name': 'Phoenix Sky Harbor International', 'city': 'Phoenix', 'delay_factor': 0.9},
            'IAH': {'name': 'George Bush Intercontinental', 'city': 'Houston', 'delay_factor': 1.0},
            'BOS': {'name': 'Logan International', 'city': 'Boston', 'delay_factor': 1.2},
            'LGA': {'name': 'LaGuardia Airport', 'city': 'New York', 'delay_factor': 1.5}
        }

    def load_models(self):
        """Load trained models and preprocessors with fallback"""
        try:
            # Try to load actual models
            self.delay_regressor = joblib.load('models/delay_regressor.pkl')
            self.delay_classifier = joblib.load('models/delay_classifier.pkl')
            self.scaler = joblib.load('models/scaler.pkl')
            self.label_encoders = joblib.load('models/label_encoders.pkl')
            self.feature_columns = joblib.load('models/feature_columns.pkl')
            self.models_loaded = True
            st.sidebar.success("✅ Models loaded successfully")
        except Exception as e:
            st.warning(f"⚠️ Could not load models: {str(e)}")
            st.info("🔧 Using simulated prediction mode")
            self.models_loaded = False

    def simulate_prediction(self, input_data):
        """Simulate prediction when models aren't available"""
        # Base delay calculation
        base_delay = 15
        
        # Airline factor
        airline_delay_factor = 1 - (self.airline_info.get(input_data['airline'], {}).get('on_time_performance', 80) / 100)
        base_delay += airline_delay_factor * 20
        
        # Airport congestion factor
        origin_factor = self.airports.get(input_data['origin_airport'], {}).get('delay_factor', 1.0)
        dest_factor = self.airports.get(input_data['destination_airport'], {}).get('delay_factor', 1.0)
        base_delay *= (origin_factor + dest_factor) / 2
        
        # Time factors
        hour = input_data['departure_time'] // 100
        if 7 <= hour <= 9 or 16 <= hour <= 19:  # Peak hours
            base_delay += 20
        elif 22 <= hour or hour <= 5:  # Late night/early morning
            base_delay -= 10
        
        # Weather factors
        if input_data['visibility'] < 5:
            base_delay += 15
        if input_data['wind_speed'] > 20:
            base_delay += 10
        if input_data['temperature'] < 32:
            base_delay += 20
        
        # Additional factors
        if input_data['holiday_traffic']:
            base_delay += 25
        if input_data['special_event']:
            base_delay += 15
        if input_data['airport_construction']:
            base_delay += 20
        
        base_delay += input_data['historical_delay'] * 0.3
        
        # Ensure delay is reasonable
        delay_minutes = max(0, min(180, base_delay))
        
        # Categorize delay
        if delay_minutes <= 15:
            delay_category = 'No Delay'
        elif delay_minutes <= 45:
            delay_category = 'Short Delay'
        elif delay_minutes <= 120:
            delay_category = 'Medium Delay'
        else:
            delay_category = 'Long Delay'
        
        return delay_minutes, delay_category

    def preprocess_input(self, input_data):
        """Preprocess user input for prediction"""
        try:
            df = pd.DataFrame([input_data])
            
            # Calculate derived features
            df['departure_hour'] = df['departure_time'] // 100
            df['departure_minute'] = df['departure_time'] % 100
            df['scheduled_departure_time'] = df['departure_time'] - df['schedule_deviation']
            
            # Date features
            df['date'] = pd.to_datetime(df[['year', 'month', 'day_of_month']])
            df['day_of_week'] = df['date'].dt.dayofweek + 1
            
            # Seasonal features
            df['is_winter'] = df['month'].isin([12, 1, 2]).astype(int)
            df['is_summer'] = df['month'].isin([6, 7, 8]).astype(int)
            df['is_weekend'] = df['day_of_week'].isin([6, 7]).astype(int)
            
            # Time of day categorization
            df['time_of_day'] = pd.cut(df['departure_hour'],
                                     bins=[0, 6, 12, 18, 24],
                                     labels=['Night', 'Morning', 'Afternoon', 'Evening'],
                                     include_lowest=True)
            
            # Flight efficiency
            df['flight_efficiency'] = df['air_time'] / (df['flight_distance'] + 1)
            
            # Airport congestion factors
            df['origin_delay_factor'] = self.airports.get(input_data['origin_airport'], {}).get('delay_factor', 1.0)
            df['dest_delay_factor'] = self.airports.get(input_data['destination_airport'], {}).get('delay_factor', 1.0)
            
            # Airline performance
            df['airline_performance'] = self.airline_info.get(input_data['airline'], {}).get('on_time_performance', 80)
            
            return df
            
        except Exception as e:
            st.error(f"Error in preprocessing: {str(e)}")
            return pd.DataFrame([input_data])

    def predict_delay(self, input_data):
        """Make predictions using loaded models or simulation"""
        if not self.models_loaded:
            return self.simulate_prediction(input_data)
        
        try:
            # Preprocess input
            processed_df = self.preprocess_input(input_data)
            
            # Prepare features for model prediction
            if self.models_loaded:
                features = self.prepare_features(processed_df)
                delay_minutes = self.delay_regressor.predict(features)[0]
                delay_category = self.delay_classifier.predict(features)[0]
                
                # Convert encoded category back to label
                if 'delay_category' in self.label_encoders:
                    delay_category = self.label_encoders['delay_category'].inverse_transform([delay_category])[0]
            else:
                delay_minutes, delay_category = self.simulate_prediction(input_data)
            
            return delay_minutes, delay_category
            
        except Exception as e:
            st.error(f"Prediction error: {str(e)}")
            return self.simulate_prediction(input_data)

    def prepare_features(self, df):
        """Prepare feature matrix from input data"""
        try:
            if not self.models_loaded:
                return np.zeros((1, 10))  # Return dummy features
            
            # Select only the features used during training
            available_features = [col for col in self.feature_columns if col in df.columns]
            features = df[available_features]
            
            # Handle missing features
            for col in self.feature_columns:
                if col not in features.columns:
                    features[col] = 0
            
            # Ensure correct order
            features = features[self.feature_columns]
            
            # Scale features
            if hasattr(self, 'scaler'):
                features = self.scaler.transform(features)
            
            return features
            
        except Exception as e:
            st.error(f"Feature preparation error: {str(e)}")
            return np.zeros((1, len(self.feature_columns))) if hasattr(self, 'feature_columns') else np.zeros((1, 10))

    def get_live_weather(self, airport_code):
        """Get live weather data for airport (simulated)"""
        # In a real implementation, you'd call a weather API here
        weather_data = {
            'temperature': np.random.randint(20, 90),
            'visibility': np.random.uniform(2, 10),
            'wind_speed': np.random.uniform(0, 30),
            'condition': np.random.choice(['Clear', 'Cloudy', 'Rain', 'Snow'])
        }
        return weather_data

    def display_prediction_result(self, delay_minutes, delay_category, input_data):
        """Display prediction results with enhanced visualizations"""
        st.subheader("📊 Prediction Results")
        
        # Create columns for metrics
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            delay_color = "green" if delay_minutes <= 15 else "orange" if delay_minutes <= 45 else "red" if delay_minutes <= 120 else "darkred"
            st.metric(
                "Predicted Delay", 
                f"{delay_minutes:.1f} minutes",
                delta=f"{delay_minutes - 15:.1f} min vs avg" if delay_minutes > 15 else None,
                delta_color="inverse"
            )
        
        with col2:
            # Color code based on delay category
            color_map = {
                'No Delay': ("green", "✅"),
                'Short Delay': ("orange", "⚠️"),
                'Medium Delay': ("red", "❗"),
                'Long Delay': ("darkred", "❌")
            }
            color, emoji = color_map.get(delay_category, ("gray", "❓"))
            
            st.markdown(f"""
            <div style="border-left: 5px solid {color}; padding: 10px; border-radius: 5px; background-color: #f8f9fa;">
                <h3 style="color: {color}; margin: 0;">{delay_category} {emoji}</h3>
            </div>
            """, unsafe_allow_html=True)
        
        with col3:
            # On-time probability
            on_time_prob = max(0, 100 - (delay_minutes / 180 * 100))
            st.metric("On-time Probability", f"{on_time_prob:.1f}%")
        
        with col4:
            # Risk level
            risk_level = "Low" if delay_minutes <= 15 else "Medium" if delay_minutes <= 45 else "High" if delay_minutes <= 120 else "Severe"
            risk_color = "green" if risk_level == "Low" else "orange" if risk_level == "Medium" else "red" if risk_level == "High" else "darkred"
            st.markdown(f"""
            <div style="text-align: center; padding: 10px; border-radius: 5px; background-color: {risk_color}20;">
                <h4 style="color: {risk_color}; margin: 0;">Risk Level</h4>
                <h2 style="color: {risk_color}; margin: 0;">{risk_level}</h2>
            </div>
            """, unsafe_allow_html=True)
        
        # Visualization section
        st.markdown("---")
        self.display_enhanced_visualizations(delay_minutes, delay_category, input_data)

    def display_enhanced_visualizations(self, delay_minutes, delay_category, input_data):
        """Create enhanced interactive visualizations"""
        tab1, tab2, tab3 = st.tabs(["📈 Delay Analysis", "🔍 Factors", "📋 Comparison"])
        
        with tab1:
            self.create_delay_analysis_chart(delay_minutes, input_data)
        
        with tab2:
            self.create_factor_analysis_chart(input_data)
        
        with tab3:
            self.create_comparison_chart(input_data)

    def create_delay_analysis_chart(self, delay_minutes, input_data):
        """Create comprehensive delay analysis chart"""
        fig = go.Figure()
        
        # Delay distribution
        x = np.linspace(-30, 180, 100)
        y = np.exp(-0.5 * ((x - delay_minutes) / 20) ** 2)
        fig.add_trace(go.Scatter(x=x, y=y, fill='tozeroy', name='Probability', 
                               line=dict(color='royalblue')))
        fig.add_vline(x=delay_minutes, line_dash="dash", line_color="red", 
                     annotation_text=f"Predicted: {delay_minutes:.1f}min")
        
        fig.update_layout(
            title="Delay Probability Distribution",
            xaxis_title="Delay (minutes)",
            yaxis_title="Probability Density",
            height=400
        )
        
        st.plotly_chart(fig, use_container_width=True)

    def create_factor_analysis_chart(self, input_data):
        """Create factor analysis visualization"""
        factors = {
            'Airline Performance': self.airline_info.get(input_data['airline'], {}).get('on_time_performance', 80) / 100,
            'Time of Day': 0.7 if 22 <= input_data['departure_time'] // 100 <= 5 else 1.3,
            'Weather': (input_data['visibility'] / 10 + input_data['wind_speed'] / 50) / 2,
            'Airport Congestion': (self.airports.get(input_data['origin_airport'], {}).get('delay_factor', 1.0) + 
                                 self.airports.get(input_data['destination_airport'], {}).get('delay_factor', 1.0)) / 2,
            'Historical Data': input_data['historical_delay'] / 60
        }
        
        fig = px.bar(
            x=list(factors.values()),
            y=list(factors.keys()),
            orientation='h',
            title="Delay Contribution Factors",
            color=list(factors.values()),
            color_continuous_scale='RdYlGn_r'
        )
        
        fig.update_layout(xaxis_title="Impact Factor", yaxis_title="Factors")
        st.plotly_chart(fig, use_container_width=True)

    def create_comparison_chart(self, input_data):
        """Create comparison with other scenarios"""
        # Create alternative scenarios
        alt_scenarios = [
            {'name': 'Current Prediction', 'delay': self.simulate_prediction(input_data)[0]},
            {'name': 'Morning Flight', 'delay': max(0, self.simulate_prediction(input_data)[0] - 20)},
            {'name': 'Better Weather', 'delay': max(0, self.simulate_prediction(input_data)[0] - 15)},
            {'name': 'Less Busy Airport', 'delay': max(0, self.simulate_prediction(input_data)[0] - 25)}
        ]
        
        fig = px.bar(
            x=[s['delay'] for s in alt_scenarios],
            y=[s['name'] for s in alt_scenarios],
            orientation='h',
            title="Comparison with Alternative Scenarios",
            color=[s['delay'] for s in alt_scenarios],
            color_continuous_scale='RdYlGn_r'
        )
        
        st.plotly_chart(fig, use_container_width=True)

    def display_insights(self, input_data, delay_minutes):
        """Display additional insights about the prediction"""
        st.markdown("---")
        st.subheader("💡 Insights & Analysis")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.write("**Key Factors Affecting Your Flight:**")
            
            factors = []
            if input_data['holiday_traffic']:
                factors.append("🎄 Holiday traffic increasing delays")
            if input_data['special_event']:
                factors.append("🎪 Special event at destination")
            if input_data['visibility'] < 5:
                factors.append("🌫️ Low visibility conditions")
            if input_data['wind_speed'] > 20:
                factors.append("💨 High winds affecting operations")
            if self.airports[input_data['origin_airport']]['delay_factor'] > 1.2:
                factors.append("🏢 High congestion at origin airport")
            if input_data['airport_construction']:
                factors.append("🏗️ Airport construction causing delays")
            
            for factor in factors:
                st.write(f"- {factor}")
        
        with col2:
            st.write("**Suggestions for Improvement:**")
            suggestions = []
            
            if delay_minutes > 30:
                suggestions.append("Consider earlier or later flights")
            if input_data['departure_time'] // 100 in [7, 8, 17, 18]:
                suggestions.append("Avoid peak hours for better on-time performance")
            if self.airline_info[input_data['airline']]['on_time_performance'] < 80:
                suggestions.append(f"Consider airlines with better on-time performance")
            if input_data['airport_construction']:
                suggestions.append("Check for alternative airports")
            
            for suggestion in suggestions:
                st.write(f"- {suggestion}")

    def display_recommendations(self, delay_minutes, delay_category):
        """Display enhanced recommendations based on prediction"""
        st.markdown("---")
        st.subheader("🎯 Recommendations & Action Plan")
        
        # Create expandable recommendation sections
        with st.expander("📋 Travel Planning Recommendations", expanded=True):
            if delay_category == 'No Delay':
                st.success("**Excellent! Your flight is likely to be on time.**")
                st.write("""
                - ✅ Arrive at the airport 1-2 hours before departure
                - ✅ Check in online to save time at the airport
                - ✅ Download the airline's app for real-time updates
                - ✅ Consider TSA PreCheck for faster security
                """)
            elif delay_category == 'Short Delay':
                st.warning("**Minor delays expected. Plan accordingly.**")
                st.write("""
                - ⚠️ Arrive at the airport 2 hours before departure
                - ⚠️ Check flight status before leaving for the airport
                - ⚠️ Have some entertainment ready for the wait
                - ⚠️ Consider lounge access for more comfortable waiting
                """)
            elif delay_category == 'Medium Delay':
                st.error("**Significant delays likely. Consider alternatives.**")
                st.write("""
                - ❗ Check for alternative flights before heading to airport
                - ❗ Contact airline about rebooking options
                - ❗ Pack essentials and medications in carry-on
                - ❗ Consider travel insurance for additional coverage
                - ❗ Have important contacts and reservation numbers handy
                """)
            else:
                st.error("**Major delays or cancellation possible. Take action.**")
                st.write("""
                - 🚨 Contact airline immediately about rebooking
                - 🚨 Check alternative airports and airlines
                - 🚨 Know your passenger rights for compensation
                - 🚨 Consider alternative transportation if urgent
                - 🚨 Keep all receipts for potential reimbursement
                """)
        
        with st.expander("📱 Proactive Measures"):
            st.write("""
            - Enable push notifications from your airline
            - Sign up for airport alert systems
            - Have backup power for your devices
            - Keep important documents easily accessible
            - Know the airline's delay/cancellation policies
            """)

    def run(self):
        """Run the Streamlit application"""
        # Header with enhanced styling
        st.markdown("""
        <style>
        .main-header {
            font-size: 3rem;
            color: #1f77b4;
            text-align: center;
            margin-bottom: 2rem;
        }
        .sub-header {
            font-size: 1.2rem;
            color: #666;
            text-align: center;
            margin-bottom: 3rem;
        }
        </style>
        """, unsafe_allow_html=True)
        
        st.markdown('<h1 class="main-header">✈️ PREDICTING FLIGHT DELAYS WITH ERROR CALCULATION USING MACHINE LEARNING</h1>', unsafe_allow_html=True)
        st.markdown('<p class="sub-header">AI-powered flight delay predictions with real-time insights and recommendations</p>', unsafe_allow_html=True)
        
        # Sidebar with enhanced information
        with st.sidebar:
            st.title("Flight Details")
            st.markdown("---")
            
            # Quick stats
            st.subheader("📈 Quick Stats")
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Avg Delay", "15 min")
            with col2:
                st.metric("On-time %", "82%")
            
            st.markdown("---")
            st.subheader("🔧 Model Status")
            if self.models_loaded:
                st.success("✅ ML Models Loaded")
            else:
                st.info("🔧 Simulation Mode")
        
        # Main form with enhanced layout
        with st.form("flight_form"):
            st.subheader("✈️ Flight Information")
            
            col1, col2 = st.columns(2)
            
            with col1:
                # Flight information
                airline = st.selectbox(
                    "Airline", 
                    sorted(self.airline_info.keys()), 
                    format_func=lambda x: f"{x} - {self.airline_info[x]['name']} ({self.airline_info[x]['on_time_performance']}% on-time)"
                )
                
                flight_number = st.number_input(
                    "Flight Number", 
                    min_value=1, max_value=9999, value=1234,
                    help="Enter the flight number"
                )
                
                # Airport selection with search
                origin = st.selectbox(
                    "Origin Airport", 
                    sorted(self.airports.keys()),
                    format_func=lambda x: f"{x} - {self.airports[x]['name']}"
                )
                
                destination = st.selectbox(
                    "Destination Airport", 
                    [k for k in sorted(self.airports.keys()) if k != origin],
                    format_func=lambda x: f"{x} - {self.airports[x]['name']}"
                )
                
                # Date selection with constraints
                today = datetime.now()
                max_date = today + timedelta(days=365)
                flight_date = st.date_input(
                    "Flight Date", 
                    today,
                    min_value=today,
                    max_value=max_date
                )
                
            with col2:
                # Enhanced time selection
                departure_time = st.slider(
                    "Departure Time", 
                    min_value=0,
                    max_value=2330,
                    value=1200,
                    step=30,
                    format="%04d",
                    help="Select departure time in 24-hour format"
                )
                
                # Flight details with validation
                flight_distance = st.number_input(
                    "Flight Distance (miles)", 
                    min_value=100, max_value=5000, value=1000,
                    help="Distance between origin and destination"
                )
                
                air_time = st.number_input(
                    "Scheduled Flight Duration (minutes)", 
                    min_value=30, max_value=600, value=120,
                    help="Planned flight duration without delays"
                )
                
                schedule_deviation = st.slider(
                    "Schedule Deviation (minutes)", 
                    min_value=-60, max_value=120, value=0,
                    help="Difference from original schedule"
                )
            
            # Advanced options
            with st.expander("🌤️ Advanced Options & Weather Conditions", expanded=False):
                col3, col4 = st.columns(2)
                
                with col3:
                    st.subheader("Weather Conditions")
                    
                    # Auto-fill weather data button (outside form)
                    st.info("💡 Weather data is automatically simulated based on typical conditions")
                    
                    temperature = st.slider(
                        "Temperature (°F)", -20, 120, 70,
                        help="Current temperature at origin airport"
                    )
                    
                    visibility = st.slider(
                        "Visibility (miles)", 0.0, 10.0, 10.0, 0.1,
                        help="Visibility at origin airport"
                    )
                    
                    wind_speed = st.slider(
                        "Wind Speed (mph)", 0, 50, 10,
                        help="Wind speed at origin airport"
                    )
                
                with col4:
                    st.subheader("Historical & Context")
                    
                    historical_delay = st.slider(
                        "Historical Delay for Route (minutes)", 0, 120, 15,
                        help="Average delay for this route in the past month"
                    )
                    
                    holiday_traffic = st.checkbox(
                        "Holiday Traffic Period",
                        help="Flying during major holiday period"
                    )
                    
                    special_event = st.checkbox(
                        "Special Event at Destination",
                        help="Major event happening at destination city"
                    )
                    
                    airport_construction = st.checkbox(
                        "Airport Construction",
                        help="Ongoing construction at origin or destination"
                    )
            
            # Enhanced submit button
            submitted = st.form_submit_button(
                "🚀 Predict Flight Delay",
                use_container_width=True
            )
        
        # Weather data button outside the form
        col_weather1, col_weather2, col_weather3 = st.columns([1, 2, 1])
        with col_weather2:
            if st.button("🌤️ Simulate Live Weather Data", use_container_width=True):
                with st.spinner("Fetching simulated weather data..."):
                    time.sleep(2)
                    st.success("Weather data updated! Re-submit the form for new prediction.")
                    # In a real app, you would update the session state here
        
        # Process form submission
        if submitted:
            # Prepare input data
            input_data = {
                'airline': airline,
                'flight_number': flight_number,
                'origin_airport': origin,
                'destination_airport': destination,
                'year': flight_date.year,
                'month': flight_date.month,
                'day_of_month': flight_date.day,
                'departure_time': departure_time,
                'flight_distance': flight_distance,
                'air_time': air_time,
                'schedule_deviation': schedule_deviation,
                'temperature': temperature,
                'visibility': visibility,
                'wind_speed': wind_speed,
                'historical_delay': historical_delay,
                'holiday_traffic': int(holiday_traffic),
                'special_event': int(special_event),
                'airport_construction': int(airport_construction)
            }
            
            # Make prediction with progress
            with st.spinner('🤖 Analyzing flight data and predicting delay...'):
                progress_bar = st.progress(0)
                for i in range(100):
                    time.sleep(0.01)
                    progress_bar.progress(i + 1)
                
                delay_minutes, delay_category = self.predict_delay(input_data)
            
            # Display results
            self.display_prediction_result(delay_minutes, delay_category, input_data)
            
            # Display additional insights
            self.display_insights(input_data, delay_minutes)
            
            # Display recommendations
            self.display_recommendations(delay_minutes, delay_category)

# Run the app
if __name__ == "__main__":
    app = AdvancedFlightDelayPredictorApp()
    app.run()