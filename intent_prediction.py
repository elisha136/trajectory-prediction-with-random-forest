"""
Intent-Aware Vessel Trajectory Prediction using Random Forest
==============================================================

This model predicts where a vessel will be in 5 minutes, taking into account:
1. Own vessel state (position, speed, course)
2. Neighboring vessels (situation awareness)
3. COLREGS encounter context (intent awareness)

The model learns that vessels alter course/speed based on nearby traffic,
not just their own kinematics.


"""

# =============================================================================
# DEPENDENCIES
# =============================================================================
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from sqlalchemy import create_engine, text
import warnings
warnings.filterwarnings('ignore')

# Machine Learning
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

# Visualization
import matplotlib.pyplot as plt
import seaborn as sns
import os
import json

# Set random seed for reproducibility
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

print("=" * 70)
print("INTENT-AWARE VESSEL TRAJECTORY PREDICTION")
print("=" * 70)
print()

# =============================================================================
# CONFIGURATION
# =============================================================================

# Database connection - UPDATE THIS WITH YOUR CREDENTIALS
DB_URL = "postgresql://postgres:changeme-strong-pass@localhost:5432/adimalara"

# Number of vessels
NUM_VESSELS = 10

# Time period
TIME_WINDOW_DAYS = 14

# Prediction horizon (seconds) - predict position 5 minutes into future
PREDICTION_HORIZON = 300  # 5 minutes

# Neighbor detection radius (meters) - 5 nautical miles
NEIGHBOR_RADIUS = 5 * 1852  # 9260 meters

# Sampling interval (seconds) - create sample every N seconds per vessel
SAMPLING_INTERVAL = 60  # 1 minute

print(f"Configuration:")
print(f"  Vessels: {NUM_VESSELS}")
print(f"  Time window: {TIME_WINDOW_DAYS} days")
print(f"  Prediction horizon: {PREDICTION_HORIZON} seconds ({PREDICTION_HORIZON//60} minutes)")
print(f"  Neighbor radius: {NEIGHBOR_RADIUS/1852:.1f} nm")
print(f"  Sampling interval: {SAMPLING_INTERVAL} seconds")
print()

# =============================================================================
# DATABASE CONNECTION
# =============================================================================
print("  Connecting to database...")

engine = create_engine(DB_URL)

try:
    with engine.connect() as conn:
        result = conn.execute(text("SELECT version();"))
        version = result.fetchone()[0]
        print(f"Connected: {version.split(',')[0]}")
except Exception as e:
    print(f"✗ Connection failed: {e}")
    exit(1)
print()

# =============================================================================
# DISCOVER DATA RANGE
# =============================================================================
print(" Discovering data range...")

discovery_query = text("""
    SELECT 
        MIN(timestamp) as earliest, MAX(timestamp) as latest,
        MIN(latitude) as min_lat, MAX(latitude) as max_lat,
        MIN(longitude) as min_lon, MAX(longitude) as max_lon,
        COUNT(*) as total_records, COUNT(DISTINCT mmsi) as unique_vessels
    FROM ais1_position
""")

data_range = pd.read_sql_query(discovery_query, engine)
print(f"  Total records: {data_range['total_records'][0]:,}")

earliest = data_range['earliest'][0]
latest = data_range['latest'][0]
total_days = (latest - earliest).days
middle_date = earliest + timedelta(days=total_days // 2)

START_TIME = middle_date - timedelta(days=TIME_WINDOW_DAYS // 2)
END_TIME = middle_date + timedelta(days=TIME_WINDOW_DAYS // 2)

LAT_MIN, LAT_MAX = float(data_range['min_lat'][0]), float(data_range['max_lat'][0])
LON_MIN, LON_MAX = float(data_range['min_lon'][0]), float(data_range['max_lon'][0])

print(f"  Query window: {START_TIME.date()} to {END_TIME.date()}")
print()

# =============================================================================
# SELECT VESSELS
# =============================================================================
print(f" Selecting {NUM_VESSELS} most active vessels...")

vessel_query = text("""
    SELECT mmsi, COUNT(*) as record_count
    FROM ais1_position
    WHERE timestamp BETWEEN :start_time AND :end_time
      AND latitude BETWEEN :lat_min AND :lat_max
      AND longitude BETWEEN :lon_min AND :lon_max
    GROUP BY mmsi HAVING COUNT(*) > 50
    ORDER BY record_count DESC LIMIT :num_vessels
""")

vessels_df = pd.read_sql_query(vessel_query, engine, params={
    'start_time': START_TIME, 'end_time': END_TIME,
    'lat_min': LAT_MIN, 'lat_max': LAT_MAX,
    'lon_min': LON_MIN, 'lon_max': LON_MAX,
    'num_vessels': NUM_VESSELS
})
MMSI_LIST = vessels_df['mmsi'].tolist()
print(f"✓ Found {len(vessels_df)} vessels, {vessels_df['record_count'].sum():,} records")
print()

# =============================================================================
# LOAD DATA
# =============================================================================
print("  Loading trajectory data...")

main_query = text("""
    SELECT mmsi, timestamp, latitude, longitude, sog, cog, true_heading, navigational_status
    FROM ais1_position
    WHERE mmsi = ANY(:mmsi_list) AND timestamp BETWEEN :start_time AND :end_time
    ORDER BY mmsi, timestamp
""")

df = pd.read_sql_query(main_query, engine, params={
    'mmsi_list': MMSI_LIST, 'start_time': START_TIME, 'end_time': END_TIME
})
print(f"Loaded {len(df):,} records")
print()

# =============================================================================
# HELPER FUNCTIONS (Reused from collision risk codebase)
# =============================================================================

def latlon_to_ned(lat, lon, lat_ref, lon_ref):
    """Convert latitude/longitude to North-East-Down (NED) coordinates.
    Based on Fossen (2011) MSS toolbox flat earth approximation."""
    R_EARTH = 6371000.0
    lat_rad, lon_rad = np.radians(lat), np.radians(lon)
    lat_ref_rad, lon_ref_rad = np.radians(lat_ref), np.radians(lon_ref)
    north = R_EARTH * (lat_rad - lat_ref_rad)
    east = R_EARTH * np.cos(lat_ref_rad) * (lon_rad - lon_ref_rad)
    return north, east


def calculate_dcpa_tcpa(pos_a, vel_a, pos_b, vel_b):
    """Calculate Distance and Time to Closest Point of Approach.
    Based on Hwang (2002) Ship Collision Avoidance formulation."""
    r_x, r_y = pos_b[0] - pos_a[0], pos_b[1] - pos_a[1]
    v_rel_x, v_rel_y = vel_b[0] - vel_a[0], vel_b[1] - vel_a[1]
    v_rel_mag = np.sqrt(v_rel_x**2 + v_rel_y**2)
    
    if v_rel_mag < 0.01:
        return np.sqrt(r_x**2 + r_y**2), 86400.0
    
    tcpa = -(r_x * v_rel_x + r_y * v_rel_y) / (v_rel_mag**2)
    tcpa = max(0, min(tcpa, 86400.0))
    
    pos_a_cpa = (pos_a[0] + vel_a[0] * tcpa, pos_a[1] + vel_a[1] * tcpa)
    pos_b_cpa = (pos_b[0] + vel_b[0] * tcpa, pos_b[1] + vel_b[1] * tcpa)
    dcpa = np.sqrt((pos_b_cpa[0] - pos_a_cpa[0])**2 + (pos_b_cpa[1] - pos_a_cpa[1])**2)
    return dcpa, tcpa


def calculate_bearing(from_pos, to_pos):
    """Calculate bearing from one position to another (degrees, 0=North)."""
    delta_north, delta_east = to_pos[0] - from_pos[0], to_pos[1] - from_pos[1]
    bearing_deg = np.degrees(np.arctan2(delta_east, delta_north))
    return bearing_deg + 360 if bearing_deg < 0 else bearing_deg


def normalize_angle_diff(angle_diff):
    """Normalize angle difference to 0-180 range."""
    angle_diff = abs(angle_diff)
    return 360 - angle_diff if angle_diff > 180 else angle_diff


def classify_encounter_type(cog_a, cog_b, bearing_a_to_b, bearing_b_to_a):
    """Classify encounter type based on COLREGS Rules 13-15.
    Returns encounter classification and give-way status."""
    rel_bearing_a = normalize_angle_diff(bearing_a_to_b - cog_a)
    rel_bearing_b = normalize_angle_diff(bearing_b_to_a - cog_b)
    course_diff = normalize_angle_diff(cog_a - cog_b)
    
    is_head_on = course_diff < 10 and rel_bearing_a < 10 and rel_bearing_b < 10
    is_overtaking = rel_bearing_b > 157.5 or rel_bearing_a > 157.5
    is_crossing = not is_head_on and not is_overtaking
    
    # Determine give-way status (is target vessel the give-way vessel?)
    is_give_way = 0
    if is_head_on:
        is_give_way = 1  # Both give way in head-on
    elif is_crossing:
        is_give_way = 1 if 0 < rel_bearing_a < 180 else 0  # Give way if other on starboard
    elif is_overtaking:
        is_give_way = 1 if rel_bearing_b > 157.5 else 0  # Overtaking vessel gives way
    
    return {
        'is_head_on': int(is_head_on),
        'is_crossing': int(is_crossing),
        'is_overtaking': int(is_overtaking),
        'is_give_way': is_give_way
    }


# =============================================================================
# CONVERT COORDINATES
# =============================================================================
print("Converting coordinates to NED...")

LAT_REF = (df['latitude'].min() + df['latitude'].max()) / 2
LON_REF = (df['longitude'].min() + df['longitude'].max()) / 2

df['north'], df['east'] = latlon_to_ned(
    df['latitude'].values, df['longitude'].values, LAT_REF, LON_REF
)

# Calculate velocity components (m/s)
# SOG is in knots, convert to m/s: 1 knot = 0.514444 m/s
df['v_north'] = df['sog'] * 0.514444 * np.cos(np.radians(df['cog']))
df['v_east'] = df['sog'] * 0.514444 * np.sin(np.radians(df['cog']))

print(f"✓ Converted {len(df):,} positions")
print(f"  Reference point: Lat={LAT_REF:.4f}, Lon={LON_REF:.4f}")
print()

# =============================================================================
# CREATE TRAJECTORY PREDICTION SAMPLES
# =============================================================================
print("  Creating intent-aware trajectory samples...")
print(f"  This extracts features for each vessel at regular intervals,")
print(f"  including awareness of neighboring vessels.")
print()

def get_vessel_state_at_time(df, mmsi, target_time, tolerance_seconds=30):
    """Get vessel state closest to target time within tolerance."""
    vessel_data = df[df['mmsi'] == mmsi]
    
    # Find records within tolerance window
    time_diffs = abs((vessel_data['timestamp'] - target_time).dt.total_seconds())
    within_tolerance = time_diffs <= tolerance_seconds
    
    if not within_tolerance.any():
        return None
    
    # Get closest record
    closest_idx = time_diffs[within_tolerance].idxmin()
    return vessel_data.loc[closest_idx]


def get_neighbors_at_time(df, target_mmsi, target_pos, target_time, radius_m, tolerance_seconds=30):
    """Find all neighboring vessels within radius at given time."""
    neighbors = []
    
    for mmsi in df['mmsi'].unique():
        if mmsi == target_mmsi:
            continue
        
        neighbor_state = get_vessel_state_at_time(df, mmsi, target_time, tolerance_seconds)
        if neighbor_state is None:
            continue
        
        # Calculate distance
        distance = np.sqrt(
            (neighbor_state['north'] - target_pos[0])**2 +
            (neighbor_state['east'] - target_pos[1])**2
        )
        
        if distance <= radius_m:
            neighbors.append({
                'mmsi': mmsi,
                'north': neighbor_state['north'],
                'east': neighbor_state['east'],
                'sog': neighbor_state['sog'],
                'cog': neighbor_state['cog'],
                'v_north': neighbor_state['v_north'],
                'v_east': neighbor_state['v_east'],
                'distance': distance
            })
    
    return neighbors


def extract_trajectory_features(df, mmsi, current_time, prediction_horizon_sec, neighbor_radius_m):
    """
    Extract intent-aware features for trajectory prediction.
    
    Features:
    - Own vessel state (6 features)
    - Historical behavior (3 features)
    - Nearest neighbor features (10 features)
    - Aggregated neighborhood (4 features)
    - Temporal features (2 features)
    
    Target:
    - delta_north: displacement in north direction (meters)
    - delta_east: displacement in east direction (meters)
    """
    
    # Get current vessel state
    vessel_data = df[df['mmsi'] == mmsi].copy()
    current_records = vessel_data[vessel_data['timestamp'] <= current_time].tail(10)
    
    if len(current_records) == 0:
        return None
    
    current = current_records.iloc[-1]
    current_pos = (current['north'], current['east'])
    current_vel = (current['v_north'], current['v_east'])
    
    # Get future position (target)
    future_time = current_time + timedelta(seconds=prediction_horizon_sec)
    future_records = vessel_data[
        (vessel_data['timestamp'] >= future_time - timedelta(seconds=30)) &
        (vessel_data['timestamp'] <= future_time + timedelta(seconds=30))
    ]
    
    if len(future_records) == 0:
        return None
    
    future = future_records.iloc[0]
    
    # Calculate target displacement
    delta_north = future['north'] - current['north']
    delta_east = future['east'] - current['east']
    
    # =================================================================
    # FEATURE EXTRACTION
    # =================================================================
    
    # === OWN VESSEL STATE (6 features) ===
    own_north = current['north']
    own_east = current['east']
    own_sog = current['sog']
    own_cog = current['cog']
    own_v_north = current['v_north']
    own_v_east = current['v_east']
    
    # === HISTORICAL BEHAVIOR (3 features) ===
    avg_sog_history = current_records['sog'].mean()
    course_stability = current_records['cog'].std() if len(current_records) > 1 else 0
    
    # Speed change rate
    if len(current_records) >= 2:
        time_diff = (current_records.iloc[-1]['timestamp'] - current_records.iloc[-2]['timestamp']).total_seconds()
        speed_change_rate = (current_records.iloc[-1]['sog'] - current_records.iloc[-2]['sog']) / (time_diff + 0.01)
    else:
        speed_change_rate = 0
    
    # === NEIGHBOR FEATURES ===
    neighbors = get_neighbors_at_time(df, mmsi, current_pos, current_time, neighbor_radius_m)
    
    # Count neighbors
    num_neighbors = len(neighbors)
    
    if num_neighbors > 0:
        # Sort by distance to get nearest
        neighbors_sorted = sorted(neighbors, key=lambda x: x['distance'])
        nearest = neighbors_sorted[0]
        
        nearest_pos = (nearest['north'], nearest['east'])
        nearest_vel = (nearest['v_north'], nearest['v_east'])
        
        # === NEAREST NEIGHBOR FEATURES (10 features) ===
        nearest_distance = nearest['distance']
        nearest_sog = nearest['sog']
        nearest_cog = nearest['cog']
        
        # Relative bearing to nearest
        bearing_to_nearest = calculate_bearing(current_pos, nearest_pos)
        relative_bearing_nearest = normalize_angle_diff(bearing_to_nearest - own_cog)
        
        # DCPA/TCPA with nearest
        nearest_dcpa, nearest_tcpa = calculate_dcpa_tcpa(
            current_pos, current_vel, nearest_pos, nearest_vel
        )
        
        # Relative speed with nearest
        nearest_relative_speed = np.sqrt(
            (nearest_vel[0] - current_vel[0])**2 +
            (nearest_vel[1] - current_vel[1])**2
        )
        
        # Course difference with nearest
        nearest_course_diff = normalize_angle_diff(own_cog - nearest_cog)
        
        # COLREGS encounter classification with nearest
        bearing_from_nearest = calculate_bearing(nearest_pos, current_pos)
        encounter = classify_encounter_type(own_cog, nearest_cog, bearing_to_nearest, bearing_from_nearest)
        
        nearest_is_head_on = encounter['is_head_on']
        nearest_is_crossing = encounter['is_crossing']
        nearest_is_give_way = encounter['is_give_way']
        
        # === AGGREGATED NEIGHBORHOOD (4 features) ===
        all_distances = [n['distance'] for n in neighbors]
        all_dcpas = []
        all_tcpas = []
        
        for n in neighbors:
            n_pos = (n['north'], n['east'])
            n_vel = (n['v_north'], n['v_east'])
            dcpa, tcpa = calculate_dcpa_tcpa(current_pos, current_vel, n_pos, n_vel)
            all_dcpas.append(dcpa)
            all_tcpas.append(tcpa)
        
        min_dcpa_neighborhood = min(all_dcpas)
        min_tcpa_neighborhood = min(all_tcpas)
        avg_distance_neighborhood = np.mean(all_distances)
        
    else:
        # No neighbors - use default values indicating "safe" situation
        nearest_distance = 99999
        nearest_sog = 0
        nearest_cog = 0
        relative_bearing_nearest = 0
        nearest_dcpa = 99999
        nearest_tcpa = 86400
        nearest_relative_speed = 0
        nearest_course_diff = 0
        nearest_is_head_on = 0
        nearest_is_crossing = 0
        nearest_is_give_way = 0
        min_dcpa_neighborhood = 99999
        min_tcpa_neighborhood = 86400
        avg_distance_neighborhood = 99999
    
    # === TEMPORAL FEATURES (2 features) ===
    hour_of_day = current_time.hour
    day_of_week = current_time.weekday()
    
    # =================================================================
    # BUILD FEATURE DICTIONARY
    # =================================================================
    
    features = {
        # Own vessel state (6)
        'own_north': own_north,
        'own_east': own_east,
        'own_sog': own_sog,
        'own_cog': own_cog,
        'own_v_north': own_v_north,
        'own_v_east': own_v_east,
        
        # Historical behavior (3)
        'avg_sog_history': avg_sog_history,
        'course_stability': course_stability,
        'speed_change_rate': speed_change_rate,
        
        # Nearest neighbor (10)
        'nearest_distance': nearest_distance,
        'nearest_sog': nearest_sog,
        'nearest_cog': nearest_cog,
        'relative_bearing_nearest': relative_bearing_nearest,
        'nearest_dcpa': nearest_dcpa,
        'nearest_tcpa': nearest_tcpa,
        'nearest_relative_speed': nearest_relative_speed,
        'nearest_course_diff': nearest_course_diff,
        'nearest_is_head_on': nearest_is_head_on,
        'nearest_is_crossing': nearest_is_crossing,
        'nearest_is_give_way': nearest_is_give_way,
        
        # Aggregated neighborhood (4)
        'num_neighbors': num_neighbors,
        'min_dcpa_neighborhood': min_dcpa_neighborhood,
        'min_tcpa_neighborhood': min_tcpa_neighborhood,
        'avg_distance_neighborhood': avg_distance_neighborhood,
        
        # Temporal (2)
        'hour_of_day': hour_of_day,
        'day_of_week': day_of_week,
        
        # Targets (for training)
        'target_delta_north': delta_north,
        'target_delta_east': delta_east,
        
        # Metadata (for analysis, not features)
        '_mmsi': mmsi,
        '_timestamp': current_time,
        '_future_north': future['north'],
        '_future_east': future['east'],
    }
    
    return features


# Generate samples
print("Generating trajectory samples...")

samples = []
sample_times = pd.date_range(start=START_TIME, end=END_TIME - timedelta(seconds=PREDICTION_HORIZON), 
                              freq=f'{SAMPLING_INTERVAL}s')

# Limit sample times for efficiency (sample every 5 minutes instead of every minute for initial run)
sample_times = sample_times[::5]  # Every 5th sample

total_iterations = len(MMSI_LIST) * len(sample_times)
processed = 0

for mmsi in MMSI_LIST:
    vessel_samples = 0
    for sample_time in sample_times:
        features = extract_trajectory_features(
            df, mmsi, sample_time, PREDICTION_HORIZON, NEIGHBOR_RADIUS
        )
        if features is not None:
            samples.append(features)
            vessel_samples += 1
        
        processed += 1
        if processed % 5000 == 0:
            print(f"  Processed {processed}/{total_iterations} ({100*processed/total_iterations:.1f}%)...", end='\r')
    
    print(f"  Vessel {mmsi}: {vessel_samples} samples" + " " * 20)

samples_df = pd.DataFrame(samples)
print(f"\n Created {len(samples_df):,} trajectory samples")
print()

# =============================================================================
# ANALYZE SAMPLES
# =============================================================================
print("  Analyzing samples...")

print(f"  Samples with neighbors: {(samples_df['num_neighbors'] > 0).sum():,} ({100*(samples_df['num_neighbors'] > 0).mean():.1f}%)")
print(f"  Avg neighbors when present: {samples_df[samples_df['num_neighbors'] > 0]['num_neighbors'].mean():.2f}")
print()

# Target statistics
print("  Target displacement statistics (meters):")
print(f"    delta_north: mean={samples_df['target_delta_north'].mean():.1f}, std={samples_df['target_delta_north'].std():.1f}")
print(f"    delta_east:  mean={samples_df['target_delta_east'].mean():.1f}, std={samples_df['target_delta_east'].std():.1f}")

# Calculate actual displacement distance
samples_df['_actual_displacement'] = np.sqrt(
    samples_df['target_delta_north']**2 + samples_df['target_delta_east']**2
)
print(f"    total displacement: mean={samples_df['_actual_displacement'].mean():.1f}m, max={samples_df['_actual_displacement'].max():.1f}m")
print()

# =============================================================================
# PREPARE TRAINING DATA
# =============================================================================
print(" Preparing training data...")

# Feature columns (exclude targets and metadata)
feature_cols = [col for col in samples_df.columns if not col.startswith('target_') and not col.startswith('_')]
target_cols = ['target_delta_north', 'target_delta_east']

X = samples_df[feature_cols].copy()
y = samples_df[target_cols].copy()

print(f"  Features: {len(feature_cols)}")
print(f"  Feature list: {feature_cols}")
print()

# Clean data
X = X.replace([np.inf, -np.inf], [1e10, -1e10])
X = X.fillna(X.median())

# Split data
X_temp, X_test, y_temp, y_test = train_test_split(
    X, y, test_size=0.15, random_state=RANDOM_SEED
)
X_train, X_val, y_train, y_val = train_test_split(
    X_temp, y_temp, test_size=0.176, random_state=RANDOM_SEED
)

print(f"  Train: {len(X_train):,} | Val: {len(X_val):,} | Test: {len(X_test):,}")
print()

# Scale features
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_val_scaled = scaler.transform(X_val)
X_test_scaled = scaler.transform(X_test)

# =============================================================================
# TRAIN MODEL
# =============================================================================
print("  Training Random Forest Regressor...")
print("  Predicting: (delta_north, delta_east) in meters")
print()

model = RandomForestRegressor(
    n_estimators=200,
    max_depth=20,
    min_samples_split=5,
    min_samples_leaf=2,
    random_state=RANDOM_SEED,
    n_jobs=-1,
    verbose=1
)

model.fit(X_train_scaled, y_train)
print("\n Training complete")
print()

# =============================================================================
# EVALUATE MODEL
# =============================================================================
print(" 10: Evaluating model...")

# Predictions
y_train_pred = model.predict(X_train_scaled)
y_val_pred = model.predict(X_val_scaled)
y_test_pred = model.predict(X_test_scaled)

def evaluate_predictions(y_true, y_pred, dataset_name):
    """Calculate error metrics in meters."""
    # Per-component errors
    rmse_north = np.sqrt(mean_squared_error(y_true['target_delta_north'], y_pred[:, 0]))
    rmse_east = np.sqrt(mean_squared_error(y_true['target_delta_east'], y_pred[:, 1]))
    mae_north = mean_absolute_error(y_true['target_delta_north'], y_pred[:, 0])
    mae_east = mean_absolute_error(y_true['target_delta_east'], y_pred[:, 1])
    
    # Total displacement error (Euclidean distance between predicted and actual)
    error_north = y_true['target_delta_north'].values - y_pred[:, 0]
    error_east = y_true['target_delta_east'].values - y_pred[:, 1]
    euclidean_errors = np.sqrt(error_north**2 + error_east**2)
    
    rmse_total = np.sqrt(np.mean(euclidean_errors**2))
    mae_total = np.mean(euclidean_errors)
    median_error = np.median(euclidean_errors)
    p95_error = np.percentile(euclidean_errors, 95)
    
    # R² score
    r2_north = r2_score(y_true['target_delta_north'], y_pred[:, 0])
    r2_east = r2_score(y_true['target_delta_east'], y_pred[:, 1])
    
    return {
        'rmse_north': rmse_north,
        'rmse_east': rmse_east,
        'mae_north': mae_north,
        'mae_east': mae_east,
        'rmse_total': rmse_total,
        'mae_total': mae_total,
        'median_error': median_error,
        'p95_error': p95_error,
        'r2_north': r2_north,
        'r2_east': r2_east,
        'euclidean_errors': euclidean_errors
    }

train_metrics = evaluate_predictions(y_train, y_train_pred, "Train")
val_metrics = evaluate_predictions(y_val, y_val_pred, "Validation")
test_metrics = evaluate_predictions(y_test, y_test_pred, "Test")

print()

print(f"Prediction horizon: {PREDICTION_HORIZON} seconds ({PREDICTION_HORIZON//60} minutes)")
print()
print("Position Error (meters):")
print(f"  {'Dataset':<12} {'RMSE':>10} {'MAE':>10} {'Median':>10} {'95th %':>10}")
print(f"  {'-'*12} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
print(f"  {'Train':<12} {train_metrics['rmse_total']:>10.1f} {train_metrics['mae_total']:>10.1f} {train_metrics['median_error']:>10.1f} {train_metrics['p95_error']:>10.1f}")
print(f"  {'Validation':<12} {val_metrics['rmse_total']:>10.1f} {val_metrics['mae_total']:>10.1f} {val_metrics['median_error']:>10.1f} {val_metrics['p95_error']:>10.1f}")
print(f"  {'Test':<12} {test_metrics['rmse_total']:>10.1f} {test_metrics['mae_total']:>10.1f} {test_metrics['median_error']:>10.1f} {test_metrics['p95_error']:>10.1f}")
print()
print("R² Score:")
print(f"  North: {test_metrics['r2_north']:.4f}")
print(f"  East:  {test_metrics['r2_east']:.4f}")
print()

# =============================================================================
# COMPARE: KINEMATIC BASELINE
# =============================================================================
print(" 11: Comparing with kinematic baseline...")
print("  Baseline: Assume constant velocity (no intent awareness)")
print()

# Kinematic prediction: position += velocity * time
kinematic_pred_north = X_test['own_v_north'].values * PREDICTION_HORIZON
kinematic_pred_east = X_test['own_v_east'].values * PREDICTION_HORIZON

kinematic_error_north = y_test['target_delta_north'].values - kinematic_pred_north
kinematic_error_east = y_test['target_delta_east'].values - kinematic_pred_east
kinematic_euclidean_errors = np.sqrt(kinematic_error_north**2 + kinematic_error_east**2)

kinematic_rmse = np.sqrt(np.mean(kinematic_euclidean_errors**2))
kinematic_mae = np.mean(kinematic_euclidean_errors)
kinematic_median = np.median(kinematic_euclidean_errors)
kinematic_p95 = np.percentile(kinematic_euclidean_errors, 95)

print("=" * 60)
print("MODEL vs KINEMATIC BASELINE COMPARISON")
print("=" * 60)
print(f"  {'Method':<20} {'RMSE':>10} {'MAE':>10} {'Median':>10} {'95th %':>10}")
print(f"  {'-'*20} {'-'*10} {'-'*10} {'-'*10} {'-'*10}")
print(f"  {'Kinematic (v*t)':<20} {kinematic_rmse:>10.1f} {kinematic_mae:>10.1f} {kinematic_median:>10.1f} {kinematic_p95:>10.1f}")
print(f"  {'Intent-Aware RF':<20} {test_metrics['rmse_total']:>10.1f} {test_metrics['mae_total']:>10.1f} {test_metrics['median_error']:>10.1f} {test_metrics['p95_error']:>10.1f}")
print()

improvement = (kinematic_rmse - test_metrics['rmse_total']) / kinematic_rmse * 100
print(f"  Improvement over baseline: {improvement:.1f}%")
print("=" * 60)
print()

# =============================================================================
# FEATURE IMPORTANCE
# =============================================================================
print(" 12: Feature importance analysis...")

importance_df = pd.DataFrame({
    'feature': feature_cols,
    'importance': model.feature_importances_
}).sort_values('importance', ascending=False)

print("\nTop 15 Most Important Features:")
print(importance_df.head(15).to_string(index=False))
print()

# Categorize features
own_features = ['own_north', 'own_east', 'own_sog', 'own_cog', 'own_v_north', 'own_v_east']
history_features = ['avg_sog_history', 'course_stability', 'speed_change_rate']
nearest_features = [f for f in feature_cols if 'nearest' in f]
neighborhood_features = ['num_neighbors', 'min_dcpa_neighborhood', 'min_tcpa_neighborhood', 'avg_distance_neighborhood']
temporal_features = ['hour_of_day', 'day_of_week']

own_importance = importance_df[importance_df['feature'].isin(own_features)]['importance'].sum()
history_importance = importance_df[importance_df['feature'].isin(history_features)]['importance'].sum()
nearest_importance = importance_df[importance_df['feature'].isin(nearest_features)]['importance'].sum()
neighborhood_importance = importance_df[importance_df['feature'].isin(neighborhood_features)]['importance'].sum()
temporal_importance = importance_df[importance_df['feature'].isin(temporal_features)]['importance'].sum()

print("Feature Category Importance:")
print(f"  Own vessel state:    {own_importance*100:.1f}%")
print(f"  Historical behavior: {history_importance*100:.1f}%")
print(f"  Nearest neighbor:    {nearest_importance*100:.1f}%")
print(f"  Neighborhood:        {neighborhood_importance*100:.1f}%")
print(f"  Temporal:            {temporal_importance*100:.1f}%")
print()

situational_importance = nearest_importance + neighborhood_importance
print(f"  TOTAL SITUATIONAL AWARENESS: {situational_importance*100:.1f}%")
print("  (This shows how much neighbor information contributes to predictions)")
print()

# =============================================================================
# SAVE MODEL AND ARTIFACTS
# =============================================================================
print("  Saving model and artifacts...")

os.makedirs('outputs_trajectory', exist_ok=True)

joblib.dump(model, 'outputs_trajectory/trajectory_model.pkl')
joblib.dump(scaler, 'outputs_trajectory/feature_scaler.pkl')

with open('outputs_trajectory/feature_names.txt', 'w') as f:
    for feat in feature_cols:
        f.write(f"{feat}\n")

metadata = {
    'model_type': 'RandomForestRegressor',
    'prediction_horizon_seconds': PREDICTION_HORIZON,
    'neighbor_radius_meters': NEIGHBOR_RADIUS,
    'n_features': len(feature_cols),
    'features': feature_cols,
    'n_estimators': 200,
    'max_depth': 20,
    'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
    'num_vessels': NUM_VESSELS,
    'num_samples': len(samples_df),
    'test_metrics': {
        'rmse_meters': float(test_metrics['rmse_total']),
        'mae_meters': float(test_metrics['mae_total']),
        'median_error_meters': float(test_metrics['median_error']),
        'p95_error_meters': float(test_metrics['p95_error']),
        'r2_north': float(test_metrics['r2_north']),
        'r2_east': float(test_metrics['r2_east'])
    },
    'baseline_comparison': {
        'kinematic_rmse': float(kinematic_rmse),
        'model_rmse': float(test_metrics['rmse_total']),
        'improvement_percent': float(improvement)
    },
    'feature_category_importance': {
        'own_vessel': float(own_importance),
        'historical': float(history_importance),
        'nearest_neighbor': float(nearest_importance),
        'neighborhood': float(neighborhood_importance),
        'temporal': float(temporal_importance),
        'total_situational': float(situational_importance)
    }
}

with open('outputs_trajectory/model_metadata.json', 'w') as f:
    json.dump(metadata, f, indent=2)

# Save test predictions for visualization
test_results = pd.DataFrame({
    'actual_delta_north': y_test['target_delta_north'].values,
    'actual_delta_east': y_test['target_delta_east'].values,
    'pred_delta_north': y_test_pred[:, 0],
    'pred_delta_east': y_test_pred[:, 1],
    'kinematic_delta_north': kinematic_pred_north,
    'kinematic_delta_east': kinematic_pred_east,
    'error_model': test_metrics['euclidean_errors'],
    'error_kinematic': kinematic_euclidean_errors
})
test_results.to_csv('outputs_trajectory/test_predictions.csv', index=False)

print("Saved model and artifacts to outputs_trajectory/")
print()

# =============================================================================
# VISUALIZATIONS
# =============================================================================
print(" 14: Creating visualizations...")

os.makedirs('outputs_trajectory/plots', exist_ok=True)

# 1. Feature Importance
plt.figure(figsize=(12, 8))
top_feat = importance_df.head(20)
colors = []
for f in top_feat['feature']:
    if f in own_features:
        colors.append('steelblue')
    elif f in nearest_features:
        colors.append('coral')
    elif f in neighborhood_features:
        colors.append('orange')
    elif f in history_features:
        colors.append('green')
    else:
        colors.append('gray')

plt.barh(range(len(top_feat)), top_feat['importance'], color=colors)
plt.yticks(range(len(top_feat)), top_feat['feature'])
plt.xlabel('Importance')
plt.title('Feature Importance for Trajectory Prediction\n(Blue=Own, Coral=Nearest, Orange=Neighborhood, Green=History)')
plt.gca().invert_yaxis()
plt.tight_layout()
plt.savefig('outputs_trajectory/plots/feature_importance.png', dpi=300, bbox_inches='tight')
plt.close()

# 2. Error Distribution Comparison
fig, axes = plt.subplots(1, 2, figsize=(14, 5))

# Histogram
axes[0].hist(test_metrics['euclidean_errors'], bins=50, alpha=0.7, label=f'Intent-Aware Model (RMSE={test_metrics["rmse_total"]:.0f}m)', color='steelblue')
axes[0].hist(kinematic_euclidean_errors, bins=50, alpha=0.7, label=f'Kinematic Baseline (RMSE={kinematic_rmse:.0f}m)', color='coral')
axes[0].set_xlabel('Position Error (meters)')
axes[0].set_ylabel('Frequency')
axes[0].set_title('Distribution of Prediction Errors')
axes[0].legend()
axes[0].set_xlim([0, np.percentile(kinematic_euclidean_errors, 99)])

# CDF
sorted_model = np.sort(test_metrics['euclidean_errors'])
sorted_kinematic = np.sort(kinematic_euclidean_errors)
cdf_model = np.arange(1, len(sorted_model) + 1) / len(sorted_model)
cdf_kinematic = np.arange(1, len(sorted_kinematic) + 1) / len(sorted_kinematic)

axes[1].plot(sorted_model, cdf_model, label='Intent-Aware Model', color='steelblue', linewidth=2)
axes[1].plot(sorted_kinematic, cdf_kinematic, label='Kinematic Baseline', color='coral', linewidth=2)
axes[1].axhline(y=0.5, color='gray', linestyle='--', alpha=0.5)
axes[1].axhline(y=0.95, color='gray', linestyle='--', alpha=0.5)
axes[1].set_xlabel('Position Error (meters)')
axes[1].set_ylabel('Cumulative Probability')
axes[1].set_title('Cumulative Distribution of Errors')
axes[1].legend()
axes[1].set_xlim([0, np.percentile(kinematic_euclidean_errors, 99)])
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs_trajectory/plots/error_comparison.png', dpi=300, bbox_inches='tight')
plt.close()

# 3. Predicted vs Actual Displacement
fig, axes = plt.subplots(1, 2, figsize=(14, 6))

# North component
axes[0].scatter(y_test['target_delta_north'], y_test_pred[:, 0], alpha=0.3, s=5, c='steelblue')
max_val = max(abs(y_test['target_delta_north']).max(), abs(y_test_pred[:, 0]).max())
axes[0].plot([-max_val, max_val], [-max_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
axes[0].set_xlabel('Actual Delta North (m)')
axes[0].set_ylabel('Predicted Delta North (m)')
axes[0].set_title(f'North Displacement (R²={test_metrics["r2_north"]:.3f})')
axes[0].legend()
axes[0].grid(True, alpha=0.3)

# East component
axes[1].scatter(y_test['target_delta_east'], y_test_pred[:, 1], alpha=0.3, s=5, c='coral')
max_val = max(abs(y_test['target_delta_east']).max(), abs(y_test_pred[:, 1]).max())
axes[1].plot([-max_val, max_val], [-max_val, max_val], 'r--', linewidth=2, label='Perfect prediction')
axes[1].set_xlabel('Actual Delta East (m)')
axes[1].set_ylabel('Predicted Delta East (m)')
axes[1].set_title(f'East Displacement (R²={test_metrics["r2_east"]:.3f})')
axes[1].legend()
axes[1].grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('outputs_trajectory/plots/predicted_vs_actual.png', dpi=300, bbox_inches='tight')
plt.close()

# 4. Sample Trajectory Visualizations
print("  Generating sample trajectory plots...")

# Get a few sample trajectories to visualize
test_indices = X_test.index[:100]  # First 100 test samples

fig, axes = plt.subplots(2, 3, figsize=(15, 10))
axes = axes.flatten()

for idx, ax in enumerate(axes):
    if idx >= len(test_indices):
        break
    
    sample_idx = test_indices[idx]
    
    # Current position (origin for this plot)
    current_north = samples_df.loc[sample_idx, 'own_north']
    current_east = samples_df.loc[sample_idx, 'own_east']
    
    # Actual future position
    actual_delta_north = samples_df.loc[sample_idx, 'target_delta_north']
    actual_delta_east = samples_df.loc[sample_idx, 'target_delta_east']
    
    # Predicted future position (from test set)
    pred_idx = list(X_test.index).index(sample_idx)
    pred_delta_north = y_test_pred[pred_idx, 0]
    pred_delta_east = y_test_pred[pred_idx, 1]
    
    # Kinematic prediction
    kin_delta_north = kinematic_pred_north[pred_idx]
    kin_delta_east = kinematic_pred_east[pred_idx]
    
    # Plot
    ax.plot(0, 0, 'ko', markersize=10, label='Current')
    ax.plot(actual_delta_east, actual_delta_north, 'g^', markersize=12, label='Actual')
    ax.plot(pred_delta_east, pred_delta_north, 'bs', markersize=10, label='Model Pred')
    ax.plot(kin_delta_east, kin_delta_north, 'rx', markersize=10, label='Kinematic')
    
    # Draw arrows
    ax.annotate('', xy=(actual_delta_east, actual_delta_north), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='green', lw=2))
    ax.annotate('', xy=(pred_delta_east, pred_delta_north), xytext=(0, 0),
                arrowprops=dict(arrowstyle='->', color='blue', lw=1.5, ls='--'))
    
    # Calculate errors
    model_error = np.sqrt((actual_delta_north - pred_delta_north)**2 + (actual_delta_east - pred_delta_east)**2)
    kin_error = np.sqrt((actual_delta_north - kin_delta_north)**2 + (actual_delta_east - kin_delta_east)**2)
    
    ax.set_title(f'Sample {idx+1}\nModel err: {model_error:.0f}m, Kin err: {kin_error:.0f}m')
    ax.set_xlabel('East (m)')
    ax.set_ylabel('North (m)')
    ax.grid(True, alpha=0.3)
    ax.axis('equal')
    if idx == 0:
        ax.legend(fontsize=8)

plt.suptitle(f'Sample Trajectory Predictions ({PREDICTION_HORIZON//60} min horizon)', fontsize=14)
plt.tight_layout()
plt.savefig('outputs_trajectory/plots/sample_trajectories.png', dpi=300, bbox_inches='tight')
plt.close()

# 5. Feature Category Importance Pie Chart
plt.figure(figsize=(8, 8))
categories = ['Own Vessel\nState', 'Historical\nBehavior', 'Nearest\nNeighbor', 'Neighborhood\nAggregated', 'Temporal']
importances = [own_importance, history_importance, nearest_importance, neighborhood_importance, temporal_importance]
colors = ['steelblue', 'green', 'coral', 'orange', 'gray']
explode = (0, 0, 0.05, 0.05, 0)  # Emphasize situational awareness

plt.pie(importances, explode=explode, labels=categories, colors=colors, autopct='%1.1f%%',
        shadow=True, startangle=90)
plt.title(f'Feature Category Importance\n(Situational Awareness: {situational_importance*100:.1f}%)')
plt.tight_layout()
plt.savefig('outputs_trajectory/plots/category_importance_pie.png', dpi=300, bbox_inches='tight')
plt.close()

print(" Saved all visualizations")
print()

# =============================================================================
# FINAL SUMMARY
# =============================================================================
print("=" * 70)
print("TRAINING COMPLETE!")
print("=" * 70)
print()
print(f"Model: Intent-Aware Trajectory Prediction")
print(f"Prediction horizon: {PREDICTION_HORIZON} seconds ({PREDICTION_HORIZON//60} minutes)")
print()
print(f"RESULTS:")
print(f"  Test RMSE:    {test_metrics['rmse_total']:.1f} meters")
print(f"  Test MAE:     {test_metrics['mae_total']:.1f} meters")
print(f"  Median Error: {test_metrics['median_error']:.1f} meters")
print(f"  95th %ile:    {test_metrics['p95_error']:.1f} meters")
print()
print(f"COMPARISON WITH KINEMATIC BASELINE:")
print(f"  Kinematic RMSE: {kinematic_rmse:.1f} meters")
print(f"  Model RMSE:     {test_metrics['rmse_total']:.1f} meters")
print(f"  Improvement:    {improvement:.1f}%")
print()

print(f"  Neighbor features contribute {situational_importance*100:.1f}% of model importance")
print()
print(f"OUTPUT FILES:")
print(f"  outputs_trajectory/trajectory_model.pkl")
print(f"  outputs_trajectory/feature_scaler.pkl")
print(f"  outputs_trajectory/model_metadata.json")
print(f"  outputs_trajectory/test_predictions.csv")
print(f"  outputs_trajectory/plots/*.png")