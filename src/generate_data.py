import pandas as pd
import numpy as np
from faker import Faker
import random
import os

fake = Faker()
np.random.seed(42)
random.seed(42)

NUM_RECORDS = 100_000

DEVICE_TYPES = ['mobile', 'tablet', 'desktop']
DEVICE_WEIGHTS = [0.65, 0.10, 0.25]

FEATURES = ['home_feed', 'search', 'profile', 'notifications',
            'messages', 'settings', 'explore', 'checkout']
FEATURE_WEIGHTS = [0.30, 0.20, 0.15, 0.12, 0.10, 0.05, 0.05, 0.03]

AGE_GROUPS = ['18-24', '25-34', '35-44', '45+']
AGE_WEIGHTS = [0.30, 0.35, 0.20, 0.15]

CITIES = [
    'Mumbai', 'Delhi', 'Bengaluru', 'Hyderabad', 'Chennai',
    'Pune', 'Kolkata', 'Ahmedabad', 'Jaipur', 'Surat'
]

def generate_timestamp():
    return fake.date_time_between(start_date='-1y', end_date='now')

def generate_session_duration(feature, is_premium):
    base = {
        'home_feed': 8, 'explore': 10, 'search': 5,
        'messages': 12, 'profile': 3, 'notifications': 2,
        'settings': 1, 'checkout': 6
    }
    mean = base.get(feature, 5)
    if is_premium:
        mean *= 1.4
    duration = np.random.exponential(scale=mean)
    return round(min(max(duration, 0.5), 120), 2)

def generate_pages_visited(duration):
    pages = int(duration / 2) + np.random.randint(1, 5)
    return min(pages, 50)

print("Generating dataset...")

data = {
    'user_id':              [f"U{str(uid).zfill(6)}" for uid in np.random.randint(100000, 999999, size=NUM_RECORDS)],
    'session_id':           [f"S{fake.uuid4()[:8].upper()}" for _ in range(NUM_RECORDS)],
    'timestamp':            [generate_timestamp() for _ in range(NUM_RECORDS)],
    'device_type':          random.choices(DEVICE_TYPES, weights=DEVICE_WEIGHTS, k=NUM_RECORDS),
    'location':             random.choices(CITIES, k=NUM_RECORDS),
    'feature_used':         random.choices(FEATURES, weights=FEATURE_WEIGHTS, k=NUM_RECORDS),
    'age_group':            random.choices(AGE_GROUPS, weights=AGE_WEIGHTS, k=NUM_RECORDS),
    'is_premium':           np.random.choice([True, False], size=NUM_RECORDS, p=[0.25, 0.75]),
}

df = pd.DataFrame(data)

df['session_duration_mins'] = df.apply(
    lambda row: generate_session_duration(row['feature_used'], row['is_premium']), axis=1
)
df['pages_visited'] = df['session_duration_mins'].apply(generate_pages_visited)

df = df.sort_values('timestamp').reset_index(drop=True)

os.makedirs('data/raw', exist_ok=True)
output_path = 'data/raw/user_behavior.csv'
df.to_csv(output_path, index=False)

print(f"Dataset saved to {output_path}")
print(f"Shape: {df.shape}")
print(f"\nSample:\n{df.head(3)}")
print(f"\nData Types:\n{df.dtypes}")