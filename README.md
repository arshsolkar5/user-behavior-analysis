# User Behavior & Engagement Analysis

A end-to-end data analysis pipeline built in Python that simulates and analyses
user engagement data for a digital platform — covering 100,000 sessions across
devices, features, cities, and time patterns.

---

## What This Project Does

- Generates a realistic 100K-row dataset using Faker and NumPy
- Cleans and preprocesses raw data (outlier removal, type casting, feature engineering)
- Analyses user behavior across 7 dimensions
- Produces publication-ready visualizations
- Runs the full pipeline with a single command

---

## Key Insights (Sample Run)

| Metric | Value |
|---|---|
| Total Sessions | 99,000 |
| Premium Users | 24.8% |
| Avg Session Duration | 6.2 mins |
| Most Used Feature | home_feed |
| Dominant Device | Mobile (65%) |
| Peak Engagement Hour | 16:00 |
| Busiest Day | Thursday |

---

## Project Structure
```
user_behavior_analysis/
│
├── data/
│   ├── raw/                  # Original generated dataset
│   └── processed/            # Cleaned data
│
├── src/
│   ├── generate_data.py      # Dataset generation
│   ├── data_loader.py        # Cleaning & preprocessing pipeline
│   ├── analysis.py           # All analysis functions
│   └── visualize.py          # Chart generation
│
├── outputs/
│   └── plots/                # All saved visualizations (7 charts)
│
├── main.py                   # Single entry point — runs full pipeline
├── requirements.txt          # All dependencies
└── README.md
```

---

## Visualizations Generated

| # | Chart | Description |
|---|---|---|
| 01 | Top Active Users | Bar chart of top 10 users by session count |
| 02 | Hourly Engagement | Line chart of sessions and duration by hour |
| 03 | Feature Popularity | Usage count and avg duration per feature |
| 04 | Device Breakdown | Pie + bar chart by device type |
| 05 | Premium vs Free | Side-by-side behavior comparison |
| 06 | City Engagement | Session volume by city |
| 07 | Day of Week Pattern | Sessions and duration by weekday |

---

## Setup & Run

### 1. Clone the repo
```bash
git clone https://github.com/arshsolkar5/user-behavior-analysis.git
cd user-behavior-analysis
```

### 2. Create and activate virtual environment
```bash
python3 -m venv venv
source venv/bin/activate
```

### 3. Install dependencies
```bash
pip install -r requirements.txt
```

### 4. Run the full pipeline
```bash
python3 main.py
```

That's it. One command generates the data, cleans it, analyses it, and saves all charts.

---

## Tech Stack

- Python 3.14
- Pandas — data manipulation
- NumPy — numerical operations
- Matplotlib & Seaborn — visualizations
- Faker — realistic data generation

---

## Author

Arsh — Engineering Student