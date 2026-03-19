import pandas as pd

PROCESSED_PATH = "data/processed/user_behavior_clean.csv"


def load_clean_data():
    df = pd.read_csv(PROCESSED_PATH, parse_dates=['timestamp'])
    return df


def top_active_users(df, top_n=10):
    result = (
        df.groupby('user_id')
        .agg(
            total_sessions=('session_id', 'count'),
            total_duration=('session_duration_mins', 'sum'),
            avg_duration=('session_duration_mins', 'mean'),
            total_pages=('pages_visited', 'sum')
        )
        .sort_values('total_sessions', ascending=False)
        .head(top_n)
        .round(2)
    )
    return result


def hourly_engagement(df):
    result = (
        df.groupby('hour')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean')
        )
        .round(2)
    )
    return result


def feature_popularity(df):
    result = (
        df.groupby('feature_used')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean'),
            avg_pages=('pages_visited', 'mean')
        )
        .sort_values('total_sessions', ascending=False)
        .round(2)
    )
    return result


def device_breakdown(df):
    result = (
        df.groupby('device_type')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean'),
            avg_pages=('pages_visited', 'mean')
        )
        .sort_values('total_sessions', ascending=False)
        .round(2)
    )
    return result


def premium_vs_free(df):
    result = (
        df.groupby('is_premium')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean'),
            avg_pages=('pages_visited', 'mean')
        )
        .round(2)
    )
    result.index = result.index.map({True: 'Premium', False: 'Free'})
    return result


def city_engagement(df):
    result = (
        df.groupby('location')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean')
        )
        .sort_values('total_sessions', ascending=False)
        .round(2)
    )
    return result


def day_of_week_pattern(df):
    order = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    result = (
        df.groupby('day_of_week')
        .agg(
            total_sessions=('session_id', 'count'),
            avg_duration=('session_duration_mins', 'mean')
        )
        .reindex(order)
        .round(2)
    )
    return result


def run_analysis():
    print("Loading clean data...")
    df = load_clean_data()
    print(f"Rows loaded: {len(df):,}\n")

    print("=" * 50)
    print("TOP 10 ACTIVE USERS")
    print("=" * 50)
    print(top_active_users(df))

    print("\n" + "=" * 50)
    print("HOURLY ENGAGEMENT")
    print("=" * 50)
    print(hourly_engagement(df))

    print("\n" + "=" * 50)
    print("FEATURE POPULARITY")
    print("=" * 50)
    print(feature_popularity(df))

    print("\n" + "=" * 50)
    print("DEVICE BREAKDOWN")
    print("=" * 50)
    print(device_breakdown(df))

    print("\n" + "=" * 50)
    print("PREMIUM VS FREE USERS")
    print("=" * 50)
    print(premium_vs_free(df))

    print("\n" + "=" * 50)
    print("CITY-WISE ENGAGEMENT")
    print("=" * 50)
    print(city_engagement(df))

    print("\n" + "=" * 50)
    print("DAY OF WEEK PATTERN")
    print("=" * 50)
    print(day_of_week_pattern(df))


if __name__ == "__main__":
    run_analysis()