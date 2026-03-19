import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import os

import sys, os
sys.path.insert(0, os.path.join(os.path.dirname(__file__)))

from analysis import (
    load_clean_data, top_active_users, hourly_engagement,
    feature_popularity, device_breakdown, premium_vs_free,
    city_engagement, day_of_week_pattern
)

PLOTS_DIR = "outputs/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)

sns.set_theme(style="darkgrid", palette="muted")
plt.rcParams['figure.dpi'] = 150
plt.rcParams['font.size'] = 11


def save(filename):
    path = os.path.join(PLOTS_DIR, filename)
    plt.savefig(path, bbox_inches='tight')
    plt.close()
    print(f"Saved: {path}")


def plot_top_users(df):
    data = top_active_users(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=data['total_sessions'], y=data.index, ax=ax, hue=data.index, palette='Blues_d', legend=False)
    ax.set_title('Top 10 Most Active Users', fontsize=14, fontweight='bold')
    ax.set_xlabel('Total Sessions')
    ax.set_ylabel('User ID')
    save("01_top_active_users.png")


def plot_hourly_engagement(df):
    data = hourly_engagement(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    axes[0].plot(data.index, data['total_sessions'], marker='o', color='steelblue', linewidth=2)
    axes[0].set_title('Sessions by Hour of Day', fontweight='bold')
    axes[0].set_xlabel('Hour')
    axes[0].set_ylabel('Total Sessions')
    axes[0].set_xticks(range(0, 24))

    axes[1].plot(data.index, data['avg_duration'], marker='o', color='coral', linewidth=2)
    axes[1].set_title('Avg Session Duration by Hour', fontweight='bold')
    axes[1].set_xlabel('Hour')
    axes[1].set_ylabel('Avg Duration (mins)')
    axes[1].set_xticks(range(0, 24))

    plt.suptitle('Hourly Engagement Pattern', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save("02_hourly_engagement.png")


def plot_feature_popularity(df):
    data = feature_popularity(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(x=data['total_sessions'], y=data.index, ax=axes[0], hue=data.index, palette='viridis', legend=False)
    axes[0].set_title('Feature Usage (Sessions)', fontweight='bold')
    axes[0].set_xlabel('Total Sessions')
    axes[0].set_ylabel('Feature')

    sns.barplot(x=data['avg_duration'], y=data.index, ax=axes[1], hue=data.index, palette='magma', legend=False)
    axes[1].set_title('Avg Session Duration per Feature', fontweight='bold')
    axes[1].set_xlabel('Avg Duration (mins)')
    axes[1].set_ylabel('')

    plt.suptitle('Feature Popularity Analysis', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save("03_feature_popularity.png")


def plot_device_breakdown(df):
    data = device_breakdown(df)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].pie(
        data['total_sessions'],
        labels=data.index,
        autopct='%1.1f%%',
        colors=sns.color_palette('pastel'),
        startangle=140
    )
    axes[0].set_title('Sessions by Device Type', fontweight='bold')

    sns.barplot(x=data.index, y=data['avg_duration'], ax=axes[1], hue=data.index, palette='Set2', legend=False)
    axes[1].set_title('Avg Duration by Device', fontweight='bold')
    axes[1].set_xlabel('Device Type')
    axes[1].set_ylabel('Avg Duration (mins)')

    plt.suptitle('Device Breakdown', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save("04_device_breakdown.png")


def plot_premium_vs_free(df):
    data = premium_vs_free(df)
    metrics = ['avg_duration', 'avg_pages']
    labels = ['Avg Duration (mins)', 'Avg Pages Visited']

    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    colors = ['#4C72B0', '#DD8452']

    for i, (metric, label) in enumerate(zip(metrics, labels)):
        axes[i].bar(data.index, data[metric], color=colors)
        axes[i].set_title(f'{label} — Free vs Premium', fontweight='bold')
        axes[i].set_ylabel(label)
        axes[i].set_xlabel('User Type')
        for j, v in enumerate(data[metric]):
            axes[i].text(j, v + 0.05, str(v), ha='center', fontweight='bold')

    plt.suptitle('Premium vs Free User Behavior', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save("05_premium_vs_free.png")


def plot_city_engagement(df):
    data = city_engagement(df)
    fig, ax = plt.subplots(figsize=(10, 6))
    sns.barplot(x=data['total_sessions'], y=data.index, ax=ax, hue=data.index, palette='coolwarm', legend=False)
    ax.set_title('City-wise Session Volume', fontsize=14, fontweight='bold')
    ax.set_xlabel('Total Sessions')
    ax.set_ylabel('City')
    save("06_city_engagement.png")


def plot_day_of_week(df):
    data = day_of_week_pattern(df)
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    sns.barplot(x=data.index, y=data['total_sessions'], ax=axes[0], hue=data.index, palette='Blues_d', legend=False)
    axes[0].set_title('Sessions by Day of Week', fontweight='bold')
    axes[0].set_xlabel('Day')
    axes[0].set_ylabel('Total Sessions')
    axes[0].tick_params(axis='x', rotation=30)


    sns.barplot(x=data.index, y=data['avg_duration'], ax=axes[1], hue=data.index, palette='Oranges_d', legend=False)
    axes[1].set_title('Avg Duration by Day of Week', fontweight='bold')
    axes[1].set_xlabel('Day')
    axes[1].set_ylabel('Avg Duration (mins)')
    axes[1].tick_params(axis='x', rotation=30)

    plt.suptitle('Day of Week Engagement Pattern', fontsize=13, fontweight='bold')
    plt.tight_layout()
    save("07_day_of_week.png")


def run_all_plots(df):
    print("Generating all plots...\n")
    plot_top_users(df)
    plot_hourly_engagement(df)
    plot_feature_popularity(df)
    plot_device_breakdown(df)
    plot_premium_vs_free(df)
    plot_city_engagement(df)
    plot_day_of_week(df)
    print("\nAll plots saved to outputs/plots/")


if __name__ == "__main__":
    df = load_clean_data()
    run_all_plots(df)