"""
========================================================
  Netflix Data: Cleaning, Analysis and Visualization
  Internship Project | Data Analyst & Data Scientist
========================================================
Tools: Python, ML, SQL, Excel, Tableau
Domain: Data Analyst & Data Scientist
Difficulty: Intermediate
"""

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os
import warnings

warnings.filterwarnings('ignore')
plt.style.use('seaborn-v0_8-whitegrid')
os.makedirs('charts', exist_ok=True)

# ===========================================
# STEP 1: LOAD DATASET
# ===========================================
print("=" * 55)
print("STEP 1: Loading Netflix Dataset")
print("=" * 55)

data = pd.read_csv('netflix_data.csv')
print(f"Shape: {data.shape}")
print(data.head())
print("\nData Types:")
print(data.dtypes)

# ===========================================
# STEP 2: DATA CLEANING
# ===========================================
print("\n" + "=" * 55)
print("STEP 2: Data Cleaning")
print("=" * 55)

# Check missing values
print("\nMissing Values:")
print(data.isnull().sum())

# Remove duplicates
before = len(data)
data = data.drop_duplicates()
print(f"\nDuplicates removed: {before - len(data)}")

# Convert date_added to datetime
data['date_added'] = pd.to_datetime(data['date_added'])

# Extract temporal features
data['year']  = data['date_added'].dt.year
data['month'] = data['date_added'].dt.month
data['day']   = data['date_added'].dt.day

print("\nCleaned dataset info:")
print(data.info())

# ===========================================
# STEP 3: EXPLORATORY DATA ANALYSIS (EDA)
# ===========================================
print("\n" + "=" * 55)
print("STEP 3: Exploratory Data Analysis")
print("=" * 55)

# --- 3.1 Content Type Distribution ---
freq = data['type'].value_counts()
print("\nContent Type Distribution:")
print(freq)

fig, axes = plt.subplots(1, 2, figsize=(12, 5))
sns.countplot(data=data, x='type', palette=['#E50914','#FF8C00'], ax=axes[0])
axes[0].set_title('Content Count by Type', fontsize=14, fontweight='bold')
axes[0].set_xlabel('Type'); axes[0].set_ylabel('Count')
for p in axes[0].patches:
    axes[0].annotate(f'{int(p.get_height()):,}',
                     (p.get_x() + p.get_width()/2, p.get_height() + 30),
                     ha='center', fontsize=12, fontweight='bold')
axes[1].pie(freq.values, labels=freq.index, autopct='%1.0f%%',
            colors=['#E50914','#FF8C00'], startangle=90,
            wedgeprops=dict(width=0.6, edgecolor='white', linewidth=3),
            textprops={'fontsize': 14, 'fontweight': 'bold'})
axes[1].set_title('Content Distribution', fontsize=14, fontweight='bold')
plt.suptitle('Total Content on Netflix', fontsize=16, fontweight='bold')
plt.tight_layout()
plt.savefig('charts/01_content_distribution.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.2 Ratings ---
ratings = data['rating'].value_counts().reset_index().sort_values('count', ascending=False)
print("\nRating Counts:")
print(ratings)

fig, ax = plt.subplots(figsize=(12, 6))
ax.bar(ratings['rating'], ratings['count'], color='#E50914', alpha=0.85, edgecolor='white')
ax.set_title('Rating Frequency on Netflix', fontsize=16, fontweight='bold')
ax.set_xlabel('Rating'); ax.set_ylabel('Frequency')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('charts/02_ratings.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.3 Top 10 Countries ---
top10 = data['country'].value_counts().reset_index().head(10)
print("\nTop 10 Countries:")
print(top10)

fig, ax = plt.subplots(figsize=(12, 6))
bar_colors = ['#E50914', '#B20710', '#B20710'] + ['#FF6B6B'] * 7
ax.bar(top10['country'], top10['count'], color=bar_colors, edgecolor='white')
ax.set_title('Top 10 Countries with Most Content on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Country'); ax.set_ylabel('Number of Titles')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('charts/03_top10_countries.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.4 Monthly Releases ---
monthly_movie = data[data['type'] == 'Movie']['month'].value_counts().sort_index()
monthly_tv    = data[data['type'] == 'TV Show']['month'].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(monthly_movie.index, monthly_movie.values, marker='o', label='Movies', color='#E50914', lw=2.5)
ax.plot(monthly_tv.index, monthly_tv.values, marker='s', label='TV Shows', color='#FF8C00', lw=2.5)
ax.set_title('Monthly Releases of Movies and TV Shows on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Month'); ax.set_ylabel('Number of Releases')
ax.set_xticks(range(1, 13))
ax.set_xticklabels(['Jan','Feb','Mar','Apr','May','Jun','Jul','Aug','Sep','Oct','Nov','Dec'])
ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('charts/04_monthly_releases.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.5 Yearly Releases ---
yearly_movie = data[data['type'] == 'Movie']['year'].value_counts().sort_index()
yearly_tv    = data[data['type'] == 'TV Show']['year'].value_counts().sort_index()

fig, ax = plt.subplots(figsize=(12, 6))
ax.plot(yearly_movie.index, yearly_movie.values, marker='o', label='Movies', color='#E50914', lw=2.5)
ax.plot(yearly_tv.index, yearly_tv.values, marker='s', label='TV Shows', color='#FF8C00', lw=2.5)
ax.set_title('Yearly Releases of Movies and TV Shows on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Year'); ax.set_ylabel('Number of Releases')
ax.legend(fontsize=12); ax.grid(True, alpha=0.3)
plt.tight_layout()
plt.savefig('charts/05_yearly_releases.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.6 Movie Genres ---
pop_movie = data[data['type'] == 'Movie']['listed_in'].value_counts().head(8)
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(pop_movie.index, pop_movie.values, color='#E50914', alpha=0.85)
ax.set_title('Top Movie Genres on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Count'); ax.invert_yaxis()
plt.tight_layout()
plt.savefig('charts/06_movie_genres.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.7 TV Show Genres ---
pop_tv = data[data['type'] == 'TV Show']['listed_in'].value_counts().head(8)
fig, ax = plt.subplots(figsize=(12, 6))
ax.barh(pop_tv.index, pop_tv.values, color='#FF8C00', alpha=0.85)
ax.set_title('Top TV Show Genres on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Count'); ax.invert_yaxis()
plt.tight_layout()
plt.savefig('charts/07_tv_genres.png', dpi=150, bbox_inches='tight')
plt.close()

# --- 3.8 Top Directors ---
top_dirs = data['director'].value_counts().reset_index().sort_values('count', ascending=False)[1:15]
fig, ax = plt.subplots(figsize=(12, 7))
ax.bar(top_dirs['director'], top_dirs['count'], color='#E50914', alpha=0.85, edgecolor='white')
ax.set_title('Top 14 Directors on Netflix', fontsize=15, fontweight='bold')
ax.set_xlabel('Director'); ax.set_ylabel('Number of Titles')
ax.tick_params(axis='x', rotation=45)
plt.tight_layout()
plt.savefig('charts/08_top_directors.png', dpi=150, bbox_inches='tight')
plt.close()

# ===========================================
# STEP 4: DESCRIBE STATISTICS
# ===========================================
print("\n" + "=" * 55)
print("STEP 4: Descriptive Statistics")
print("=" * 55)
print(data.describe())

# ===========================================
# STEP 5: KEY INSIGHTS
# ===========================================
print("\n" + "=" * 55)
print("STEP 5: Key Insights Summary")
print("=" * 55)
print(f"Total titles:        {len(data):,}")
print(f"Movies:              {(data['type']=='Movie').sum():,} ({(data['type']=='Movie').mean():.0%})")
print(f"TV Shows:            {(data['type']=='TV Show').sum():,} ({(data['type']=='TV Show').mean():.0%})")
print(f"Most common rating:  {data['rating'].mode()[0]}")
print(f"Top country:         {data['country'].mode()[0]}")
print(f"Peak year added:     {data['year'].value_counts().index[0]}")
print(f"Total countries:     {data['country'].nunique()}")
print(f"Total directors:     {data['director'].nunique()}")
print("\nAll charts saved to /charts/ folder!")
print("Project complete.")
