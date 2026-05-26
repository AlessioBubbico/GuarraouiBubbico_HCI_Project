# Utility functions for Chapter 3 analysis
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


COUNTRY_MAPPING = {
    'USA': 'United States',
    'US': 'United States',
    'United States of America': 'United States',
    'UK': 'United Kingdom',
    'South Korea': 'South Korea',
    'North Korea': 'North Korea'
}
# ==========================================
# 1. GEOGRAPHIC DISTRIBUTION FUNCTIONS
# ==========================================

def prepare_location_data(people_df):
    """
        Extracts countries from the 'location' column and counts users per country.

        Parameters:
        - people_df (pd.DataFrame): DataFrame containing a `location` column with values
            like "City, Country" or similar.

        Returns:
        - pd.DataFrame: DataFrame with columns `country` and `people_count`.
    """
    
    locations_clean = (
        people_df.dropna(subset=['location'])
        .assign(country=people_df['location'].str.split(',').str[-1].str.strip())
    )
    
    country_counts = locations_clean.groupby('country').size().reset_index(name='people_count')
    return country_counts


def normalize_country_names(country_counts_df):
    """
        Normalizes country names to match Plotly's standard geographical nomenclature.
        Applies a standard mapping dictionary to fix alternative or abbreviated names.

        Parameters:
        - country_counts_df (pd.DataFrame): DataFrame with columns `country` and `people_count`.

        Returns:
        - pd.DataFrame: Aggregated DataFrame with normalized `country` names and summed
            `people_count`.
    """
    country_mapping = COUNTRY_MAPPING
    
    df = country_counts_df.copy()
    df['country'] = df['country'].replace(country_mapping)
    
    df = df.groupby('country', as_index=False).agg({'people_count': 'sum'})
    
    return df
        
    
def make_country_bar_chart(country_counts_df):
    """
    Creates a horizontal bar chart showing the distribution of users per country.
    Shows ALL countries, dynamically adjusting height, and explicitly shows the total count.

    Parameters:
    - country_counts_df (pd.DataFrame): DataFrame with columns `country` and `people_count`.

    Returns:
    - plotly.graph_objects.Figure: Horizontal bar chart Figure.
    """
    
    total_countries = len(country_counts_df)
    
    all_countries = country_counts_df.sort_values('people_count', ascending=True)
    dynamic_height = max(600, total_countries * 20)
    
    fig = go.Figure(data=[
        go.Bar(
            y=all_countries['country'],
            x=all_countries['people_count'],
            orientation='h',
            marker=dict(
                color=all_countries['people_count'],
                colorscale='Turbo',
                showscale=True,
                colorbar=dict(title="Number of Users")
            ),
            text=all_countries['people_count'],
            textposition='auto',
            hovertemplate='<b>%{y}</b><br>Users: %{x}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        
        title=dict(
            text=f"Geographic Distribution of Users<br><sup>Total unique countries represented: <b>{total_countries}</b></sup>",
            font=dict(size=16)
        ),
        xaxis_title="Number of Users",
        yaxis_title="Country",
        height=dynamic_height,
        template="plotly_white",
        font=dict(size=10),
        margin=dict(l=150, t=80) 
    )
    return fig

def make_heatmap(map_data_df):
    """
    Creates an interactive geographical choropleth map.
    Uses a manual LOGARITHMIC color scale for compatibility across all Plotly versions.

    Parameters:
    - map_data_df (pd.DataFrame): DataFrame with columns `country` and `people_count`.

    Returns:
    - plotly.graph_objs._figure.Figure: Choropleth map Figure.
    """
   
    df_for_map = map_data_df[map_data_df['people_count'] > 0].copy()

    df_for_map['log_people'] = np.log10(df_for_map['people_count'])

    fig = px.choropleth(
        df_for_map,
        locations='country',
        locationmode='country names',
        color='log_people',  
        hover_name='country',
        hover_data={'log_people': False, 'people_count': True}, 
        color_continuous_scale='Spectral_r',     
        title='Global Distribution of Anime Community Members'
    )
    
    fig.update_layout(
        geo=dict(showframe=False, showcoastlines=True, projection_type='equirectangular'),
        margin=dict(l=0, r=0, t=50, b=0),
        coloraxis_colorbar=dict(
            title="Number of Users",
            tickvals=[0, 1, 2, 3, 4, 5], 
            ticktext=['1', '10', '100', '1k', '10k', '100k+'], 
        )
    )
    
    return fig 

def make_animated_heatmap(profiles_df):
    """
    Create an animated choropleth map showing how the anime community
    spread over time. The map is colored by the cumulative number of
    registered users per country, following the timeline in the `joined` column.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing at least `joined` and
      `location` columns. `joined` should be parseable as a datetime.

    Returns:
    - plotly.graph_objs._figure.Figure: Animated choropleth Figure keyed by year.
    """

    df = profiles_df.dropna(subset=['joined', 'location']).copy()
    
    df['year'] = pd.to_datetime(df['joined'], errors='coerce').dt.year
    df['country'] = df['location'].str.split(',').str[-1].str.strip()
    df['country'] = df['country'].replace(COUNTRY_MAPPING)
    
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)

    start_year = df['year'].min()
    end_year = df['year'].max()
    all_years = range(start_year, end_year + 1)
    all_countries = df['country'].unique()
    
    
    idx = pd.MultiIndex.from_product([all_countries, all_years], names=['country', 'year'])
    
    df_counts = df.groupby(['country', 'year']).size().reset_index(name='new_users')
    
    df_full = df_counts.set_index(['country', 'year']).reindex(idx, fill_value=0).reset_index()
    
    
    df_full = df_full.sort_values(by=['country', 'year'])
    df_full['total_users'] = df_full.groupby('country')['new_users'].cumsum()
    
    df_full['log_users'] = np.log10(df_full['total_users'] + 1)
    max_log = df_full['log_users'].max()

    fig = px.choropleth(
        df_full,
        locations='country',
        locationmode='country names',
        color='log_users',
        hover_name='country',
        hover_data={'log_users': False, 'total_users': True, 'new_users': True, 'year': True},
        animation_frame='year',
        color_continuous_scale='Spectral_r',
        range_color=[0, max_log],
        title='Global Diffusion of the Anime Community Over Time'
    )
    
    fig.update_layout(
        geo=dict(showframe=False, showcoastlines=True, projection_type='equirectangular'),
        margin=dict(l=0, r=0, t=60, b=0),
        height=600,
        coloraxis_colorbar=dict(
            title="Cumulative Users",
            tickvals=[0, 1, 2, 3, 4, 5], 
            ticktext=['1', '10', '100', '1k', '10k', '100k+'], 
        )
    )
    
    fig.update_layout(
        updatemenus=[{
            'type': 'buttons',
            'showactive': False,
            'buttons': [
                {
                    'label': 'Play',
                    'method': 'animate',
                    'args': [
                        None,
                        {
                            'frame': {'duration': 500, 'redraw': True},
                            'fromcurrent': True,
                            'transition': {'duration': 300}
                        }
                    ]
                },
                {
                    'label': 'Pause',
                    'method': 'animate',
                    'args': [
                        [None],
                        {
                            'frame': {'duration': 0},
                            'mode': 'immediate',
                            'fromcurrent': True,
                            'transition': {'duration': 0}
                        }
                    ]
                }
            ]
        }]
    )
    
    return fig
# ==========================================
# 2. TEMPORAL TRENDS FUNCTIONS
# ==========================================

def prepare_temporal_data(profiles_df):
    """
        Extracts join years and countries directly from profiles_df.
        Fills missing years with 0 to prevent jagged "spaghetti" lines in Plotly.

        Parameters:
        - profiles_df (pd.DataFrame): DataFrame with `joined` and `location` columns.

        Returns:
        - pd.DataFrame: Long-form DataFrame with columns `join_year`, `country`, and
            `new_users` ready for time-series plotting.
    """
    
    df = profiles_df.dropna(subset=['joined', 'location']).copy()
    df['join_year'] = pd.to_datetime(df['joined'], errors='coerce').dt.year
    df['country'] = df['location'].str.split(',').str[-1].str.strip()
    
    df['country'] = df['country'].replace(COUNTRY_MAPPING)
    
    df = df.dropna(subset=['join_year'])
    df['join_year'] = df['join_year'].astype(int)
    
    raw_growth = (
        df.groupby(['country', 'join_year'])
        .size()
        .reset_index(name='new_users')
    )
    
    pivot_df = raw_growth.pivot(index='join_year', columns='country', values='new_users').fillna(0)
    
    growth_df = pivot_df.reset_index().melt(
        id_vars='join_year', 
        value_name='new_users'
    )
    
    growth_df = growth_df.sort_values(['country', 'join_year'])
    
    return growth_df


def plot_temporal_growth(growth_df):
    """
    Plots an interactive multi-line chart of new users over time.
    Shows only the Top 10 countries by default, leaving the rest available in the legend.

    Parameters:
    - growth_df (pd.DataFrame): DataFrame with columns `join_year`, `country`, and `new_users`.

    Returns:
    - plotly.graph_objs._figure.Figure: Line chart Figure.
    """
    
    top_10_countries = growth_df.groupby('country')['new_users'].sum().nlargest(10).index.tolist()
    
    fig = px.line(
        growth_df,
        x='join_year',
        y='new_users',
        color='country',
        title='The Global Takeover: Annual New Users by Country',
        labels={'join_year': 'Year Joined', 'new_users': 'New Users', 'country': 'Country'},
        template='plotly_white',
        markers=True
    )
    
    fig.for_each_trace(
        lambda trace: trace.update(visible=True) if trace.name in top_10_countries else trace.update(visible='legendonly')
    )
    
    fig.update_layout(
        hovermode='x unified',
        legend_title_text='Interactive Menu:<br>(Click name to toggle)',
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Number of New Users"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig

def analyze_survivor_bias(profiles_df):
    """
    Analyzes the average number of completed anime by registration year to prove
    the 'Survivor Bias' hypothesis for recent years.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing `joined` and `completed` columns.

    Returns:
    - plotly.graph_objs._figure.Figure: Bar chart Figure showing average completed anime per join year.
    """
    import pandas as pd
    import plotly.express as px
    
    df = profiles_df.copy()
    
    df['join_year'] = pd.to_datetime(df['joined'], errors='coerce').dt.year
    df = df.dropna(subset=['join_year'])
    df['join_year'] = df['join_year'].astype(int)
    
    df['completed_num'] = pd.to_numeric(df['completed'].astype(str).str.replace(',', ''), errors='coerce')
    
    avg_completed = df.groupby('join_year')['completed_num'].mean().reset_index()
    
    fig = px.bar(
        avg_completed,
        x='join_year',
        y='completed_num',
        title='Proving the Bias: Average Anime Completed by Registration Year',
        labels={'join_year': 'Year Joined', 'completed_num': 'Average Completed Anime'},
        template='plotly_white'
    )
    
    fig.update_traces(marker_color='#e74c3c') 
    fig.update_layout(
        xaxis=dict(showgrid=False, title=""), 
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Avg. Completed Anime"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig

def plot_anime_masterpieces_over_time(anime_df):
    """
    Analyzes the 'hype' factor by counting how many highly-rated anime
    (score >= 8.0) were released each year. Uses details_optimized dataset.

    Parameters:
    - anime_df (pd.DataFrame): DataFrame with columns `start_date` (datetime-like) and `score` (numeric).

    Returns:
    - plotly.graph_objs._figure.Figure: Bar chart Figure of yearly counts of highly-rated anime.
    """
    
    df = anime_df.dropna(subset=['start_date', 'score']).copy()
    
    df['release_year'] = df['start_date'].dt.year
    
    df = df[(df['release_year'] >= 2005) & (df['release_year'] <= 2025)]
    
    df['is_masterpiece'] = (df['score'] >= 8.0).astype(int)
    
    yearly_hits = df.groupby('release_year')['is_masterpiece'].sum().reset_index()
    yearly_hits.rename(columns={'is_masterpiece': 'hit_count'}, inplace=True)
    
    fig = px.bar(
        yearly_hits,
        x='release_year',
        y='hit_count',
        title='The "Hype" Factor: Highly Rated Anime Released per Year (Score ≥ 8.0)',
        labels={'release_year': 'Release Year', 'hit_count': 'Number of Masterpieces'},
        template='plotly_white',
        color='hit_count',
        color_continuous_scale='Sunsetdark'
    )
    
    fig.update_layout(
        xaxis=dict(showgrid=False, title="", dtick=1), 
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Highly Rated Anime (Count)"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig

    # ==========================================
# 3. DEMOGRAPHIC FUNCTIONS (GENDER & AGE)
# ==========================================

def plot_gender_breakdown(profiles_df):
    """
    Analyzes the gender distribution of the anime community.
    Handles NaN values by categorizing them as 'Not Specified'.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame with a `gender` categorical column.

    Returns:
    - plotly.graph_objs._figure.Figure: Pie chart Figure showing gender breakdown.
    """
    
    df = profiles_df.copy()

    # Ensure the 'Not Specified' category exists and fill missing genders
    df['gender'] = df['gender'].cat.add_categories('Not Specified').fillna('Not Specified')

    df['gender'] = df['gender'].str.capitalize()

    gender_counts = df['gender'].value_counts().reset_index()
    gender_counts.columns = ['gender', 'user_count']

    color_map = {
        'Male': '#3498db',         # Blue
        'Female': '#e74c3c',       # Red / Dark pink
        'Non-binary': '#9b59b6',   # Purple
        'Not specified': '#95a5a6' # Gray
    }
    
    fig = px.pie(
        gender_counts,
        names='gender',
        values='user_count',
        title='Who Watches Anime? Community Gender Breakdown',
        color='gender',
        color_discrete_map=color_map,
        hole=0.4 
    )
    
    fig.update_traces(textposition='inside', textinfo='percent+label')
    fig.update_layout(margin=dict(t=60, b=40, l=0, r=0))
    
    return fig

def process_demographic_trends(ratings_file_path, profiles_df, anime_details_df, chunk_size=1000000):
    """
    Processes the massive ratings CSV file in chunks to prevent Out-Of-Memory (OOM) errors.
    Merges the data with user profiles and anime details to extract demographic engagement.
    Returns a highly aggregated, lightweight DataFrame ready for Sunburst Chart visualization.
    
    Parameters:
    - ratings_file_path (str): The path to the ratings CSV file.
    - profiles_df (pd.DataFrame): The dataframe containing user profiles (must have 'username', 'gender').
    - anime_details_df (pd.DataFrame): The dataframe containing anime details (must have 'mal_id', 'demographics').
    - chunk_size (int): Number of rows to read per chunk (default: 1,000,000).
    
    Returns:
    - pd.DataFrame: Aggregated view counts grouped by gender and anime demographics.
    """
    
    print("Starting chunked extraction for demographic trends...")
    
    # 1. Prepare reference datasets in memory
    prof_mini = profiles_df[['username', 'gender']].copy()
    # Ensure the 'Not Specified' category exists and normalize casing
    prof_mini['gender'] = prof_mini['gender'].cat.add_categories('Not Specified').fillna('Not Specified').str.capitalize()
    
    anime_mini = anime_details_df[['mal_id', 'demographics']].copy()
    anime_mini = anime_mini.dropna(subset=['demographics'])
    
    # 2. Accumulator for partial results
    accumulated_trends = pd.DataFrame()
    
    # Memory optimization for CSV reading
    dtypes = {'username': 'string', 'anime_id': 'int32'}
    chunk_count = 0
    
    # 3. Block processing (Chunking)
    for chunk in pd.read_csv(ratings_file_path, usecols=['username', 'anime_id'], dtype=dtypes, chunksize=chunk_size):
        chunk_count += 1
        print(f"  -> Processing chunk {chunk_count}...")
        
        # Merges
        merged = chunk.merge(prof_mini, on='username', how='inner')
        merged = merged.merge(anime_mini, left_on='anime_id', right_on='mal_id', how='inner')
        
        # Aggregate the chunk
        chunk_trend = merged.groupby(['gender', 'demographics'], observed=True).size().reset_index(name='view_count')
        accumulated_trends = pd.concat([accumulated_trends, chunk_trend])
        
    # 4. Final aggregation
    final_trends = accumulated_trends.groupby(['gender', 'demographics'], observed=True)['view_count'].sum().reset_index()
    print("Data processing completed successfully!")
    
    return final_trends

def plot_demographic_heatmap(agg_df):
    """
    Creates a Heatmap to explore the relationship between user gender and anime demographics.
    Uses a pivot table to format the aggregated data correctly for a matrix visualization.

    Parameters:
    - agg_df (pd.DataFrame): Aggregated DataFrame with columns `gender`, `demographics`, and `view_count`.

    Returns:
    - plotly.graph_objs._figure.Figure: Heatmap Figure (imshow) with gender vs demographics.
    """
    
    pivot_df = agg_df.pivot(index='gender', columns='demographics', values='view_count')
    
    
    pivot_df = pivot_df.fillna(0)
    
    fig = px.imshow(
        pivot_df,
        text_auto=True, 
        aspect="auto",  
        color_continuous_scale='Viridis', 
        title='Heatmap: User Gender vs Anime Demographics',
        labels=dict(x="Anime Demographic", y="User Gender", color="Completed Anime")
    )
    
    fig.update_layout(
        xaxis_title="Target Demographic",
        yaxis_title="User Gender",
        margin=dict(t=60, l=0, r=0, b=0)
    )
    
    return fig

def plot_drop_rate_by_gender(profiles_df):
    """
    Calculates the Drop Rate metric for each user and visualizes
    its distribution across genders using a Violin Plot. Includes an inner box plot for summary statistics.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing `completed`, `dropped`, and `gender` columns.

    Returns:
    - plotly.graph_objs._figure.Figure: Violin plot Figure of drop rate by gender.
    """
    
    df = profiles_df.dropna(subset=['completed', 'dropped', 'gender']).copy()

    df['completed'] = pd.to_numeric(df['completed'], errors='coerce')
    df['dropped'] = pd.to_numeric(df['dropped'], errors='coerce')
    
    df = df.dropna(subset=['completed', 'dropped'])
    df = df[df['completed'] >= 10]
    
    
    df['gender'] = df['gender'].cat.add_categories('Not specified').fillna('Not specified').str.capitalize()
    
    df['drop_rate'] = (df['dropped'] / (df['completed'] + df['dropped'])) * 100
    
    df_filtered = df[df['drop_rate'] <= 50]
    
    color_map = {
        'Male': '#3498db',
        'Female': '#e74c3c',
        'Non-binary': '#9b59b6',
        'Not specified': '#95a5a6'
    }
    
    fig = px.violin(
        df_filtered,
        x='gender',
        y='drop_rate',
        color='gender',
        color_discrete_map=color_map,
        box=True,       
        points=False,   
        title='The Patience Hypothesis: Anime Drop Rate by Gender',
        labels={'drop_rate': 'Drop Rate (%)', 'gender': 'User Gender'},
        template='plotly_white'
    )
    
    fig.update_layout(
        xaxis_title="",
        yaxis_title="Drop Rate (%)",
        showlegend=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )
    
    return fig

def plot_engagement_depth(profiles_df):
    """
    Creates a histogram to analyze the engagement depth of users based on
    the number of anime they have completed. Filters out extreme outliers.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing a `completed` column.

    Returns:
    - plotly.graph_objs._figure.Figure: Histogram Figure of completed anime counts.
    """
    import pandas as pd
    import plotly.express as px
    
    df = profiles_df.dropna(subset=['completed']).copy()
    
    df['completed'] = pd.to_numeric(df['completed'], errors='coerce')
    df = df.dropna(subset=['completed'])
    
    df_filtered = df[df['completed'] <= 1500]
    
    fig = px.histogram(
        df_filtered,
        x='completed',
        nbins=50,
        title='Casual vs. Hardcore: Engagement Depth (Completed Anime)',
        labels={'completed': 'Number of Completed Anime', 'count': 'Number of Users'},
        color_discrete_sequence=['#f39c12'], 
        template='plotly_white'
    )
    
    fig.update_layout(
        xaxis_title="Completed Anime",
        yaxis_title="Number of Users",
        bargap=0.1,
        margin=dict(t=60, l=40, r=20, b=40)
    )
    
    return fig

def plot_engagement_demographics(profiles_df):
    """
    Categorizes users into engagement tiers and creates a 100% Stacked Bar Chart
    to visualize how the gender distribution shifts across different levels of fandom.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing `completed` and `gender` columns.

    Returns:
    - plotly.graph_objs._figure.Figure: Stacked bar chart Figure (percentage by engagement tier).
    """
    import pandas as pd
    import plotly.express as px
    
    df = profiles_df.dropna(subset=['completed', 'gender']).copy()
    df['completed'] = pd.to_numeric(df['completed'], errors='coerce')
    df = df.dropna(subset=['completed'])
    df['gender'] = df['gender'].cat.add_categories('Not specified').fillna('Not specified').str.capitalize()
    
    bins = [-1, 50, 200, 500, 1500]
    labels = ['Casual (0-50)', 'Regular (51-200)', 'Dedicated (201-500)', 'Hardcore (501-1500)']
    df['engagement_tier'] = pd.cut(df['completed'], bins=bins, labels=labels)
    
    tier_gender_counts = df.groupby(['engagement_tier', 'gender'], observed=False).size().reset_index(name='count')
    
    tier_totals = tier_gender_counts.groupby('engagement_tier', observed=False)['count'].transform('sum')
    tier_gender_counts['percentage'] = (tier_gender_counts['count'] / tier_totals) * 100
    
    tier_gender_counts = tier_gender_counts.dropna(subset=['percentage'])
    
    color_map = {
        'Male': '#3498db',
        'Female': '#e74c3c',
        'Non-binary': '#9b59b6',
        'Not specified': '#95a5a6'
    }
    
    fig = px.bar(
        tier_gender_counts,
        x='engagement_tier',
        y='percentage',
        color='gender',
        color_discrete_map=color_map,
        title='The Gender Shift: Demographics by Engagement Tier',
        labels={'percentage': 'Percentage of Users (%)', 'engagement_tier': 'Engagement Tier'},
        text=tier_gender_counts['percentage'].apply(lambda x: f'{x:.1f}%'), 
        template='plotly_white'
    )
    
    fig.update_layout(
        barmode='stack', 
        xaxis_title="",
        yaxis_title="Proportion (%)",
        margin=dict(t=60, l=40, r=20, b=40)
    )
    
    fig.update_traces(textposition='inside', textfont=dict(color='white', size=12))
    
    return fig

def plot_age_distribution(profiles_df):
    """
    Calculates the age of users from their birthday and plots the distribution.
    Filters out unrealistic outliers (ages < 10 or > 80) for an accurate representation.

    Parameters:
    - profiles_df (pd.DataFrame): DataFrame containing a `birthday` column parseable as datetime.

    Returns:
    - plotly.graph_objs._figure.Figure: Histogram Figure of user ages (filtered between 10 and 80).
    """
    import pandas as pd
    import plotly.express as px
    
    # 1. Work on a copy with valid birthday values
    df = profiles_df.dropna(subset=['birthday']).copy()

    # 2. Convert to datetime (errors='coerce' turns invalid values into NaT/Null)
    df['birthday'] = pd.to_datetime(df['birthday'], errors='coerce')
    df = df.dropna(subset=['birthday'])

    # 3. Calculate estimated age (use 2025 as the reference year)
    df['age'] = 2025 - df['birthday'].dt.year

    # 4. Outlier filter: keep realistic ages between 10 and 80
    df_filtered = df[(df['age'] >= 10) & (df['age'] <= 80)]

    # 5. Create the histogram
    fig = px.histogram(
        df_filtered,
        x='age',
        nbins=35, # Number of bins for age grouping
        title='The Anime Audience: Age Distribution',
        labels={'age': 'User Age', 'count': 'Number of Users'},
        color_discrete_sequence=['#2ecc71'], # Emerald green
        template='plotly_white'
    )
    
    # 6. Estetica del grafico
    fig.update_layout(
        xaxis_title="Age (Years)",
        yaxis_title="Number of Users",
        bargap=0.05,
        margin=dict(t=60, l=40, r=20, b=40)
    )
    
    return fig