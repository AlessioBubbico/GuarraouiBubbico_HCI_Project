import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
 
 

# 6.1 

def plot_studio_lorenz_curve(details_df):
    """
    Computes and plots the Lorenz Curve for anime studio production.
    Studios are sorted from least to most productive. The x-axis represents
    the cumulative share of studios, the y-axis the cumulative share of
    total anime produced.
    The further the curve bows below the diagonal, the more oligopolistic
    the market. Annotates the Gini coefficient as a summary inequality index.
    Adds invisible hover points at three narrative milestones along the curve.
    No for-loops: uses groupby, cumsum and trapz entirely.

    Parameters:
    - details_df (pd.DataFrame): DataFrame containing at least `mal_id` and `studios`.

    Returns:
    - plotly.graph_objs._figure.Figure: Lorenz curve Figure with Gini annotation.
    """
    df = details_df[['mal_id', 'studios']].copy()
    df = df.dropna(subset=['studios'])
    df = df[df['studios'].str.strip() != '']
 
    studio_counts = (
        df.groupby('studios')['mal_id']
        .count()
        .reset_index(name='productions')
        .sort_values('productions')
        .reset_index(drop=True)
    )
 
    productions = studio_counts['productions'].values
    n = len(productions)
 
    cumulative_studios = np.arange(1, n + 1) / n
    cumulative_productions = productions.cumsum() / productions.sum()
 
    # Gini coefficient via trapezoid formula (vectorised)
    gini = 1 - 2 * np.trapezoid(cumulative_productions, cumulative_studios)
 
    fig = go.Figure()
 
   
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        line=dict(color='#bdc3c7', width=2, dash='dash'),
        name='Perfect Equality',
        hoverinfo='skip'
    ))
 
    
    fig.add_trace(go.Scatter(
        x=np.concatenate([[0], cumulative_studios]),
        y=np.concatenate([[0], cumulative_productions]),
        mode='lines',
        line=dict(color='#e74c3c', width=3),
        fill='tonexty',
        fillcolor='rgba(231, 76, 60, 0.15)',
        name='Actual Distribution',
        hoverinfo='skip'
    ))
 
    
    hover_x = [0.60, 0.95, 1.00]
    hover_y = [0.08115, 0.39288, 1.00]
    hover_labels = [
        '<b>Bottom 60% of studios</b><br>produce only 8% of all anime',
        '<b>Bottom 95% of studios</b><br>produce only 39% of all anime<br><br>The top 5% produce the remaining 61%',
        '<b>Toei Animation</b><br>882 anime — the single most<br>productive studio in the dataset'
    ]
 
    fig.add_trace(go.Scatter(
        x=hover_x,
        y=hover_y,
        mode='markers',
        marker=dict(size=12, color='#e74c3c', line=dict(width=2, color='white')),
        name='Key Milestones',
        hovertemplate='%{customdata}<extra></extra>',
        customdata=hover_labels
    ))
 
    fig.update_layout(
        title='The Studio Power Structure: Lorenz Curve of Anime Production',
        xaxis_title='Cumulative Share of Studios (ranked by output)',
        yaxis_title='Cumulative Share of Total Productions',
        template='plotly_white',
        legend=dict(yanchor="top", y=0.15, xanchor="left", x=0.01),
        margin=dict(t=60, l=40, r=20, b=40),
        annotations=[dict(
            x=0.72, y=0.20,
            text=f'<b>Gini Coefficient: {gini:.3f}</b><br>(0 = perfect equality, 1 = max concentration)',
            showarrow=False,
            bgcolor='rgba(255,255,255,0.85)',
            bordercolor='#e74c3c',
            borderwidth=1,
            font=dict(size=12)
        )]
    )
 
    return fig

def plot_studio_growth_over_time(details_df):
    """
    For each year between 1960 and 2025, computes:
    - Total number of distinct studios active (produced at least one anime)
    - Number of studios appearing for the first time (new entrants)
    Handles multi-studio entries by splitting on comma before counting.
    Visualises as a bar + line dual-axis chart:
    bars = new entrants per year, line = total active studios.
    No for-loops: uses explode, groupby and transform entirely.

    Parameters:
    - details_df (pd.DataFrame): DataFrame containing `mal_id`, `studios`, and `start_date`.

    Returns:
    - plotly.graph_objs._figure.Figure: Dual-axis Figure showing new vs active studios per year.
    """
    df = details_df[['mal_id', 'studios', 'start_date']].copy()
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['year', 'studios'])
    df = df[(df['year'] >= 1960) & (df['year'] <= 2025)]
    df['year'] = df['year'].astype(int)
 
    
    df['studios'] = df['studios'].str.split(',')
    df = df.explode('studios')
    df['studios'] = df['studios'].str.strip()
    df = df[df['studios'] != '']
 
    
    active_per_year = (
        df.groupby('year')['studios']
        .nunique()
        .reset_index(name='active_studios')
    )
 
    
    first_appearance = (
        df.groupby('studios')['year']
        .min()
        .reset_index(name='first_year')
    )
 

    new_per_year = (
        first_appearance.groupby('first_year')['studios']
        .count()
        .reset_index(name='new_studios')
        .rename(columns={'first_year': 'year'})
    )
 
    merged = active_per_year.merge(new_per_year, on='year', how='left').fillna(0)
    merged['new_studios'] = merged['new_studios'].astype(int)
 
    fig = go.Figure()
 
    fig.add_trace(go.Bar(
        x=merged['year'],
        y=merged['new_studios'],
        name='New Studios (first appearance)',
        marker_color='rgba(231, 76, 60, 0.5)',
        yaxis='y1'
    ))
 
    fig.add_trace(go.Scatter(
        x=merged['year'],
        y=merged['active_studios'],
        name='Total Active Studios',
        mode='lines',
        line=dict(color='#2c3e50', width=3),
        yaxis='y2'
    ))
 
    fig.update_layout(
        title='An Expanding Universe: New vs. Total Active Studios per Year (1960–2025)',
        xaxis_title='Year',
        yaxis=dict(
            title='New Studios (first appearance)',
            showgrid=False
        ),
        yaxis2=dict(
            title='Total Active Studios',
            overlaying='y',
            side='right',
            showgrid=True
        ),
        template='plotly_white',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(t=60, l=40, r=60, b=40),
        bargap=0.2
    )
 
    return fig


def plot_studio_experience_vs_score(details_df):
    """
    For each anime with a valid score, computes the producing studio's
    'experience' at the time of production — defined as the number of years
    elapsed since that studio's first anime in the dataset.
    Studios with multiple entries are handled via explode + groupby min.
    Experience is then bucketed into three maturity stages:
    Early (0-2 years), Growing (3-9 years), Mature (10+ years).
    Visualises score distributions across stages as a box plot.
    No for-loops: uses explode, groupby, merge and pd.cut entirely.

    Parameters:
    - details_df (pd.DataFrame): DataFrame containing `mal_id`, `studios`, `start_date`, and `score`.

    Returns:
    - plotly.graph_objs._figure.Figure: Box plot Figure of anime score by studio maturity stage.
    """
    df = details_df[['mal_id', 'studios', 'start_date', 'score']].copy()
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['score', 'year', 'studios'])
    df = df[df['studios'].str.strip() != '']
 
    df['studios'] = df['studios'].str.split(',')
    df = df.explode('studios')
    df['studios'] = df['studios'].str.strip()
    df = df[df['studios'] != '']
    df['year'] = df['year'].astype(int)
 
    first_year = (
        df.groupby('studios')['year']
        .min()
        .reset_index(name='first_year')
    )
 
    df = df.merge(first_year, on='studios')
    df['experience'] = df['year'] - df['first_year']
 
    df['maturity'] = pd.cut(
        df['experience'],
        bins=[-1, 2, 9, float('inf')],
        labels=['Early (0–2 years)', 'Growing (3–9 years)', 'Mature (10+ years)']
    )
 
    fig = px.box(
        df,
        x='maturity',
        y='score',
        color='maturity',
        title='Does Experience Matter? Anime Score by Studio Maturity Stage',
        labels={
            'maturity': 'Studio Maturity at Time of Production',
            'score': 'Anime Score'
        },
        template='plotly_white',
        color_discrete_map={
            'Early (0–2 years)': '#e74c3c',
            'Growing (3–9 years)': '#e67e22',
            'Mature (10+ years)': '#2c3e50'
        },
        category_orders={'maturity': ['Early (0–2 years)', 'Growing (3–9 years)', 'Mature (10+ years)']}
    )
 
    fig.update_traces(marker=dict(opacity=0.3, size=3))
    fig.update_layout(
        showlegend=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )
 
    return fig

# 6.2

def plot_specialisation_distribution(person_anime_works_df):
    """
    For each person in person_anime_works, normalises position names by
    stripping episode/variant suffixes (e.g. 'Key Animation (ep 1)' ->
    'Key Animation'), then computes the number of distinct roles per person.
    Plots the distribution as a log-scale histogram to reveal whether the
    industry workforce tends toward specialisation (few roles) or versatility
    (many roles).
    No for-loops: uses str.replace, groupby and nunique entirely.

    Parameters:
    - person_anime_works_df (pd.DataFrame): DataFrame with `person_mal_id` and `position`.

    Returns:
    - plotly.graph_objs._figure.Figure: Log-scale histogram Figure of distinct roles per professional.
    """
    df = person_anime_works_df.copy()
    df['position_clean'] = (
        df['position']
        .str.replace(r'\s*\(.*\)', '', regex=True)
        .str.strip()
    )
 
    roles_per_person = (
        df.groupby('person_mal_id')['position_clean']
        .nunique()
        .reset_index(name='distinct_roles')
    )
 
    median_val = roles_per_person['distinct_roles'].median()
 
    fig = px.histogram(
        roles_per_person,
        x='distinct_roles',
        nbins=50,
        log_y=True,
        title='Specialists or Generalists? Distribution of Distinct Roles per Professional',
        labels={
            'distinct_roles': 'Number of Distinct Roles',
            'count': 'Number of Professionals (log scale)'
        },
        template='plotly_white',
        color_discrete_sequence=['#2c3e50']
    )
 
    fig.add_vline(
        x=median_val,
        line_dash='dash',
        line_color='#e74c3c',
        annotation_text=f'Median: {int(median_val)} role(s)',
        annotation_position='top right'
    )
 
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        bargap=0.05
    )
 
    return fig

def plot_specialisation_over_time(person_anime_works_df, details_df):
    """
    For each professional, computes their 'generation' as the decade of their
    first credit in person_anime_works, then measures their average number of
    distinct roles across their career.
    A declining trend over decades would indicate increasing specialisation —
    professionals becoming more focused on fewer roles over time.
    No for-loops: uses str.replace, merge, groupby entirely.

    Parameters:
    - person_anime_works_df (pd.DataFrame): DataFrame with `person_mal_id`, `position`, and `anime_mal_id`.
    - details_df (pd.DataFrame): Details DataFrame containing `mal_id` and `start_date` used to derive years.

    Returns:
    - plotly.graph_objs._figure.Figure: Line chart Figure showing median distinct roles by generation (decade).
    """
    df = person_anime_works_df.copy()
    df['position_clean'] = (
        df['position']
        .str.replace(r'\s*\(.*\)', '', regex=True)
        .str.strip()
    )
    
    df = df.merge(
        details_df[['mal_id', 'start_date']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)
 
    first_year = (
        df.groupby('person_mal_id')['year']
        .min()
        .reset_index(name='first_year')
    )
 
 
    roles_per_person = (
        df.groupby('person_mal_id')['position_clean']
        .nunique()
        .reset_index(name='distinct_roles')
    )
 
    merged = roles_per_person.merge(first_year, on='person_mal_id')
 
    
    bins = [1959, 1969, 1979, 1989, 1999, 2009, 2019, 2030]
    labels = ['1960s', '1970s', '1980s', '1990s', '2000s', '2010s', '2020s']
    merged['decade'] = pd.cut(merged['first_year'], bins=bins, labels=labels)
    merged = merged.dropna(subset=['decade'])
 
    avg_roles = (
        merged.groupby('decade', observed=True)['distinct_roles']
        .median()
        .reset_index(name='median_roles')
    )
 
    fig = px.line(
        avg_roles,
        x='decade',
        y='median_roles',
        markers=True,
        title='Growing Specialisation? Median Distinct Roles by Professional Generation',
        labels={
            'decade': 'Career Start Decade',
            'median_roles': 'Median Distinct Roles per Professional'
        },
        template='plotly_white',
        color_discrete_sequence=['#e74c3c']
    )
 
    fig.update_traces(
        marker=dict(size=10, color='#e74c3c', line=dict(width=2, color='white')),
        line=dict(width=3)
    )
 
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40)
    )
 
    return fig

def plot_va_vs_production_growth(voice_works_df, details_df):
    """
    Compares the growth of anime productions and active voice actors over time,
    both indexed to 1980 = 100 for direct comparability.
    If VA growth outpaces production growth, the workload is spreading across
    more professionals. If productions grow faster, the same VAs are working more.
    No for-loops: uses merge and groupby entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame with voice actor credits including `person_mal_id` and `anime_mal_id`.
    - details_df (pd.DataFrame): Details DataFrame containing `mal_id` and `start_date`.

    Returns:
    - plotly.graph_objs._figure.Figure: Line chart Figure indexed to 1980 showing anime vs VA growth.
    """
    
    productions = (
        details_df.assign(
            year=lambda d: pd.to_datetime(d['start_date'], errors='coerce').dt.year
        )
        .dropna(subset=['year'])
        .query('1980 <= year <= 2025')
        .groupby('year')['mal_id']
        .count()
        .reset_index(name='anime_count')
    )
    productions['year'] = productions['year'].astype(int)
 
    active_va = (
        voice_works_df.merge(
            details_df[['mal_id', 'start_date']],
            left_on='anime_mal_id',
            right_on='mal_id'
        )
        .assign(
            year=lambda d: pd.to_datetime(d['start_date'], errors='coerce').dt.year
        )
        .dropna(subset=['year'])
        .query('1980 <= year <= 2025')
        .groupby('year')['person_mal_id']
        .nunique()
        .reset_index(name='va_count')
    )
    active_va['year'] = active_va['year'].astype(int)
 
    # Merge and index to 1980 = 100
    df = productions.merge(active_va, on='year')
    base_anime = df.loc[df['year'] == 1980, 'anime_count'].values[0]
    base_va = df.loc[df['year'] == 1980, 'va_count'].values[0]
 
    df['anime_index'] = (df['anime_count'] / base_anime) * 100
    df['va_index'] = (df['va_count'] / base_va) * 100
 
    fig = go.Figure()
 
    fig.add_trace(go.Scatter(
        x=df['year'],
        y=df['anime_index'],
        name='Anime Productions',
        mode='lines',
        line=dict(color='#2c3e50', width=3),
        hovertemplate='<b>Anime Productions</b><br>Year: %{x}<br>Index: %{y:.1f}<extra></extra>'
    ))
 
    fig.add_trace(go.Scatter(
        x=df['year'],
        y=df['va_index'],
        name='Active Voice Actors',
        mode='lines',
        line=dict(color='#e74c3c', width=3),
        hovertemplate='<b>Active Voice Actors</b><br>Year: %{x}<br>Index: %{y:.1f}<extra></extra>'
    ))
 
    fig.add_hline(
        y=100,
        line_dash='dash',
        line_color='#bdc3c7',
        annotation_text='1980 baseline',
        annotation_position='bottom right'
    )
 
    fig.update_layout(
        title='More Anime, More Voice Actors? Production vs. VA Growth (1980 = 100)',
        xaxis_title='Year',
        yaxis_title='Growth Index (1980 = 100)',
        template='plotly_white',
        legend=dict(yanchor="top", y=0.99, xanchor="left", x=0.01),
        margin=dict(t=60, l=40, r=20, b=40),
        hovermode='x unified'
    )
 
    return fig

def plot_va_workload_animated(voice_works_df, details_df):
    """
    For each year and voice actor, computes:
    - distinct anime dubbed that year (x-axis)
    - distinct characters dubbed that year (y-axis)
    Points are coloured by workload tier:
    - Light (2-4 characters), Medium (5-14), Heavy (15+)
    Point size reflects the number of characters dubbed.
    Animation frame is the year, with a play button.
    No for-loops: uses merge, groupby, pd.cut entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame with `person_mal_id`, `anime_mal_id`, and `character_mal_id`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id` and `start_date` used to derive years.

    Returns:
    - plotly.graph_objs._figure.Figure: Animated scatter Figure of VA workload over time.
    """
    df = voice_works_df.merge(
        details_df[['mal_id', 'start_date']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['year'])
    df = df.query('1980 <= year <= 2025')
    df['year'] = df['year'].astype(int)
 
    va_per_year = (
        df.groupby(['year', 'person_mal_id'])
        .agg(
            anime_count=('anime_mal_id', 'nunique'),
            character_count=('character_mal_id', 'nunique')
        )
        .reset_index()
    )
 
    va_per_year = va_per_year[va_per_year['character_count'] >= 2]
 
    va_per_year['workload'] = pd.cut(
        va_per_year['character_count'],
        bins=[1, 4, 14, float('inf')],
        labels=['Light (2–4 characters)', 'Medium (5–14 characters)', 'Heavy (15+ characters)']
    )
 
    color_map = {
        'Light (2–4 characters)':   '#95a5a6',
        'Medium (5–14 characters)': '#e67e22',
        'Heavy (15+ characters)':   '#e74c3c'
    }
 
    fig = px.scatter(
        va_per_year,
        x='anime_count',
        y='character_count',
        animation_frame='year',
        color='workload',
        size='character_count',
        size_max=30,
        opacity=0.6,
        title='The Dubbing Workforce in Motion: VA Workload Over Time (1980–2025)',
        labels={
            'anime_count': 'Distinct Anime Dubbed',
            'character_count': 'Distinct Characters Dubbed',
            'workload': 'Workload Tier',
            'year': 'Year'
        },
        template='plotly_white',
        color_discrete_map=color_map,
        category_orders={'workload': ['Light (2–4 characters)', 'Medium (5–14 characters)', 'Heavy (15+ characters)']}
    )
 
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        xaxis=dict(range=[0, 50]),
        yaxis=dict(range=[0, 80]),
        legend=dict(
            title='Workload Tier<br><sup>(point size = number of characters)</sup>',
            yanchor="top",
            y=0.99,
            xanchor="right",
            x=0.99
        )
    )
 
    fig.layout.updatemenus[0].buttons[0].args[1]['frame']['duration'] = 800
    fig.layout.updatemenus[0].buttons[0].args[1]['transition']['duration'] = 400
 
    return fig

def plot_va_experience_vs_score(voice_works_df, details_df):
    """
    For each voice actor - anime pair, computes the VA's cumulative experience
    at the time of that production — defined as the number of distinct anime
    they had already dubbed before that title's start date.
    Experience is then bucketed into four stages and compared against the
    anime score using a box plot.
    No for-loops: uses merge, groupby, transform and pd.cut entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame with `person_mal_id` and `anime_mal_id`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id`, `start_date`, and `score`.

    Returns:
    - plotly.graph_objs._figure.Figure: Box plot Figure of score by VA experience bucket.
    """
    df = voice_works_df.merge(
        details_df[['mal_id', 'start_date', 'score']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    df['start_date'] = pd.to_datetime(df['start_date'], errors='coerce')
    df = df.dropna(subset=['start_date', 'score'])
    df = df.sort_values('start_date')
 
    df['cumulative_anime'] = (
        df.groupby('person_mal_id')['anime_mal_id']
        .transform(lambda x: x.expanding().count() - 1)
    )
 
    df_unique = df.drop_duplicates(subset=['person_mal_id', 'anime_mal_id']).copy()
    
    df_unique['experience'] = pd.cut(
        df_unique['cumulative_anime'],
        bins=[-1, 0, 9, 49, float('inf')],
        labels=['Debut (1st anime)', 'Early (2–10)', 'Experienced (11–50)', 'Veteran (50+)']
    )
 
    fig = px.box(
        df_unique,
        x='experience',
        y='score',
        color='experience',
        title='Does VA Experience Predict Anime Quality?',
        labels={
            'experience': 'Voice Actor Experience at Time of Production',
            'score': 'Anime Score'
        },
        template='plotly_white',
        color_discrete_map={
            'Debut (1st anime)':      '#bdc3c7',
            'Early (2–10)':           '#e67e22',
            'Experienced (11–50)':    '#e74c3c',
            'Veteran (50+)':          '#2c3e50'
        },
        category_orders={'experience': ['Debut (1st anime)', 'Early (2–10)', 'Experienced (11–50)', 'Veteran (50+)']}
    )
 
    fig.update_traces(marker=dict(opacity=0.2, size=3))
    fig.update_layout(
        showlegend=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )
 
    return fig

# 6.3

def plot_dubbing_languages_overview(voice_works_df):
    """
    Computes the total number of dubbing credits per language across
    the entire dataset and plots a horizontal bar chart.
    Gives an immediate overview of which languages have the largest
    dubbing infrastructure in absolute terms.
    No for-loops: uses groupby and sort_values entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame containing a `language` column and `person_mal_id`.

    Returns:
    - plotly.graph_objs._figure.Figure: Horizontal bar chart Figure of dubbing credits by language.
    """
    lang_counts = (
        voice_works_df.groupby('language', observed=True)['person_mal_id']
        .count()
        .reset_index(name='credits')
        .sort_values('credits', ascending=True)
    )
 
    fig = px.bar(
        lang_counts,
        x='credits',
        y='language',
        orientation='h',
        title='The Languages of Anime: Total Dubbing Credits by Language',
        labels={
            'credits': 'Total Dubbing Credits',
            'language': ''
        },
        template='plotly_white',
        color='credits',
        color_continuous_scale='Reds'
    )
 
    fig.update_layout(
        coloraxis_showscale=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )
 
    return fig

def plot_languages_vs_score(voice_works_df, details_df):
    """
    For each anime, computes the number of distinct dubbing languages
    and plots the median score per language count as a line chart with
    the distribution of scores shown as a box plot underneath.
    Reveals whether anime dubbed in more languages tend to score higher.
    No for-loops: uses groupby, merge and median entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame with `anime_mal_id` and `language`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id`, `title`, and `score`.

    Returns:
    - plotly.graph_objs._figure.Figure: Box + median line Figure of score by language count.
    """
    lang_count = (
        voice_works_df.groupby('anime_mal_id')['language']
        .nunique()
        .reset_index(name='lang_count')
    )
 
    merged = lang_count.merge(
        details_df[['mal_id', 'title', 'score']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    merged['score'] = pd.to_numeric(merged['score'], errors='coerce')
    merged = merged.dropna(subset=['score'])
 
    fig = px.box(
        merged,
        x='lang_count',
        y='score',
        title='A Quality Signal: Anime Score by Number of Dubbing Languages',
        labels={
            'lang_count': 'Number of Dubbing Languages',
            'score': 'Anime Score'
        },
        template='plotly_white',
        color='lang_count',
        color_discrete_sequence=px.colors.sequential.Oranges[1:]
    )
 
    # Add median line on top
    medians = merged.groupby('lang_count')['score'].median().reset_index()
 
    fig.add_trace(go.Scatter(
        x=medians['lang_count'],
        y=medians['score'],
        mode='lines+markers',
        name='Median Score',
        line=dict(color='#2c3e50', width=2.5, dash='dash'),
        marker=dict(size=8, color='#2c3e50')
    ))
 
    fig.update_traces(marker=dict(opacity=0.2, size=3), selector=dict(type='box'))
    fig.update_layout(
        showlegend=True,
        coloraxis_showscale=False,
        margin=dict(t=60, l=40, r=20, b=40),
        xaxis=dict(tickmode='linear', tick0=1, dtick=1)
    )
 
    return fig

def plot_languages_vs_year(voice_works_df, details_df):
    """
    For each anime, computes the number of distinct dubbing languages
    and plots the distribution of release years per language count
    as a box plot.
    Reveals whether mono-language anime are exclusively old productions
    or whether modern anime also remain largely undubbed in foreign languages.
    No for-loops: uses groupby and merge entirely.

    Parameters:
    - voice_works_df (pd.DataFrame): DataFrame with `anime_mal_id` and `language`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id` and `start_date`.

    Returns:
    - plotly.graph_objs._figure.Figure: Violin plot Figure of release year distribution by language count.
    """
    lang_count = (
        voice_works_df.groupby('anime_mal_id')['language']
        .nunique()
        .reset_index(name='lang_count')
    )
 
    merged = lang_count.merge(
        details_df[['mal_id', 'start_date']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    merged['year'] = pd.to_datetime(merged['start_date'], errors='coerce').dt.year
    merged = merged.dropna(subset=['year'])
    merged['year'] = merged['year'].astype(int)
    merged['lang_count'] = merged['lang_count'].astype(str)
 
    fig = px.violin(
        merged,
        x='lang_count',
        y='year',
        color='lang_count',
        title='Old Classics or Modern Hits? Release Year Distribution by Number of Dubbing Languages',
        labels={
            'lang_count': 'Number of Dubbing Languages',
            'year': 'Release Year'
        },
        template='plotly_white',
        color_discrete_sequence=px.colors.sequential.Reds[1:],
        category_orders={'lang_count': [str(i) for i in range(1, 12)]},
        box=True,
        points=False
    )
 
    fig.update_traces(marker=dict(opacity=0.2, size=3))
    fig.update_layout(
        showlegend=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )
 
    return fig


