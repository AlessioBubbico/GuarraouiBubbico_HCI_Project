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
 
    # Perfect equality diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        line=dict(color='#bdc3c7', width=2, dash='dash'),
        name='Perfect Equality',
        hoverinfo='skip'
    ))
 
    # Lorenz curve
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
 
    # --- Narrative hover points ---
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
    """
    df = details_df[['mal_id', 'studios', 'start_date']].copy()
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['year', 'studios'])
    df = df[(df['year'] >= 1960) & (df['year'] <= 2025)]
    df['year'] = df['year'].astype(int)
 
    # Split multi-studio entries and explode
    df['studios'] = df['studios'].str.split(',')
    df = df.explode('studios')
    df['studios'] = df['studios'].str.strip()
    df = df[df['studios'] != '']
 
    # Total active studios per year
    active_per_year = (
        df.groupby('year')['studios']
        .nunique()
        .reset_index(name='active_studios')
    )
 
    # First year each studio appears in the dataset
    first_appearance = (
        df.groupby('studios')['year']
        .min()
        .reset_index(name='first_year')
    )
 
    # New entrants per year
    new_per_year = (
        first_appearance.groupby('first_year')['studios']
        .count()
        .reset_index(name='new_studios')
        .rename(columns={'first_year': 'year'})
    )
 
    merged = active_per_year.merge(new_per_year, on='year', how='left').fillna(0)
    merged['new_studios'] = merged['new_studios'].astype(int)
 
    fig = go.Figure()
 
    # Bars — new entrants
    fig.add_trace(go.Bar(
        x=merged['year'],
        y=merged['new_studios'],
        name='New Studios (first appearance)',
        marker_color='rgba(231, 76, 60, 0.5)',
        yaxis='y1'
    ))
 
    # Line — total active studios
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
    """
    df = details_df[['mal_id', 'studios', 'start_date', 'score']].copy()
    df['score'] = pd.to_numeric(df['score'], errors='coerce')
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['score', 'year', 'studios'])
    df = df[df['studios'].str.strip() != '']
 
    # Split multi-studio entries and explode
    df['studios'] = df['studios'].str.split(',')
    df = df.explode('studios')
    df['studios'] = df['studios'].str.strip()
    df = df[df['studios'] != '']
    df['year'] = df['year'].astype(int)
 
    # First year each studio appears
    first_year = (
        df.groupby('studios')['year']
        .min()
        .reset_index(name='first_year')
    )
 
    # Merge and compute experience
    df = df.merge(first_year, on='studios')
    df['experience'] = df['year'] - df['first_year']
 
    # Bucket into maturity stages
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

def plot_specialisation_distribution(person_anime_works_df):
    """
    For each person in person_anime_works, normalises position names by
    stripping episode/variant suffixes (e.g. 'Key Animation (ep 1)' -> 
    'Key Animation'), then computes the number of distinct roles per person.
    Plots the distribution as a log-scale histogram to reveal whether the
    industry workforce tends toward specialisation (few roles) or versatility
    (many roles).
    No for-loops: uses str.replace, groupby and nunique entirely.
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
    """
    df = person_anime_works_df.copy()
    df['position_clean'] = (
        df['position']
        .str.replace(r'\s*\(.*\)', '', regex=True)
        .str.strip()
    )
 
    # Join with start_date
    df = df.merge(
        details_df[['mal_id', 'start_date']],
        left_on='anime_mal_id',
        right_on='mal_id'
    )
    df['year'] = pd.to_datetime(df['start_date'], errors='coerce').dt.year
    df = df.dropna(subset=['year'])
    df['year'] = df['year'].astype(int)
 
    # First year of each professional's career
    first_year = (
        df.groupby('person_mal_id')['year']
        .min()
        .reset_index(name='first_year')
    )
 
    # Distinct roles per professional
    roles_per_person = (
        df.groupby('person_mal_id')['position_clean']
        .nunique()
        .reset_index(name='distinct_roles')
    )
 
    merged = roles_per_person.merge(first_year, on='person_mal_id')
 
    # Bucket into decades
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


