import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from functools import reduce


BG    = '#0d1117'                  
PAPER = '#161b22'                 
FONT  = '#e6edf3'                  
GRID  = '#30363d'                  
ABGC  = 'rgba(22,27,34,0.92)'     
FORMAT_COLORS = {
    'TV': '#58a6ff',               
    'Movie': '#3fb950',             
    'OVA': '#d2a8ff',               
    'ONA': '#ffa657',              
    'Music': '#f85149',            
    'Special': '#79c0ff',           
    'TV Special': '#8b949e',       
    'CM': '#a371f7',               
    'PV': '#56d364',               
}
SEASON_MAP = {
    12: 'Winter', 1: 'Winter', 2: 'Winter',
    3: 'Spring', 4: 'Spring', 5: 'Spring',
    6: 'Summer', 7: 'Summer', 8: 'Summer',
    9: 'Fall', 10: 'Fall', 11: 'Fall',
}

TYPE_GROUP_MAP = {
    'TV': 'TV',
    'Movie': 'Movie',
    'OVA': 'OVA',
    'ONA': 'ONA',
    'Music': 'Music',
    'Special': 'Special',
}


def _load(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path)
    df['year'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.year.astype('Int64')
    )
    df['decade'] = (df['year'] // 10 * 10).astype('Int64')
    
    df['month'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.month
    )
    df['season'] = df['month'].map(SEASON_MAP)
    
    return df



# Graph of the prologue
def get_dataset_overview_chart(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path, parse_dates=['start_date'])
    df['year'] = df['start_date'].dt.year.astype('Int64')
    df['decade'] = (df['year'] // 10 * 10).astype('Int64')

    min_year = df['year'].min()
    max_year = df['year'].max()
    total_titles = len(df)

    decade_counts = (
        df.dropna(subset=['decade'])
        .groupby('decade')
        .size()
        .reset_index(name='count')
        .sort_values('decade')
    )
    decade_counts['decade'] = decade_counts['decade'].astype(int)
    decade_counts['label'] = decade_counts['decade'].astype(str) + 's'

    df['type_group'] = df['type'].map(TYPE_GROUP_MAP).fillna('Other')
    type_counts = (
        df.groupby('type_group')
        .size()
        .reset_index(name='count')
        .sort_values('count', ascending=False)
    )
    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=[
            f'Titles produced by decade',
            'Catalogue composition by format',
        ],
        specs=[[{'type': 'bar'}, {'type': 'domain'}]],
    )
    DECADE_COLORS = [
        '#1a2a3a', '#1e3a5f', '#1a5276', '#1f618d',
        '#2e86c1', '#3498db', '#58a6ff', '#79c0ff',
        '#a5d6ff', '#c8e1ff'
    ]
    formatted_counts = (decade_counts['count']
                        .astype(str)
                        .str.replace(r'(\d)(?=(\d{3})+(?!\d))', r'\1,', regex=True))
    fig.add_trace(go.Bar(
        x=decade_counts['label'],
        y=decade_counts['count'],
        marker_color=DECADE_COLORS * (len(decade_counts) // len(DECADE_COLORS) + 1),
        marker_line=dict(color=BG, width=0.8),
        text=formatted_counts,
        textposition='outside',
        hovertemplate='%{x}: %{y:,} titles<extra></extra>',
        showlegend=False,
    ), row=1, col=1)

    colors_series = type_counts['type_group'].map(FORMAT_COLORS).fillna('#8b949e')
    fig.add_trace(go.Pie(
        labels=type_counts['type_group'],
        values=type_counts['count'],
        hole=0.5,
        marker=dict(
            colors=colors_series.tolist(),
            line=dict(color=BG, width=1.5),
        ),
        texttemplate='<b>%{label}</b><br>%{percent}',
        hovertemplate='<b>%{label}</b><br>%{value:,} titles<br>%{percent}<extra></extra>',
        showlegend=False,
    ), row=1, col=2)
    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        margin=dict(t=70, b=50, l=60, r=40),
        title='The Anime Universe',
        width=1200, height=480,
    )

    return fig


# Graph of the historical history of anime 
def get_historical_formats_chart(path='../data/optimized/details_optimized.csv'):

    df = _load(path)
    
    subset = df.dropna(subset=['year', 'type']).copy()
    min_year = int(subset['year'].min())
    max_year = int(subset['year'].max())
    yr_fmt = (
        subset[(subset['year'] >= min_year) & (subset['year'] <= max_year)]
        .groupby(['year', 'type'])
        .size()
        .reset_index(name='count')
    )
    yr_fmt['year'] = yr_fmt['year'].astype(int)
    
    fig = go.Figure()
    extended_colors = {
        'TV': '#58a6ff',
        'Movie': '#3fb950',
        'OVA': '#d2a8ff',
        'ONA': '#ffa657',
        'Special': '#79c0ff',
        'Music': '#f85149',
        'TV Special': '#8b949e',
        'CM': '#a371f7',
        'PV': '#56d364',
    }
    
    primary_formats = {'TV', 'Movie', 'OVA', 'ONA'}
    
    all_formats = sorted(yr_fmt['type'].unique())
    
    def add_format_trace(fmt):
        fmt_data = yr_fmt[yr_fmt['type'] == fmt].sort_values('year')
        color = extended_colors.get(fmt, '#8b949e')
        width = 3 if fmt in primary_formats else 1.5
        fig.add_trace(go.Scatter(
            x=fmt_data['year'],
            y=fmt_data['count'],
            mode='lines',
            name=fmt,
            line=dict(color=color, width=width),
            fill=None,
            hovertemplate=f'<b>{fmt}</b><br>Year: %{{x}}<br>Titles: %{{y}}<extra></extra>',
        ))
    np.vectorize(add_format_trace)(all_formats)
    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        margin=dict(t=120, b=70, l=80, r=50),
        title='<b>Anime Production Trend</b><br>' +
              '<sub>Annual anime output by format</sub>',
        xaxis=dict(
            title='Year',
            gridcolor=GRID,
            zerolinecolor=GRID,
            dtick=10,
            showgrid=True,
        ),
        yaxis=dict(
            title='Titles produced annually',
            gridcolor=GRID,
            zerolinecolor=GRID,
            showgrid=True,
        ),
        legend=dict(
            bgcolor=ABGC,
            bordercolor=GRID,
            borderwidth=1,
            x=0.02,
            y=0.98,
        ),
        hovermode='x unified',
        width=1500,
        height=1000,
    )
    
    return fig



# Graph of the anime released each season by year 
def get_seasonal_production_patterns(path='../data/optimized/details_optimized.csv'):

    details_df = pd.read_csv(path)
    seasonal_df = details_df.dropna(subset=['year', 'season']).copy()
    seasonal_df['year'] = seasonal_df['year'].astype(int)
    
    def create_format_heatmap(format_type, format_label, color_scale):
        format_df = seasonal_df[seasonal_df['type'] == format_type]
        
        # Aggregate by season and year
        season_agg = format_df.groupby(['season', 'year'], as_index=False).size()
        season_agg.rename(columns={'size': 'count'}, inplace=True)
        pivot_data = season_agg.pivot(index='season', columns='year', values='count').fillna(0)
        season_order = ['winter', 'spring', 'summer', 'fall']
        
        def get_valid_season(s):
            return s if s in pivot_data.index else None
        
        valid_seasons = pd.Series(season_order).apply(get_valid_season).dropna().tolist()
        pivot_data = pivot_data.reindex(valid_seasons)
        
        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns.astype(int),
            y=pivot_data.index.str.capitalize(),
            colorscale=color_scale,
            hovertemplate='<b>%{y}</b><br>Year: %{x}<br>' + format_label + ' Released: %{z:,.0f}<extra></extra>',
            colorbar=dict(title=f'{format_label}<br>Count', thickness=20, len=0.7),
        ))
        
        fig.update_layout(
            paper_bgcolor=PAPER, plot_bgcolor=PAPER,
            font=dict(color=FONT, family='Inter, sans-serif', size=11),
            title=f'<b>{format_label} Seasonal Production Heatmap</b><br><sub>Bright = High Production Season</sub>',
            xaxis=dict(title='Year', dtick=5),
            yaxis=dict(title='Season'),
            width=1400, height=500,
        )
        return fig
    
    fig_tv = create_format_heatmap('TV', 'TV Series', 'Blues')
    fig_movie = create_format_heatmap('Movie', 'Movies', 'Greens')
    fig_ona = create_format_heatmap('ONA', 'ONA (Streaming)', 'Oranges')
    
    return fig_tv, fig_movie, fig_ona




