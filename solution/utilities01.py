import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
from functools import reduce
from pathlib import Path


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


def _load(path=None):
    if path is None:
        path = Path(__file__).resolve().parent.parent / 'data' / 'optimized' / 'details_optimized.csv'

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
def get_dataset_overview_chart(path=None):
    df = _load(path)

    min_year = int(df['year'].min())
    max_year = int(df['year'].max())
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
def get_historical_formats_chart(path=None):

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
    for fmt in all_formats:
        add_format_trace(fmt)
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
    

def get_seasonal_rhythm_heatmap(path=None, start_year=1960, anime_type=None):
    df = _load(path)

    subset = df.dropna(subset=['year', 'season']).copy()
    subset['year'] = subset['year'].astype(int)
    subset = subset[subset['year'] >= start_year]

    if anime_type is not None:
        subset = subset[subset['type'] == anime_type]

    season_order = ['Winter', 'Spring', 'Summer', 'Fall']

    seasonal_counts = (
        subset.groupby(['season', 'year'])
        .size()
        .reset_index(name='count')
    )

    pivot = (
        seasonal_counts
        .pivot(index='season', columns='year', values='count')
        .fillna(0)
        .reindex(season_order)
    )

    title_type = "All formats" if anime_type is None else anime_type

    fig = go.Figure(data=go.Heatmap(
        z=pivot.values,
        x=pivot.columns,
        y=pivot.index,
        colorscale='Blues',
        colorbar=dict(title='Titles released'),
        hovertemplate=(
            '<b>%{y}</b><br>' +
            'Year: %{x}<br>' +
            'Titles released: %{z:,.0f}' +
            '<extra></extra>'
        )
    ))

    fig.update_layout(
        title=(
            f'<b>The Seasonalization of Anime Production</b><br>'
            f'<sub>Release density by season and year — {title_type}</sub>'
        ),
        paper_bgcolor=PAPER,
        plot_bgcolor=PAPER,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        width=1400,
        height=520,
        margin=dict(t=80, b=50, l=80, r=40),
        xaxis=dict(
            title='Release year',
            dtick=5,
            showgrid=False
        ),
        yaxis=dict(
            title='Broadcast season'
        )
    )

    return fig






#############################################
def get_seasonal_production_patterns(path=None, shared_color_scale=False):
    """
    Creates three seasonal production heatmaps for TV, Movie and ONA.

    The charts use:
    - the same x-axis range, computed from the dataset
    - the same season order
    - consistent layout and styling
    - optional shared color scale
    """

    details_df = _load(path)

    season_order = ['Winter', 'Spring', 'Summer', 'Fall']
    selected_formats = ['TV', 'Movie', 'ONA']

    format_config = {
        'TV': {
            'label': 'TV Series',
            'colorscale': [
                [0.0, '#f0f6fc'],
                [0.2, '#c9dff0'],
                [0.4, '#8bbbd9'],
                [0.6, '#4f91c7'],
                [0.8, '#2166ac'],
                [1.0, '#08306b'],
            ],
        },
        'Movie': {
            'label': 'Movies',
            'colorscale': [
                [0.0, '#f0f6fc'],
                [0.2, '#d9ead3'],
                [0.4, '#a8ddb5'],
                [0.6, '#74c476'],
                [0.8, '#238b45'],
                [1.0, '#005a32'],
            ],
        },
        'ONA': {
            'label': 'ONA',
            'colorscale': [
                [0.0, '#f0f6fc'],
                [0.2, '#fee6ce'],
                [0.4, '#fdae6b'],
                [0.6, '#f16913'],
                [0.8, '#d94801'],
                [1.0, '#8c2d04'],
            ],
        },
    }

    df = details_df.dropna(subset=['year', 'season', 'type']).copy()
    df = df[df['type'].isin(selected_formats)].copy()

    df['year'] = df['year'].astype(int)

    min_year = int(df['year'].min())
    max_year = int(df['year'].max())
    all_years = list(range(min_year, max_year + 1))

    grouped = (
        df.groupby(['type', 'season', 'year'])
        .size()
        .reset_index(name='count')
    )

    global_zmax = grouped['count'].max() if shared_color_scale else None

    def create_format_heatmap(format_type):
        config = format_config[format_type]

        format_counts = grouped[grouped['type'] == format_type].copy()

        full_index = pd.MultiIndex.from_product(
            [season_order, all_years],
            names=['season', 'year']
        )

        pivot_data = (
            format_counts
            .set_index(['season', 'year'])['count']
            .reindex(full_index, fill_value=0)
            .reset_index()
            .pivot(index='season', columns='year', values='count')
            .reindex(season_order)
        )

        zmax = global_zmax if shared_color_scale else pivot_data.values.max()

        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            zmin=0,
            zmax=zmax,
            colorscale=config['colorscale'],
            colorbar=dict(
                title='Count',
                thickness=18,
                len=0.70,
                outlinewidth=0,
                tickfont=dict(color=FONT),
            ),
            hovertemplate=(
                '<b>%{y}</b><br>'
                'Year: %{x}<br>'
                'Titles: %{z:,.0f}'
                '<extra></extra>'
            )
        ))

        fig.update_layout(
            paper_bgcolor=PAPER,
            plot_bgcolor=BG,
            font=dict(color=FONT, family='Inter, sans-serif', size=11),
            title=f'<b>{config["label"]} Seasonal Production</b>',
            width=1450,
            height=420,
            margin=dict(t=70, b=50, l=80, r=80),
            xaxis=dict(
                title='Release year',
                range=[min_year - 0.5, max_year + 0.5],
                dtick=5,
                showgrid=False,
                zeroline=False,
                color=FONT,
            ),
            yaxis=dict(
                title='Season',
                categoryorder='array',
                categoryarray=season_order,
                showgrid=False,
                zeroline=False,
                color=FONT,
            )
        )

        return fig

    return (
        create_format_heatmap('TV'),
        create_format_heatmap('Movie'),
        create_format_heatmap('ONA')
    )