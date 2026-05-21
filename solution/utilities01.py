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
    


'''
# heatmaps of the seasonal production patterns
def get_seasonal_production_patterns(path=None, shared_color_scale=True):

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

    global_zmax = grouped['count'].max()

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

        fig = go.Figure(data=go.Heatmap(
            z=pivot_data.values,
            x=pivot_data.columns,
            y=pivot_data.index,
            zmin=0,
            zmax=global_zmax,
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
'''

def get_catalogue_seasonal_pressure_heatmap(path=None, maturity_threshold=0.10):
   
    df = _load(path)

    season_order = ['Winter', 'Spring', 'Summer', 'Fall']

    seasonal_df = df.dropna(subset=['year', 'season']).copy()
    seasonal_df['year'] = seasonal_df['year'].astype(int)

    annual_counts = (
        seasonal_df
        .groupby('year')
        .size()
        .reset_index(name='annual_titles')
    )

    max_annual_titles = annual_counts['annual_titles'].max()

    mature_years = annual_counts[
        annual_counts['annual_titles'] >= max_annual_titles * maturity_threshold
    ]

    min_year = int(mature_years['year'].min())
    max_year = int(seasonal_df['year'].max())

    seasonal_df = seasonal_df[
        (seasonal_df['year'] >= min_year) &
        (seasonal_df['year'] <= max_year)
    ].copy()

    all_years = pd.Index(
        np.arange(min_year, max_year + 1),
        name='year'
    )

    full_index = pd.MultiIndex.from_product(
        [season_order, all_years],
        names=['season', 'year']
    )

    season_counts = (
        seasonal_df
        .groupby(['season', 'year'])
        .size()
        .rename('count')
        .reindex(full_index, fill_value=0)
        .reset_index()
    )

    pivot_data = (
        season_counts
        .pivot(index='season', columns='year', values='count')
        .reindex(season_order)
    )

    fig = px.imshow(
        pivot_data,
        labels=dict(
            x='Release year',
            y='Season',
            color='Titles released'
        ),
        color_continuous_scale=[
            [0.00, '#fff7bc'],
            [0.20, '#fee391'],
            [0.40, '#fec44f'],
            [0.60, '#fe9929'],
            [0.80, '#ec7014'],
            [1.00, '#b10026'],
        ],
        text_auto=True,
        aspect='auto',
        title=(
            '<b>The Seasonal Pressure of Anime Production</b><br>'
            f'<sub>Full catalogue releases by season and year ({min_year}–{max_year})</sub>'
        )
    )

    fig.update_traces(
        hovertemplate=(
            '<b>%{y}</b><br>'
            'Year: %{x}<br>'
            'Titles released: %{z:,}'
            '<extra></extra>'
        ),
        textfont=dict(size=9, color='#24292f')
    )

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        width=1450,
        height=620,
        margin=dict(t=95, b=75, l=90, r=90),
        coloraxis_colorbar=dict(
            title='Titles released',
            thickness=18,
            len=0.75,
            outlinewidth=0,
            tickfont=dict(color=FONT)
        ),
        xaxis=dict(
            title='Release year',
            dtick=1,
            tickangle=-90,
            showgrid=False,
            zeroline=False,
            color=FONT
        ),
        yaxis=dict(
            title='Season',
            categoryorder='array',
            categoryarray=season_order,
            showgrid=False,
            zeroline=False,
            color=FONT
        )
)

    return fig


def get_tv_episode_architecture_sankey(path=None):

    df = _load(path)

    tv = df[['mal_id', 'title', 'type', 'status', 'episodes', 'year']].copy()
    tv['episodes'] = pd.to_numeric(tv['episodes'], errors='coerce')

    tv = tv.dropna(subset=['year', 'episodes'])
    tv['year'] = tv['year'].astype(int)

    tv = tv[
        (tv['type'] == 'TV') &
        (tv['episodes'] > 0)
    ].copy()

    if 'status' in tv.columns:
        tv = tv[tv['status'] == 'Finished Airing'].copy()

    tv['decade_num'] = (tv['year'] // 10) * 10
    tv['decade'] = tv['decade_num'].astype(str) + 's'

    episode_labels = [
        'Short / irregular (1–9)',
        'One-cour (10–14)',
        'Extended / two-cour (15–26)',
        'Long-running (27+)'
    ]

    tv['episode_class'] = pd.cut(
        tv['episodes'],
        bins=[0, 9, 14, 26, np.inf],
        labels=episode_labels,
        include_lowest=True
    )

    flows = (
        tv.groupby(['decade_num', 'decade', 'episode_class'], observed=False)
        .size()
        .reset_index(name='count')
    )

    flows = flows[flows['count'] > 0].copy()
    flows['episode_class'] = flows['episode_class'].astype(str)

    decade_totals = (
        flows.groupby('decade')['count']
        .sum()
        .reset_index(name='decade_total')
    )

    flows = flows.merge(decade_totals, on='decade', how='left')
    flows['share_in_decade'] = flows['count'] / flows['decade_total'] * 100

    decade_nodes = (
        flows[['decade_num', 'decade']]
        .drop_duplicates()
        .sort_values('decade_num')
        .rename(columns={'decade': 'label'})
        [['label']]
    )

    episode_nodes = pd.DataFrame({'label': episode_labels})

    nodes = (
        pd.concat([decade_nodes, episode_nodes], ignore_index=True)
        .drop_duplicates()
        .reset_index(drop=True)
    )

    nodes['node_id'] = np.arange(len(nodes))

    source_map = nodes.rename(columns={
        'label': 'decade',
        'node_id': 'source'
    })

    target_map = nodes.rename(columns={
        'label': 'episode_class',
        'node_id': 'target'
    })

    flows = flows.merge(
        source_map[['decade', 'source']],
        on='decade',
        how='left'
    )

    flows = flows.merge(
        target_map[['episode_class', 'target']],
        on='episode_class',
        how='left'
    )

    node_color_map = {
        'Short / irregular (1–9)': '#8b949e',
        'One-cour (10–14)': '#58a6ff',
        'Extended / two-cour (15–26)': '#3fb950',
        'Long-running (27+)': '#d2a8ff'
    }

    link_color_map = {
        'Short / irregular (1–9)': 'rgba(139,148,158,0.35)',
        'One-cour (10–14)': 'rgba(88,166,255,0.45)',
        'Extended / two-cour (15–26)': 'rgba(63,185,80,0.45)',
        'Long-running (27+)': 'rgba(210,168,255,0.45)'
    }

    nodes['color'] = nodes['label'].map(node_color_map).fillna('#30363d')
    flows['link_color'] = flows['episode_class'].map(link_color_map).fillna(
        'rgba(139,148,158,0.25)'
    )

    customdata = np.column_stack((
        flows['decade'],
        flows['episode_class'],
        flows['count'],
        flows['share_in_decade'].round(1)
    ))

    fig = go.Figure(data=[go.Sankey(
        arrangement='snap',
        node=dict(
            pad=18,
            thickness=18,
            line=dict(color=BG, width=0.7),
            label=nodes['label'],
            color=nodes['color'],
            hovertemplate='<b>%{label}</b><extra></extra>'
        ),
        link=dict(
            source=flows['source'],
            target=flows['target'],
            value=flows['share_in_decade'],
            color=flows['link_color'],
            customdata=customdata,
            hovertemplate=(
                '<b>%{customdata[0]} → %{customdata[1]}</b><br>'
                'Share within decade: %{customdata[3]}%<br>'
                'TV titles: %{customdata[2]:,}'
                '<extra></extra>'
            )
        )
    )])

    fig.update_layout(
        title=(
            '<b>From Long Runs to Modular Seasons</b><br>'
            '<sub>Episode architecture of finished TV anime, normalized by decade</sub>'
        ),
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        width=1450,
        height=650,
        margin=dict(t=90, b=40, l=40, r=40)
    )

    return fig


SOURCE_GROUP_MAP = {
    'Manga': 'Manga',
    'Web manga': 'Manga',
    '4-koma manga': 'Manga',
    'Light novel': 'Light novel',
    'Novel': 'Novel',
    'Book': 'Novel',
    'Picture book': 'Novel',
    'Visual novel': 'Visual novel',
    'Game': 'Game',
    'Original': 'Original',
    'Other': 'Other',
    'Unknown': 'Unknown'
}

def get_source_evolution_bubble_matrix(path=None):
    """
    Creates a bubble matrix showing how anime source material changed by decade.

    Research question:
    Where did anime's expanding production pipeline find its stories,
    and how did that narrative supply change over time?

    No explicit for-loops or list comprehensions are used.
    """

    df = _load(path)

    source_df = df[['mal_id', 'source', 'decade']].copy()

    source_df = source_df.dropna(subset=['decade'])
    source_df['decade'] = source_df['decade'].astype(int)
    source_df['decade_label'] = source_df['decade'].astype(str) + 's'

    source_df['source'] = source_df['source'].fillna('Unknown')
    source_df['source_group'] = source_df['source'].replace(SOURCE_GROUP_MAP)
    source_df['source_group'] = source_df['source_group'].fillna('Other')

    bubble_df = (
        source_df
        .groupby(['decade', 'decade_label', 'source_group'], observed=False)
        .agg(title_count=('mal_id', 'count'))
        .reset_index()
    )

    decade_totals = (
        bubble_df
        .groupby('decade_label')['title_count']
        .sum()
        .reset_index(name='decade_total')
    )

    bubble_df = bubble_df.merge(decade_totals, on='decade_label', how='left')
    bubble_df['share_in_decade'] = (
        bubble_df['title_count'] / bubble_df['decade_total'] * 100
    )

    source_order = (
        bubble_df
        .groupby('source_group')['title_count']
        .sum()
        .sort_values(ascending=True)
        .index
        .tolist()
    )

    decade_order = (
        bubble_df[['decade', 'decade_label']]
        .drop_duplicates()
        .sort_values('decade')
        ['decade_label']
        .tolist()
    )

    fig = px.scatter(
        bubble_df,
        x='decade_label',
        y='source_group',
        size='title_count',
        color='source_group',
        category_orders={
            'decade_label': decade_order,
            'source_group': source_order
        },
        size_max=55,
        labels={
            'decade_label': 'Release decade',
            'source_group': 'Source material',
            'title_count': 'Titles',
            'share_in_decade': 'Share within decade'
        },
        title='<b>The Adaptation Engine</b><br><sub>Evolution of anime source material by decade</sub>',
        color_discrete_sequence=[
            '#58a6ff',
            '#3fb950',
            '#d2a8ff',
            '#ffa657',
            '#f85149',
            '#79c0ff',
            '#8b949e',
            '#a371f7'
        ],
        custom_data=['title_count', 'share_in_decade']
    )

    fig.update_traces(
        marker=dict(
            opacity=0.78,
            line=dict(width=1, color=BG)
        ),
        hovertemplate=(
            '<b>%{y}</b><br>'
            'Decade: %{x}<br>'
            'Titles: %{customdata[0]:,}<br>'
            'Share within decade: %{customdata[1]:.1f}%'
            '<extra></extra>'
        )
    )

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        width=1450,
        height=700,
        margin=dict(t=95, b=70, l=150, r=60),
        showlegend=False,
        xaxis=dict(
            title='Release decade',
            gridcolor=GRID,
            zeroline=False
        ),
        yaxis=dict(
            title='Source material',
            gridcolor=GRID,
            zeroline=False
        )
    )

    return fig