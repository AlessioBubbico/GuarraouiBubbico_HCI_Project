import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots

BG    = '#0d1117'
PAPER = '#161b22'
FONT  = '#e6edf3'
GRID  = '#30363d'
ABGC  = 'rgba(22,27,34,0.92)'




##################################################
#    CHART 1 : historical timeline of formats    #
##################################################

def get_dataset_overview_chart(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path)
    df['year'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.year.astype('Int64')
    )
    df['decade'] = (df['year'] // 10 * 10).astype('Int64')

    # Identificazione dell'intervallo reale presente nel dataset
    min_year = df['year'].min()
    max_year = df['year'].max()
    total_titles = len(df)

    # Pannello Sinistro: Conteggio titoli per decade (Bar Chart)
    # Rimuoviamo il query statico per includere tutto l'intervallo
    decade_counts = (
        df.dropna(subset=['decade'])
        .groupby('decade')
        .size()
        .reset_index(name='count')
        .sort_values('decade')
    )
    decade_counts['decade'] = decade_counts['decade'].astype(int)
    decade_counts['label']  = decade_counts['decade'].astype(str) + 's'

    # Pannello Destro: Composizione per formato (Pie Chart)
    TYPE_GROUP = {
        'TV':'TV', 'Movie':'Movie', 'OVA':'OVA',
        'ONA':'ONA', 'Music':'Music', 'Special':'Special',
    }
    df['type_group'] = df['type'].map(TYPE_GROUP).fillna('Other')
    type_counts = (
        df.groupby('type_group')
        .size()
        .reset_index(name='count')
        .sort_values('count', ascending=False)
    )
    
    # Creazione Subplots
    fig = make_subplots(
        rows=1, cols=2,
        column_widths=[0.55, 0.45],
        subplot_titles=[
            f'Titles produced by decade ({min_year} - {max_year})',
            'Catalogue composition by format',
        ],
        specs=[[{'type': 'bar'}, {'type': 'domain'}]],
    )

    # Definizione colori (estesa per coprire più decadi se necessario)
    DECADE_COLORS = [
        '#1a2a3a','#1e3a5f','#1a5276','#1f618d',
        '#2e86c1','#3498db','#58a6ff','#79c0ff',
        '#a5d6ff','#c8e1ff'
    ]

    # Aggiunta Bar Chart
    fig.add_trace(go.Bar(
        x=decade_counts['label'],
        y=decade_counts['count'],
        marker_color=DECADE_COLORS * (len(decade_counts) // len(DECADE_COLORS) + 1),
        marker_line=dict(color='#0d1117', width=0.8),
        text=decade_counts['count'].apply(lambda v: f'{v:,}'),
        textposition='outside',
        hovertemplate='%{x}: %{y:,} titles<extra></extra>',
        showlegend=False,
    ), row=1, col=1)

    # Aggiunta Pie Chart
    fig.add_trace(go.Pie(
        labels=type_counts['type_group'],
        values=type_counts['count'],
        hole=0.5,
        marker=dict(
            colors=['#58a6ff','#3fb950','#d2a8ff',
                    '#ffa657','#f85149','#79c0ff','#8b949e'],
            line=dict(color='#0d1117', width=1.5),
        ),
        texttemplate='<b>%{label}</b><br>%{percent}',
        hovertemplate='<b>%{label}</b><br>%{value:,} titles<br>%{percent}<extra></extra>',
        showlegend=False,
    ), row=1, col=2)

    # Annotazione centrale dinamica
    fig.add_annotation(
        text=f'<b>{total_titles:,}</b><br>total titles',
        x=0.78, y=0.5,
        xref='paper', yref='paper',
        showarrow=False,
        font=dict(size=13),
    )

    # Layout finale (senza range fisso sull'asse Y)
    fig.update_layout(
        template='plotly_dark',
        margin=dict(t=70, b=50, l=60, r=40),
        title='The Anime Universe at a Glance',
        width=1200, height=480,
    )

    return fig




##################################################
#    CHART 2 : Scale of global audience          #
##################################################

def get_conquest_scale_chart(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path)
    df['year'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.year.astype('Int64')
    )

    yr = (
        df.dropna(subset=['year'])
        .query('1917 <= year <= 2025')
        .groupby('year')['members']
        .sum()
        .reset_index()
        .rename(columns={'members': 'annual'})
    )
    yr['year']       = yr['year'].astype(int)
    yr['cumulative'] = yr['annual'].cumsum()

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=yr['year'],
        y=yr['cumulative'],
        mode='lines',
        fill='tozeroy',
        fillcolor='rgba(88,166,255,0.08)',
        line=dict(color='#58a6ff', width=3),
        hovertemplate='%{x}: %{y:,.0f} total engagements<extra></extra>',
        name='Cumulative audience',
    ))

    fig.add_vrect(
        x0=1960, x1=1984,
        fillcolor='rgba(210,168,255,0.04)', line_width=0,
        annotation_text='Cinema & early TV',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.35)'),
    )
    fig.add_vrect(
        x0=1984, x1=1999,
        fillcolor='rgba(88,166,255,0.04)', line_width=0,
        annotation_text='VHS & OVA era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.35)'),
    )
    fig.add_vrect(
        x0=1999, x1=2012,
        fillcolor='rgba(63,185,80,0.04)', line_width=0,
        annotation_text='DVD & fansub era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.35)'),
    )
    fig.add_vrect(
        x0=2012, x1=2024,
        fillcolor='rgba(255,166,87,0.05)', line_width=0,
        annotation_text='Streaming era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.35)'),
    )

    fig.add_annotation(
        x=1988, y=13_634_884,
        text='<b>Akira & Totoro (1988)</b><br>First global films',
        showarrow=True, arrowhead=2, arrowcolor='#d2a8ff',
        ax=-20, ay=-60,
        font=dict(size=10, color='#d2a8ff'),
        bgcolor=ABGC, bordercolor='#d2a8ff', borderwidth=1, borderpad=5,
    )
    fig.add_annotation(
        x=1995, y=32_310_524,
        text='<b>Evangelion (1995)</b><br>Cultural turning point',
        showarrow=True, arrowhead=2, arrowcolor='#79c0ff',
        ax=80, ay=-50,
        font=dict(size=10, color='#79c0ff'),
        bgcolor=ABGC, bordercolor='#79c0ff', borderwidth=1, borderpad=5,
    )
    fig.add_annotation(
        x=2006, y=157_505_304,
        text='<b>Death Note (2006)</b><br>First internet-era global hit',
        showarrow=True, arrowhead=2, arrowcolor='#3fb950',
        ax=80, ay=-50,
        font=dict(size=10, color='#3fb950'),
        bgcolor=ABGC, bordercolor='#3fb950', borderwidth=1, borderpad=5,
    )
    fig.add_annotation(
        x=2013, y=444_216_267,
        text='<b>Attack on Titan (2013)</b><br>Mainstream breakthrough',
        showarrow=True, arrowhead=2, arrowcolor='#ffa657',
        ax=80, ay=-50,
        font=dict(size=10, color='#ffa657'),
        bgcolor=ABGC, bordercolor='#ffa657', borderwidth=1, borderpad=5,
    )
    fig.add_annotation(
        x=2020, y=914_685_407,
        text='<b>COVID lockdowns (2020)</b><br>Final acceleration',
        showarrow=True, arrowhead=2, arrowcolor='#f85149',
        ax=-80, ay=-50,
        font=dict(size=10, color='#f85149'),
        bgcolor=ABGC, bordercolor='#f85149', borderwidth=1, borderpad=5,
    )

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        margin=dict(t=70, b=50, l=80, r=40),
        title='How Anime Conquered the World — Cumulative Audience Engagements (1960–2024)',
        xaxis=dict(
            title='Year',
            gridcolor=GRID,
            zerolinecolor=GRID,
            dtick=5,
        ),
        yaxis=dict(
            title='Cumulative member-additions',
            gridcolor=GRID,
            zerolinecolor=GRID,
            tickformat=',.0f',
        ),
        showlegend=False,
        hovermode='x unified',
        width=1200,
        height=560,
    )
    return fig





##################################################
#    CHART 3 : Top 25Largest global audience     #
##################################################

def get_global_hits_scatter(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path)
    df['year'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.year.astype('Int64')
    )

    top25 = (
        df.dropna(subset=['year', 'score', 'members', 'genres'])
        .query('members >= 500_000 and 1960 <= year <= 2024')
        .nlargest(25, 'members')
        .copy()
    )
    top25['year'] = top25['year'].astype(int)
    top25['first_genre'] = top25['genres'].str.split(', ').str[0]

    # Expanded mapping — handles Supernatural, Award Winning correctly
    GENRE_MAP = {
        'Action'       : 'Action',
        'Drama'        : 'Drama',
        'Comedy'       : 'Comedy',
        'Adventure'    : 'Adventure',
        'Sports'       : 'Sports',
        'Mystery'      : 'Mystery',
        'Romance'      : 'Romance',
        'Supernatural' : 'Thriller / Supernatural',
        'Award Winning': 'Award Winning',
        'Sci-Fi'       : 'Sci-Fi',
    }
    top25['genre_label'] = top25['first_genre'].map(GENRE_MAP).fillna('Other')

    GENRE_COLORS = {
        'Action'                : '#f85149',
        'Drama'                 : '#58a6ff',
        'Comedy'                : '#e3b341',
        'Adventure'             : '#ffa657',
        'Sports'                : '#3fb950',
        'Mystery'               : '#56d364',
        'Romance'               : '#ff7eb6',
        'Thriller / Supernatural': '#d2a8ff',
        'Award Winning'         : '#79c0ff',
        'Sci-Fi'                : '#f0883e',
        'Other'                 : '#8b949e',
    }

    top25 = top25.sort_values('members', ascending=True)
    top25['label'] = top25['title'] + '  (' + top25['year'].astype(str) + ')'
    top25['color'] = top25['genre_label'].map(GENRE_COLORS)

    fig = go.Figure()

    fig.add_trace(go.Bar(
        x=top25['members'],
        y=top25['label'],
        orientation='h',
        marker_color=top25['color'],
        marker_line=dict(color=PAPER, width=0.6),
        customdata=top25[['title', 'year', 'score', 'genre_label']].values,
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            'Year: %{customdata[1]}<br>'
            'Members: %{x:,}<br>'
            'Score: %{customdata[2]}<br>'
            'Genre: %{customdata[3]}<extra></extra>'
        ),
    ))

    # Score as text annotation on each bar
    top25['score_label'] = top25['score'].apply(lambda v: f'⭐ {v:.2f}')
    fig.add_trace(go.Bar(
        x=[0] * len(top25),
        y=top25['label'],
        orientation='h',
        text=top25['score_label'],
        textposition='outside',
        textfont=dict(size=9, color='rgba(230,237,243,0.6)'),
        marker_color='rgba(0,0,0,0)',
        hoverinfo='skip',
        showlegend=False,
    ))

    # Era boundary vertical lines
    fig.add_vline(
        x=0, line_width=0,  # invisible anchor
    )
    fig.add_annotation(
        x=4_230_312 * 0.05, y=24,
        text='← Pre-streaming era titles still dominate the top',
        showarrow=False,
        font=dict(size=9, color='rgba(230,237,243,0.4)'),
        xanchor='left',
    )

    # Build manual legend via invisible scatter traces
    legend_genres = top25['genre_label'].unique()
    for genre in legend_genres:
        fig.add_trace(go.Bar(
            x=[None], y=[None],
            name=genre,
            marker_color=GENRE_COLORS.get(genre, '#8b949e'),
            showlegend=True,
        ))

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        margin=dict(t=70, b=50, l=320, r=80),
        title='The 25 Anime That Conquered the World — Ranked by Global Audience',
        xaxis=dict(
            title='Total member-additions',
            gridcolor=GRID,
            zerolinecolor=GRID,
            tickformat=',.0f',
        ),
        yaxis=dict(
            gridcolor=GRID,
            zerolinecolor=GRID,
            tickfont=dict(size=10),
        ),
        barmode='overlay',
        showlegend=True,
        legend=dict(
            bgcolor=ABGC,
            bordercolor=GRID,
            borderwidth=1,
            title='Primary Genre',
            font=dict(size=10),
        ),
        width=1200,
        height=700,
    )
    return fig

