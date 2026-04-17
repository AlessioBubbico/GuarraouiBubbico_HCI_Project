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



# CHART 1 : historical timeline of formats 
def get_historical_formats_chart():
    details_df = pd.read_csv('../data/optimized/details_optimized.csv')
    
    
    details_df['year'] = pd.to_datetime(details_df['start_date'], errors='coerce').dt.year
    
    formats_to_keep = ['TV', 'OVA', 'Movie', 'ONA']
    historical_df = details_df[details_df['type'].isin(formats_to_keep)].dropna(subset=['year'])
    
    timeline_df = historical_df.groupby(['year', 'type'], as_index=False).size()
    timeline_df.rename(columns={'size': 'production_count'}, inplace=True)
    
    historical_df_sorted = timeline_df.sort_values(by=['year', 'type'])
    
    fig_timeline = px.line(
        historical_df_sorted,
        x='year',
        y='production_count',
        color='type',
        title='Macroeconomic Evolution of Anime: Detailed Production Volume by Format',
        labels={
            'year': 'Release Year', 
            'production_count': 'Total Productions',
            'type': 'Media Format'
        },
        template='plotly_dark'
    )
    
    fig_timeline.update_traces(line=dict(width=3))
    
    fig_timeline.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        width=1200, 
        height=800
    )
    
    return fig_timeline



# CHART 2 : Scale of global audience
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



#CHART 3: titles that became global hits
def get_global_hits_scatter(path='../data/optimized/details_optimized.csv'):
    df = pd.read_csv(path)
    df['year'] = (
        pd.to_datetime(df['start_date'], errors='coerce', utc=True)
        .dt.year.astype('Int64')
    )

    hits = (
        df.dropna(subset=['year', 'score', 'members', 'genres'])
        .query('members >= 500_000 and 1917 <= year <= 2025')
        .copy()
    )
    hits['year']        = hits['year'].astype(int)
    hits['first_genre'] = hits['genres'].str.split(', ').str[0]

    TOP_GENRES = ['Action', 'Drama', 'Comedy', 'Adventure',
                  'Sports', 'Mystery', 'Romance']
    hits['genre_group'] = hits['first_genre'].where(
        hits['first_genre'].isin(TOP_GENRES), 'Other'
    )

    GENRE_COLORS = {
        'Action'   : '#f85149',
        'Drama'    : '#58a6ff',
        'Comedy'   : '#e3b341',
        'Adventure': '#ffa657',
        'Sports'   : '#3fb950',
        'Mystery'  : '#56d364',
        'Romance'  : '#ff7eb6',
        'Other'    : '#8b949e',
    }

    top_title = hits.nlargest(1, 'members').iloc[0]

    fig = px.scatter(
        hits,
        x='year',
        y='members',
        color='genre_group',
        size='score',
        size_max=30,
        color_discrete_map=GENRE_COLORS,
        hover_name='title',
        custom_data=['title', 'year', 'members', 'score', 'genre_group'],
        labels={
            'year'       : 'Year',
            'members'    : 'Total members',
            'genre_group': 'Genre',
        },
        title='The Titles That Conquered the World — 494 Anime with 500K+ Members (1986–2024)',
    )

    fig.update_traces(
        marker=dict(opacity=0.82, line=dict(color=PAPER, width=0.8)),
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            'Year: %{customdata[1]}<br>'
            'Members: %{customdata[2]:,}<br>'
            'Score: %{customdata[3]}<br>'
            'Genre: %{customdata[4]}<extra></extra>'
        ),
    )

    fig.add_vrect(
        x0=1984, x1=1999,
        fillcolor='rgba(210,168,255,0.05)', line_width=0,
        annotation_text='VHS & OVA era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.3)'),
    )
    fig.add_vrect(
        x0=1999, x1=2012,
        fillcolor='rgba(88,166,255,0.05)', line_width=0,
        annotation_text='DVD & fansub era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.3)'),
    )
    fig.add_vrect(
        x0=2012, x1=2024,
        fillcolor='rgba(255,166,87,0.06)', line_width=0,
        annotation_text='Streaming era',
        annotation_position='top left',
        annotation_font=dict(size=9, color='rgba(230,237,243,0.3)'),
    )

    fig.add_annotation(
        x=1988, y=928_332,
        text='<b>Akira (1988)</b>',
        showarrow=True, arrowhead=2,
        arrowcolor='#d2a8ff', ax=-70, ay=-40,
        font=dict(size=9, color='#d2a8ff'),
        bgcolor=ABGC, bordercolor='#d2a8ff', borderwidth=1, borderpad=4,
    )
    fig.add_annotation(
        x=1995, y=1_962_199,
        text='<b>Evangelion (1995)</b>',
        showarrow=True, arrowhead=2,
        arrowcolor='#79c0ff', ax=90, ay=-40,
        font=dict(size=9, color='#79c0ff'),
        bgcolor=ABGC, bordercolor='#79c0ff', borderwidth=1, borderpad=4,
    )
    fig.add_annotation(
        x=int(top_title['year']), y=top_title['members'],
        text=f"<b>{top_title['title']}</b><br>{top_title['members']:,} members",
        showarrow=True, arrowhead=2,
        arrowcolor='#f85149', ax=70, ay=-45,
        font=dict(size=9, color='#f85149'),
        bgcolor=ABGC, bordercolor='#f85149', borderwidth=1, borderpad=4,
    )

    fig.update_layout(
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=11),
        margin=dict(t=70, b=50, l=70, r=40),
        xaxis=dict(title='Year', gridcolor=GRID, zerolinecolor=GRID, dtick=4),
        yaxis=dict(title='Total members', gridcolor=GRID, zerolinecolor=GRID),
        legend=dict(
            bgcolor=ABGC, bordercolor=GRID,
            borderwidth=1, title='Primary Genre',
        ),
        hovermode='closest',
        width=1200,
        height=620,
    )
    return fig