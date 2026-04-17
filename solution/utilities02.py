    
import pandas as pd
import plotly.express as px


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



# ─────────────────────────────────────────────────────────────────────────────
# CHART 6 — source material violin plot
# ─────────────────────────────────────────────────────────────────────────────
def get_source_violin_chart(path='../data/optimized/details_optimized.csv'):
    df = _load(path)

    SOURCE_ORDER = [
        'Light novel', 'Novel', 'Web manga', 'Manga',
        '4-koma manga', 'Visual novel', 'Game', 'Original'
    ]
    COLORS = [
        '#58a6ff', '#3fb950', '#79c0ff', '#2ea043',
        '#388bfd', '#d2a8ff', '#ffa657', '#f85149'
    ]

    plot_df = (
        df.dropna(subset=['source', 'score'])
        .query('source in @SOURCE_ORDER and score > 0')
        .copy()
    )

    fig = go.Figure()

    pd.DataFrame({'src': SOURCE_ORDER, 'col': COLORS}).apply(
        lambda r: fig.add_trace(go.Violin(
            y=plot_df.loc[plot_df['source'] == r.src, 'score'],
            x=plot_df.loc[plot_df['source'] == r.src, 'source'],
            name=r.src,
            box_visible=True,
            meanline_visible=True,
            fillcolor=r.col,
            line_color='white',
            opacity=0.75,
            showlegend=False,
            hovertemplate=f'<b>{r.src}</b><br>Score: %{{y:.2f}}<extra></extra>',
        )),
        axis=1
    )

    # Median reference line
    fig.add_hline(
        y=plot_df['score'].median(),
        line_dash='dot', line_color='#8b949e',
        annotation_text=f'Overall median: {plot_df["score"].median():.2f}',
        annotation_font=dict(color='#8b949e', size=10),
        annotation_position='top right',
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text=(
                '<b>Score Distribution by Source Material</b><br>'
                '<sup>Box = IQR · White line = mean · Width = density of titles at that score</sup>'
            ),
            font_size=15, x=0.01,
        ),
        xaxis=dict(
            title='Source Material',
            categoryorder='array',
            categoryarray=SOURCE_ORDER,
            gridcolor=GRID,
        ),
        yaxis=dict(
            title='MAL Score',
            range=[1, 10],
            dtick=1,
            gridcolor=GRID,
        ),
        violinmode='overlay',
        width=1050, height=500,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CHART 7 — genre score bubble chart
# ─────────────────────────────────────────────────────────────────────────────
def get_genre_score_chart(path='../data/optimized/details_optimized.csv'):
    df = _load(path)

    genres_exp = (
        df.assign(genre=df['genres'].fillna('').str.split(', '))
        .explode('genre')
        .query('genre != ""')
        .dropna(subset=['score'])
    )

    genre_agg = (
        genres_exp
        .groupby('genre', observed=True)
        .agg(count=('mal_id', 'count'), avg_score=('score', 'mean'))
        .query('count >= 80')
        .reset_index()
        .sort_values('avg_score', ascending=False)
    )

    fig = px.scatter(
        genre_agg,
        x='avg_score',
        y='count',
        size='count',
        color='avg_score',
        text='genre',
        color_continuous_scale='RdYlGn',
        range_color=[6.0, 7.4],
        size_max=60,
        log_y=True,
        title=(
            '<b>Genre Quality vs. Volume — Who Scores Best and Who Dominates?</b><br>'
            '<sup>Bubble size = number of titles · Colour = avg MAL score · Y axis log scale</sup>'
        ),
        labels={
            'avg_score': 'Average MAL Score',
            'count': 'Number of Titles (log scale)',
            'genre': 'Genre',
        },
    )

    fig.update_traces(
        textposition='top center',
        textfont=dict(size=9, color=FONT),
        marker=dict(opacity=0.82, line=dict(width=0.5, color='rgba(255,255,255,0.2)')),
        hovertemplate=(
            '<b>%{text}</b><br>'
            'Avg score: %{x:.3f}<br>'
            'Titles: %{y:,}<extra></extra>'
        ),
    )

    fig.add_vline(
        x=genre_agg['avg_score'].mean(),
        line_dash='dot', line_color='#8b949e',
        annotation_text=f'Genre avg: {genre_agg["avg_score"].mean():.2f}',
        annotation_font=dict(size=9, color='#8b949e'),
        annotation_position='top left',
    )

    fig.update_layout(
        **{k: v for k, v in BASE_LAYOUT.items()},
        xaxis=dict(title='Average MAL Score', gridcolor=GRID, dtick=0.1),
        yaxis=dict(title='Number of Titles (log)', gridcolor=GRID),
        coloraxis_showscale=False,
        width=1050, height=560,
        title_font_size=14,
    )
    return fig


# ─────────────────────────────────────────────────────────────────────────────
# CHART 8 — studio quality bar chart
# ─────────────────────────────────────────────────────────────────────────────
def get_studio_quality_chart(path='../data/optimized/details_optimized.csv'):
    df = _load(path)

    studios_exp = (
        df.assign(studio=df['studios'].fillna('').str.split(', '))
        .explode('studio')
        .query('studio != ""')
        .dropna(subset=['score'])
    )

    studio_agg = (
        studios_exp
        .groupby('studio', observed=True)
        .agg(
            count         =('mal_id',   'count'),
            avg_score     =('score',    'mean'),
            total_members =('members',  'sum'),
        )
        .query('count >= 20')
        .nlargest(15, 'avg_score')
        .reset_index()
        .sort_values('avg_score', ascending=True)
    )

    fig = go.Figure()

    fig.add_trace(go.Bar(
        y=studio_agg['studio'],
        x=studio_agg['avg_score'],
        orientation='h',
        marker=dict(
            color=studio_agg['total_members'],
            colorscale='Blues',
            showscale=True,
            colorbar=dict(
                title='Total<br>Members',
                tickfont=dict(color=FONT, size=9),
                titlefont=dict(color=FONT, size=10),
                x=1.01,
            ),
            line=dict(width=0.4, color='rgba(255,255,255,0.15)'),
        ),
        text=studio_agg['avg_score'].round(2),
        textposition='outside',
        textfont=dict(size=10, color=FONT),
        customdata=studio_agg[['count', 'total_members']].values,
        hovertemplate=(
            '<b>%{y}</b><br>'
            'Avg score: %{x:.3f}<br>'
            'Titles: %{customdata[0]:,}<br>'
            'Total members: %{customdata[1]:,.0f}<extra></extra>'
        ),
    ))

    fig.add_vline(
        x=studio_agg['avg_score'].mean(),
        line_dash='dot', line_color='#ffa657',
        annotation_text='Top-15 avg',
        annotation_font=dict(size=9, color='#ffa657'),
        annotation_position='top right',
    )

    fig.update_layout(
        **BASE_LAYOUT,
        title=dict(
            text=(
                '<b>Top 15 Studios by Average MAL Score</b><br>'
                '<sup>Min 20 titles · Bar colour = cumulative audience (total members)</sup>'
            ),
            font_size=15, x=0.01,
        ),
        xaxis=dict(
            title='Average MAL Score',
            range=[6.8, 8.0],
            gridcolor=GRID,
            dtick=0.2,
        ),
        yaxis=dict(title='', gridcolor=GRID),
        width=950, height=560,
    )
    return fig