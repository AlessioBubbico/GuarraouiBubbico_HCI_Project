import pandas as pd
import numpy as np
import plotly.graph_objects as go
from pathlib import Path


BG = '#0d1117'
PAPER = '#161b22'
FONT = '#e6edf3'
GRID = '#30363d'
ABGC = 'rgba(22,27,34,0.92)'


FAV_TYPE_COLORS = {
    'Anime': '#58a6ff',
    'Characters': '#d2a8ff',
    'People': '#3fb950',
    'Companies': '#ffa657',
    'Unknown': '#8b949e'
}


def _load_favs(path=None):
    """
    Loads and standardizes the favourites dataset.
    """

    if path is None:
        path = (
            Path(__file__).resolve().parent.parent
            / 'data'
            / 'cleaned_datasets'
            / 'favs_cleaned.csv'
        )

    df = pd.read_csv(path)

    df['fav_type'] = (
        df['fav_type']
        .astype('string')
        .str.strip()
        .str.lower()
        .fillna('unknown')
    )

    df['fav_type_label'] = df['fav_type'].replace({
        'anime': 'Anime',
        'character': 'Characters',
        'characters': 'Characters',
        'person': 'People',
        'people': 'People',
        'company': 'Companies',
        'companies': 'Companies',
        'unknown': 'Unknown'
    })

    return df


def get_favourite_type_summary(path=None):
    """
    Returns favourite counts and percentage shares by favourite type.
    """

    favs_df = _load_favs(path)

    summary = (
        favs_df
        .groupby('fav_type_label')
        .size()
        .reset_index(name='favourite_count')
    )

    summary['share'] = (
        summary['favourite_count']
        / summary['favourite_count'].sum()
        * 100
    )

    summary = (
        summary
        .sort_values('favourite_count', ascending=False)
        .reset_index(drop=True)
    )

    return summary


def get_favourite_type_waffle_chart(path=None, rows=10, cols=10):
    """
    Creates a waffle chart showing how favourites are distributed across
    anime, characters, people, and companies.

    Each square represents approximately 1% of all favourites when rows*cols = 100.

    Research question:
    When fans express deep attachment on MyAnimeList, what do they attach to?

    No explicit for-loops or list comprehensions are used.
    """

    summary = get_favourite_type_summary(path)

    total_squares = rows * cols

    summary['square_count_raw'] = (
        summary['share'] / 100 * total_squares
    )

    summary['square_count'] = (
        summary['square_count_raw']
        .round()
        .astype(int)
    )

    square_difference = total_squares - summary['square_count'].sum()

    if square_difference != 0:
        max_idx = summary['favourite_count'].idxmax()
        summary.loc[max_idx, 'square_count'] = (
            summary.loc[max_idx, 'square_count'] + square_difference
        )

    waffle_df = (
        summary
        .loc[summary.index.repeat(summary['square_count'])]
        .reset_index(drop=True)
    )

    waffle_df['square_id'] = np.arange(len(waffle_df))
    waffle_df['x'] = waffle_df['square_id'] % cols
    waffle_df['y'] = rows - 1 - (waffle_df['square_id'] // cols)

    waffle_df['color'] = (
        waffle_df['fav_type_label']
        .map(FAV_TYPE_COLORS)
        .fillna('#8b949e')
    )

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=waffle_df['x'],
        y=waffle_df['y'],
        mode='markers',
        marker=dict(
            symbol='square',
            size=34,
            color=waffle_df['color'],
            line=dict(color=BG, width=2)
        ),
        customdata=np.column_stack((
            waffle_df['fav_type_label'],
            waffle_df['favourite_count'],
            waffle_df['share']
        )),
        hovertemplate=(
            '<b>%{customdata[0]}</b><br>'
            'Favourites: %{customdata[1]:,}<br>'
            'Share: %{customdata[2]:.1f}%'
            '<extra></extra>'
        ),
        showlegend=False
    ))

    label_data = summary.copy()
    label_data['color'] = (
        label_data['fav_type_label']
        .map(FAV_TYPE_COLORS)
        .fillna('#8b949e')
    )

    label_data['label_text'] = (
        '<b>' + label_data['fav_type_label'] + '</b>: '
        + label_data['favourite_count'].map('{:,}'.format)
        + ' favourites — '
        + label_data['share'].map('{:.1f}%'.format)
    )

    label_data['label_y'] = (
        np.arange(len(label_data)) * -0.55
    )

    fig.add_trace(go.Scatter(
        x=np.repeat(cols + 1.2, len(label_data)),
        y=label_data['label_y'],
        mode='markers+text',
        marker=dict(
            symbol='square',
            size=16,
            color=label_data['color']
        ),
        text=label_data['label_text'],
        textposition='middle right',
        textfont=dict(color=FONT, size=13),
        hoverinfo='skip',
        showlegend=False
    ))

    fig.update_layout(
        title=(
            '<b>Favourites as the First Trace of Attachment</b><br>'
            '<sub>Each square represents approximately 1% of all favourites</sub>'
        ),
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=12),
        width=1200,
        height=650,
        margin=dict(t=90, b=40, l=40, r=40),
        xaxis=dict(
            visible=False,
            range=[-0.7, cols + 8]
        ),
        yaxis=dict(
            visible=False,
            range=[-2.5, rows - 0.2],
            scaleanchor='x',
            scaleratio=1
        )
    )

    return fig


def _load_characters(path=None):
    """
    Loads the character dataset.

    Expected columns:
    - character_mal_id
    - name
    - favorites
    """

    if path is None:
        path = (
            Path(__file__).resolve().parent.parent
            / 'data'
            / 'cleaned_datasets'
            / 'characters_cleaned.csv'
        )

    df = pd.read_csv(path)

    df['favorites'] = pd.to_numeric(
        df['favorites'],
        errors='coerce'
    ).fillna(0)

    df['name'] = (
        df['name']
        .astype('string')
        .str.strip()
        .fillna('Unknown')
    )

    return df


def get_character_pantheon_curve(path=None):
    """
    Creates a Pareto-style concentration curve for character favourites.

    Research question:
    Is character attachment spread evenly across characters, or concentrated
    around a small pantheon of icons?

    No explicit for-loops or list comprehensions are used.
    """

    characters_df = _load_characters(path)

    characters_df = (
        characters_df
        .sort_values('favorites', ascending=False)
        .reset_index(drop=True)
    )

    characters_df['rank'] = np.arange(1, len(characters_df) + 1)

    total_characters = len(characters_df)
    total_favourites = characters_df['favorites'].sum()

    characters_df['character_share'] = (
        characters_df['rank'] / total_characters * 100
    )

    characters_df['cumulative_favourites'] = (
        characters_df['favorites'].cumsum()
    )

    characters_df['favourite_share'] = (
        characters_df['cumulative_favourites'] / total_favourites * 100
    )

    top_1_count = int(np.ceil(total_characters * 0.01))
    top_5_count = int(np.ceil(total_characters * 0.05))
    top_10_count = int(np.ceil(total_characters * 0.10))

    top_1_share = characters_df.loc[top_1_count - 1, 'favourite_share']
    top_5_share = characters_df.loc[top_5_count - 1, 'favourite_share']
    top_10_share = characters_df.loc[top_10_count - 1, 'favourite_share']

    count_for_50 = int(np.searchsorted(
        characters_df['favourite_share'].to_numpy(),
        50
    ) + 1)

    count_for_80 = int(np.searchsorted(
        characters_df['favourite_share'].to_numpy(),
        80
    ) + 1)

    share_chars_for_50 = count_for_50 / total_characters * 100
    share_chars_for_80 = count_for_80 / total_characters * 100

    sorted_favorites = np.sort(characters_df['favorites'].to_numpy())
    cumulative_sorted = np.cumsum(sorted_favorites)

    lorenz_y = np.concatenate((
        np.array([0]),
        cumulative_sorted / cumulative_sorted[-1]
    ))

    lorenz_x = np.linspace(0, 1, len(lorenz_y))

    gini = 1 - 2 * np.trapezoid(lorenz_y, lorenz_x)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=characters_df['character_share'],
        y=characters_df['favourite_share'],
        mode='lines',
        name='Cumulative favourites',
        line=dict(color='#d2a8ff', width=4),
        customdata=np.column_stack((
            characters_df['rank'],
            characters_df['name'],
            characters_df['favorites']
        )),
        hovertemplate=(
            '<b>Top %{x:.2f}% of characters</b><br>'
            'Cumulative favourite share: %{y:.2f}%<br>'
            'Rank reached: %{customdata[0]:,}<br>'
            'Character at this rank: %{customdata[1]}<br>'
            'Character favourites: %{customdata[2]:,}'
            '<extra></extra>'
        )
    ))

    fig.add_trace(go.Scatter(
        x=[0, 100],
        y=[0, 100],
        mode='lines',
        name='Perfect equality',
        line=dict(color='#8b949e', width=2, dash='dash'),
        hoverinfo='skip'
    ))

    fig.add_trace(go.Scatter(
        x=[1, 5, 10],
        y=[top_1_share, top_5_share, top_10_share],
        mode='markers+text',
        name='Pantheon thresholds',
        marker=dict(
            size=14,
            color='#f78166',
            line=dict(color=BG, width=2)
        ),
        text=[
            f'Top 1%: {top_1_share:.1f}%',
            f'Top 5%: {top_5_share:.1f}%',
            f'Top 10%: {top_10_share:.1f}%'
        ],
        textposition='bottom right',
        hovertemplate=(
            '<b>%{text}</b><br>'
            'Character share: %{x:.1f}%<br>'
            'Favourite share: %{y:.1f}%'
            '<extra></extra>'
        )
    ))

    fig.add_vline(
        x=share_chars_for_50,
        line_dash='dot',
        line_color='#58a6ff',
        annotation_text=(
            f'{share_chars_for_50:.2f}% of characters capture 50% of favourites'
        ),
        annotation_position='top left'
    )

    fig.add_vline(
        x=share_chars_for_80,
        line_dash='dot',
        line_color='#3fb950',
        annotation_text=(
            f'{share_chars_for_80:.2f}% of characters capture 80% of favourites'
        ),
        annotation_position='bottom right'
    )

    fig.update_layout(
        title=(
            '<b>The Pantheon Effect</b><br>'
            '<sub>How concentrated is character attachment?</sub>'
        ),
        paper_bgcolor=PAPER,
        plot_bgcolor=BG,
        font=dict(color=FONT, family='Inter, sans-serif', size=12),
        width=1350,
        height=700,
        margin=dict(t=95, b=70, l=90, r=70),
        hovermode='closest',
        legend=dict(
            bgcolor=ABGC,
            bordercolor=GRID,
            borderwidth=1,
            x=0.02,
            y=0.98
        ),
        annotations=[
            dict(
                x=0.97,
                y=0.08,
                xref='paper',
                yref='paper',
                showarrow=False,
                align='right',
                bgcolor=ABGC,
                bordercolor=GRID,
                borderwidth=1,
                font=dict(size=12, color=FONT),
                text=(
                    f'<b>Gini coefficient: {gini:.3f}</b><br>'
                    f'Total characters: {total_characters:,}<br>'
                    f'Total favourites: {int(total_favourites):,}'
                )
            )
        ],
        xaxis=dict(
            title='Top share of characters (%)',
            range=[0, 100],
            gridcolor=GRID,
            zeroline=False,
            ticksuffix='%',
            color=FONT
        ),
        yaxis=dict(
            title='Cumulative share of character favourites (%)',
            range=[0, 100],
            gridcolor=GRID,
            zeroline=False,
            ticksuffix='%',
            color=FONT
        )
    )

    return fig


def get_character_pantheon_summary(path=None):
    """
    Returns concentration metrics for character favourites.
    """

    characters_df = _load_characters(path)

    characters_df = (
        characters_df
        .sort_values('favorites', ascending=False)
        .reset_index(drop=True)
    )

    total_characters = len(characters_df)
    total_favourites = characters_df['favorites'].sum()

    characters_df['rank'] = np.arange(1, total_characters + 1)

    characters_df['favourite_share'] = (
        characters_df['favorites'].cumsum() / total_favourites * 100
    )

    top_1_count = int(np.ceil(total_characters * 0.01))
    top_5_count = int(np.ceil(total_characters * 0.05))
    top_10_count = int(np.ceil(total_characters * 0.10))

    count_for_50 = int(np.searchsorted(
        characters_df['favourite_share'].to_numpy(),
        50
    ) + 1)

    count_for_80 = int(np.searchsorted(
        characters_df['favourite_share'].to_numpy(),
        80
    ) + 1)

    summary = pd.DataFrame({
        'metric': [
            'Total characters',
            'Total character favourites',
            'Top 1% favourite share',
            'Top 5% favourite share',
            'Top 10% favourite share',
            'Characters needed for 50% of favourites',
            'Characters needed for 80% of favourites'
        ],
        'value': [
            total_characters,
            int(total_favourites),
            characters_df.loc[top_1_count - 1, 'favourite_share'],
            characters_df.loc[top_5_count - 1, 'favourite_share'],
            characters_df.loc[top_10_count - 1, 'favourite_share'],
            count_for_50,
            count_for_80
        ]
    })

    return summary