import pandas as pd
import numpy as np
import ast
import gc


def free_vars(namespace: dict, *names: str) -> None:
    """
    Delete the named variables from the given namespace and run gc.collect().

    Usage (from a notebook cell):
        from utils_ch6 import free_vars
        free_vars(globals(), 'df1', 'df2', 'fig')
    """
    freed = [n for n in names if namespace.pop(n, None) is not None]
    gc.collect()
    print(f"Freed: {freed}")


def extract_genre_counts(top_anime_df):
    """
    Extracts and counts all genres from the top anime.
    The 'genres' column contains string representations of lists like "['Action', 'Drama']".
    Returns a DataFrame with genre names and their counts.
    """
    all_genres = []
    
    for genres_str in top_anime_df['genres'].dropna():
        # Convert string representation to actual list
        try:
            genres_list = ast.literal_eval(genres_str)
            all_genres.extend(genres_list)
        except (ValueError, SyntaxError):
            continue
    
    # Count occurrences
    genre_counts = pd.Series(all_genres).value_counts().reset_index()
    genre_counts.columns = ['genre', 'count']
    
    return genre_counts


def compute_viewing_stats(top_anime_df, stats_df):
    """
    Merges top anime with stats and calculates viewing percentages.
    Returns DataFrame with title, completed, plan_to_watch, and their percentages.
    """
    merged = top_anime_df.merge(
        stats_df[['mal_id', 'completed', 'plan_to_watch', 'total']], 
        on='mal_id', 
        how='left'
    )
    
    # Calculate percentages
    merged['completed_pct'] = (merged['completed'] / merged['total'] * 100).round(1)
    merged['ptw_pct'] = (merged['plan_to_watch'] / merged['total'] * 100).round(1)
    
    return merged[['title', 'degree', 'completed', 'plan_to_watch', 'completed_pct', 'ptw_pct']].copy()


def annotate_points(ax, df, x_col, y_col, label_col, fontsize=7):
    """
    Adds text annotations to a scatter plot for each row in df.
    Avoids using explicit loops in the notebook.
    """
    df.apply(
        lambda row: ax.annotate(
            row[label_col],
            xy=(row[x_col], row[y_col]),
            xytext=(5, 3),
            textcoords='offset points',
            fontsize=fontsize
        ),
        axis=1
    )


def add_titles(degree_df, details_df):
    """
    Merges degree DataFrame with anime titles and score from details.
    Returns only the columns needed for analysis.
    """
    merged = degree_df.merge(
        details_df[['mal_id', 'title', 'score']],
        on='mal_id',
        how='left'
    )
    return merged.sort_values('degree', ascending=False).reset_index(drop=True)


def compute_degree(recs_df):
    """
    Calculates the degree of each node (anime) in the recommendation graph.
    Degree = number of times an anime appears in either column of the edge list.
    """
    both_sides = pd.concat([
        recs_df['mal_id'],
        recs_df['recommendation_mal_id']
    ])
    return both_sides.value_counts().rename_axis('mal_id').reset_index(name='degree')


def plot_viewing_comparison(viewing_stats, ax):
    """
    Draws a grouped horizontal bar chart comparing completed % vs plan-to-watch %
    for each anime in viewing_stats.
    Expects columns: title, completed_pct, ptw_pct.
    """
    import numpy as np
    y_pos = np.arange(len(viewing_stats))
    bar_height = 0.35

    ax.barh(y_pos - bar_height / 2, viewing_stats['completed_pct'],
            bar_height, label='Completed (%)', color='steelblue')
    ax.barh(y_pos + bar_height / 2, viewing_stats['ptw_pct'],
            bar_height, label='Plan to Watch (%)', color='coral')

    ax.set_yticks(y_pos)
    ax.set_yticklabels(viewing_stats['title'], fontsize=9)
    ax.invert_yaxis()
    ax.set_xlabel('Percentage of Users')
    ax.set_title('Completed vs Plan to Watch — Top 20 Network Hubs', fontsize=13, pad=15)
    ax.legend(loc='lower right')


def compute_hidden_gems(ranked_df, min_degree=5, n=20):
    """
    Classifies every connected anime into one of four quadrants based on
    median degree (network prominence) and median score (quality):
      - Hidden Gem:        high score, low degree
      - Well-Deserved Hub: high score, high degree
      - Overhyped:         low score, high degree
      - Forgotten:         low score, low degree

    Parameters
    ----------
    ranked_df   : DataFrame with columns mal_id, title, degree, score
    min_degree  : minimum number of connections to include an anime
    n           : how many top titles to return for gems and overhyped

    Returns
    -------
    classified_df : full DataFrame with a 'quadrant' column
    top_gems      : top-n Hidden Gems sorted by score desc
    top_overhyped : top-n Overhyped sorted by degree desc, score asc
    """
    df = ranked_df.dropna(subset=['score']).copy()
    df = df[df['degree'] >= min_degree].reset_index(drop=True)

    med_degree = df['degree'].median()
    med_score  = df['score'].median()

    def _classify(row):
        hi_score  = row['score']  >= med_score
        hi_degree = row['degree'] >= med_degree
        if hi_score and not hi_degree:
            return 'Hidden Gem'
        elif hi_score and hi_degree:
            return 'Well-Deserved Hub'
        elif not hi_score and hi_degree:
            return 'Overhyped'
        else:
            return 'Forgotten'

    df['quadrant'] = df.apply(_classify, axis=1)

    top_gems = (
        df[df['quadrant'] == 'Hidden Gem']
        .sort_values('score', ascending=False)
        .head(n)
        .reset_index(drop=True)
    )
    top_overhyped = (
        df[df['quadrant'] == 'Overhyped']
        .sort_values(['degree', 'score'], ascending=[False, True])
        .head(n)
        .reset_index(drop=True)
    )

    return df, top_gems, top_overhyped


def plot_gem_quadrant(classified_df, top_gems, top_overhyped, ax):
    """
    Draws a four-quadrant scatter plot (quality vs network prominence).
    Annotates the top 5 Hidden Gems and the top 5 Overhyped titles.
    """
    import numpy as np

    palette = {
        'Hidden Gem':       '#27ae60',
        'Well-Deserved Hub':'#2980b9',
        'Overhyped':        '#e74c3c',
        'Forgotten':        '#bdc3c7',
    }

    med_degree = classified_df['degree'].median()
    med_score  = classified_df['score'].median()

    for quadrant, group in classified_df.groupby('quadrant'):
        ax.scatter(
            group['degree'], group['score'],
            c=palette[quadrant], label=quadrant,
            alpha=0.55, s=25, linewidths=0,
        )

    # Quadrant dividers
    ax.axvline(med_degree, color='#888888', linestyle='--', linewidth=0.9, alpha=0.7)
    ax.axhline(med_score,  color='#888888', linestyle='--', linewidth=0.9, alpha=0.7)

    # Quadrant labels
    ax.text(0.02, 0.98, 'Hidden Gems',        transform=ax.transAxes,
            fontsize=9, color=palette['Hidden Gem'],       va='top', fontweight='bold')
    ax.text(0.98, 0.98, 'Well-Deserved Hubs', transform=ax.transAxes,
            fontsize=9, color=palette['Well-Deserved Hub'], va='top', ha='right', fontweight='bold')
    ax.text(0.02, 0.02, 'Forgotten',          transform=ax.transAxes,
            fontsize=9, color='#7f8c8d',                   va='bottom', fontweight='bold')
    ax.text(0.98, 0.02, 'Overhyped',          transform=ax.transAxes,
            fontsize=9, color=palette['Overhyped'],         va='bottom', ha='right', fontweight='bold')

    # Annotate top-5 Hidden Gems
    for _, row in top_gems.head(5).iterrows():
        ax.annotate(
            row['title'],
            xy=(row['degree'], row['score']),
            xytext=(6, 2), textcoords='offset points',
            fontsize=6.5, color=palette['Hidden Gem'],
            arrowprops=dict(arrowstyle='-', color=palette['Hidden Gem'], lw=0.5),
        )

    # Annotate top-5 Overhyped
    for _, row in top_overhyped.head(5).iterrows():
        ax.annotate(
            row['title'],
            xy=(row['degree'], row['score']),
            xytext=(6, -10), textcoords='offset points',
            fontsize=6.5, color=palette['Overhyped'],
            arrowprops=dict(arrowstyle='-', color=palette['Overhyped'], lw=0.5),
        )

    ax.set_xlabel('Degree (number of recommendation links)', fontsize=11)
    ax.set_ylabel('MAL Score', fontsize=11)
    ax.set_title('The Four Quadrants: Quality vs Network Prominence', fontsize=13, pad=12)
    ax.legend(loc='center right', fontsize=8, framealpha=0.8)


def build_sunburst_quadrant_genres(classified_df, details_df):
    """
    Builds the DataFrame needed for a Plotly sunburst chart:
      centre ring  = quadrant label (Hidden Gem, Well-Deserved Hub, Overhyped, Forgotten)
      outer ring   = genres that appear in each quadrant
      value        = number of anime in that (quadrant, genre) pair

    Parameters
    ----------
    classified_df : DataFrame with columns mal_id, quadrant  (output of compute_hidden_gems)
    details_df    : DataFrame with columns mal_id, genres     (string repr of a list)

    Returns
    -------
    sunburst_df : DataFrame with columns [quadrant, genre, count]
    """
    import ast

    merged = classified_df[['mal_id', 'quadrant']].merge(
        details_df[['mal_id', 'genres']], on='mal_id', how='left'
    )

    rows = []
    for _, row in merged.iterrows():
        try:
            genre_list = ast.literal_eval(row['genres']) if pd.notna(row['genres']) else []
        except (ValueError, SyntaxError):
            genre_list = []
        for g in genre_list:
            rows.append({'quadrant': row['quadrant'], 'genre': g})

    if not rows:
        return pd.DataFrame(columns=['quadrant', 'genre', 'count'])

    exploded = pd.DataFrame(rows)
    sunburst_df = (
        exploded.groupby(['quadrant', 'genre'])
        .size()
        .reset_index(name='count')
    )
    return sunburst_df


import plotly.express as px

def get_interactive_scatter(plot_df):
    """
    Generates an interactive scatter plot using Plotly.
    Handles the score categorization and adds a custom annotation for the bubble size.
    """
    plot_df['Score Range'] = plot_df['score'].apply(lambda x: f"{int(x)} - {int(x)+1}")
    plot_df = plot_df.sort_values('Score Range', ascending=False)
    
    fig = px.scatter(
        plot_df,
        x="degree", y="score", size="completed", color="Score Range",
        hover_name="title", 
        hover_data={"Score Range": False, "score": True, "degree": True, "completed": True},
        title="Top 100 Hubs: Recommendations vs Quality vs Completion",
        labels={"degree": "Total Recommendations", "score": "Average MAL Score", "completed": "Completed Views"},
        size_max=45, template="plotly_white"
    )
    
    fig.add_annotation(
        text="ℹ️ <b>Bubble Size:</b> Number of Completed Views (Hover to see exact value)",
        xref="paper", yref="paper",
        x=0.01, y=0.98,
        showarrow=False,
        font=dict(size=12, color="#333333"),
        bgcolor="rgba(240, 240, 240, 0.9)",
        bordercolor="lightgray",
        borderwidth=1,
        borderpad=6
    )
    
    fig.update_layout(
        legend=dict(title="MAL Score Range", yanchor="middle", y=0.5, xanchor="left", x=1.02, bgcolor="rgba(255,255,255,0.9)"),
        xaxis=dict(range=[0, 1000]),
        yaxis=dict(range=[0, 10]),
        margin=dict(r=160),
    )
    
    return fig


def compute_drop_rate_by_quadrant(classified_df, stats_df):
    """
    Merges the quadrant classification with stats data to compute per-anime
    drop rate (dropped / total * 100) and completed rate.
    Returns:
        merged_df  — one row per anime, with drop_pct and completed_pct columns
        drop_stats — summary table (mean, median, count) grouped by quadrant
    """
    merged = classified_df.merge(
        stats_df[['mal_id', 'dropped', 'completed', 'total']],
        on='mal_id', how='inner'
    )
    merged = merged[merged['total'] > 0].copy()
    merged['drop_pct']      = merged['dropped']   / merged['total'] * 100
    merged['completed_pct'] = merged['completed'] / merged['total'] * 100

    drop_stats = (
        merged.groupby('quadrant')[['drop_pct', 'completed_pct']]
        .agg(['mean', 'median', 'count'])
        .round(2)
    )
    drop_stats.columns = ['_'.join(c) for c in drop_stats.columns]
    drop_stats = drop_stats.reset_index()
    return merged, drop_stats


def plot_drop_rate_by_quadrant(merged_df, ax):
    """
    Box plot of drop rate (%) distribution for each quadrant.
    Points are individual anime; boxes show the spread; mean is annotated.
    """
    quadrant_colors = {
        'Hidden Gem':        '#27ae60',
        'Well-Deserved Hub': '#2980b9',
        'Overhyped':         '#e74c3c',
        'Forgotten':         '#bdc3c7',
    }
    order = ['Hidden Gem', 'Well-Deserved Hub', 'Overhyped', 'Forgotten']

    data_by_quadrant = [
        merged_df[merged_df['quadrant'] == q]['drop_pct'].dropna().values
        for q in order
    ]

    bp = ax.boxplot(
        data_by_quadrant,
        patch_artist=True,
        widths=0.5,
        medianprops=dict(color='black', linewidth=2),
        flierprops=dict(marker='o', markersize=3, alpha=0.3, linestyle='none'),
    )

    for patch, q in zip(bp['boxes'], order):
        patch.set_facecolor(quadrant_colors[q])
        patch.set_alpha(0.7)

    ax.set_xticks(range(1, len(order) + 1))
    ax.set_xticklabels(order, fontsize=11)
    ax.set_ylabel('Drop Rate (% of total interactions)', fontsize=11)
    ax.set_title(
        'Do Users Abandon Some Quadrants More Often?\nDrop Rate Distribution by Quadrant',
        fontsize=13
    )
    ax.set_ylim(bottom=0)
    ax.yaxis.grid(True, linestyle='--', alpha=0.5)
    ax.set_axisbelow(True)

    for i, (q, data) in enumerate(zip(order, data_by_quadrant), 1):
        if len(data) > 0:
            mean_val = data.mean()
            ax.annotate(
                f'mean\n{mean_val:.1f}%',
                xy=(i, mean_val),
                xytext=(i + 0.28, mean_val),
                fontsize=8.5,
                color='#333333',
                va='center',
            )