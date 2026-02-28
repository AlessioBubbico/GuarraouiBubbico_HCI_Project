import pandas as pd
import numpy as np
import ast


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
        legend=dict(title="MAL Score Range", yanchor="bottom", y=0.05, xanchor="right", x=0.95, bgcolor="rgba(255, 255, 255, 0.9)")
    )
    
    return fig