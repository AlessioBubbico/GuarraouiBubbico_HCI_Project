import pandas as pd
import numpy as np


def filter_subgraph(recs_df, top_ids):
    """
    Filters the edge list to keep only edges where BOTH nodes are in top_ids.
    """
    edges = recs_df[
        recs_df['mal_id'].isin(top_ids) &
        recs_df['recommendation_mal_id'].isin(top_ids)
    ].copy()
    return edges


def build_adjacency_matrix(recs_df, top_anime_df):
    """
    Builds an adjacency matrix (DataFrame) showing connections between top anime.
    Rows and columns are anime titles. Cell [i,j] = 1 if anime i recommends anime j.
    """
    top_ids = set(top_anime_df['mal_id'])
    edges = filter_subgraph(recs_df, top_ids)
    
    # Create title lookup
    id_to_title = top_anime_df.set_index('mal_id')['title'].to_dict()
    
    # Build matrix
    titles = top_anime_df['title'].tolist()
    matrix = pd.DataFrame(0, index=titles, columns=titles)
    
    # Fill in the connections
    for _, row in edges.iterrows():
        src_title = id_to_title[row['mal_id']]
        dst_title = id_to_title[row['recommendation_mal_id']]
        matrix.at[src_title, dst_title] = 1
    
    return matrix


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
