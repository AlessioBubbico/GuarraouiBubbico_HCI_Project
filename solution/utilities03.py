import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from general_ut import load_optimized_csv

def plot_top_anticipated_anime(stats_df, details_df):
    """
    Merges stats and details to find the top 20 most anticipated anime
    based on the 'plan_to_watch' count, returning a horizontal bar chart.

    Parameters:
    - stats_df (pd.DataFrame): Statistics DataFrame containing at least `mal_id` and `plan_to_watch`.
    - details_df (pd.DataFrame): Details DataFrame containing at least `mal_id` and `title`.

    Returns:
    - plotly.graph_objs._figure.Figure: Horizontal bar chart Figure showing top 20 anticipated titles.
    """
    
    
    stats = stats_df[['mal_id', 'plan_to_watch']].copy()
    details = details_df[['mal_id', 'title']].copy()
    
    
   
    stats['plan_to_watch'] = pd.to_numeric(stats['plan_to_watch'], errors='coerce')
    stats = stats.dropna(subset=['plan_to_watch'])
    
    
    merged_df = pd.merge(stats, details, on='mal_id')
    
    
    top_20 = merged_df.sort_values(by='plan_to_watch', ascending=False).head(20)
    
    
    fig = px.bar(
        top_20,
        x='plan_to_watch',
        y='title',
        orientation='h',
        title='The Hype Machine: Top 20 Most Anticipated Anime',
        labels={'plan_to_watch': 'Number of Users (Plan to Watch)', 'title': ''},
        color='plan_to_watch',
        color_continuous_scale='Reds', # Palette rossa/infuocata per l'Hype
        template='plotly_white'
    )
    
    
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        margin=dict(t=60, l=20, r=20, b=40),
        coloraxis_showscale=False 
    )
    
    return fig

def plot_hype_source_sankey(stats_df, details_df):
    """
    Create a Sankey Diagram to visualize the "flow"
    of hype from the source material to the Top 100 Anime.

    Parameters:
    - stats_df (pd.DataFrame): Statistics DataFrame with `mal_id` and `plan_to_watch`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id` and `source`.

    Returns:
    - plotly.graph_objs._figure.Figure: Sankey diagram Figure visualizing source-to-hype flows.
    """
    
    id_col = 'mal_id' 
    
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    details = details_df[[id_col, 'source']].copy()
    stats['plan_to_watch'] = pd.to_numeric(stats['plan_to_watch'], errors='coerce')
    
    merged = pd.merge(stats, details, on=id_col).dropna(subset=['plan_to_watch', 'source'])
    merged['source'] = merged['source'].astype(str).replace(['Web manga', '4-koma manga'], 'Manga')
    merged['source'] = merged['source'].replace(['Unknown'], 'Other')
    
    top_1000 = merged.sort_values('plan_to_watch', ascending=False).head(1000)
    counts = top_1000['source'].value_counts()
    
    labels = counts.index.tolist() + ["Top 1000 Anticipated Anime"]
    target_idx = len(labels) - 1 
    
    source_indices = list(range(len(counts)))
    target_indices = [target_idx] * len(counts)
    values = counts.values.tolist()
    
    
    color_map = {
        'Manga': 'rgba(203, 42, 39, 0.8)',       # Rosso Hype
        'Light novel': 'rgba(230, 126, 34, 0.8)', # Arancio
        'Original': 'rgba(149, 165, 166, 0.8)',   # Grigio 
        'Visual novel': 'rgba(155, 89, 182, 0.8)',# Viola
        'Game': 'rgba(241, 196, 15, 0.8)',        # Giallo
        'Other': 'rgba(52, 73, 94, 0.8)'          # Blu scuro
    }
    
    node_colors = [color_map.get(cat, 'rgba(189, 195, 199, 0.8)') for cat in counts.index] + ['rgba(44, 62, 80, 0.9)']
    link_colors = [color_map.get(cat, 'rgba(189, 195, 199, 0.5)').replace('0.8', '0.4') for cat in counts.index]
    
    fig = go.Figure(data=[go.Sankey(
        node=dict(
            pad=20,
            thickness=30,
            line=dict(color="black", width=0.5),
            label=labels,
            color=node_colors
        ),
        link=dict(
            source=source_indices,
            target=target_indices,
            value=values,
            color=link_colors,
            hovertemplate='%{source.label} → %{value} Anime<extra></extra>'
        )
    )])
    
    fig.update_layout(
        title_text="The Flow of Hype: Where do the Top 1000 Anime come from?",
        font=dict(size=14, color='black'),
        height=500,
        margin=dict(t=60, l=20, r=20, b=20),
        plot_bgcolor='white'
    )
    
    return fig

def plot_global_hype_density(stats_df, details_df):
    """
    Create a Density Heatmap using ALL the 20,000+ anime in the dataset.
    Resolves the Plotly bug by calculating the logarithm mathematically with Numpy.

    Parameters:
    - stats_df (pd.DataFrame): Statistics DataFrame containing `mal_id` and `plan_to_watch`.
    - details_df (pd.DataFrame): Details DataFrame containing `mal_id` and `score`.

    Returns:
    - plotly.graph_objs._figure.Figure: Density heatmap Figure of log-hype vs final score.
    """
   
    
    id_col = 'mal_id' 
    
    
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    details = details_df[[id_col, 'score']].copy()
    
    merged = pd.merge(stats, details, on=id_col)
    merged['plan_to_watch'] = pd.to_numeric(merged['plan_to_watch'], errors='coerce')
    merged['score'] = pd.to_numeric(merged['score'], errors='coerce')
    
   
    merged = merged.dropna()
    merged = merged[merged['plan_to_watch'] > 0]
    
   
    merged['log_hype'] = np.log10(merged['plan_to_watch'])
    
    
    fig = px.density_heatmap(
        merged,
        x='log_hype',
        y='score',
        nbinsx=50,
        nbinsy=40,
        color_continuous_scale='Plasma', 
        title='The Global Landscape: Hype vs. Reality (20,000+ Anime)',
        labels={
            'log_hype': 'Anticipation Magnitude (Log10 of Plan to Watch)', 
            'score': 'Reality (Final User Score)'
        },
        template='plotly_white'
    )
    
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        xaxis=dict(
            tickmode='array',
            tickvals=[1, 2, 3, 4, 5, 6],
            ticktext=['10', '100', '1K', '10K', '100K', '1M+'] 
        )
    )
    
    return fig

def plot_vanguard_demographics(stats_df, details_df):
    """
    Create a Scatter Plot of the Top 500 anime colored by Target Demographic.
    Demonstrates which segment of the audience leads the global conquest.

    Parameters:
    - stats_df (pd.DataFrame): Statistics DataFrame with `mal_id` and `plan_to_watch`.
    - details_df (pd.DataFrame): Details DataFrame with `mal_id`, `title`, `score`, and optionally `demographics`.

    Returns:
    - plotly.graph_objs._figure.Figure: Scatter plot Figure of top 500 titles colored by demographic.
    """
    
    id_col = 'mal_id'
    
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    cols_to_keep = [id_col, 'title', 'score']
    if 'demographics' in details_df.columns:
        cols_to_keep.append('demographics')
        
    details = details_df[cols_to_keep].copy()
    merged = pd.merge(stats, details, on=id_col).dropna(subset=['plan_to_watch', 'score'])
    
    merged['plan_to_watch'] = pd.to_numeric(merged['plan_to_watch'], errors='coerce')
    merged['score'] = pd.to_numeric(merged['score'], errors='coerce')
    merged = merged.dropna(subset=['plan_to_watch', 'score'])
    
    def clean_demo(x):
        x = str(x)
        if 'Shounen' in x: return 'Shounen (Young Male)'
        elif 'Seinen' in x: return 'Seinen (Adult Male)'
        elif 'Shoujo' in x: return 'Shoujo (Young Female)'
        elif 'Josei' in x: return 'Josei (Adult Female)'
        elif 'Kids' in x: return 'Kids'
        else: return 'General Audience / Unknown'
        
    if 'demographics' in merged.columns:
        merged['Target Audience'] = merged['demographics'].apply(clean_demo)
    else:
        merged['Target Audience'] = 'General Audience / Unknown'
        
    top_500 = merged.sort_values('plan_to_watch', ascending=False).head(500)
    
    fig = px.scatter(
        top_500, 
        x='plan_to_watch', 
        y='score',
        color='Target Audience', 
        hover_name='title',
        title='Weapons of the Vanguard: The Top 500 by Demographic Target',
        labels={'plan_to_watch': 'Global Buzz (Plan to Watch)', 'score': 'Final Score (Territory Held)'},
        template='plotly_white', 
        opacity=0.8,
        color_discrete_map={
            'Shounen (Young Male)': '#e74c3c',       
            'Seinen (Adult Male)': '#34495e',        
            'Shoujo (Young Female)': '#e84393',      
            'General Audience / Unknown': '#bdc3c7'  
        }
    )
    
    fig.update_traces(marker=dict(size=12, line=dict(width=1, color='White')))
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        legend_title_text='Target Demographic'
    )
    
    return fig
    

def plot_pre_release_bias(file_path):
    """
    Analyze the distribution of ratings assigned to anime in the 'Plan to Watch' state.
    Use chunking to process large datasets without saturating RAM.

    Parameters:
    - file_path (str): Path to the CSV file containing ratings with a `score` column.

    Returns:
    - plotly.graph_objs._figure.Figure | None: Bar chart Figure of score distribution, or None if file not found.
    """

    score_counts = pd.Series(dtype=int)
    chunk_size = 1000000  


    try:
        for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=['score']):
            
            valid_scores = chunk[chunk['score'] > 0]['score']
            
            counts = valid_scores.value_counts()
            score_counts = score_counts.add(counts, fill_value=0)
    except FileNotFoundError:
        print(f"Errore: Il file {file_path} non è stato trovato. Verifica il percorso.")
        return None

    
    score_counts = score_counts.sort_index()

    
    df_plot = pd.DataFrame({
        'Score': score_counts.index.astype(int),
        'Count': score_counts.values
    })

    fig = px.bar(
        df_plot,
        x='Score',
        y='Count',
        title='Pre-Release Bias: Score Distribution in "Plan to Watch" State',
        labels={'Score': 'Assigned Score (1-10)', 'Count': 'Number of Ratings'},
        template='plotly_white'
    )

    fig.update_xaxes(tickmode='linear', tick0=1, dtick=1)
    fig.update_traces(marker_color='#2c3e50') 
    fig.update_layout(margin=dict(t=60, l=40, r=20, b=40))

    return fig

def plot_bias_vs_reality(ptw_path, completed_path):
    """
    Compare the distribution of ratings between 'Plan to Watch' and 'Completed'.
    Use a density area plot (Ridgeline/Density style) for a more elegant visual impact.

    Parameters:
    - ptw_path (str): Path to the 'plan_to_watch' ratings CSV file (must have `score`).
    - completed_path (str): Path to the 'completed' ratings CSV file (must have `score`).

    Returns:
    - plotly.graph_objs._figure.Figure | None: Figure comparing distributions, or None on read error.
    """

    def get_score_distribution(file_path):
        score_counts = pd.Series(dtype=int)
        chunk_size = 1000000
        try:
            for chunk in pd.read_csv(file_path, chunksize=chunk_size, usecols=['score']):
                valid_scores = chunk[chunk['score'] > 0]['score']
                score_counts = score_counts.add(valid_scores.value_counts(), fill_value=0)
        except Exception as e:
            print(f"Errore nella lettura di {file_path}: {e}")
            return None
        
        score_counts = score_counts.reindex(range(1, 11), fill_value=0)
        return score_counts

    print("Elaborazione dati 'Plan to Watch' in corso...")
    ptw_counts = get_score_distribution(ptw_path)
    
    print("Elaborazione dati 'Completed' in corso...")
    comp_counts = get_score_distribution(completed_path)

    if ptw_counts is None or comp_counts is None:
        return None


    ptw_pct = (ptw_counts / ptw_counts.sum()) * 100
    comp_pct = (comp_counts / comp_counts.sum()) * 100

    
    fig = go.Figure()
    
    fig.add_trace(go.Scatter(
        x=comp_pct.index, 
        y=comp_pct.values, 
        name='Reality (Completed)',
        mode='lines',
        line=dict(color='#34495e', width=3, shape='spline'), 
        fill='tozeroy',
        fillcolor='rgba(52, 73, 94, 0.4)' 
    ))

    
    fig.add_trace(go.Scatter(
        x=ptw_pct.index, 
        y=ptw_pct.values, 
        name='Anticipation (Plan to Watch)', 
        mode='lines',
        line=dict(color='#e74c3c', width=3, shape='spline'), 
        fill='tozeroy',
        fillcolor='rgba(231, 76, 60, 0.3)' 
    ))


    fig.update_layout(
        title='The Reality Check: Pre-Release Bias vs. Final Verdict',
        xaxis_title='Assigned Score',
        yaxis_title='Density (% of Total Votes)',
        template='plotly_white',
        hovermode="x unified", 
        legend=dict(
            yanchor="top",
            y=0.99,
            xanchor="left",
            x=0.01,
            bgcolor='rgba(255,255,255,0.8)'
        ),
        margin=dict(t=60, l=40, r=20, b=40)
    )
    
    fig.update_xaxes(tickmode='linear', tick0=1, dtick=1, range=[1, 10])

    return fig

def plot_hype_vs_dropout_tiered(stats_df, details_df):
    """
    Analyze the correlation between hype (Plan to Watch) and drop rate,
    segmenting titles into 'Tiers' (levels) of popularity to overcome
    the problem of overplotting and visualize the median trend through a Box Plot.

    Parameters:
    - stats_df (pd.DataFrame): Statistics DataFrame containing `mal_id`, `plan_to_watch`, `dropped`, and `completed`.
    - details_df (pd.DataFrame): Details DataFrame containing `mal_id`, `title`, and `type`.

    Returns:
    - plotly.graph_objs._figure.Figure: Box plot Figure of drop rate across hype tiers.
    """

    id_col = 'mal_id'
    
    
    df = pd.merge(stats_df[[id_col, 'plan_to_watch', 'dropped', 'completed']],
                  details_df[[id_col, 'title', 'type']], on=id_col)
                  
    
    df['plan_to_watch'] = pd.to_numeric(df['plan_to_watch'], errors='coerce')
    df['dropped'] = pd.to_numeric(df['dropped'], errors='coerce')
    df['completed'] = pd.to_numeric(df['completed'], errors='coerce')
    df = df.dropna()
    df = df[df['type'] == 'TV'].copy()
    df = df[(df['completed'] + df['dropped']) > 5000].copy()

    
    df['drop_rate'] = (df['dropped'] / (df['completed'] + df['dropped'])) * 100

    
    bins = [0, 10000, 50000, 200000, float('inf')]
    labels = ['Niche (<10k)', 'Medium (10k-50k)', 'Mainstream (50k-200k)', 'Blockbuster (>200k)']
    df['hype_tier'] = pd.cut(df['plan_to_watch'], bins=bins, labels=labels)

    
    fig = px.box(
        df,
        x='hype_tier',
        y='drop_rate',
        color='hype_tier',
        title='The Tourist Effect: Drop Rate Across Anticipation Tiers',
        labels={
            'hype_tier': 'Anticipation Level (Plan to Watch)', 
            'drop_rate': 'Drop Rate (%)'
        },
        template='plotly_white',
        points="all", 
        color_discrete_sequence=px.colors.qualitative.Prism
    )
    
    
    fig.update_xaxes(categoryorder='array', categoryarray=labels)
    fig.update_traces(marker=dict(opacity=0.1, size=3)) 
    fig.update_layout(
        showlegend=False,
        margin=dict(t=60, l=40, r=20, b=40)
    )

    return fig