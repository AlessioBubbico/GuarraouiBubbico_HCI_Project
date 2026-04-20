import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


def plot_top_anticipated_anime(stats_df, details_df):
    """
    Merges stats and details to find the top 20 most anticipated anime 
    based on the 'plan_to_watch' count, returning a horizontal bar chart.
    """
    import pandas as pd
    import plotly.express as px
    
    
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
    Crea un meraviglioso Diagramma di Sankey per visualizzare il "flusso" 
    dell'Hype dal materiale d'origine fino ai Top 100 Anime.
    """
    
    id_col = 'mal_id' 
    
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    details = details_df[[id_col, 'source']].copy()
    stats['plan_to_watch'] = pd.to_numeric(stats['plan_to_watch'], errors='coerce')
    
    merged = pd.merge(stats, details, on=id_col).dropna(subset=['plan_to_watch', 'source'])
    merged['source'] = merged['source'].replace(['Web manga', '4-koma manga'], 'Manga')
    merged['source'] = merged['source'].replace(['Unknown'], 'Other')
    
    top_100 = merged.sort_values('plan_to_watch', ascending=False).head(100)
    counts = top_100['source'].value_counts()
    
    labels = counts.index.tolist() + ["Top 100 Anticipated Anime"]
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
        title_text="The Flow of Hype: Where do the Top 100 Anime come from?",
        font=dict(size=14, color='black'),
        height=500,
        margin=dict(t=60, l=20, r=20, b=20),
        plot_bgcolor='white'
    )
    
    return fig

def plot_global_hype_density(stats_df, details_df):
    """
    Crea una Density Heatmap usando TUTTI i 20.000+ anime del dataset.
    Risolve il bug di Plotly calcolando il logaritmo matematicamente con Numpy.
    """
    import pandas as pd
    import numpy as np
    import plotly.express as px
    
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
    Crea uno Scatter Plot dei Top 500 anime colorati per Target Demografico.
    Dimostra quale fetta di pubblico guida la conquista globale.
    """
    import pandas as pd
    import plotly.express as px
    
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
    Analizza la distribuzione dei voti assegnati agli anime nello stato 'Plan to Watch'.
    Utilizza la lettura a blocchi (chunking) per elaborare dataset di grandi dimensioni 
    senza saturare la memoria RAM.
    """
    import pandas as pd
    import plotly.express as px

    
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