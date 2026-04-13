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
    
    # 1. Selezioniamo solo le colonne che ci servono per risparmiare memoria
    # NOTA: Assicurati che la colonna ID si chiami 'mal_id' in entrambi i file. 
    # Se si chiama 'anime_mal_id' o in un altro modo, modificalo qui sotto!
    stats = stats_df[['mal_id', 'plan_to_watch']].copy()
    details = details_df[['mal_id', 'title']].copy()
    
    
    # 2. Convertiamo i dati in numeri per evitare TypeError
    stats['plan_to_watch'] = pd.to_numeric(stats['plan_to_watch'], errors='coerce')
    stats = stats.dropna(subset=['plan_to_watch'])
    
    # 3. Uniamo i dataset usando l'ID dell'anime
    merged_df = pd.merge(stats, details, on='mal_id')
    
    
    # 4. Ordiniamo per hype decrescente e prendiamo la Top 20
    top_20 = merged_df.sort_values(by='plan_to_watch', ascending=False).head(20)
    
    # 5. Creiamo il Bar Chart Orizzontale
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
    
    # Estetica: ordiniamo dal più alto in alto, al più basso in basso
    fig.update_layout(
        yaxis={'categoryorder': 'total ascending'},
        margin=dict(t=60, l=20, r=20, b=40),
        coloraxis_showscale=False # Nascondiamo la barra dei colori laterale per un look più pulito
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