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

def plot_global_hype_density(stats_df, details_df):
    """
    Crea una Density Heatmap usando TUTTI i 20.000+ anime del dataset.
    Risolve il bug di Plotly calcolando il logaritmo matematicamente con Numpy.
    """
    import pandas as pd
    import numpy as np
    import plotly.express as px
    
    # Usa il nome corretto per l'ID (es. 'anime_id' o 'mal_id')
    id_col = 'mal_id' 
    
    # 1. Unione e pulizia dati 
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    details = details_df[[id_col, 'score']].copy()
    
    merged = pd.merge(stats, details, on=id_col)
    merged['plan_to_watch'] = pd.to_numeric(merged['plan_to_watch'], errors='coerce')
    merged['score'] = pd.to_numeric(merged['score'], errors='coerce')
    
    # Rimuoviamo i valori nulli e gli zeri per poter fare il logaritmo
    merged = merged.dropna()
    merged = merged[merged['plan_to_watch'] > 0]
    
    # 2. IL TRUCCO: Calcoliamo noi il logaritmo base 10
    # (es. 100 utenti -> 2; 1000 utenti -> 3; 1.000.000 utenti -> 6)
    merged['log_hype'] = np.log10(merged['plan_to_watch'])
    
    # 3. Creazione della Density Heatmap (ora su scala lineare ma con dati logaritmici)
    fig = px.density_heatmap(
        merged,
        x='log_hype',
        y='score',
        nbinsx=50,
        nbinsy=40,
        color_continuous_scale='Plasma', # Palette ad alto contrasto (viola, giallo)
        title='The Global Landscape: Hype vs. Reality (20,000+ Anime)',
        labels={
            'log_hype': 'Anticipation Magnitude (Log10 of Plan to Watch)', 
            'score': 'Reality (Final User Score)'
        },
        template='plotly_white'
    )
    
    # 4. Estetica per far capire l'asse X
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        xaxis=dict(
            tickmode='array',
            tickvals=[1, 2, 3, 4, 5, 6],
            ticktext=['10', '100', '1K', '10K', '100K', '1M+'] # Etichette facili da leggere!
        )
    )
    
    return fig

def plot_hype_vs_reality_scatter(stats_df, details_df):
    """
    Creates a Scatter Plot comparing the Hype (Plan to Watch) vs Reality (Score).
    Focuses on the Top 500 most anticipated anime to maintain readability.
    """
    import pandas as pd
    import plotly.express as px
    
    # Usa il nome corretto della tua colonna ID! (es. 'anime_id' o 'mal_id')
    id_col = 'mal_id' 
    
    # 1. Uniamo i dati che ci servono
    stats = stats_df[[id_col, 'plan_to_watch']].copy()
    details = details_df[[id_col, 'title', 'score', 'type']].copy()
    
    merged = pd.merge(stats, details, on=id_col).dropna(subset=['plan_to_watch', 'score'])
    
    # 2. Convertiamo in numeri
    merged['plan_to_watch'] = pd.to_numeric(merged['plan_to_watch'], errors='coerce')
    merged['score'] = pd.to_numeric(merged['score'], errors='coerce')
    merged = merged.dropna()
    
    # 3. Prendiamo i Top 500 più attesi per avere un grafico leggibile
    top_500 = merged.sort_values(by='plan_to_watch', ascending=False).head(500)
    
    # 4. Creiamo lo Scatter Plot
    fig = px.scatter(
        top_500,
        x='plan_to_watch',
        y='score',
        hover_name='title', # Passando il mouse vedrai il titolo dell'anime!
        color='score',      # I puntini cambiano colore in base al voto
        color_continuous_scale='RdYlGn', # Rosso (basso), Giallo (medio), Verde (alto)
        title='Hype vs. Reality: Do Anticipated Anime Deliver?',
        labels={
            'plan_to_watch': 'Anticipation (Plan to Watch Users)', 
            'score': 'Reality (Final User Score)'
        },
        template='plotly_white',
        opacity=0.8
    )
    
    fig.update_traces(marker=dict(size=10, line=dict(width=1, color='DarkSlateGrey')))
    
    # 5. Estetica: Mettiamo in evidenza il fatto che la scala X è molto ampia
    fig.update_layout(
        margin=dict(t=60, l=40, r=20, b=40),
        coloraxis_colorbar=dict(title="Score")
    )
    
    return fig