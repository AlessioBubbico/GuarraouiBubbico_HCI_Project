# Utility functions for Chapter 3 analysis
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go


COUNTRY_MAPPING = {
    'USA': 'United States',
    'US': 'United States',
    'United States of America': 'United States',
    'UK': 'United Kingdom',
    'South Korea': 'South Korea',
    'North Korea': 'North Korea'
}
# ==========================================
# 1. GEOGRAPHIC DISTRIBUTION FUNCTIONS
# ==========================================

def prepare_location_data(people_df):
    """
    Extracts countries from the 'location' column and counts users per country.
    Returns a DataFrame with 'country' and 'people_count'.
    """
    # Drop missing locations and extract the last part of the string (usually the country)
    locations_clean = (
        people_df.dropna(subset=['location'])
        .assign(country=people_df['location'].str.split(',').str[-1].str.strip())
    )
    
    # Group by country and count the occurrences
    country_counts = locations_clean.groupby('country').size().reset_index(name='people_count')
    return country_counts


def normalize_country_names(country_counts_df):
    """
    Normalizes country names to match Plotly's standard geographical nomenclature.
    Applies a standard mapping dictionary to fix alternative or abbreviated names.
    """
    country_mapping = COUNTRY_MAPPING
    
    df = country_counts_df.copy()
    df['country'] = df['country'].replace(country_mapping)
    
    # Recalculate counts after normalization (to merge duplicate country entries)
    df = df.groupby('country', as_index=False).agg({'people_count': 'sum'})
    
    return df
        
    
    


def make_country_bar_chart(country_counts_df):
    """
    Creates a horizontal bar chart showing the distribution of users per country.
    Shows ALL countries, dynamically adjusting height, and explicitly shows the total count.
    """
    import plotly.graph_objects as go
    
    total_countries = len(country_counts_df)
    
    all_countries = country_counts_df.sort_values('people_count', ascending=True)
    dynamic_height = max(600, total_countries * 20)
    
    fig = go.Figure(data=[
        go.Bar(
            y=all_countries['country'],
            x=all_countries['people_count'],
            orientation='h',
            marker=dict(
                color=all_countries['people_count'],
                colorscale='Turbo',
                showscale=True,
                colorbar=dict(title="Number of Users")
            ),
            text=all_countries['people_count'],
            textposition='auto',
            hovertemplate='<b>%{y}</b><br>Users: %{x}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        
        title=dict(
            text=f"Geographic Distribution of Users<br><sup>Total unique countries represented: <b>{total_countries}</b></sup>",
            font=dict(size=16)
        ),
        xaxis_title="Number of Users",
        yaxis_title="Country",
        height=dynamic_height,
        template="plotly_white",
        font=dict(size=10),
        margin=dict(l=150, t=80) 
    )
    return fig

def make_heatmap(map_data_df):
    """
    Creates an interactive geographical choropleth map.
    Uses a manual LOGARITHMIC color scale for compatibility across all Plotly versions.
    """
   
    df_for_map = map_data_df[map_data_df['people_count'] > 0].copy()

    df_for_map['log_people'] = np.log10(df_for_map['people_count'])

    fig = px.choropleth(
        df_for_map,
        locations='country',
        locationmode='country names',
        color='log_people',  
        hover_name='country',
        hover_data={'log_people': False, 'people_count': True}, 
        color_continuous_scale='Spectral_r',     
        title='Global Distribution of Anime Community Members'
    )
    
    fig.update_layout(
        geo=dict(showframe=False, showcoastlines=True, projection_type='equirectangular'),
        margin=dict(l=0, r=0, t=50, b=0),
        coloraxis_colorbar=dict(
            title="Number of Users",
            tickvals=[0, 1, 2, 3, 4, 5], 
            ticktext=['1', '10', '100', '1k', '10k', '100k+'], 
        )
    )
    
    return fig

# ==========================================
# 2. TEMPORAL TRENDS FUNCTIONS
# ==========================================

def prepare_temporal_data(profiles_df):
    """
    Extracts join years and countries directly from profiles_df.
    Fills missing years with 0 to prevent jagged "spaghetti" lines in Plotly.
    """
    import pandas as pd
    
    # 1. Filtriamo e puliamo (come prima)
    df = profiles_df.dropna(subset=['joined', 'location']).copy()
    df['join_year'] = pd.to_datetime(df['joined'], errors='coerce').dt.year
    df['country'] = df['location'].str.split(',').str[-1].str.strip()
    
    # Usa il dizionario globale che abbiamo definito in cima al file
    df['country'] = df['country'].replace(COUNTRY_MAPPING)
    
    df = df.dropna(subset=['join_year'])
    df['join_year'] = df['join_year'].astype(int)
    
    # 2. Raggruppiamo per Paese + Anno
    raw_growth = (
        df.groupby(['country', 'join_year'])
        .size()
        .reset_index(name='new_users')
    )
    
    # 3. IL TRUCCO MAGICO: Pivot per riempire i buchi con 0
    # Creiamo una tabella dove le colonne sono i paesi, le righe gli anni.
    # Se un incrocio non esiste, mettiamo 0.
    pivot_df = raw_growth.pivot(index='join_year', columns='country', values='new_users').fillna(0)
    
    # 4. Melt: Riportiamo la tabella nel formato lungo perfetto per Plotly
    growth_df = pivot_df.reset_index().melt(
        id_vars='join_year', 
        value_name='new_users'
    )
    
    # Ordiniamo per far impazzire meno Plotly
    growth_df = growth_df.sort_values(['country', 'join_year'])
    
    return growth_df


def plot_temporal_growth(growth_df):
    """
    Plots an interactive multi-line chart of new users over time.
    Shows only the Top 10 countries by default, leaving the rest available in the legend.
    """
    import plotly.express as px
    
    # 1. Calcoliamo quali sono i Top 10 paesi in base al totale degli iscritti
    top_10_countries = growth_df.groupby('country')['new_users'].sum().nlargest(10).index.tolist()
    
    # 2. Creiamo il grafico base con tutte le linee
    fig = px.line(
        growth_df,
        x='join_year',
        y='new_users',
        color='country',
        title='The Global Takeover: Annual New Users by Country',
        labels={'join_year': 'Year Joined', 'new_users': 'New Users', 'country': 'Country'},
        template='plotly_white',
        markers=True
    )
    
    # 3. IL TRUCCO MAGICO: Cicliamo su tutte le linee disegnate.
    # Se il nome del paese è nei Top 10, lo lasciamo visibile ('True').
    # Se non lo è, lo impostiamo su 'legendonly' (spento di default).
    fig.for_each_trace(
        lambda trace: trace.update(visible=True) if trace.name in top_10_countries else trace.update(visible='legendonly')
    )
    
    # 4. Estetica
    fig.update_layout(
        hovermode='x unified',
        legend_title_text='Interactive Menu:<br>(Click name to toggle)',
        xaxis=dict(showgrid=False, title=""),
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Number of New Users"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig

def analyze_survivor_bias(profiles_df):
    """
    Analyzes the average number of completed anime by registration year to prove
    the 'Survivor Bias' hypothesis for recent years.
    """
    import pandas as pd
    import plotly.express as px
    
    df = profiles_df.copy()
    
    # Estraiamo l'anno
    df['join_year'] = pd.to_datetime(df['joined'], errors='coerce').dt.year
    df = df.dropna(subset=['join_year'])
    df['join_year'] = df['join_year'].astype(int)
    
    # Convertiamo 'completed' in numero, rimuovendo le virgole (es. "2,899" -> 2899)
    df['completed_num'] = pd.to_numeric(df['completed'].astype(str).str.replace(',', ''), errors='coerce')
    
    # Raggruppiamo per anno e calcoliamo la MEDIA degli anime completati
    avg_completed = df.groupby('join_year')['completed_num'].mean().reset_index()
    
    # Creiamo un bar chart per mostrare il crollo di engagement per i nuovi utenti
    fig = px.bar(
        avg_completed,
        x='join_year',
        y='completed_num',
        title='Proving the Bias: Average Anime Completed by Registration Year',
        labels={'join_year': 'Year Joined', 'completed_num': 'Average Completed Anime'},
        template='plotly_white'
    )
    
    # Usiamo un colore diverso (es. rosso/arancio) per distinguerlo dal grafico precedente
    fig.update_traces(marker_color='#e74c3c') 
    fig.update_layout(
        xaxis=dict(showgrid=False, title=""), 
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Avg. Completed Anime"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig

def plot_anime_masterpieces_over_time(anime_df):
    """
    Analyzes the 'hype' factor by counting how many highly-rated anime 
    (score >= 8.0) were released each year.
    Uses details_optimized dataset.
    """
    
    df = anime_df.dropna(subset=['start_date', 'score']).copy()
    
    df['release_year'] = df['start_date'].dt.year
    
    df = df[(df['release_year'] >= 2005) & (df['release_year'] <= 2025)]
    
    df['is_masterpiece'] = (df['score'] >= 8.0).astype(int)
    
    yearly_hits = df.groupby('release_year')['is_masterpiece'].sum().reset_index()
    yearly_hits.rename(columns={'is_masterpiece': 'hit_count'}, inplace=True)
    
    fig = px.bar(
        yearly_hits,
        x='release_year',
        y='hit_count',
        title='The "Hype" Factor: Highly Rated Anime Released per Year (Score ≥ 8.0)',
        labels={'release_year': 'Release Year', 'hit_count': 'Number of Masterpieces'},
        template='plotly_white',
        color='hit_count',
        color_continuous_scale='Sunsetdark'
    )
    
    fig.update_layout(
        xaxis=dict(showgrid=False, title="", dtick=1), 
        yaxis=dict(showgrid=True, gridcolor='#e0e0e0', title="Highly Rated Anime (Count)"),
        margin=dict(l=40, r=20, t=60, b=40)
    )
    
    return fig