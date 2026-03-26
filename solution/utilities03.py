# Utility functions for Chapter 3 analysis
import pandas as pd
import plotly.express as px


def prepare_location_data(people_df):
    """
    Estrai paesi da relevant_location e conta persone per paese.
    Ritorna DataFrame con country e people_count.
    """
    locations_clean = (
        people_df.dropna(subset=['relevant_location'])
        .assign(country=people_df['relevant_location'].str.split(',').str[-1].str.strip())
    )
    
    country_counts = locations_clean.groupby('country').size().reset_index(name='people_count')
    return country_counts


def normalize_country_names(country_counts_df):
    """
    Normalizza i nomi dei paesi per matchare con Plotly.
    Applica mapping standard per paesi con nomi alternativi.
    """
    country_mapping = {
        'USA': 'United States',
        'United States of America': 'United States',
        'UK': 'United Kingdom',
        'South Korea': 'South Korea',
        'North Korea': 'North Korea',
    }
    
    df = country_counts_df.copy()
    df['country'] = df['country'].replace(country_mapping)
    
    # Riconta dopo normalizzazione (paesi duplicati si sommano)
    df = df.groupby('country', as_index=False).agg({'people_count': 'sum'})
    
    return df


def make_country_bar_chart(country_counts_df):
    """
    Crea bar chart orizzontale con la distribuzione di persone per paese.
    Ritorna figura Plotly.
    """
    import plotly.graph_objects as go
    
    # Ordina per numero di persone
    country_counts_sorted = country_counts_df.sort_values('people_count', ascending=True)
    
    fig = go.Figure(data=[
        go.Bar(
            y=country_counts_sorted['country'],
            x=country_counts_sorted['people_count'],
            orientation='h',
            marker=dict(
                color=country_counts_sorted['people_count'],
                colorscale='Viridis',
                showscale=True,
                colorbar=dict(title="Numero di Persone")
            ),
            text=country_counts_sorted['people_count'],
            textposition='auto',
            hovertemplate='<b>%{y}</b><br>Persone: %{x}<extra></extra>'
        )
    ])
    
    fig.update_layout(
        title=f"Distribuzione Geografica: {len(country_counts_df)} Paesi nel Dataset",
        xaxis_title="Numero di Persone",
        yaxis_title="Paese",
        height=500,
        template="plotly_white",
        font=dict(size=12)
    )
    
    return fig


def make_heatmap(map_data_df):
    """
    Crea mappa geografica interattiva con Plotly.
    Ritorna figura Plotly.
    """
    fig = px.choropleth(
        map_data_df,
        locations='country',
        locationmode='country names',
        color='people_count',
        hover_name='country',
        color_continuous_scale='Viridis',
        title='Global Distribution of Anime Community Members'
    )
    
    fig.update_geos(
        showcountries=True,
        countrycolor='lightgray',
        showocean=True,
        oceancolor='lightblue'
    )
    
    return fig


def prepare_temporal_data(profiles_df):
    """
    Prepara i dati temporali dal file profiles.
    Parsea le date, converte a datetime, rimuove valori mancanti.
    Ritorna DataFrame con 'joined' come datetime.
    """
    df = profiles_df.dropna(subset=['joined']).copy()
    df['joined'] = pd.to_datetime(df['joined'], format='%b %d, %Y', errors='coerce')
    df = df.dropna(subset=['joined'])
    return df.sort_values('joined')


def create_global_timeline(temporal_df):
    """
    Crea una timeline globale mostrando la crescita cumulativa degli utenti nel tempo.
    Ritorna figura Plotly.
    """
    import plotly.graph_objects as go
    
    # Aggrega per mese e calcola conteggio cumulativo
    timeline = (
        temporal_df
        .assign(month=temporal_df['joined'].dt.to_period('M'))
        .groupby('month')
        .size()
        .reset_index(name='new_users')
    )
    
    timeline['month'] = timeline['month'].dt.to_timestamp()
    timeline['cumulative_users'] = timeline['new_users'].cumsum()
    
    # Crea figura con doppio asse y
    fig = go.Figure()
    
    # Bar chart: nuovi utenti per mese
    fig.add_trace(go.Bar(
        x=timeline['month'],
        y=timeline['new_users'],
        name='New Users per Month',
        marker=dict(color='rgba(100, 150, 255, 0.6)'),
        hovertemplate='<b>%{x|%B %Y}</b><br>New Users: %{y}<extra></extra>'
    ))
    
    # Line chart: utenti cumulativi
    fig.add_trace(go.Scatter(
        x=timeline['month'],
        y=timeline['cumulative_users'],
        name='Cumulative Users',
        mode='lines',
        line=dict(color='darkblue', width=3),
        yaxis='y2',
        hovertemplate='<b>%{x|%B %Y}</b><br>Total Users: %{y:,.0f}<extra></extra>'
    ))
    
    # Layout con dual y-axes
    fig.update_layout(
        title='Community Growth Over Time: Global Timeline',
        xaxis_title='Time',
        yaxis=dict(
            title='New Users per Month',
            side='left',
            gridcolor='lightgray'
        ),
        yaxis2=dict(
            title='Cumulative Users',
            side='right',
            overlaying='y',
            gridcolor=None
        ),
        hovermode='x unified',
        template='plotly_white',
        height=500,
        font=dict(size=12),
        legend=dict(
            x=0.01,
            y=0.99,
            bgcolor='rgba(255,255,255,0.8)',
            bordercolor='gray',
            borderwidth=1
        )
    )
    
    return fig