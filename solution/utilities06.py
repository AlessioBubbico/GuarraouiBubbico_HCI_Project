import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
 
 

# 6.1 

def plot_studio_lorenz_curve(details_df):
    """
    Computes and plots the Lorenz Curve for anime studio production.
    Studios are sorted from least to most productive. The x-axis represents
    the cumulative share of studios, the y-axis the cumulative share of
    total anime produced.
    The further the curve bows below the diagonal, the more oligopolistic
    the market. Annotates the Gini coefficient as a summary inequality index.
    Adds invisible hover points at three narrative milestones along the curve.
    No for-loops: uses groupby, cumsum and trapz entirely.
    """
    df = details_df[['mal_id', 'studios']].copy()
    df = df.dropna(subset=['studios'])
    df = df[df['studios'].str.strip() != '']
 
    studio_counts = (
        df.groupby('studios')['mal_id']
        .count()
        .reset_index(name='productions')
        .sort_values('productions')
        .reset_index(drop=True)
    )
 
    productions = studio_counts['productions'].values
    n = len(productions)
 
    cumulative_studios = np.arange(1, n + 1) / n
    cumulative_productions = productions.cumsum() / productions.sum()
 
    # Gini coefficient via trapezoid formula (vectorised)
    gini = 1 - 2 * np.trapezoid(cumulative_productions, cumulative_studios)
 
    fig = go.Figure()
 
    # Perfect equality diagonal
    fig.add_trace(go.Scatter(
        x=[0, 1],
        y=[0, 1],
        mode='lines',
        line=dict(color='#bdc3c7', width=2, dash='dash'),
        name='Perfect Equality',
        hoverinfo='skip'
    ))
 
    # Lorenz curve
    fig.add_trace(go.Scatter(
        x=np.concatenate([[0], cumulative_studios]),
        y=np.concatenate([[0], cumulative_productions]),
        mode='lines',
        line=dict(color='#e74c3c', width=3),
        fill='tonexty',
        fillcolor='rgba(231, 76, 60, 0.15)',
        name='Actual Distribution',
        hoverinfo='skip'
    ))
 
    # --- Narrative hover points ---
    hover_x = [0.60, 0.95, 1.00]
    hover_y = [0.08115, 0.39288, 1.00]
    hover_labels = [
        '<b>Bottom 60% of studios</b><br>produce only 8% of all anime',
        '<b>Bottom 95% of studios</b><br>produce only 39% of all anime<br><br>The top 5% produce the remaining 61%',
        '<b>Toei Animation</b><br>882 anime — the single most<br>productive studio in the dataset'
    ]
 
    fig.add_trace(go.Scatter(
        x=hover_x,
        y=hover_y,
        mode='markers',
        marker=dict(size=12, color='#e74c3c', line=dict(width=2, color='white')),
        name='Key Milestones',
        hovertemplate='%{customdata}<extra></extra>',
        customdata=hover_labels
    ))
 
    fig.update_layout(
        title='The Studio Power Structure: Lorenz Curve of Anime Production',
        xaxis_title='Cumulative Share of Studios (ranked by output)',
        yaxis_title='Cumulative Share of Total Productions',
        template='plotly_white',
        legend=dict(yanchor="top", y=0.15, xanchor="left", x=0.01),
        margin=dict(t=60, l=40, r=20, b=40),
        annotations=[dict(
            x=0.72, y=0.20,
            text=f'<b>Gini Coefficient: {gini:.3f}</b><br>(0 = perfect equality, 1 = max concentration)',
            showarrow=False,
            bgcolor='rgba(255,255,255,0.85)',
            bordercolor='#e74c3c',
            borderwidth=1,
            font=dict(size=12)
        )]
    )
 
    return fig

