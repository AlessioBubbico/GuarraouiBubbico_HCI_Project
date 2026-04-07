    
import pandas as pd
import plotly.express as px

def get_historical_formats_chart():
    details_df = pd.read_csv('/home/donia/Desktop/HCI/GuarraouiBubbico_HCI_Project/data/optimized/details_optimized.csv')
    
    
    details_df['year'] = pd.to_datetime(details_df['start_date'], errors='coerce').dt.year
    
    formats_to_keep = ['TV', 'OVA', 'Movie', 'ONA']
    historical_df = details_df[details_df['type'].isin(formats_to_keep)].dropna(subset=['year'])
    
    timeline_df = historical_df.groupby(['year', 'type'], as_index=False).size()
    timeline_df.rename(columns={'size': 'production_count'}, inplace=True)
    
    historical_df_sorted = timeline_df.sort_values(by=['year', 'type'])
    
    fig_timeline = px.line(
        historical_df_sorted,
        x='year',
        y='production_count',
        color='type',
        title='Macroeconomic Evolution of Anime: Detailed Production Volume by Format',
        labels={
            'year': 'Release Year', 
            'production_count': 'Total Productions',
            'type': 'Media Format'
        },
        template='plotly_dark'
    )
    
    fig_timeline.update_traces(line=dict(width=3))
    
    fig_timeline.update_layout(
        hovermode="x unified",
        legend=dict(
            orientation="h",
            yanchor="bottom",
            y=1.02,
            xanchor="right",
            x=1
        ),
        width=1200, 
        height=800
    )
    
    return fig_timeline