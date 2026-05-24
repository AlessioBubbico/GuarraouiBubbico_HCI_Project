# Utility functions for Chapter 5 analysis
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from numpy import trapezoid


# What fans choose to love
def plot_fav_type_waffle(favs_df):
    
    COLOR_MAP = {
        "character": "#E63946",
        "anime"    : "#58a6ff",
        "people"   : "#3fb950",
        "company"  : "#ffa657",
    }

    fav_agg = (
        favs_df
        .groupby("fav_type", as_index=False)
        .agg(count=("username", "count"))
        .assign(
            label     = lambda d: d["fav_type"].str.capitalize(),
            color     = lambda d: d["fav_type"].map(COLOR_MAP).fillna("#6e7681"),
            pct       = lambda d: (d["count"] / d["count"].sum() * 100).round(1),
            cells     = lambda d: (d["count"] / d["count"].sum() * 100).round(0).astype(int),
            legend_y  = lambda d: 8.8 - d.reset_index(drop=True).index * 2.8,
            count_fmt = lambda d: d["count"].apply(lambda v: f"{v:,}"),
        )
        .sort_values("count", ascending=False)
        .reset_index(drop=True)
    )
    fav_agg["legend_text"] = (
        "<span style='color:" + fav_agg["color"] + "; font-size:18px'>■</span>  "
        + "<b>" + fav_agg["label"] + "</b><br>"
        + "<span style='font-size:11px; color:rgba(255,255,255,0.6)'>"
        + fav_agg["count_fmt"] + "  (" + fav_agg["pct"].astype(str) + "%)</span>"
    )

    total = int(fav_agg["count"].sum())

    
    type_seq = (
        fav_agg
        .loc[fav_agg.index.repeat(fav_agg["cells"])]
        .reset_index(drop=True)
        .iloc[:100]
    )
    grid = pd.DataFrame({
        "gx"   : np.arange(100) % 10,
        "gy"   : np.arange(100) // 10,
        "color": type_seq["color"].values,
        "label": type_seq["label"].values,
    })

    
    chars_per_u = favs_df[favs_df["fav_type"] == "character"].groupby("username")["id"].count()
    pct_maxed   = round((chars_per_u == 10).mean() * 100, 1)

   
    legend_annotations = fav_agg.assign(
        legend_y = 8.8 - fav_agg.index * 2.8
    ).apply(
        lambda r: dict(
            x=11.2, y=r["legend_y"], text=r["legend_text"],
            showarrow=False, xanchor="left",
            font=dict(size=13), xref="x", yref="y",
        ),
        axis=1,
    ).tolist()

    insight = dict(
        x=4.5, y=-1.5,
        showarrow=False,
        font=dict(size=11, color="rgba(255,255,255,0.65)"),
        align="center", xref="x", yref="y",
    )

    fig = go.Figure()
    fig.add_trace(go.Scatter(
        x=grid["gx"], y=grid["gy"],
        mode="markers",
        marker=dict(
            symbol="square", size=36,
            color=grid["color"].tolist(),
            line=dict(width=2.5, color="#0d0d0d"),
        ),
        text=grid["label"],
        hovertemplate="%{text}<extra></extra>",
        showlegend=False,
    ))
    # Replace the fig.update_layout block at the end of the plot_fav_type_waffle function in utilities05.py with this:

    fig.update_layout(
        template="plotly_dark",
        annotations=legend_annotations,
        xaxis=dict(visible=False, range=[-0.7, 17]),
        yaxis=dict(visible=False, range=[-2.5, 10.5]),
        height=400,
        margin=dict(l=20, r=20, t=20, b=20),
    )
    return fig
   
    



