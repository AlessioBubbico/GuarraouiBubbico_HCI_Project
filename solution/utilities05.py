# Utility functions for Chapter 5 analysis
import pandas as pd
import numpy as np
import plotly.express as px
import plotly.graph_objects as go
from numpy import trapezoid


# What fans choose to love
def plot_fav_type(favs_df):
    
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
   


# charcater fame
def plot_character_fav(characters_df):
   
    plot_df = (
        characters_df[characters_df["favorites"] > 0]
        .sort_values("favorites", ascending=False)
        .reset_index(drop=True)
        .assign(
            rank=lambda d: np.arange(1, len(d) + 1),
            log_rank=lambda d: np.log10(np.arange(1, len(d) + 1)),
            log_favs=lambda d: np.log10(d["favorites"]),
        )
    )

    n_zero = int((characters_df["favorites"] == 0).sum())
    n_total = len(characters_df)

    # Downsample the very long tail slightly so the browser doesn't freeze, 
    # but keep the top 1000 characters exact.
    top_df = plot_df.iloc[:1000]
    tail_df = plot_df.iloc[1000:].sample(n=min(6000, len(plot_df)-1000), random_state=42)
    viz_df = pd.concat([top_df, tail_df])

    # Build annotations using .apply() to avoid for-loops and list comprehensions
    # Redesigned offsets: A wide vertical stack to completely eliminate overlap
    offsets = pd.DataFrame({
        "ax": [100, 140, 170, 140, 100],  # Pushes text far to the right in an arc
        "ay": [-90, -45,   0,  45,  90]   # Stacks text vertically with strict 45px gaps
    })
    
    top5 = plot_df.head(5).reset_index(drop=True)
    
    ann_list = pd.concat([top5, offsets], axis=1).apply(
        lambda r: dict(
            x=r["log_rank"], y=r["log_favs"],
            text=f"<b>{r['name']}</b>",
            showarrow=True, arrowhead=2, arrowwidth=1.2,
            arrowcolor="rgba(255,255,255,0.45)",
            ax=r["ax"], ay=r["ay"],
            bgcolor="rgba(0,0,0,0.75)",
            bordercolor="rgba(255,255,255,0.2)",
            borderwidth=1,
            font=dict(size=10, color="white"),
        ),
        axis=1,
    ).tolist()

    insight_annotation = dict(
        x=3.5, y=4.5,

        showarrow=False,
        bgcolor="rgba(230,57,70,0.18)",
        bordercolor="#E63946", borderwidth=1,
        font=dict(size=12, color="white"),
        align="left",
    )
    
    # Add the text box to the annotation list
    ann_list.append(insight_annotation)

    fig = go.Figure()

    fig.add_trace(go.Scatter(
        x=viz_df["log_rank"],
        y=viz_df["log_favs"],
        mode="markers",
        marker=dict(
            size=5,
            color=viz_df["log_favs"],
            colorscale="Reds",
            opacity=0.6,
            line=dict(width=0)
        ),
        customdata=viz_df[["name", "rank", "favorites"]].values,
        hovertemplate=(
            "<b>%{customdata[0]}</b><br>"
            "Rank: %{customdata[1]:,}<br>"
            "Favourites: %{customdata[2]:,}<extra></extra>"
        ),
        showlegend=False,
    ))

    fig.update_layout(
        template="plotly_dark",
        annotations=ann_list,
        xaxis=dict(
            title="Character Rank",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.07)",
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=["1st", "10th", "100th", "1,000th", "10,000th", "100,000th"],
        ),
        yaxis=dict(
            title="Total Favourites",
            showgrid=True,
            gridcolor="rgba(255,255,255,0.07)",
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=["1", "10", "100", "1K", "10K", "100K"],
        ),
        height=560,
        margin=dict(l=70, r=50, t=115, b=70),
    )

    return fig




# main vs supporting

def plot_role_violin(characters_df, character_anime_works_df):
    """
    Violin plot comparing the favourites distribution of Main vs Supporting characters.
    Calculates log density in Pandas first to ensure the violin shape renders correctly.
    """
    import numpy as np
    import pandas as pd
    import plotly.express as px

    has_main = (
        character_anime_works_df
        .assign(is_main=lambda d: d["role"] == "Main")
        .groupby("character_mal_id")["is_main"]
        .any()
        .reset_index()
        .assign(primary_role=lambda d: d["is_main"].map({True: "Main", False: "Supporting"}))
        .drop(columns="is_main")
    )

    plot_df = (
        characters_df
        .merge(has_main, on="character_mal_id", how="left")
        .assign(primary_role=lambda d: d["primary_role"].fillna("Supporting"))
        .query("favorites > 0")
        .assign(Log_Favourites=lambda d: np.log10(d["favorites"]))
        .rename(columns={"primary_role": "Role"})
    )

    fig = px.violin(
        plot_df,
        x="Role",
        y="Log_Favourites",
        color="Role",
        color_discrete_map={"Main": "#58a6ff", "Supporting": "#E63946"},
        box=True,
        points=False,
        hover_data={"favorites": True, "Log_Favourites": False, "Role": False},
        labels={"Log_Favourites": "Favourites (log scale)", "Role": ""},
        template="plotly_dark",
    )
    
    fig.update_layout(
        showlegend=False,
        height=520,
        margin=dict(l=60, r=40, t=110, b=60),
        yaxis=dict(
            tickmode="array",
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=["1", "10", "100", "1K", "10K", "100K"]
        )
    )
    
    return fig


def plot_pure_supporting_bar(characters_df, character_anime_works_df):

    is_pure_supp = (
        character_anime_works_df
        .assign(is_supp=lambda d: d["role"] == "Supporting")
        .groupby("character_mal_id")["is_supp"]
        .all()
        .reset_index()
        .query("is_supp == True")["character_mal_id"]
    )

    top_df = (
        characters_df[characters_df["character_mal_id"].isin(is_pure_supp)]
        .query("favorites > 0")
        .sort_values("favorites", ascending=True)
        .tail(12)
        .reset_index(drop=True)
    )

    fig = px.bar(
        top_df,
        x="favorites",
        y="name",
        orientation="h",
        color="favorites",
        color_continuous_scale="Reds",
        text="favorites",
        title="<b> Top Supporting-Only Characters</b><br>",
        labels={"favorites": "Favourites", "name": ""},
        template="plotly_dark",
    )
    fig.update_traces(texttemplate="%{text:,}", textposition="outside")
    fig.update_layout(
        coloraxis_showscale=False,
        height=480,
        margin=dict(l=160, r=80, t=100, b=50),
    )
    return fig


def plot_nicknames(character_nicknames_df, characters_df):
    """
    Draws a Box Plot showing the multiplier effect of nicknames on favourites.
    Groups nicknames into 5 discrete categories to create a clear 'staircase' effect.
    Strictly avoids loops and list comprehensions.
    """
    import numpy as np
    import pandas as pd
    import plotly.express as px

    # 1. Count nicknames per character
    nick_counts = (
        character_nicknames_df
        .dropna(subset=["nickname"])
        .groupby("character_mal_id", as_index=False)
        .agg(n_nicks=("nickname", "count"))
    )

    # 2. Merge, filter, and create discrete categories
    plot_df = (
        characters_df
        .merge(nick_counts, on="character_mal_id", how="inner")
        .query("favorites > 0")
        .assign(
            Log_Favourites=lambda d: np.log10(d["favorites"]),
            n_nicks_capped=lambda d: d["n_nicks"].clip(upper=5),
            Category=lambda d: d["n_nicks_capped"].map({
                1: "1 Nickname",
                2: "2 Nicknames",
                3: "3 Nicknames",
                4: "4 Nicknames",
                5: "5+ Nicknames"
            })
        )
        .sort_values("n_nicks_capped")
    )

    # 3. Create the Box Plot
    fig = px.box(
        plot_df,
        x="Category",
        y="Log_Favourites",
        color="Category",
        color_discrete_sequence=["#457B9D", "#2A9D8F", "#E9C46A", "#F4A261", "#E63946"],
        points="outliers", # Shows only the extreme dots (the icons) to keep it clean
        hover_data={"favorites": True, "name": True, "Category": False, "Log_Favourites": False},
        title="<b>Nicknames as cultural penetration</b>",
        template="plotly_dark",
        labels={"Category": "Number of Community Nicknames"}
    )
    
    # 4. Add annotations for the top 5 absolute icons (vectorized, no loops)
    top_icons = plot_df.sort_values("favorites", ascending=False).head(5).reset_index(drop=True)
    
    offsets = pd.DataFrame({
        "ax": [-60,  60, -60,  70, -70],
        "ay": [  0, -20, -30,  20,  30]
    })
    
    ann_list = pd.concat([top_icons, offsets], axis=1).apply(
        lambda r: dict(
            x=r["Category"], y=r["Log_Favourites"],
            text=f"<b>{r['name']}</b>",
            showarrow=True, arrowhead=2, arrowwidth=1.5,
            arrowcolor="rgba(255,255,255,0.45)",
            ax=r["ax"], ay=r["ay"],
            font=dict(size=10, color="white"),
            bgcolor="rgba(0,0,0,0.75)",
            bordercolor="rgba(255,255,255,0.15)",
            borderwidth=1
        ),
        axis=1
    ).tolist()

    fig.update_layout(
        showlegend=False,
        yaxis_title="Total Favourites (log scale)",
        yaxis=dict(
            tickmode="array",
            tickvals=[0, 1, 2, 3, 4, 5],
            ticktext=["1", "10", "100", "1K", "10K", "100K"]
        ),
        annotations=ann_list,
        height=580,
        margin=dict(l=70, r=50, t=110, b=70)
    )

    return fig