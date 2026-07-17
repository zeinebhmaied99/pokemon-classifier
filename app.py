from pathlib import Path
from datetime import datetime
import json

import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


# =========================================================
# Configuration générale
# =========================================================

st.set_page_config(
    page_title="Pokémon Classification Dashboard",
    page_icon="⚡",
    layout="wide"
)

BASE_DIR = Path(__file__).resolve().parent


def find_file(filename: str) -> Path:
    """
    Cherche un fichier à la racine du projet,
    puis dans le dossier data/.
    """
    possible_paths = [
        BASE_DIR / filename,
        BASE_DIR / "data" / filename,
    ]

    for path in possible_paths:
        if path.exists():
            return path

    raise FileNotFoundError(
        f"Le fichier '{filename}' est introuvable. "
        f"Vérifie qu'il se trouve dans {BASE_DIR} ou dans data/."
    )


# =========================================================
# Chargement avec cache
# =========================================================

@st.cache_data
def load_data():
    raw_path = find_file("raw_data.csv")
    clean_path = find_file("clean_data.csv")

    raw_df = pd.read_csv(raw_path)
    clean_df = pd.read_csv(clean_path)

    return raw_df, clean_df


@st.cache_resource
def load_model_artifacts():
    model = joblib.load(find_file("model.pkl"))
    scaler = joblib.load(find_file("scaler.pkl"))
    label_encoder = joblib.load(find_file("label_encoder.pkl"))

    return model, scaler, label_encoder


@st.cache_data
def load_metrics():
    metrics_path = find_file("model_metrics.json")

    with open(metrics_path, "r", encoding="utf-8") as file:
        return json.load(file)


try:
    raw_df, clean_df = load_data()
    model, scaler, label_encoder = load_model_artifacts()
    metrics = load_metrics()

except (FileNotFoundError, OSError, ValueError) as error:
    st.error(f"Erreur pendant le chargement des fichiers : {error}")
    st.stop()


FEATURES = metrics["features"]
TARGET = "primary_type"
CLASS_LABELS = metrics["class_labels"]
BEST_MODEL_NAME = metrics["best_model"]


# =========================================================
# Barre latérale
# =========================================================

st.sidebar.title("⚡ Navigation")

page = st.sidebar.radio(
    "Choisir une section",
    [
        "Accueil",
        "Vue des données",
        "Exploration EDA",
        "Performance du modèle",
        "Prédiction en direct",
    ]
)

st.sidebar.divider()

available_types = sorted(clean_df[TARGET].dropna().unique())

selected_types = st.sidebar.multiselect(
    "Filtrer les types de Pokémon",
    options=available_types,
    default=available_types
)

if selected_types:
    filtered_df = clean_df[
        clean_df[TARGET].isin(selected_types)
    ].copy()
else:
    filtered_df = clean_df.iloc[0:0].copy()
    st.sidebar.warning("Sélectionne au moins un type.")


# =========================================================
# 1. Accueil
# =========================================================

if page == "Accueil":

    st.title("⚡ Pokémon Classification Dashboard")

    st.markdown(
        """
        Cette application présente un pipeline de data science complet.
        Les données sont récupérées automatiquement depuis PokéAPI,
        nettoyées et utilisées pour entraîner un modèle capable de prédire
        le type principal d'un Pokémon à partir de ses statistiques.
        """
    )

    st.markdown(
        "**Source des données :** "
        "[PokéAPI](https://pokeapi.co/api/v2/pokemon?limit=200)"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric(
        "Nombre de Pokémon",
        len(clean_df)
    )

    col2.metric(
        "Nombre de classes",
        clean_df[TARGET].nunique()
    )

    col3.metric(
        "Meilleur modèle",
        BEST_MODEL_NAME
    )

    st.subheader("Objectif du modèle")

    st.write(
        "Le modèle utilise la taille, le poids, l'expérience de base, "
        "les HP, l'attaque, la défense, l'attaque spéciale, "
        "la défense spéciale et la vitesse afin de prédire "
        "la colonne `primary_type`."
    )

    st.subheader("Variables utilisées")

    st.code("\n".join(FEATURES))


# =========================================================
# 2. Vue des données
# =========================================================

elif page == "Vue des données":

    st.title("📋 Vue des données")

    raw_tab, clean_tab = st.tabs(
        ["Données brutes", "Données nettoyées"]
    )

    with raw_tab:
        st.subheader("Aperçu de raw_data.csv")
        st.dataframe(raw_df.head(50), use_container_width=True)

    with clean_tab:
        st.subheader("Aperçu de clean_data.csv")
        st.dataframe(clean_df.head(50), use_container_width=True)

    st.subheader("Comparaison avant et après nettoyage")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### Données brutes")
        st.metric("Lignes", raw_df.shape[0])
        st.metric("Colonnes", raw_df.shape[1])
        st.metric(
            "Valeurs manquantes",
            int(raw_df.isna().sum().sum())
        )
        st.metric(
            "Doublons",
            int(raw_df.duplicated().sum())
        )

    with col2:
        st.markdown("### Données nettoyées")
        st.metric("Lignes", clean_df.shape[0])
        st.metric("Colonnes", clean_df.shape[1])
        st.metric(
            "Valeurs manquantes",
            int(clean_df.isna().sum().sum())
        )
        st.metric(
            "Doublons",
            int(clean_df.duplicated().sum())
        )

    with st.expander("Afficher les valeurs manquantes par colonne"):
        missing_comparison = pd.DataFrame({
            "raw_missing": raw_df.isna().sum(),
            "clean_missing": clean_df.isna().sum()
        })

        st.dataframe(
            missing_comparison,
            use_container_width=True
        )

    with st.expander("Statistiques descriptives"):
        st.dataframe(
            clean_df.describe(include="all"),
            use_container_width=True
        )


# =========================================================
# 3. EDA
# =========================================================

elif page == "Exploration EDA":

    st.title("📊 Exploration interactive")

    st.info(
        "Les graphiques sont mis à jour automatiquement selon "
        "les types choisis dans la barre latérale."
    )

    if filtered_df.empty:
        st.warning("Aucune donnée à afficher.")
        st.stop()

    # Graphique 1 : équilibre des classes
    type_counts = (
        filtered_df[TARGET]
        .value_counts()
        .rename_axis("primary_type")
        .reset_index(name="count")
    )

    fig_balance = px.bar(
        type_counts,
        x="primary_type",
        y="count",
        title="Nombre de Pokémon par type principal",
        labels={
            "primary_type": "Type principal",
            "count": "Nombre de Pokémon"
        }
    )

    st.plotly_chart(
        fig_balance,
        use_container_width=True
    )

    # Graphique 2 : matrice de corrélation
    numeric_columns = [
        column
        for column in FEATURES
        if column in filtered_df.columns
    ]

    correlation = filtered_df[numeric_columns].corr()

    fig_correlation = px.imshow(
        correlation,
        text_auto=".2f",
        aspect="auto",
        title="Matrice de corrélation des variables numériques",
        labels={
            "color": "Corrélation"
        },
        zmin=-1,
        zmax=1
    )

    st.plotly_chart(
        fig_correlation,
        use_container_width=True
    )

    # Graphique 3 : relation entre deux variables
    st.subheader("Relation entre deux variables")

    col1, col2 = st.columns(2)

    with col1:
        x_feature = st.selectbox(
            "Variable de l'axe X",
            numeric_columns,
            index=numeric_columns.index("attack")
            if "attack" in numeric_columns else 0
        )

    with col2:
        y_feature = st.selectbox(
            "Variable de l'axe Y",
            numeric_columns,
            index=numeric_columns.index("defense")
            if "defense" in numeric_columns else 1
        )

    fig_scatter = px.scatter(
        filtered_df,
        x=x_feature,
        y=y_feature,
        color=TARGET,
        hover_name="name",
        title=f"{x_feature} par rapport à {y_feature}",
        labels={
            x_feature: x_feature.replace("_", " ").title(),
            y_feature: y_feature.replace("_", " ").title(),
            TARGET: "Type principal"
        }
    )

    st.plotly_chart(
        fig_scatter,
        use_container_width=True
    )

    # Graphique 4 : boxplot interactif
    box_feature = st.selectbox(
        "Variable à comparer entre les classes",
        numeric_columns,
        index=numeric_columns.index("hp")
        if "hp" in numeric_columns else 0
    )

    fig_box = px.box(
        filtered_df,
        x=TARGET,
        y=box_feature,
        color=TARGET,
        points="outliers",
        title=f"Distribution de {box_feature} selon le type",
        labels={
            TARGET: "Type principal",
            box_feature: box_feature.replace("_", " ").title()
        }
    )

    fig_box.update_layout(showlegend=False)

    st.plotly_chart(
        fig_box,
        use_container_width=True
    )


# =========================================================
# 4. Performance du modèle
# =========================================================

elif page == "Performance du modèle":

    st.title("🤖 Performance du modèle")

    st.success(f"Modèle sélectionné : {BEST_MODEL_NAME}")

    model_results = pd.DataFrame(
        metrics["all_model_results"]
    ).T.reset_index()

    model_results = model_results.rename(
        columns={
            "index": "model",
            "accuracy": "Accuracy",
            "precision": "Macro Precision",
            "recall": "Macro Recall",
            "f1": "Macro F1"
        }
    )

    st.subheader("Comparaison des modèles")

    st.dataframe(
        model_results.style.format({
            "Accuracy": "{:.3f}",
            "Macro Precision": "{:.3f}",
            "Macro Recall": "{:.3f}",
            "Macro F1": "{:.3f}"
        }),
        use_container_width=True
    )

    fig_models = px.bar(
        model_results,
        x="model",
        y="Macro F1",
        title="Comparaison du macro F1-score",
        labels={
            "model": "Modèle",
            "Macro F1": "Macro F1-score"
        }
    )

    st.plotly_chart(
        fig_models,
        use_container_width=True
    )

    # Matrice de confusion
    st.subheader("Matrice de confusion")

    confusion_matrix = np.array(
        metrics["confusion_matrix"]
    )

    fig_confusion = px.imshow(
        confusion_matrix,
        x=CLASS_LABELS,
        y=CLASS_LABELS,
        text_auto=True,
        aspect="auto",
        title=f"Matrice de confusion — {BEST_MODEL_NAME}",
        labels={
            "x": "Classe prédite",
            "y": "Classe réelle",
            "color": "Nombre"
        }
    )

    fig_confusion.update_xaxes(tickangle=45)

    st.plotly_chart(
        fig_confusion,
        use_container_width=True
    )

    # Importance des variables
    st.subheader("Importance des variables")

    if hasattr(model, "feature_importances_"):

        importance_values = model.feature_importances_

        importance_title = "Importance des variables — Random Forest"

    elif hasattr(model, "coef_"):

        # Pour une classification multiclasse, on calcule
        # la moyenne de la valeur absolue des coefficients.
        importance_values = np.mean(
            np.abs(model.coef_),
            axis=0
        )

        importance_title = (
            "Importance moyenne des variables — "
            "coefficients de la régression logistique"
        )

    else:
        importance_values = None
        importance_title = ""

    if importance_values is not None:

        importance_df = pd.DataFrame({
            "feature": FEATURES,
            "importance": importance_values
        }).sort_values(
            "importance",
            ascending=True
        )

        fig_importance = px.bar(
            importance_df,
            x="importance",
            y="feature",
            orientation="h",
            title=importance_title,
            labels={
                "importance": "Importance",
                "feature": "Variable"
            }
        )

        st.plotly_chart(
            fig_importance,
            use_container_width=True
        )

    else:
        st.warning(
            "Le modèle sélectionné ne fournit pas "
            "d'importance des variables."
        )

    st.markdown(
        """
        **Interprétation :** le modèle est comparé principalement avec le
        macro F1-score, car les classes de Pokémon ne possèdent pas toutes
        le même nombre d'exemples.
        """
    )


# =========================================================
# 5. Prédiction en direct
# =========================================================

elif page == "Prédiction en direct":

    st.title("🔮 Prédiction en direct")

    st.write(
        "Entre les statistiques d'un Pokémon fictif, puis clique "
        "sur **Prédire le type**."
    )

    input_values = {}

    columns = st.columns(3)

    for index, feature in enumerate(FEATURES):

        minimum = float(clean_df[feature].min())
        maximum = float(clean_df[feature].max())
        median = float(clean_df[feature].median())

        with columns[index % 3]:

            input_values[feature] = st.number_input(
                label=feature.replace("_", " ").title(),
                min_value=minimum,
                max_value=maximum,
                value=median,
                step=1.0,
                key=f"input_{feature}"
            )

    st.divider()

    if st.button(
        "Prédire le type",
        type="primary",
        use_container_width=True
    ):

        input_dataframe = pd.DataFrame(
            [[input_values[feature] for feature in FEATURES]],
            columns=FEATURES
        )

        scaled_input = scaler.transform(input_dataframe)

        encoded_prediction = model.predict(scaled_input)[0]

        predicted_class = label_encoder.inverse_transform(
            [encoded_prediction]
        )[0]

        st.success(
            f"Type principal prédit : **{predicted_class.upper()}**"
        )

        if hasattr(model, "predict_proba"):

            probabilities = model.predict_proba(
                scaled_input
            )[0]

            probability_df = pd.DataFrame({
                "Type": label_encoder.classes_,
                "Probabilité": probabilities
            }).sort_values(
                "Probabilité",
                ascending=False
            )

            st.subheader("Probabilités prédites")

            fig_probability = px.bar(
                probability_df,
                x="Probabilité",
                y="Type",
                orientation="h",
                title="Probabilité estimée pour chaque type",
                labels={
                    "Probabilité": "Probabilité",
                    "Type": "Type de Pokémon"
                }
            )

            fig_probability.update_layout(
                yaxis={
                    "categoryorder": "total ascending"
                }
            )

            st.plotly_chart(
                fig_probability,
                use_container_width=True
            )

            st.dataframe(
                probability_df.style.format({
                    "Probabilité": "{:.2%}"
                }),
                use_container_width=True
            )


# =========================================================
# Pied de page
# =========================================================

st.divider()

try:
    last_updated_timestamp = find_file(
        "clean_data.csv"
    ).stat().st_mtime

    last_updated = datetime.fromtimestamp(
        last_updated_timestamp
    ).strftime("%d/%m/%Y")

except OSError:
    last_updated = "date inconnue"

st.caption(
    f"Données : PokéAPI | Dernière mise à jour locale : {last_updated}"
)