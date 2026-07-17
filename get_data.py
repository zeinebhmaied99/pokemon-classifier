from pathlib import Path
import time

import pandas as pd
import requests


# Configuration
API_URL = "https://pokeapi.co/api/v2/pokemon"
NUMBER_OF_POKEMON = 200
PAGE_SIZE = 100
OUTPUT_FILE = Path("raw_data.csv")


def get_pokemon_list(max_pokemon: int) -> list:
    """
    Récupère la liste des Pokémon en gérant la pagination.
    """
    pokemon_list = []
    url = API_URL
    params = {
        "limit": PAGE_SIZE,
        "offset": 0,
    }

    while url and len(pokemon_list) < max_pokemon:
        print(f"Récupération de la page : {url}")

        response = requests.get(
            url,
            params=params if url == API_URL else None,
            timeout=30,
        )
        response.raise_for_status()

        data = response.json()
        pokemon_list.extend(data["results"])

        # L'API fournit directement l'URL de la page suivante
        url = data.get("next")
        params = None

    return pokemon_list[:max_pokemon]


def get_pokemon_details(pokemon: dict) -> dict:
    """
    Récupère et transforme les informations détaillées
    d'un Pokémon.
    """
    response = requests.get(pokemon["url"], timeout=30)
    response.raise_for_status()

    details = response.json()

    # Transformation de la liste "stats" en dictionnaire
    stats = {
        item["stat"]["name"]: item["base_stat"]
        for item in details["stats"]
    }

    # Classement des types selon leur slot
    types = sorted(details["types"], key=lambda item: item["slot"])

    primary_type = types[0]["type"]["name"]
    secondary_type = (
        types[1]["type"]["name"]
        if len(types) > 1
        else None
    )

    return {
        "id": details["id"],
        "name": details["name"],
        "height": details["height"],
        "weight": details["weight"],
        "base_experience": details.get("base_experience"),
        "hp": stats.get("hp"),
        "attack": stats.get("attack"),
        "defense": stats.get("defense"),
        "special_attack": stats.get("special-attack"),
        "special_defense": stats.get("special-defense"),
        "speed": stats.get("speed"),
        "primary_type": primary_type,
        "secondary_type": secondary_type,
    }


def main() -> None:
    print("Début de la récupération des données...")

    try:
        pokemon_list = get_pokemon_list(NUMBER_OF_POKEMON)
    except requests.RequestException as error:
        print(f"Erreur pendant la récupération de la liste : {error}")
        return

    pokemon_data = []

    for index, pokemon in enumerate(pokemon_list, start=1):
        try:
            details = get_pokemon_details(pokemon)
            pokemon_data.append(details)

            print(
                f"{index}/{len(pokemon_list)} : "
                f"{details['name']} récupéré"
            )

            # Petite pause pour éviter d'envoyer trop de requêtes rapidement
            time.sleep(0.05)

        except requests.RequestException as error:
            print(
                f"Erreur pour {pokemon['name']} : {error}. "
                "Ce Pokémon est ignoré."
            )

    # Création du tableau
    dataframe = pd.DataFrame(pokemon_data)

    # Création automatique du dossier data
    OUTPUT_FILE.parent.mkdir(parents=True, exist_ok=True)

    # Sauvegarde du fichier CSV
    dataframe.to_csv(OUTPUT_FILE, index=False)

    print("\nRécupération terminée.")
    print(f"Nombre de Pokémon enregistrés : {len(dataframe)}")
    print(f"Dimensions du tableau : {dataframe.shape}")
    print(f"Fichier créé : {OUTPUT_FILE.resolve()}")

    print("\nPremières lignes :")
    print(dataframe.head())


if __name__ == "__main__":
    main()