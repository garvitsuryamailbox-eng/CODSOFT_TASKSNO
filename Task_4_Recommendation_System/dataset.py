"""
Task 4: Dataset Module for Movie Recommendation System
CodSoft Artificial Intelligence Internship

Provides movie metadata, genres, keywords, cast, and user rating histories.
"""

from typing import List, Dict, Any

# Curated benchmark dataset of diverse movies
MOVIES_METADATA: List[Dict[str, Any]] = [
    {
        "id": 1,
        "title": "Inception",
        "year": 2010,
        "genres": ["Sci-Fi", "Action", "Thriller", "Mind-Bending"],
        "director": "Christopher Nolan",
        "cast": ["Leonardo DiCaprio", "Joseph Gordon-Levitt", "Elliot Page"],
        "overview": "A thief who steals corporate secrets through dream-sharing technology is given the inverse task of planting an idea into the mind of a C.E.O."
    },
    {
        "id": 2,
        "title": "Interstellar",
        "year": 2014,
        "genres": ["Sci-Fi", "Drama", "Adventure", "Space"],
        "director": "Christopher Nolan",
        "cast": ["Matthew McConaughey", "Anne Hathaway", "Jessica Chastain"],
        "overview": "A team of explorers travel through a wormhole in space in an attempt to ensure humanity's survival as Earth faces famine."
    },
    {
        "id": 3,
        "title": "The Dark Knight",
        "year": 2008,
        "genres": ["Action", "Crime", "Drama", "Superhero"],
        "director": "Christopher Nolan",
        "cast": ["Christian Bale", "Heath Ledger", "Aaron Eckhart"],
        "overview": "When the menace known as the Joker wreaks havoc and chaos on Gotham City, Batman must accept one of the greatest psychological tests of his ability to fight injustice."
    },
    {
        "id": 4,
        "title": "The Matrix",
        "year": 1999,
        "genres": ["Sci-Fi", "Action", "Cyberpunk", "Mind-Bending"],
        "director": "Lana Wachowski",
        "cast": ["Keanu Reeves", "Laurence Fishburne", "Carrie-Anne Moss"],
        "overview": "A computer hacker learns from mysterious rebels about the true nature of his reality and his role in the war against its controllers."
    },
    {
        "id": 5,
        "title": "Pulp Fiction",
        "year": 1994,
        "genres": ["Crime", "Drama", "Cult", "Thriller"],
        "director": "Quentin Tarantino",
        "cast": ["John Travolta", "Uma Thurman", "Samuel L. Jackson"],
        "overview": "The lives of two mob hitmen, a boxer, a gangster and his wife, and a pair of diner bandits intertwine in four tales of violence and redemption."
    },
    {
        "id": 6,
        "title": "Fight Club",
        "year": 1999,
        "genres": ["Drama", "Psychological", "Thriller", "Cult"],
        "director": "David Fincher",
        "cast": ["Brad Pitt", "Edward Norton", "Helena Bonham Carter"],
        "overview": "An insomniac office worker looking for a way to change his life crosses paths with a devil-may-care soap maker and forms an underground fight club."
    },
    {
        "id": 7,
        "title": "Forrest Gump",
        "year": 1994,
        "genres": ["Drama", "Romance", "Comedy", "Inspirational"],
        "director": "Robert Zemeckis",
        "cast": ["Tom Hanks", "Robin Wright", "Gary Sinise"],
        "overview": "The history of the United States from the 1950s to the '70s unfolds from the perspective of an Alabama man with an IQ of 75 yearning to be reunited with his childhood sweetheart."
    },
    {
        "id": 8,
        "title": "The Shawshank Redemption",
        "year": 1994,
        "genres": ["Drama", "Crime", "Inspirational", "Classic"],
        "director": "Frank Darabont",
        "cast": ["Tim Robbins", "Morgan Freeman", "Bob Gunton"],
        "overview": "Two imprisoned men bond over a number of years, finding solace and eventual redemption through acts of common decency."
    },
    {
        "id": 9,
        "title": "Spirited Away",
        "year": 2001,
        "genres": ["Animation", "Adventure", "Fantasy", "Anime"],
        "director": "Hayao Miyazaki",
        "cast": ["Rumi Hiiragi", "Miyu Irino", "Mari Natsuki"],
        "overview": "During her family's move to the suburbs, a sullen 10-year-old girl wanders into a world ruled by gods, witches, and spirits where humans are changed into beasts."
    },
    {
        "id": 10,
        "title": "Your Name",
        "year": 2016,
        "genres": ["Animation", "Romance", "Fantasy", "Anime", "Drama"],
        "director": "Makoto Shinkai",
        "cast": ["Ryunosuke Kamiki", "Mone Kamishiraishi", "Ryo Narita"],
        "overview": "Two teenagers share a profound, magical connection upon discovering they are swapping bodies, but things become complicated when the boy decides to meet in person."
    },
    {
        "id": 11,
        "title": "Avengers: Endgame",
        "year": 2019,
        "genres": ["Action", "Sci-Fi", "Adventure", "Superhero"],
        "director": "Anthony Russo",
        "cast": ["Robert Downey Jr.", "Chris Evans", "Mark Ruffalo"],
        "overview": "After the devastating events of Infinity War, the universe is in ruins. With the help of remaining allies, the Avengers assemble once more to reverse Thanos' actions."
    },
    {
        "id": 12,
        "title": "Parasite",
        "year": 2019,
        "genres": ["Thriller", "Drama", "Dark Comedy", "Mystery"],
        "director": "Bong Joon Ho",
        "cast": ["Song Kang-ho", "Lee Sun-kyun", "Cho Yeo-jeong"],
        "overview": "Greed and class discrimination threaten the newly formed symbiotic relationship between the wealthy Park family and the destitute Kim clan."
    }
]

# User ratings matrix (Users 101-106 across movies 1-12)
USER_RATINGS: List[Dict[str, Any]] = [
    # User 101: Sci-Fi & Mind-Bending Enthusiast (Nolan/Matrix fan)
    {"user_id": 101, "movie_id": 1, "rating": 5.0},
    {"user_id": 101, "movie_id": 2, "rating": 5.0},
    {"user_id": 101, "movie_id": 3, "rating": 4.5},
    {"user_id": 101, "movie_id": 4, "rating": 4.8},
    {"user_id": 101, "movie_id": 7, "rating": 2.5},
    {"user_id": 101, "movie_id": 11, "rating": 4.0},

    # User 102: Drama, Crime & Classic Cinema Enthusiast
    {"user_id": 102, "movie_id": 5, "rating": 5.0},
    {"user_id": 102, "movie_id": 6, "rating": 4.5},
    {"user_id": 102, "movie_id": 7, "rating": 4.8},
    {"user_id": 102, "movie_id": 8, "rating": 5.0},
    {"user_id": 102, "movie_id": 12, "rating": 4.7},
    {"user_id": 102, "movie_id": 11, "rating": 2.0},

    # User 103: Animation & Japanese Anime Enthusiast
    {"user_id": 103, "movie_id": 9, "rating": 5.0},
    {"user_id": 103, "movie_id": 10, "rating": 5.0},
    {"user_id": 103, "movie_id": 7, "rating": 3.5},
    {"user_id": 103, "movie_id": 1, "rating": 3.0},

    # User 104: Blockbuster Action & Sci-Fi Fan
    {"user_id": 104, "movie_id": 1, "rating": 4.5},
    {"user_id": 104, "movie_id": 3, "rating": 5.0},
    {"user_id": 104, "movie_id": 4, "rating": 4.2},
    {"user_id": 104, "movie_id": 11, "rating": 5.0},
    {"user_id": 104, "movie_id": 9, "rating": 2.0},

    # User 105: Thriller & Dark Psychological Cinephile
    {"user_id": 105, "movie_id": 3, "rating": 4.5},
    {"user_id": 105, "movie_id": 5, "rating": 4.8},
    {"user_id": 105, "movie_id": 6, "rating": 5.0},
    {"user_id": 105, "movie_id": 12, "rating": 5.0},
    {"user_id": 105, "movie_id": 7, "rating": 2.0}
]
