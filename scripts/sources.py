"""Print provider pages. Does not transfer files or perform authentication."""
SOURCES = {
    "DFL tracking": "https://doi.org/10.6084/m9.figshare.28196177.v1",
    "Metrica": "https://github.com/metrica-sports/sample-data",
    "SkillCorner": "https://github.com/SkillCorner/opendata",
    "StatsBomb": "https://github.com/hudl/open-data",
    "SoccerTrack": "https://github.com/AtomScott/SoccerTrack-v2",
}

if __name__ == "__main__":
    for provider, url in SOURCES.items():
        print(provider, url)
