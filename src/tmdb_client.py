import json
import time
from pathlib import Path
from typing import Optional

import requests

TMDB_BASE_URL = "https://api.themoviedb.org/3"


class TMDbClient:
    def __init__(
        self,
        api_key: str,
        cache_dir: str = "data/raw/tmdb_cache",
        requests_per_second: float = 4.0,
    ):
        if not api_key:
            raise ValueError(
                "Missing TMDB_API_KEY."
            )
        self.api_key = api_key
        self.cache_dir = Path(cache_dir)
        self.cache_dir.mkdir(parents=True, exist_ok=True)
        self.min_interval = 1.0 / requests_per_second
        self._last_request_time = 0.0

    def _throttle(self):
        elapsed = time.time() - self._last_request_time
        if elapsed < self.min_interval:
            time.sleep(self.min_interval - elapsed)
        self._last_request_time = time.time()

    def _cache_path(self, tmdb_id: int) -> Path:
        return self.cache_dir / f"{tmdb_id}.json"

    def get_movie_full(self, tmdb_id: int, force_refresh: bool = False) -> Optional[dict]:
        """
        Retrieves details, credits, and keywords in a single api call
        (via `append_to_response`), with disk caching and retry logic.
        Returns `None` if the movie does not exist (404) or after 3 network failures.
        """
        cache_file = self._cache_path(tmdb_id)
        if cache_file.exists() and not force_refresh:
            with open(cache_file, "r", encoding="utf-8") as f:
                return json.load(f)

        url = f"{TMDB_BASE_URL}/movie/{tmdb_id}"
        params = {
            "api_key": self.api_key,
            "append_to_response": "credits,keywords",
        }

        for attempt in range(3):
            self._throttle()
            try:
                resp = requests.get(url, params=params, timeout=10)
            except requests.RequestException as e:
                print(f"[warn] network error for tmdb_id={tmdb_id}: {e}, retry...")
                time.sleep(2 * (attempt + 1))
                continue

            if resp.status_code == 200:
                data = resp.json()
                with open(cache_file, "w", encoding="utf-8") as f:
                    json.dump(data, f)
                return data
            elif resp.status_code == 404:
                return None
            elif resp.status_code == 429:
                retry_after = int(resp.headers.get("Retry-After", 2))
                print(f"[warn] rate limited, pause {retry_after}s")
                time.sleep(retry_after)
            else:
                print(f"[warn] status {resp.status_code} pour tmdb_id={tmdb_id}, retry...")
                time.sleep(2 * (attempt + 1))

        print(f"[error] definitive failure for tmdb_id={tmdb_id}")
        return None

    def discover_movie_ids_by_decade(
        self, start_year: int, end_year: int, max_pages: int, min_vote_count: int = 1
    ) -> list:
        """
        Returns the tmdb_ids of movies released between start_year and end_year via
        /discover/movie, sorted by popularity, up to max_pages.
        """
        ids = []
        url = f"{TMDB_BASE_URL}/discover/movie"
        for page in range(1, max_pages + 1):
            params = {
                "api_key": self.api_key,
                "primary_release_date.gte": f"{start_year}-01-01",
                "primary_release_date.lte": f"{end_year}-12-31",
                "sort_by": "popularity.desc",
                "vote_count.gte": min_vote_count,
                "include_adult": "false",
                "page": page,
            }
            self._throttle()
            try:
                resp = requests.get(url, params=params, timeout=10)
            except requests.RequestException as e:
                print(f"[warn] discover error page {page} ({start_year}-{end_year}): {e}")
                continue

            if resp.status_code != 200:
                print(f"[warn] discover status {resp.status_code} page {page}")
                break

            data = resp.json()
            results = data.get("results", [])
            if not results:
                break

            ids.extend([m["id"] for m in results])
            if page >= data.get("total_pages", 1):
                break

        return ids

    @staticmethod
    def parse_movie(raw: Optional[dict]) -> Optional[dict]:
        """Flattens a raw TMDb response into a DataFrame ready for pandas."""
        if raw is None:
            return None

        genres = [g["name"] for g in raw.get("genres", [])]
        keywords = [k["name"] for k in raw.get("keywords", {}).get("keywords", [])]

        cast_list = raw.get("credits", {}).get("cast", [])
        top_cast = [c["name"] for c in cast_list[:5]]

        crew_list = raw.get("credits", {}).get("crew", [])
        directors = [c["name"] for c in crew_list if c.get("job") == "Director"]

        return {
            "tmdb_id": raw.get("id"),
            "imdb_id": raw.get("imdb_id"),
            "title": raw.get("title"),
            "original_title": raw.get("original_title"),
            "overview": raw.get("overview") or "",
            "genres": genres,
            "keywords": keywords,
            "cast": top_cast,
            "director": directors[0] if directors else None,
            "release_date": raw.get("release_date") or None,
            "runtime": raw.get("runtime"),
            "popularity": raw.get("popularity"),
            "vote_average": raw.get("vote_average"),
            "vote_count": raw.get("vote_count"),
            "poster_path": raw.get("poster_path"),
            "original_language": raw.get("original_language"),
        }
