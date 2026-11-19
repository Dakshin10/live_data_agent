"""API Clients package."""

from app.clients.open_meteo import (
    CityNotFoundError,
    OpenMeteoClient,
    OpenMeteoError,
    RateLimitExceededError,
    WeatherAPIResponseError,
)

__all__ = [
    "OpenMeteoClient",
    "OpenMeteoError",
    "CityNotFoundError",
    "RateLimitExceededError",
    "WeatherAPIResponseError",
]
