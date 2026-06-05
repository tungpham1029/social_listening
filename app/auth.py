from fastapi import (
    Depends,
    HTTPException
)

from fastapi.security.api_key import (
    APIKeyHeader
)

from app.core.config import API_KEY


api_key_header = APIKeyHeader(
    name="X-API-Key",
    auto_error=False
)


def get_api_key(
    api_key: str = Depends(api_key_header)
):

    if api_key != API_KEY:

        raise HTTPException(
            status_code=403,
            detail="Invalid API key"
        )

    return api_key