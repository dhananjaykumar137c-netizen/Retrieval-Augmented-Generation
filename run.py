"""Root entrypoint to start the FastAPI web server."""

import logging

import uvicorn

from backend.config import HOST, PORT

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  %(levelname)-8s  %(message)s",
)


def main() -> None:
    """Run the Uvicorn server."""
    uvicorn.run(
        "backend.api.server:app",
        host=HOST,
        port=PORT,
        reload=True,
    )


if __name__ == "__main__":
    main()
