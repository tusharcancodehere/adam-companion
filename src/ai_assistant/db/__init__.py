"""SQLite persistence package."""

from ai_assistant.db.connection import open_db
from ai_assistant.db.repository import Repository

__all__ = ["Repository", "open_db"]


if __name__ == "__main__":
    print("db package exports:", __all__)
