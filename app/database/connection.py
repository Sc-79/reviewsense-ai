import os

from dotenv import load_dotenv
from sqlalchemy import create_engine
from sqlalchemy.orm import declarative_base, sessionmaker

# Load environment variables from .env
load_dotenv()

# Read database URL
DATABASE_URL = os.getenv("DATABASE_URL")

if not DATABASE_URL:
    raise RuntimeError("DATABASE_URL is not configured in .env")

# Create database engine
engine = create_engine(DATABASE_URL, pool_pre_ping=True)

# Create database session
SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False)

# Base class for database models
Base = declarative_base()
