# ReviewSense AI - Docker Deployment

## Project Architecture

ReviewSense AI uses Docker Compose to run:

1. PostgreSQL Database
2. FastAPI Backend
3. Streamlit Frontend
4. Machine Learning Trainer

## Requirements

- Docker Desktop
- Docker Compose
- Windows PowerShell

## Step 1: Configure Environment

Copy the environment example:

```powershell
Copy-Item .env.example .env