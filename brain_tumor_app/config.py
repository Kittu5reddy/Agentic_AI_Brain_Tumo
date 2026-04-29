"""
Configuration for Brain Tumor Detection & Clinical Decision Support System.
"""
import os
from pathlib import Path

BASE_DIR = os.path.abspath(os.path.dirname(__file__))

# Load .env file if it exists
try:
    from dotenv import load_dotenv
    env_file = os.path.join(BASE_DIR, ".env")
    if os.path.exists(env_file):
        load_dotenv(env_file)
except ImportError:
    pass  # python-dotenv not installed, will use environment variables


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY", "brain-tumor-secret-key-change-in-production-2024")
    SQLALCHEMY_DATABASE_URI = "sqlite:///" + os.path.join(BASE_DIR, "brain_tumor.db")
    SQLALCHEMY_TRACK_MODIFICATIONS = False
    OPENAI_API_KEY = os.environ.get("OPENAI_API_KEY", "your-openai-api-key-here")
    UPLOAD_FOLDER = os.path.join(BASE_DIR, "static", "uploads")
    MAX_CONTENT_LENGTH = 50 * 1024 * 1024  # 50 MB
    MODEL_PATH = os.path.join(BASE_DIR, "models", "best_unet_v3.pth")
    WTF_CSRF_ENABLED = True
