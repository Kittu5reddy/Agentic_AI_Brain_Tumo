"""
Flask Application Entry Point.
Registers blueprints, initializes database, seeds default accounts.
Integrates RAG pipeline for knowledge base management.
"""
import os
import sys

# Add app directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from flask import Flask, redirect, url_for, request, send_from_directory
from flask_login import LoginManager
from flask_wtf import CSRFProtect
import bcrypt

from config import Config
from database.db import db
from models_db.schema import User, Patient, Analysis, Report


def create_app():
    """Application factory."""
    app = Flask(__name__)
    app.config.from_object(Config)

    # Ensure upload folder exists
    os.makedirs(app.config["UPLOAD_FOLDER"], exist_ok=True)

    # Initialize extensions
    db.init_app(app)
    csrf = CSRFProtect(app)

    # Flask-Login setup
    login_manager = LoginManager()
    login_manager.init_app(app)
    login_manager.login_view = "auth.login"
    login_manager.login_message = "Please log in to access this page."
    login_manager.login_message_category = "info"

    @login_manager.user_loader
    def load_user(user_id):
        return User.query.get(int(user_id))

    # Favicon route to prevent 404 errors
    @app.route('/favicon.ico')
    def favicon():
        return send_from_directory(
            os.path.join(app.root_path, 'static'),
            'favicon.svg',
            mimetype='image/svg+xml'
        )

    # Register blueprints
    from routes.auth import auth_bp
    from routes.doctor import doctor_bp
    from routes.admin import admin_bp

    app.register_blueprint(auth_bp)
    app.register_blueprint(doctor_bp)
    app.register_blueprint(admin_bp)

    # Properly exempt specific views from CSRF using Flask-WTF's native mechanism
    # This must happen AFTER blueprint registration so the view functions are registered
    csrf.exempt(admin_bp)
    csrf.exempt(doctor_bp)

    # Initialize RAG Pipeline
    _initialize_rag(app)

    # Root route
    @app.route("/")
    def index():
        return redirect(url_for("auth.login"))

    # Create tables and seed data
    with app.app_context():
        db.create_all()
        _seed_data()

    return app


def _initialize_rag(app):
    """Initialize RAG pipeline for medical knowledge base."""
    try:
        from utils.rag_pipeline import initialize_rag
        
        # Set up RAG database path
        rag_db_path = os.path.join(os.path.dirname(__file__), "data", "chroma_db")
        api_key = app.config.get("OPENAI_API_KEY")
        
        if not api_key:
            print("[RAG] Warning: OPENAI_API_KEY not set. RAG features will be limited.")
            app.config["RAG_PIPELINE"] = None
            return
        
        # Initialize RAG pipeline
        rag_pipeline = initialize_rag(db_path=rag_db_path, api_key=api_key)
        app.config["RAG_PIPELINE"] = rag_pipeline
        
        stats = rag_pipeline.get_collection_stats()
        print(f"[RAG] Initialized. Status: {stats.get('status')} | Documents: {stats.get('total_documents', 0)}")
        
    except ImportError:
        print("[RAG] Warning: RAG dependencies not installed. Install with: pip install chromadb pypdf langchain langchain-community langchain-openai")
        app.config["RAG_PIPELINE"] = None
    except Exception as e:
        print(f"[RAG] Initialization error: {e}")
        app.config["RAG_PIPELINE"] = None


def _seed_data():
    """Create default admin and demo doctor accounts if they don't exist."""
    # Admin account
    if not User.query.filter_by(username="admin").first():
        admin_hash = bcrypt.hashpw("Admin@123".encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        admin = User(
            username="admin",
            email="admin@hospital.com",
            password_hash=admin_hash,
            role="admin",
        )
        db.session.add(admin)
        print("[Seed] Created admin account: admin / Admin@123")

    # Demo doctor account
    if not User.query.filter_by(username="doctor1").first():
        doctor_hash = bcrypt.hashpw("Doctor@123".encode("utf-8"), bcrypt.gensalt()).decode("utf-8")
        doctor = User(
            username="doctor1",
            email="doctor@hospital.com",
            password_hash=doctor_hash,
            role="doctor",
        )
        db.session.add(doctor)
        print("[Seed] Created doctor account: doctor1 / Doctor@123")

    db.session.commit()


# Create app instance
app = create_app()

if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5001, use_reloader=False)
