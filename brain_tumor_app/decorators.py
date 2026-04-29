"""Decorators for Flask routes."""
from functools import wraps


def csrf_exempt(f):
    """Decorator to exempt a view function from CSRF protection."""
    @wraps(f)
    def wrapped_view(*args, **kwargs):
        from flask import request
        request.environ['csrf.exempt'] = True
        return f(*args, **kwargs)
    return wrapped_view
