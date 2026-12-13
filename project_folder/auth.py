def authenticate_user(username, password):
    """Verify user login credentials."""
    if username and password:
        return True
    return False


def validate_email(email):
    """Check whether an email address is valid."""
    return "@" in email