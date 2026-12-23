"""bcrypt authentication and role management.

Passwords are never stored or logged in plaintext.  The bootstrap admin
password comes from ``DEEPSHIELD_ADMIN_PASSWORD``; when absent, a random
password is generated once and printed to the operator.
"""

from __future__ import annotations

import argparse
import getpass
import logging
import os
import re
import secrets
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import bcrypt

from deepshield.config import (
    BCRYPT_ROUNDS,
    DEFAULT_ADMIN_USERNAME,
    MAX_PASSWORD_BYTES,
    MAX_USERNAME_LENGTH,
    MIN_PASSWORD_LENGTH,
    MIN_USERNAME_LENGTH,
)
from deepshield.core import db
from deepshield.core.errors import AuthenticationError, UserExistsError

logger = logging.getLogger(__name__)

_USERNAME_RE = re.compile(r"^[A-Za-z0-9_.-]+$")


def validate_username(username: str) -> str:
    """Return a normalized username or raise ``ValueError``."""
    value = (username or "").strip()
    if not MIN_USERNAME_LENGTH <= len(value) <= MAX_USERNAME_LENGTH:
        raise ValueError(
            f"Username must be {MIN_USERNAME_LENGTH}-{MAX_USERNAME_LENGTH} characters."
        )
    if not _USERNAME_RE.match(value):
        raise ValueError("Username may contain only letters, digits, dot, underscore, hyphen.")
    return value


def validate_password(password: str) -> None:
    """Enforce length limits, including bcrypt's 72-byte ceiling."""
    if len(password) < MIN_PASSWORD_LENGTH:
        raise ValueError(f"Password must be at least {MIN_PASSWORD_LENGTH} characters.")
    if len(password.encode("utf-8")) > MAX_PASSWORD_BYTES:
        raise ValueError(f"Password must be at most {MAX_PASSWORD_BYTES} UTF-8 bytes.")


def hash_password(password: str) -> str:
    """Hash a password with bcrypt and the configured cost."""
    validate_password(password)
    return bcrypt.hashpw(password.encode("utf-8"), bcrypt.gensalt(rounds=BCRYPT_ROUNDS)).decode(
        "utf-8"
    )


def verify_password(password: str, password_hash: str) -> bool:
    """Constant-time bcrypt check; malformed hashes fail closed."""
    if not password or not password_hash:
        return False
    try:
        return bcrypt.checkpw(password.encode("utf-8"), password_hash.encode("utf-8"))
    except (ValueError, TypeError):
        return False


def create_user(
    username: str,
    password: str,
    role: str = "user",
    db_path: Path | str | None = None,
) -> int:
    """Create a user after validating the username, password, and role."""
    name = validate_username(username)
    if role not in {"user", "admin"}:
        raise ValueError("Role must be 'user' or 'admin'.")
    password_hash = hash_password(password)
    return db.create_user(name, password_hash, role=role, db_path=db_path)


def authenticate(
    username: str, password: str, db_path: Path | str | None = None
) -> dict[str, Any]:
    """Authenticate and return the user row, or raise ``AuthenticationError``."""
    user = db.get_user_by_username((username or "").strip(), db_path=db_path)
    if user is None or not verify_password(password, user["password_hash"]):
        raise AuthenticationError("Invalid username or password.")
    if not user["is_active"]:
        raise AuthenticationError("This account is disabled.")
    db.update_last_login(int(user["id"]), db_path=db_path)
    db.audit("login", user_id=int(user["id"]), db_path=db_path)
    return db.get_user_by_id(int(user["id"]), db_path=db_path) or user


def change_password(
    user_id: int, new_password: str, db_path: Path | str | None = None
) -> None:
    """Replace a user's password hash."""
    db.update_password_hash(user_id, hash_password(new_password), db_path=db_path)
    db.audit("password_change", user_id=user_id, db_path=db_path)


def require_admin(user: dict[str, Any] | None) -> None:
    """Raise ``AuthorizationError`` unless the user is an active admin."""
    from deepshield.core.errors import AuthorizationError

    if not user or user.get("role") != "admin" or not user.get("is_active"):
        raise AuthorizationError("Administrator role required.")


@dataclass(frozen=True)
class BootstrapResult:
    """Outcome of first-run admin creation."""

    username: str
    password: str | None
    generated: bool


def bootstrap_admin(
    db_path: Path | str | None = None,
    username: str = DEFAULT_ADMIN_USERNAME,
) -> BootstrapResult | None:
    """Create the first admin if the users table is empty.

    Returns ``None`` when at least one user already exists.  When the
    environment variable is absent, the generated password is returned so the
    caller can display it exactly once.
    """
    if db.count_users(db_path=db_path) > 0:
        return None
    password = os.environ.get("DEEPSHIELD_ADMIN_PASSWORD")
    generated = False
    if not password:
        password = secrets.token_urlsafe(12)
        generated = True
    create_user(username, password, role="admin", db_path=db_path)
    db.audit("bootstrap_admin", detail=f"username={username}", db_path=db_path)
    return BootstrapResult(username=username, password=password, generated=generated)


def _prompt_password() -> str:
    first = getpass.getpass("Password: ")
    second = getpass.getpass("Confirm password: ")
    if first != second:
        raise SystemExit("Passwords do not match.")
    return first


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="DeepShield user management")
    sub = parser.add_subparsers(dest="command", required=True)

    create = sub.add_parser("create-admin", help="Create an administrator")
    create.add_argument("--username", default=DEFAULT_ADMIN_USERNAME)
    create.add_argument("--password", default=None)

    create_user_parser = sub.add_parser("create-user", help="Create a regular user")
    create_user_parser.add_argument("--username", required=True)
    create_user_parser.add_argument("--password", default=None)

    reset = sub.add_parser("reset-password", help="Reset a user's password")
    reset.add_argument("--username", required=True)
    reset.add_argument("--password", default=None)

    role = sub.add_parser("set-role", help="Change a user's role")
    role.add_argument("--username", required=True)
    role.add_argument("--role", choices=("user", "admin"), required=True)

    sub.add_parser("list-users", help="List users")
    sub.add_parser("bootstrap", help="Create the first admin if none exists")
    sub.add_parser("init-db", help="Create the database schema")

    args = parser.parse_args(argv)
    db.init_db()

    if args.command == "init-db":
        print(f"Initialized {db.DB_PATH}")
        return 0
    if args.command == "list-users":
        for user in db.list_users():
            state = "active" if user["is_active"] else "disabled"
            print(
                f"{user['id']:>3}  {user['username']:<24} {user['role']:<6} "
                f"{state:<8} last_login={user['last_login'] or '-'}"
            )
        return 0
    if args.command == "bootstrap":
        result = bootstrap_admin()
        if result is None:
            print("Users already exist; nothing to bootstrap.")
            return 0
        print(f"Created admin '{result.username}'.")
        if result.generated:
            print(f"Generated password (shown once): {result.password}")
        return 0
    if args.command in {"create-admin", "create-user"}:
        role_name = "admin" if args.command == "create-admin" else "user"
        password = args.password or _prompt_password()
        try:
            user_id = create_user(args.username, password, role=role_name)
        except (UserExistsError, ValueError) as exc:
            print(f"Error: {exc}")
            return 1
        print(f"Created {role_name} '{args.username}' (id={user_id}).")
        return 0
    if args.command == "reset-password":
        user = db.get_user_by_username(args.username)
        if user is None:
            print(f"Error: no such user '{args.username}'.")
            return 1
        change_password(int(user["id"]), args.password or _prompt_password())
        print(f"Password updated for '{args.username}'.")
        return 0
    if args.command == "set-role":
        user = db.get_user_by_username(args.username)
        if user is None:
            print(f"Error: no such user '{args.username}'.")
            return 1
        db.set_user_role(int(user["id"]), args.role)
        print(f"Role for '{args.username}' set to {args.role}.")
        return 0
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
