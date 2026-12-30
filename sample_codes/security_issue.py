"""Sample Python program containing common security vulnerabilities (for educational review only)."""

import hashlib
import os
import pickle
import sqlite3
import subprocess

API_KEY = "DEMO_PLACEHOLDER_API_KEY_123456"
ADMIN_PASSWORD = "DemoExamplePassword_NotReal!"


def get_user_record(db_path: str, username: str):
    """Vulnerable SQL query using string interpolation."""
    conn = sqlite3.connect(db_path)
    cursor = conn.cursor()
    query = f"SELECT id, username FROM users WHERE username = '{username}'"
    cursor.execute(query)
    return cursor.fetchall()


def hash_password(password: str) -> str:
    """Weak hashing algorithm (MD5)."""
    return hashlib.md5(password.encode("utf-8")).hexdigest()


def run_ping(host: str) -> None:
    """Command injection risk via os.system and shell=True."""
    os.system("ping -c 1 " + host)
    subprocess.run(f"echo Checking {host}", shell=True, check=False)


def evaluate_expression(user_expr: str):
    """Unsafe dynamic code execution."""
    return eval(user_expr)


def load_cached_object(raw_bytes: bytes):
    """Unsafe deserialization via pickle."""
    return pickle.loads(raw_bytes)
