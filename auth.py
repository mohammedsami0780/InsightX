"""User accounts, password security and per-user history storage for InsightX."""
from __future__ import annotations
import hashlib, hmac, os, re, sqlite3, time
from contextlib import contextmanager
from datetime import datetime
from pathlib import Path

DATA_DIR = Path(os.environ.get('INSIGHTX_DATA_DIR') or Path(__file__).resolve().parent / 'data')
DB_PATH = DATA_DIR / 'insightx.sqlite3'
MAX_ATTEMPTS, LOCK_SECONDS = 5, 15 * 60
USERNAME_RE = re.compile(r'^[A-Za-z0-9_.]{3,30}$')
EMAIL_RE = re.compile(r'^[^@\s]{1,64}@[^@\s]+\.[^@\s]{2,}$')
_SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


_SCHEMA = '''
CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    username TEXT NOT NULL UNIQUE COLLATE NOCASE,
    email TEXT NOT NULL UNIQUE COLLATE NOCASE,
    password_hash TEXT NOT NULL,
    created_at TEXT NOT NULL,
    failed_count INTEGER NOT NULL DEFAULT 0,
    locked_until REAL NOT NULL DEFAULT 0);
CREATE TABLE IF NOT EXISTS history (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    user_id INTEGER NOT NULL REFERENCES users(id) ON DELETE CASCADE,
    created_at TEXT, dataset TEXT, question TEXT, result TEXT);
'''


@contextmanager
def db():
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    fresh = not DB_PATH.exists()
    con = sqlite3.connect(DB_PATH, timeout=10)
    con.execute('PRAGMA foreign_keys=ON')
    if fresh: con.executescript(_SCHEMA)
    try:
        yield con
        con.commit()
    finally:
        con.close()


def init_db():
    with db() as con:
        con.executescript(_SCHEMA)


def hash_password(password: str) -> str:
    salt = os.urandom(16)
    digest = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return f'scrypt${salt.hex()}${digest.hex()}'


def verify_password(password: str, stored: str) -> bool:
    try:
        _, salt, digest = stored.split('$')
        candidate = hashlib.scrypt(password.encode(), salt=bytes.fromhex(salt), **_SCRYPT)
        return hmac.compare_digest(candidate, bytes.fromhex(digest))
    except (ValueError, TypeError):
        return False


_DUMMY_HASH = hash_password('insightx-timing-equaliser')


def password_problem(password: str) -> str | None:
    if len(password) < 8: return 'Password must be at least 8 characters.'
    if len(password) > 128: return 'Password must be 128 characters or fewer.'
    if not re.search(r'[A-Za-z]', password) or not re.search(r'\d', password): return 'Password must contain at least one letter and one number.'
    return None


def register(username: str, email: str, password: str, confirm: str) -> tuple[bool, str]:
    username, email = username.strip(), email.strip().lower()
    if not USERNAME_RE.match(username): return False, 'Username must be 3-30 characters: letters, numbers, dot or underscore.'
    if not EMAIL_RE.match(email) or len(email) > 254: return False, 'Enter a valid email address.'
    problem = password_problem(password)
    if problem: return False, problem
    if password != confirm: return False, 'Passwords do not match.'
    try:
        with db() as con:
            con.execute('INSERT INTO users(username,email,password_hash,created_at) VALUES(?,?,?,?)', (username, email, hash_password(password), datetime.now().strftime('%Y-%m-%d')))
    except sqlite3.IntegrityError:
        return False, 'That username or email is already registered.'
    return True, 'Account created.'


def authenticate(identifier: str, password: str) -> tuple[dict | None, str]:
    identifier = identifier.strip()
    with db() as con:
        row = con.execute('SELECT id,username,email,password_hash,created_at,failed_count,locked_until FROM users WHERE username=? OR email=?', (identifier, identifier.lower())).fetchone()
        now = time.time()
        if row is None:
            verify_password(password, _DUMMY_HASH)
            return None, 'Invalid username or password.'
        uid, username, email, stored, created, failed, locked_until = row
        if locked_until > now:
            return None, f'Too many failed attempts. Try again in {int((locked_until - now) // 60) + 1} minute(s).'
        if verify_password(password, stored):
            con.execute('UPDATE users SET failed_count=0, locked_until=0 WHERE id=?', (uid,))
            return {'id': uid, 'username': username, 'email': email, 'created_at': created}, 'Signed in.'
        failed += 1
        con.execute('UPDATE users SET failed_count=?, locked_until=? WHERE id=?', (0 if failed >= MAX_ATTEMPTS else failed, now + LOCK_SECONDS if failed >= MAX_ATTEMPTS else 0, uid))
        return None, 'Invalid username or password.'


def save_history(user_id: int, dataset: str, question: str, result) -> None:
    with db() as con:
        con.execute('INSERT INTO history(user_id,created_at,dataset,question,result) VALUES(?,?,?,?,?)', (user_id, datetime.now().strftime('%Y-%m-%d %H:%M:%S'), dataset, question, str(result)[:10000]))


def history_rows(user_id: int) -> list[tuple]:
    with db() as con:
        return con.execute('SELECT created_at,dataset,question,result FROM history WHERE user_id=? ORDER BY id DESC LIMIT 200', (user_id,)).fetchall()


def clear_history(user_id: int) -> None:
    with db() as con:
        con.execute('DELETE FROM history WHERE user_id=?', (user_id,))
