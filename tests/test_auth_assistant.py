import importlib, sys, time
from pathlib import Path
import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


@pytest.fixture()
def auth(tmp_path, monkeypatch):
    monkeypatch.setenv('INSIGHTX_DATA_DIR', str(tmp_path))
    import auth as module
    module = importlib.reload(module)
    module.init_db()
    return module


def test_register_and_login(auth):
    assert auth.register('sami_1', 'Sami@Example.com', 'Secret123', 'Secret123')[0]
    user, _ = auth.authenticate('sami_1', 'Secret123')
    assert user and user['username'] == 'sami_1'
    assert auth.authenticate('SAMI@example.com', 'Secret123')[0]


def test_password_is_hashed_not_stored(auth):
    auth.register('sami_1', 'a@b.co', 'Secret123', 'Secret123')
    with auth.db() as con:
        stored = con.execute('SELECT password_hash FROM users').fetchone()[0]
    assert 'Secret123' not in stored and stored.startswith('scrypt$')


@pytest.mark.parametrize('u,e,p,c', [('ab', 'a@b.co', 'Secret123', 'Secret123'), ('good_name', 'bad-email', 'Secret123', 'Secret123'),
                                     ('good_name', 'a@b.co', 'short1', 'short1'), ('good_name', 'a@b.co', 'onlyletters', 'onlyletters'),
                                     ('good_name', 'a@b.co', 'Secret123', 'Different1')])
def test_register_validation(auth, u, e, p, c):
    assert auth.register(u, e, p, c)[0] is False


def test_duplicate_user_rejected(auth):
    assert auth.register('sami_1', 'a@b.co', 'Secret123', 'Secret123')[0]
    assert auth.register('SAMI_1', 'other@b.co', 'Secret123', 'Secret123')[0] is False
    assert auth.register('other', 'A@B.co', 'Secret123', 'Secret123')[0] is False


def test_lockout_after_failed_attempts(auth):
    auth.register('sami_1', 'a@b.co', 'Secret123', 'Secret123')
    for _ in range(auth.MAX_ATTEMPTS): assert auth.authenticate('sami_1', 'wrong')[0] is None
    user, msg = auth.authenticate('sami_1', 'Secret123')
    assert user is None and 'Too many' in msg


def test_unknown_user_gets_generic_message(auth):
    assert auth.authenticate('nobody', 'x')[1] == 'Invalid username or password.'


def test_history_is_private_per_user(auth):
    auth.register('user_a', 'a@b.co', 'Secret123', 'Secret123'); auth.register('user_b', 'b@b.co', 'Secret123', 'Secret123')
    a = auth.authenticate('user_a', 'Secret123')[0]; b = auth.authenticate('user_b', 'Secret123')[0]
    auth.save_history(a['id'], 'd.csv', 'q', 'r')
    assert len(auth.history_rows(a['id'])) == 1 and auth.history_rows(b['id']) == []
    auth.clear_history(b['id']); assert len(auth.history_rows(a['id'])) == 1


def test_assistant_only_answers_about_insightx():
    import assistant
    assert 'Upload dataset' in assistant.reply('How do I upload a file?')
    assert assistant.reply('What is the weather in Paris?') == assistant.FALLBACK
    assert assistant.reply('Who won the world cup') == assistant.FALLBACK
    assert 'scrypt' in assistant.reply('Is my password secure?')
