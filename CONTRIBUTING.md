# Contributing

## Setup

```bash
python3 -m venv venv
source venv/bin/activate
pip install -r requirements.txt
npm install
cp config.example.yaml config.yaml
```

## Tests

Run the Python and Node test suites before opening a pull request:

```bash
PYTHONPATH=. ./venv/bin/python -m pytest tests/ -v
node --test tests/*.test.js
```

## Pull requests

- Keep changes focused; do not mix refactoring with behaviour changes.
- Add a test for every bug fix and every new behaviour.
- Match the style of the surrounding code.
- Update `README.md` when user-visible behaviour changes.
- Never commit `config.yaml`, `.env`, `.wa-session/`, audio files, or logs.
- Report security issues privately as described in [SECURITY.md](SECURITY.md).
