import os

# The web-app tests in test_smartcycle.py use a fake material-only model, so
# don't load CLIP when app.server is imported. test_smartcycle_clip.py
# switches the server to CLIP mode with a fake recognizer.
os.environ.setdefault("SMARTCYCLE_MODEL", "mobilenet")
