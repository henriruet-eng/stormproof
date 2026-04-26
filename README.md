# stormproof
Bot-advisor > challenging Ray Dalio 

## Development setup

This repository contains a Streamlit app backed by local CSV data files.

1. Create and activate a virtual environment:

   `python3 -m venv .venv`

   `source .venv/bin/activate`

2. Install dependencies:

   `python -m pip install -r requirements.txt`

3. Run the app:

   `streamlit run app.py --server.address 0.0.0.0 --server.port 8501`

4. Open the app at `http://localhost:8501`.

The checked-in Streamlit config runs the app in headless mode and disables first-run telemetry prompts for local development.
