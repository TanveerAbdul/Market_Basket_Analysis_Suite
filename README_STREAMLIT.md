# Deploying Market Basket Analysis Suite on Streamlit

This adds a Streamlit app (streamlit_app.py) to run Apriori and Association Rules on transaction data.

Files added:
- streamlit_app.py
- requirements.txt

How to run locally
1. Create a virtual environment and install dependencies:
   python -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\Scripts\activate
   pip install -r requirements.txt

2. Run the app:
   streamlit run streamlit_app.py

How to deploy on Streamlit Community Cloud
1. Push these files to your GitHub repository (root).
2. Go to https://share.streamlit.io and sign in.
3. Click "New app" → select your repository, branch (main), and set the main file path to `streamlit_app.py`.
4. Click "Deploy".

Notes and tips
- If your repo already contains specialized modules for Market Basket Analysis (e.g., custom preprocessing or models), I can integrate them into streamlit_app.py to use existing code — tell me the file paths.
- If your dataset is large, increase min_support or pre-aggregate transactions to reduce memory use.
- The sample app supports:
  - Invoice/Description (rows of invoice-item) CSVs.
  - Transaction rows where each row contains a delimiter-separated list of items.
  - One-hot encoded transaction matrices (columns are items, values 0/1).
