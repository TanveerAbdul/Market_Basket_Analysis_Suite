# Deploying Market Basket Analysis Suite on Streamlit

This adds a Streamlit app (streamlit_app.py) to run Apriori and Association Rules on transaction data.

Files added/updated:
- streamlit_app.py (improved error handling and large-dataset guards)
- requirements.txt (added scikit-learn and scipy)

How to run locally
1. Create a virtual environment and install dependencies:
   python -m venv .venv
   source .venv/bin/activate   # on Windows: .venv\\Scripts\\activate
   pip install -r requirements.txt

2. Run the app:
   streamlit run streamlit_app.py

How to deploy on Streamlit Community Cloud
1. Push these files to your GitHub repository (root).
2. Go to https://share.streamlit.io and sign in.
3. Click "New app" → select your repository, branch (main), and set the main file path to `streamlit_app.py`.
4. Click "Deploy".

Tips if the app fails to build:
- Ensure requirements.txt includes scikit-learn and scipy (both are needed by mlxtend). If you get import errors during build, add these packages to requirements.txt and redeploy.
- For large datasets, increase min_support or pre-aggregate transactions to avoid long Apriori runs.


Please redeploy the Streamlit app (or invite copilot to the Streamlit app so I can redeploy it) after these changes. If there are runtime/build errors, paste the Streamlit build/runtime logs here and I will iterate further.
