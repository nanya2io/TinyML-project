# BeeBuzz smart hive (ESP32 simulation)

## Get the model
Run BeeBuzz_TinyML.ipynb in Colab (Run all). Unzip the downloaded beebuzz_model.zip into `model/`.

## Run on your laptop (Python 3.12)
    pip install -r requirements.txt
    streamlit run app.py

## Put it online (free)
1. Create a GitHub repository and upload everything in this folder, including `model/`.
2. Go to share.streamlit.io, sign in with GitHub, choose Create app.
3. Pick the repository, set the main file to `app.py`. Under Advanced settings choose Python 3.12. Deploy.

Audio dataset and clips: credit the Kaggle dataset authors and check its licence before making the repository public.
Code written with assistance from Claude (Anthropic).
