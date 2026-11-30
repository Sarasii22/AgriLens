# AgriLens (rice edition)

AgriLens helps small-scale rice farmers in Sri Lanka understand a problem in their crop.
Take a photo of a rice leaf or grain head and get simple, sourced advice in English, Sinhala or Tamil.

Built for the ML Empowerment Build Challenge.

## Built with

- Python
- Streamlit
- Google Gemini API
- Google Colab
- PyTorch
- Torchvision
- EfficientNet-B0
- ONNX
- ONNX Runtime
- NumPy
- Pillow
- Pydantic
- SQLite
- Google Drive

## Inspiration

Small rice farmers often notice leaf or grain-head problems before they can get expert help. We wanted to make that first step easier: a farmer could take a photo, receive understandable guidance, and know when to seek professional advice.

AgriLens was inspired by the goal of reducing uncertainty for small-scale rice growers in Sri Lanka. We wanted the system to be useful without pretending that a photograph provides a certain diagnosis.

## What it does

AgriLens is a rice crop health assistant built with Streamlit.

Users can:

- Upload a clear photo of a rice leaf or grain head.
- Receive an explanation of visible symptoms.
- Identify one of five trained disease classes or report healthy rice.
- Choose guidance in English, Sinhala, or Tamil.
- Create an account and save recent scans.
- Reopen previous results or export them as CSV.
- Delete their scan history or account.

The application supports rice leaf blast, rice neck blast, brown spot, narrow brown spot, rice hispa, healthy rice, and unsure, poor-quality, or non-rice images. AgriLens also explicitly advises farmers to consult agricultural officers before purchasing or applying chemicals.

## How we built it

AgriLens combines two AI approaches:

1. **Trained image classifier**
   - EfficientNet-B0 architecture
   - ONNX Runtime for CPU-compatible inference
   - Trained using Google Colab and an NVIDIA T4 GPU
   - Preprocessing that matches the training pipeline
   - Confidence threshold of 80%

2. **Gemini vision assistant**
   - Checks whether the photo contains rice
   - Detects image quality and the plant part shown
   - Confirms whether labels such as neck blast match the visible anatomy
   - Provides a fallback when the trained model is uncertain

We designed a decision pipeline that lets the trained model make confident predictions while Gemini verifies photo suitability and handles uncertain cases. Gemini is not called unnecessarily, helping preserve API quota.

Advice is generated from a local knowledge base of source-based Markdown reference cards. Responses are returned as short, structured points and do not rely on invented pesticide names or chemical doses.

The supporting application includes Python and Streamlit for the interface, SQLite for accounts and scan history, PBKDF2 password hashing with random salts, caching for diagnoses and generated advice, ONNX Runtime for local model inference, CSV export, and a Google Colab notebook for training and exporting the model.

The trained model achieved 86.9% test accuracy and a 0.8663 macro F1 score during training. The configuration records 3,611 training-side images across the five disease classes.

## Challenges we ran into

The biggest challenge was preventing confident-looking but incorrect predictions. Plant disease images can be misleading, and even a good model may focus on the background instead of the leaf or grain.

The training notebook therefore:

- Removed broken images and exact duplicates.
- Kept near-duplicates in the same dataset split.
- Used crop and colour augmentation.
- Tested whether backgrounds alone could predict disease classes.
- Exported preprocessing settings alongside the model.

We also had to handle conflicting predictions, uncertain or poor-quality photos, anatomically inconsistent labels, Gemini API limits, advice formatting across three languages, duplicate scan-saving, missing model files, unavailable API access, and keeping API keys and passwords outside source data.

## Accomplishments that we're proud of

- Built a complete rice diagnosis application rather than only a model.
- Successfully exported and deployed an EfficientNet-B0 model in ONNX format.
- Added a hybrid model-plus-language-model decision pipeline.
- Created safeguards against unsuitable photos and inconsistent labels.
- Grounded generated advice in Markdown reference cards.
- Added English, Sinhala, and Tamil support.
- Built private scan history with account deletion and CSV export.
- Implemented rate-limit handling and friendly setup errors.
- Added an evaluation script that reports accuracy, confidence, uncertainty, and common misclassifications.
- Designed the interface around short, practical farmer guidance instead of technical output.

## What we learned

We learned that a machine-learning project must be judged as a complete decision system, not just by model accuracy.

Important lessons included:

- A confidence score does not guarantee correctness.
- Separate photo validation is valuable for preventing misleading diagnoses.
- Near-duplicates can make test scores unrealistically optimistic.
- Background bias can be difficult to detect without dedicated tests.
- Simple, structured advice is more usable than long AI-generated paragraphs.
- API quota management should be considered during system design.
- Local reference cards are an effective way to constrain advice and reduce hallucination.
- User data requires careful handling, even in a small prototype.
- Farmers need uncertainty and escalation paths, not just a disease name.

## What's next for AgriLens

Our next priorities are to:

- Replace remaining unverified reference cards with guidance confirmed by Sri Lankan agricultural sources.
- Collect and test real phone photos from rice fields.
- Increase support for narrow brown spot and additional rice diseases.
- Improve field-wide disease monitoring rather than analysing only one leaf or grain head.
- Add geolocation-based seasonal or regional support.
- Improve the mobile experience and offline caching.
- Add voice input and fully verified Sinhala and Tamil guidance.
- Introduce expert review and feedback for uncertain diagnoses.
- Expand beyond rice while preserving the existing safety and source-grounding model.
- Publish clear model limitations and real-world test results before field deployment.

## How it works

1. **Look:** an AI vision model (Google Gemini) examines the photo and must choose ONE label from a fixed list:
   leaf blast, neck blast, brown spot, narrow brown spot, hispa, healthy, or "unsure".
2. **Retrieve:** the app loads the matching reference card from `cards/`. These cards are short notes
   written from Department of Agriculture Sri Lanka pages, each with its source link.
3. **Write:** the AI writes advice using ONLY that card, in the farmer's language, with no pesticide names or doses.
4. **Be honest:** if the photo is unclear, not rice, or the AI is unsure, the app says so and gives cautious,
   clearly labelled "unverified" general guidance instead of guessing.

## Run it on your computer

    python -m venv .venv
    # Windows PowerShell:  .venv\Scripts\Activate.ps1      Mac/Linux:  source .venv/bin/activate
    pip install -r requirements.txt
    # copy .streamlit/secrets.toml.example to .streamlit/secrets.toml and paste your Gemini API key
    python check_setup.py
    streamlit run app.py

## Test accuracy

Put your own test photos in `test_images/<label>/` (labels: leaf_blast, neck_blast, brown_spot,
narrow_brown_spot, hispa, healthy, not_rice), then run `python evaluate.py`.

## Project files

- `app.py` - the Streamlit web app
- `engine.py` - diagnosis, card lookup and advice logic
- `cards/` - the knowledge base (one Markdown file per condition)
- `evaluate.py` - measures accuracy on your test photos
- `check_setup.py` - checks your API key and model

## Limits (please read)

- Rice only for now. Other crops are a future extension.
- AgriLens gives general guidance, not a certain diagnosis. Farmers should confirm serious problems
  with a Department of Agriculture or agrarian services officer.
- Reference cards are short summaries written in our own words; see each card for its source.

## Sources

- Department of Agriculture Sri Lanka, Rice Research and Development Institute, "Rice In Sri Lanka - Rice Diseases" pages.
- Add every other source you use here.
