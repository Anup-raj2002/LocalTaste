LocalTaste – Restaurant Recommendation and Sentiment Analysis Platform

LocalTaste is a machine learning-based restaurant discovery platform that helps users find restaurants based on food preferences and locality. It also provides sentiment analysis to classify opinions expressed in restaurant reviews.

The application combines content-based recommendation techniques, machine learning-based sentiment classification, and a web interface.

**Live Application:** https://local-taste-ten.vercel.app/

**Backend API:** https://localtaste-api.onrender.com

Features

Restaurant Recommendation
- Content-based restaurant recommendations.
- TF-IDF feature extraction for restaurant information.
- K-Nearest Neighbors (KNN) for similarity-based recommendations.
- Locality-aware restaurant discovery.
- City-level recommendation fallback when locality-specific results are unavailable.
- Natural-language food preference input.

Sentiment Analysis
- Machine learning-based sentiment classification.
- TF-IDF text vectorization.
- Trained Naive Bayes classifier.
- Sentiment predictions for user-provided text.

Web Application
- React-based frontend.
- FastAPI backend.
- REST API communication.
- Separate interfaces for restaurant recommendations and sentiment analysis.

Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React.js, JavaScript, Vite |
| Styling | CSS |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Recommendation | TF-IDF, K-Nearest Neighbors |
| Sentiment Analysis | Naive Bayes |
| Database | SQLite |
| Artifact Storage | Hugging Face |
| Frontend Deployment | Vercel |
| Backend Deployment | Render |
| Version Control | Git, GitHub |

System Architecture

The React frontend communicates with the FastAPI backend through REST API requests. The backend processes recommendation and sentiment-analysis requests using the corresponding machine learning components and stored artifacts.

![LocalTaste System Architecture](./Architecture%20Diagram.png)

Repository Structure

```text
LocalTaste/
├── backend/
├── frontend/
├── scripts/
├── .gitignore
├── Architecture Diagram.png
├── README.md
├── app.py
├── baseline_results.csv
├── download_artifacts.py
├── explore.py
├── fix_text.py
├── package-lock.json
├── package.json
├── recommender.py
└── upload_artifacts.py
```

The SQLite database and trained machine learning artifacts are hosted separately on Hugging Face rather than being stored directly in the GitHub repository.

Machine Learning Components

1. Restaurant Recommendation

The recommendation system follows a content-based approach:

1. Restaurant information is represented using textual features.
2. TF-IDF converts the text into numerical feature vectors.
3. K-Nearest Neighbors identifies similar restaurants.
4. Locality-aware filtering helps provide geographically relevant recommendations.
5. A city-level recommendation fallback is used when locality-specific recommendations are unavailable.

The processed restaurant data is stored in an SQLite database.

2. Sentiment Analysis

The sentiment analysis component uses a trained Naive Bayes classifier.

1. Receives text entered by the user.
2. Transforms the text using the saved TF-IDF vectorizer.
3. Passes the transformed features to the trained classifier.
4. Returns the predicted sentiment through the API.

API Endpoints

The FastAPI backend exposes the following endpoints:

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/parse-and-recommend` | Processes user preferences and returns restaurant recommendations. |
| POST | `/api/sentiment` | Classifies sentiment from input text. |

Interactive API documentation is available at:

https://localtaste-api.onrender.com/docs

Local Installation and Setup

 Prerequisites

- Python 3.10 or later
- Node.js and npm
- Git
- Hugging Face access token with read permission for the artifact repository

1. Clone the Repository

```bash
git clone https://github.com/Anup-raj2002/LocalTaste.git
cd LocalTaste
```

2. Set Up the Backend

Create a virtual environment:

```bash
python -m venv venv
```

Activate it on Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install the dependencies:

```bash
pip install -r backend/requirements.txt
```

 3. Download Required Artifacts

LocalTaste requires a processed SQLite database and trained machine learning artifacts hosted on Hugging Face.

Set your Hugging Face read token in PowerShell:

```powershell
$env:HF_TOKEN="your_huggingface_read_token"
```

Download the artifacts:

```bash
python download_artifacts.py
```

The download script retrieves the required files:

- `localtaste.db`
- `sentiment_model.pkl`
- `tfidf_vectorizer.pkl`

**Note:** Access to the private Hugging Face dataset repository is required to download these files.

 4. Start the Backend

From the project root:

```bash
uvicorn main:app --app-dir backend --reload
```

Backend URL:

http://127.0.0.1:8000

API documentation:

http://127.0.0.1:8000/docs

 5. Set Up the Frontend

Open another terminal:

```bash
cd frontend
npm install
npm run dev
```

Frontend URL:

http://localhost:5173

Deployment

LocalTaste uses separate hosting platforms for the frontend and backend.

 Frontend – Vercel

**Live URL:** https://local-taste-ten.vercel.app/

| Setting | Value |
|---|---|
| Framework | Vite |
| Root Directory | `frontend` |
| Build Command | `npm run build` |
| Output Directory | `dist` |

Environment variable:

```env
VITE_API_URL=https://localtaste-api.onrender.com/api
```

 Backend – Render
Live URL: https://localtaste-api.onrender.com

Build command:

```bash
pip install -r backend/requirements.txt && python download_artifacts.py
```

Start command:

```bash
uvicorn main:app --app-dir backend --host 0.0.0.0 --port $PORT
```

Required environment variable:

```env
HF_TOKEN=your_huggingface_read_token
```

The backend downloads the required database and model artifacts during the build process.

Artifact Management

Large binary artifacts are maintained separately from the GitHub source repository.

Hugging Face Dataset: 
https://huggingface.co/datasets/anupraj2002/localtaste-artifacts

The dataset repository contains:

- Processed SQLite restaurant database.
- Trained Naive Bayes sentiment model.
- TF-IDF vectorizer.

The project includes two scripts for artifact management:

- `upload_artifacts.py` – uploads project artifacts to Hugging Face.
- `download_artifacts.py` – downloads the required artifacts for local execution and deployment.

Future Improvements

- Evaluate recommendation quality using ranking-based metrics.
- Compare recommendation performance against a popularity-based baseline.
- Experiment with additional recommendation algorithms.
- Improve natural-language preference extraction.
- Expand sentiment classification evaluation.
- Incorporate user interaction history for personalized recommendations.
