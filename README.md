Local Taste:An AI-Powered Restaurant Recommendation and Sentiment Analysis Platform

LocalTaste is a machine learning-based restaurant discovery platform designed to help users find restaurants based on their food preferences and understand customer opinions through sentiment analysis.

The application combines content-based recommendation techniques, machine learning-based sentiment classification, and a web interface to provide an interactive restaurant discovery experience.

Live Application: https://local-taste-ten.vercel.app/

Backend API: https://localtaste-api.onrender.com
1. Project Overview

Finding restaurants that match individual food preferences can be challenging when dealing with large restaurant datasets and varying customer reviews.

LocalTaste addresses this problem through two primary capabilities:

- **Restaurant Recommendation:** Uses TF-IDF-based feature representation and K-Nearest Neighbors (KNN) to identify restaurants based on user preferences.
- **Sentiment Analysis:** Uses a trained Naive Bayes classification model to analyze text and classify customer sentiment.

The platform provides an interactive interface where users can discover restaurants and explore sentiment predictions.
2. Key Features

 Restaurant Recommendation

- Content-based restaurant recommendation.
- TF-IDF feature extraction for restaurant information.
- KNN-based similarity search.
- Locality-aware recommendations.
- Universal city-level recommendation fallback.
- Restaurant discovery through natural-language preferences.

Sentiment Analysis

- Machine learning-based sentiment classification.
- Text-based sentiment prediction.
- Pre-trained Naive Bayes model.
- Dedicated sentiment analysis interface.

Web Application

- React-based frontend.
- FastAPI backend.
- REST API communication.
- Responsive user interface.
- Separate restaurant discovery and sentiment analysis experiences.

 3. Technology Stack

| Component | Technologies |
|---|---|
| Frontend | React.js, JavaScript, Vite |
| Styling | CSS |
| Backend | Python, FastAPI |
| Machine Learning | Scikit-learn |
| Recommendation | TF-IDF, K-Nearest Neighbors |
| Sentiment Analysis | Naive Bayes |
| Database | SQLite |
| Model Storage | Pickle |
| Artifact Hosting | Hugging Face |
| Frontend Deployment | Vercel |
| Backend Deployment | Render |
| Version Control | Git, GitHub |

4. System Architecture

The application follows a frontend-backend architecture. The React frontend communicates with the FastAPI backend through REST API requests. The backend processes requests using the recommendation engine, sentiment classifier, and stored data artifacts.

## Architecture Diagram

![LocalTaste Architecture](./Architecture%20Diagram.png)
```

5. Repository Structure

```text
LocalTaste/
│
├── backend/
│   ├── main.py
│   ├── requirements.txt
│   └── ...
│
├── frontend/
│   ├── public/
│   ├── src/
│   │   ├── assets/
│   │   ├── components/
│   │   ├── api.js
│   │   ├── App.jsx
│   │   ├── App.css
│   │   └── index.css
│   ├── package.json
│   └── vite.config.js
│
├── data/
│   └── processed/
│       └── localtaste.db
│
├── models/
│   ├── sentiment_model.pkl
│   └── tfidf_vectorizer.pkl
│
├── download_artifacts.py
├── upload_artifacts.py
├── .gitignore
└── README.md
```

The database and trained model artifacts are hosted separately in a Hugging Face dataset repository to avoid storing large binary files directly in Git.

6. Local Installation and Setup
 Prerequisites

Install the following:

- Python 3.10 or later
- Node.js and npm
- Git

Step 1: Clone the Repository

```bash
git clone https://github.com/Anup-raj2002/LocalTaste.git
cd LocalTaste
```

Step 2: Set Up the Backend

Create a virtual environment:

```bash
python -m venv venv
```

Activate it using Windows PowerShell:

```powershell
.\venv\Scripts\Activate.ps1
```

Install backend dependencies:

```bash
pip install -r backend/requirements.txt
```

Step 3: Download Required Artifacts

LocalTaste uses a SQLite database and pre-trained machine learning artifacts hosted on Hugging Face.

Set the Hugging Face access token:

```powershell
$env:HF_TOKEN="your_huggingface_read_token"
```

Download the required artifacts:

```bash
python download_artifacts.py
```

The script downloads and verifies:

- `localtaste.db`
- `sentiment_model.pkl`
- `tfidf_vectorizer.pkl`

The Hugging Face token must have read access to the artifact repository.

Step 4: Start the Backend

From the project root:

```bash
uvicorn main:app --app-dir backend --reload
```

The backend will be available at:

```text
http://127.0.0.1:8000
```

FastAPI documentation:

```text
http://127.0.0.1:8000/docs
```

Step 5: Set Up the Frontend

Open another terminal:

```bash
cd frontend
npm install
```

Start the development server:

```bash
npm run dev
```

The frontend will be available at:

```text
http://localhost:5173
```

 7. API Endpoints

The application exposes REST API endpoints through FastAPI.

| Method | Endpoint | Description |
|---|---|---|
| POST | `/api/parse-and-recommend` | Processes user preferences and generates restaurant recommendations. |
| POST | `/api/sentiment` | Performs sentiment classification on input text. |

Restaurant Recommendation

Request:

```json
{
  "text": "I want affordable North Indian food in Bangalore"
}
```

Endpoint:

```text
POST /api/parse-and-recommend
```

Sentiment Classification

Request:

```json
{
  "text": "The food was excellent and the service was great"
}
```

Endpoint:

```text
POST /api/sentiment
```

For interactive API testing, visit `/docs` on the running backend.

8. Machine Learning Components

Restaurant Recommendation System

The recommendation engine uses a content-based approach.

1. Restaurant information is represented using textual features.
2. TF-IDF converts text into numerical feature vectors.
3. KNN identifies similar restaurants based on feature similarity.
4. Locality-aware filtering helps generate geographically relevant recommendations.
5. A universal city-level KNN provides a fallback when locality-specific recommendations are unavailable.

The system uses the processed restaurant dataset stored in SQLite.

Sentiment Analysis

The sentiment analysis component uses a trained Naive Bayes classification model.

1. Receives user-provided text.
2. Transforms text using the saved TF-IDF vectorizer.
3. Passes the feature representation to the trained classifier.
4. Returns the predicted sentiment through the API.

The trained model and vectorizer are loaded from the stored artifacts during backend initialization.

9. Deployment

LocalTaste is deployed using separate frontend and backend hosting services.

Frontend Deployment

Platform: Vercel

Production URL: https://local-taste-ten.vercel.app/

Configuration:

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

Backend Deployment

Platform: Render

Production URL: https://localtaste-api.onrender.com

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

The backend downloads its database and model artifacts during the build process.

10. Artifact Management

Large project artifacts are maintained separately from the GitHub source repository.

Hugging Face Dataset Repository:

https://huggingface.co/datasets/anupraj2002/localtaste-artifacts

The repository stores:

- Processed SQLite restaurant database.
- Trained sentiment classification model.
- TF-IDF vectorizer.

The `upload_artifacts.py` script supports uploading artifacts, while `download_artifacts.py` retrieves the files required for application execution and deployment.

Access to the private dataset repository requires an appropriate Hugging Face token.

11. Future Improvements

Potential improvements include:

- Enhanced natural-language preference extraction.
- More advanced recommendation algorithms.
- Improved personalization using user interaction history.
- Expanded sentiment classification and evaluation.
- Recommendation performance optimization.
- Additional restaurant and review datasets.