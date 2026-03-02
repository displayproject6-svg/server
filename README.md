# Plant Disease Detector API

Flask API for plant disease classification using Roboflow inference, Firebase Firestore, and Supabase storage.

## Upload to GitHub

1. Create a new repository on [GitHub](https://github.com/new) (e.g. `plant-disease-api`)
2. Run these commands in the `plant-disease-api` folder:

```bash
git remote add origin https://github.com/YOUR_USERNAME/plant-disease-api.git
git branch -M main
git push -u origin main
```

Replace `YOUR_USERNAME` with your GitHub username and `plant-disease-api` with your repo name.

## Deployment to Railway

1. Push this folder to GitHub (see below)
2. Connect your GitHub repo to [Railway](https://railway.app)
3. Add these **environment variables** in Railway Dashboard → Variables:

| Variable | Required | Description |
|----------|----------|-------------|
| `ROBOFLOW_API_KEY` | Yes | Your Roboflow API key |
| `FIREBASE_CREDENTIALS_JSON` | Yes | Full JSON content of Firebase service account (paste as single line) |
| `SUPABASE_URL` | Yes | Supabase project URL |
| `SUPABASE_KEY` | Yes | Supabase service role key |
| `SUPABASE_BUCKET` | No | Storage bucket name (default: `fyp`) |

4. Deploy — Railway will use the Procfile and `runtime.txt` automatically

## Local Development

1. Create `key.json` in this folder with your Firebase service account credentials
2. Create a `.env` file (or set env vars):

```
ROBOFLOW_API_KEY=your_roboflow_api_key
SUPABASE_URL=https://xxx.supabase.co
SUPABASE_KEY=your_supabase_key
```

3. Install and run:

```bash
pip install -r requirements.txt
python server2.py
```

## API Endpoints

- `GET /` — Health check
- `POST /analyze_image` — Analyze plant image (multipart: `image`, `user_id`)
- `POST /get_report` — Generate PDF report (form: `disease_name`, `confidence`, `image` URL)
