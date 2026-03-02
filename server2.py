import re
from collections import Counter
from difflib import SequenceMatcher
from inference_sdk import InferenceHTTPClient
from PIL import Image
from flask import Flask, request, jsonify, send_file
import io
import json
import firebase_admin
import os
from firebase_admin import credentials, firestore
import datetime
from reportlab.lib import colors
from reportlab.lib.pagesizes import letter
from reportlab.lib.units import inch
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
import requests
from reportlab.platypus import (
    SimpleDocTemplate, Paragraph, Spacer, Image as PlatypusImage,
    Table, TableStyle, ListFlowable, ListItem
)
from reportlab.lib.enums import TA_CENTER
from supabase import create_client, Client

CLIENT = InferenceHTTPClient(
    api_url="https://serverless.roboflow.com",
    api_key="QWdt6eWDlb3LiXMDk22y"
)

# Ensemble: run inference with all 3 models and use majority vote or highest confidence
ROBOFLOW_MODEL_IDS = [
    "plant-disease-classification-dm0qt/2",
    "plant-disease-lfscz/2",
    "plant-disease-finder-1r3nk/3",
]

# Firebase: use key.json (local) or FIREBASE_CREDENTIALS_JSON env var (Railway)
db = None
collection_ref = None
_cred = None
if os.path.exists("key.json"):
    _cred = credentials.Certificate("key.json")
elif os.getenv("FIREBASE_CREDENTIALS_JSON"):
    _cred = credentials.Certificate(json.loads(os.getenv("FIREBASE_CREDENTIALS_JSON")))
if _cred:
    firebase_admin.initialize_app(_cred)
    db = firestore.client()
    collection_ref = db.collection("plant_diseases")
else:
    raise RuntimeError("Firebase credentials required: provide key.json or set FIREBASE_CREDENTIALS_JSON env var.")


# Supabase client - set env vars SUPABASE_URL and SUPABASE_KEY
SUPABASE_URL = "https://ekujjmawtjafopaqxwfz.storage.supabase.co" #os.getenv("SUPABASE_URL")
SUPABASE_KEY = "eyJhbGciOiJIUzI1NiIsInR5cCI6IkpXVCJ9.eyJpc3MiOiJzdXBhYmFzZSIsInJlZiI6ImVrdWpqbWF3dGphZm9wYXF4d2Z6Iiwicm9sZSI6InNlcnZpY2Vfcm9sZSIsImlhdCI6MTc1NzU4MDc3MiwiZXhwIjoyMDczMTU2NzcyfQ.3fJuXNK0dog7jzi0msXgpJ4FV4dby7kKhq2TvTvrV1c"#os.getenv("SUPABASE_KEY")
SUPABASE_BUCKET = "fyp" #os.getenv("fyp", "images")
if not SUPABASE_URL or not SUPABASE_KEY:
    raise RuntimeError("SUPABASE_URL and SUPABASE_KEY must be set in environment")

supabase: Client = create_client(SUPABASE_URL, SUPABASE_KEY)

app = Flask(__name__)


@app.route("/", methods=["GET"])
def health():
    """Health check for Railway and load balancers."""
    return jsonify({"status": "ok", "service": "plant-disease-detector"}), 200

def _upload_image_to_supabase(file_bytes: bytes, dest_path: str):
    """
    Upload bytes to Supabase bucket at dest_path.
    Returns (public_url, path)
    """
    supabase.storage.from_(SUPABASE_BUCKET).upload(dest_path, file_bytes)
    public = supabase.storage.from_(SUPABASE_BUCKET).get_public_url(dest_path)
    if not public:
        raise RuntimeError("Could not obtain public URL from Supabase response")
    return public, dest_path

@app.route('/get_report', methods=['POST'])
def get_report():
    """
    Generates a polished PDF report for a detected plant disease.
    Expects 'image' in form to be a publicly-accessible image URL string.
    """
    try:
        disease_name = request.form.get('disease_name', 'No disease information provided')
        print(disease_name)
        confidence = request.form.get('confidence', 0.0)
        image_url = (request.form.get('image') or '').strip()  # we're expecting a URL string

        # Fetch disease info from Firestore (unchanged)
        doc = collection_ref.document(disease_name).get()
        if doc.exists:
            doc_data = doc.to_dict()['english']
            symptoms = doc_data.get('symptoms', ['No symptoms provided.'])
            treatment = doc_data.get('treatment', ['No treatment provided.'])
            links = doc_data.get('links', [])
        else:
            symptoms = ["No symptoms information available."]
            treatment = ["No treatment information available."]
            links = []

        # PDF document setup (unchanged)
        buffer = io.BytesIO()
        margin = 0.75 * inch
        doc_pdf = SimpleDocTemplate(
            buffer,
            pagesize=letter,
            leftMargin=margin, rightMargin=margin,
            topMargin=margin, bottomMargin=margin,
            title="Plant Disease Analysis Report",
            author="Plant AI Service"
        )

        styles = getSampleStyleSheet()
        styles.add(ParagraphStyle(name="ReportTitle", parent=styles["Title"],
                                  fontName="Helvetica-Bold", fontSize=20,
                                  alignment=TA_CENTER, spaceAfter=12))
        styles.add(ParagraphStyle(name="SectionHeader", parent=styles["Heading2"],
                                  fontName="Helvetica-Bold", fontSize=13,
                                  spaceBefore=10, spaceAfter=6,
                                  textColor=colors.HexColor("#1f2937")))
        styles.add(ParagraphStyle(name="mBodyText", parent=styles["BodyText"],
                                  fontSize=10.5, leading=14))
        styles.add(ParagraphStyle(name="Small", parent=styles["BodyText"],
                                  fontSize=9, textColor=colors.grey))
        styles.add(ParagraphStyle(name="MetaLabel", parent=styles["BodyText"],
                                  fontSize=10.5, textColor=colors.HexColor("#374151")))
        styles.add(ParagraphStyle(name="MetaValue", parent=styles["BodyText"],
                                  fontSize=10.5, textColor=colors.HexColor("#111827")))
        styles.add(ParagraphStyle(name="Link", parent=styles["BodyText"],
                                  fontSize=10.5, textColor=colors.HexColor("#1d4ed8")))

        gen_time = datetime.datetime.now().strftime("%Y-%m-%d %H:%M")

        def _header_footer(canvas, doc_):
            canvas.saveState()
            canvas.setStrokeColor(colors.HexColor("#e5e7eb"))
            canvas.setLineWidth(0.6)
            width, height = doc_.pagesize
            canvas.line(margin, height - margin + 6, width - margin, height - margin + 6)
            canvas.setFont("Helvetica", 9)
            canvas.setFillColor(colors.grey)
            canvas.drawString(margin, height - margin + 12, "Plant Disease Analysis Report")
            canvas.setStrokeColor(colors.HexColor("#e5e7eb"))
            canvas.line(margin, margin - 12, width - margin, margin - 12)
            canvas.setFont("Helvetica", 9)
            canvas.setFillColor(colors.grey)
            canvas.drawString(margin, margin - 24, f"Generated: {gen_time}")
            canvas.drawRightString(width - margin, margin - 24, f"Page {doc_.page}")
            canvas.restoreState()

        story = []
        story.append(Paragraph("Plant Disease Analysis Report", styles["ReportTitle"]))
        story.append(Spacer(1, 4))

        meta_data = [
            [Paragraph("<b>Disease</b>", styles["MetaLabel"]), Paragraph(disease_name, styles["MetaValue"])],
            [Paragraph("<b>Confidence</b>", styles["MetaLabel"]), Paragraph(f"{float(confidence):.2f}%", styles["MetaValue"])],
            [Paragraph("<b>Generated</b>", styles["MetaLabel"]), Paragraph(gen_time, styles["MetaValue"])],
        ]
        meta_table = Table(meta_data, colWidths=[1.4*inch, None])
        meta_table.setStyle(TableStyle([
            ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#f9fafb")),
            ("BOX", (0, 0), (-1, -1), 0.6, colors.HexColor("#e5e7eb")),
            ("INNERGRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#e5e7eb")),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 8),
            ("RIGHTPADDING", (0, 0), (-1, -1), 8),
            ("TOPPADDING", (0, 0), (-1, -1), 6),
            ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
        ]))
        story.append(meta_table)
        story.append(Spacer(1, 12))

        # ---------- IMAGE (download + embed) ----------
        embedded = False
        download_error = None

        def _embed_pil_image(pil_img):
            if pil_img.mode in ("RGBA", "LA", "P", "CMYK"):
                pil_img = pil_img.convert("RGB")
            max_w, max_h = 5.5 * inch, 3.5 * inch
            pil_w, pil_h = pil_img.size
            scale = min(max_w / pil_w, max_h / pil_h, 1.0)
            draw_w, draw_h = pil_w * scale, pil_h * scale
            img_buf = io.BytesIO()
            pil_img.save(img_buf, format="JPEG", quality=85)
            img_buf.seek(0)
            report_img = PlatypusImage(img_buf, width=draw_w, height=draw_h)
            report_img.hAlign = "CENTER"
            story.append(report_img)
            story.append(Spacer(1, 6))

        if image_url:
            try:
                # download image bytes
                resp = requests.get(image_url, stream=True, timeout=10,
                                    headers={"User-Agent": "PlantAI/1.0 (+https://your-service)"})
                resp.raise_for_status()
                img_bytes = resp.content

                # Try to open with PIL even if Content-Type is missing or wrong
                pil_img = Image.open(io.BytesIO(img_bytes))
                _embed_pil_image(pil_img)
                embedded = True
            except Exception as e:
                download_error = str(e)
                # not fatal; we'll show a helpful message below

        # Show message / clickable link under image area
        if image_url:
            if download_error:
                story.append(Paragraph(f"<i>Could not download image from URL:</i> {download_error}", styles["Small"]))
                story.append(Spacer(1, 6))

            # clickable link text under the image (centered)
            link_para = Paragraph(f"<link href='{image_url}' color='#1d4ed8'>{image_url}</link>", styles["Link"])
            link_table = Table([[link_para]], colWidths=[6*inch])
            link_table.setStyle(TableStyle([("ALIGN", (0, 0), (-1, -1), "CENTER")]))
            story.append(link_table)
            story.append(Spacer(1, 12))
        else:
            # No image URL provided
            story.append(Paragraph("<i>No image provided.</i>", styles["Small"]))
            story.append(Spacer(1, 8))

        # ---------- SUMMARY / SECTIONS ----------
        story.append(Paragraph("Summary", styles["SectionHeader"]))
        sum_lines = [f"<b>Disease identified:</b> {disease_name}", f"<b>Confidence:</b> {float(confidence):.2f}%"]
        for line in sum_lines:
            story.append(Paragraph(line, styles["mBodyText"]))
        story.append(Spacer(1, 6))

        story.append(Paragraph("Symptoms", styles["SectionHeader"]))
        for i in symptoms:
            story.append(Paragraph(i, styles["mBodyText"]))
            story.append(Spacer(1, 3))
        story.append(Spacer(1, 3))

        story.append(Paragraph("Recommended Treatment", styles["SectionHeader"]))
        for i in treatment:
            story.append(Paragraph(i, styles["mBodyText"]))
            story.append(Spacer(1, 3))
        story.append(Spacer(1, 5))

        story.append(Paragraph("Useful Links", styles["SectionHeader"]))
        if links:
            link_items = []
            for link in links:
                link_para = Paragraph(f"<link href='{link}' color='#1d4ed8'>{link}</link>", styles["Link"])
                link_items.append(ListItem(link_para, leftIndent=6))
            story.append(ListFlowable(link_items, bulletType="bullet", start="circle", leftIndent=12))
        else:
            story.append(Paragraph("<i>No useful links provided.</i>", styles["Small"]))

        story.append(Spacer(1, 12))

        doc_pdf.build(story, onFirstPage=_header_footer, onLaterPages=_header_footer)

        buffer.seek(0)
        return send_file(buffer, mimetype='application/pdf', as_attachment=True,
                         download_name='plant_disease_report.pdf')

    except Exception as e:
        print(f"An error occurred: {str(e)}")
        return jsonify({"error": f"An error occurred: {str(e)}"}), 500


def _delete_image_from_supabase(path: str):
    """
    Delete a file at path from the SUPABASE_BUCKET.
    Returns True if deleted or False if not found.
    """
    resp = supabase.storage.from_(SUPABASE_BUCKET).remove([path])
    # resp may contain 'error' or 'data'. We'll treat any 'error' as failure
    if resp and isinstance(resp, dict) and resp.get("error"):
        raise RuntimeError(f"Supabase delete error: {resp['error']}")
    return True

# Similarity threshold for fuzzy match (0–1). Exact/containment get higher scores.
SIMILARITY_THRESHOLD = 0.7
_plant_diseases_doc_ids_cache = None


def _normalize_for_matching(s: str) -> str:
    """Remove spaces, hyphens, brackets, commas; lowercase for comparison."""
    if not s:
        return ""
    s = re.sub(r"[\s\-\(\)\,]", "", s).lower()
    return s


def _similarity_score(search_norm: str, doc_norm: str) -> float:
    """
    Score 0–1: exact match highest; search contained in doc or vice versa next; else ratio.
    E.g. 'yellowleafcurls' in 'tomatoyellowleafcurls' gets high score.
    """
    if not search_norm:
        return 1.0 if not doc_norm else 0.0
    if not doc_norm:
        return 0.0
    if search_norm == doc_norm:
        return 1.0
    if search_norm in doc_norm:
        return 0.88 + 0.12 * (len(search_norm) / max(len(doc_norm), 1))
    if doc_norm in search_norm:
        return 0.78 + 0.12 * (len(doc_norm) / max(len(search_norm), 1))
    return SequenceMatcher(None, search_norm, doc_norm).ratio()


def _get_plant_diseases_doc_ids() -> list:
    """Return list of all document IDs in plant_diseases (cached)."""
    global _plant_diseases_doc_ids_cache
    if _plant_diseases_doc_ids_cache is None:
        _plant_diseases_doc_ids_cache = [doc.id for doc in collection_ref.stream()]
    return _plant_diseases_doc_ids_cache


def _resolve_plant_disease_doc(disease_name: str):
    """
    Look up plant_diseases document by disease name.
    - First tries exact candidate doc IDs (spaces/underscores).
    - Then uses similarity: normalize (no spaces, hyphens, brackets), score each doc;
      if search string is contained in doc (e.g. 'yellow leaf curls' in 'Tomato Yellow Leaf Curls')
      or exact match, that doc wins. Returns best match above SIMILARITY_THRESHOLD.
    Returns (doc snapshot or None, display_name used for response).
    """
    # Fast path: exact candidate doc IDs
    candidates = [
        disease_name,
        disease_name.replace(" ", "_"),
        disease_name.replace(" ", "___"),
        disease_name.replace(" ", "_").replace("___", "_"),
    ]
    seen = set()
    for candidate in candidates:
        if not candidate or candidate in seen:
            continue
        seen.add(candidate)
        ref = collection_ref.document(candidate)
        doc = ref.get()
        if doc.exists:
            return doc, disease_name

    # Similarity path: normalize and score against all doc IDs
    search_norm = _normalize_for_matching(disease_name)
    if not search_norm:
        return None, disease_name
    best_doc_id = None
    best_score = 0.0
    for doc_id in _get_plant_diseases_doc_ids():
        doc_norm = _normalize_for_matching(doc_id)
        score = _similarity_score(search_norm, doc_norm)
        if score > best_score:
            best_score = score
            best_doc_id = doc_id
    if best_doc_id and best_score >= SIMILARITY_THRESHOLD:
        doc = collection_ref.document(best_doc_id).get()
        if doc.exists:
            return doc, best_doc_id
    return None, disease_name


def _ensure_list(value, default_item="No information provided."):
    """Normalize value to a list of strings for symptoms/treatment."""
    if value is None:
        return [default_item]
    if isinstance(value, list):
        if not value:
            return [default_item]
        return [str(item).strip() for item in value if str(item).strip()]
    s = str(value).strip()
    return [s] if s else [default_item]


def _ensure_string_list(value):
    """Normalize value to a list of non-empty strings for links/images."""
    if value is None:
        return []
    if isinstance(value, list):
        return [str(item).strip() for item in value if str(item).strip()]
    s = str(value).strip()
    return [s] if s else []


def toLanguage(data, confidence, disease_name, isHealthy):
    result_data = {"name": disease_name, "confidence": round(confidence, 2)}
    if isHealthy:
        result_data['description'] = data.get('description') or 'No description provided.'
    else:
        result_data['symptoms'] = _ensure_list(
            data.get('symptoms'),
            default_item='No symptoms provided.'
        )
        result_data['treatment'] = _ensure_list(
            data.get('treatment'),
            default_item='No treatment provided.'
        )
    result_data['links'] = _ensure_string_list(data.get('links'))
    result_data['images'] = _ensure_string_list(data.get('images'))
    return result_data


def _normalize_disease_name(raw_class: str):
    """Convert raw Roboflow class to display name (spaces) and canonical key for voting."""
    display = raw_class.replace('___', ' ').replace('_', ' ').strip()
    canonical = display.lower().replace(' ', '')
    return display, canonical


def _run_single_model_inference(pil_img: Image.Image, model_id: str):
    """
    Run one Roboflow model on the image.
    Returns (display_name, confidence, failed).
    - failed=True: API call raised (e.g. 502); do not count as "no plant" vote.
    - failed=False, display_name=None: success but no predictions (counts as "no plant" vote).
    - failed=False, display_name set: success with prediction.
    """
    try:
        result = CLIENT.infer(pil_img, model_id=model_id)
        if not result or "predictions" not in result or len(result["predictions"]) == 0:
            return None, 0.0, False  # success, no predictions
        prediction = result["predictions"][0]
        raw_class = prediction.get("class") or ""
        conf = float(prediction.get("confidence", 0)) * 100
        display, _ = _normalize_disease_name(raw_class)
        return display, conf, False  # success, has prediction
    except Exception as e:
        print(f"Model {model_id} inference error: {e}")
        return None, 0.0, True  # failed (e.g. 502) — do not count as "no plant"


def _run_ensemble_inference(pil_img: Image.Image):
    """
    Run all 3 Roboflow models. Return "No Plant Found" only when a majority of
    *successful* model runs agree on no plant (not when models fail with 502 etc).
    """
    results_with_pred = []  # (display_name, canonical, confidence)
    no_plant_votes = 0
    print("--- Model predictions ---")
    for model_id in ROBOFLOW_MODEL_IDS:
        display_name, confidence, failed = _run_single_model_inference(pil_img, model_id)
        if failed:
            print(f"  {model_id}: FAILED (e.g. 502)")
            continue  # skip failed models; they don't vote
        if display_name is not None:
            _, canonical = _normalize_disease_name(display_name.replace('___', ' ').replace('_', ' '))
            results_with_pred.append((display_name, canonical, confidence))
            print(f"  {model_id}: disease_name={display_name!r}, confidence={confidence:.2f}%")
        else:
            no_plant_votes += 1
            print(f"  {model_id}: disease_name='No Plant Found', confidence=0.00%")

    total_success = len(results_with_pred) + no_plant_votes
    if total_success == 0:
        # All models failed (e.g. 502) — no agreement, treat as service error
        print("--- Final result: __SERVICE_ERROR__, 0.0 (reason: all_models_failed) ---")
        return "__SERVICE_ERROR__", 0.0

    majority = (total_success + 1) // 2
    if no_plant_votes >= majority:
        print(f"--- Final result: 'No Plant Found', 0.0 (reason: majority_no_plant, no_plant_votes={no_plant_votes}, total_success={total_success}) ---")
        return "No Plant Found", 0.0

    if not results_with_pred:
        print("--- Final result: 'No Plant Found', 0.0 (reason: no_predictions_after_filter) ---")
        return "No Plant Found", 0.0

    # Majority vote by canonical name among successful predictions
    canonical_counts = Counter(canonical for (_, canonical, _) in results_with_pred)
    best_canonical, count = canonical_counts.most_common(1)[0]
    if count >= 2:
        candidates = [(disp, conf) for (disp, can, conf) in results_with_pred if can == best_canonical]
        best_display, best_conf = max(candidates, key=lambda x: x[1])
        print(f"--- Final result: {best_display!r}, {best_conf:.2f}% (reason: majority_vote, canonical={best_canonical!r}, votes={count}) ---")
        return best_display, best_conf
    best = max(results_with_pred, key=lambda x: x[2])
    print(f"--- Final result: {best[0]!r}, {best[2]:.2f}% (reason: highest_confidence, no_majority) ---")
    return best[0], best[2]


def _run_inference_on_pil_image(pil_img: Image.Image):
    """
    Run ensemble of 3 Roboflow models, then resolve disease details from Firebase (same result shape as before).
    Returns (dataEnglish, dataUrdu). On service error (all models failed), disease_name is "__SERVICE_ERROR__".
    """
    disease_name, confidence = _run_ensemble_inference(pil_img)
    if disease_name == "__SERVICE_ERROR__":
        return None, None  # caller should return 503 / retry message
    if disease_name == "No Plant Found" or confidence <= 0:
        fallback = {
            "name": "No Plant Found",
            "confidence": 0.0,
            "symptoms": [],
            "treatment": [],
            "links": [],
            "images": [],
        }
        return fallback, fallback.copy()
    doc, disease_name = _resolve_plant_disease_doc(disease_name)
    dataEnglish = {}
    dataUrdu = {}
    if doc is not None:
        doc_data = doc.to_dict()
        isHealthy = str(disease_name).lower().replace(' ', '').__contains__('healthy')
        # Support both 'english' and 'English' and flat doc (symptoms/treatment at root)
        english_data = doc_data.get('english') or doc_data.get('English') or doc_data
        urdu_data = doc_data.get('urdu') or doc_data.get('Urdu') or {}
        dataEnglish = toLanguage(english_data if isinstance(english_data, dict) else {}, confidence, disease_name, isHealthy)
        dataUrdu = toLanguage(urdu_data if isinstance(urdu_data, dict) else {}, confidence, (urdu_data.get('name') if isinstance(urdu_data, dict) else None) or disease_name, isHealthy)
    else:
        base = {
            "name": disease_name,
            "confidence": round(confidence, 2),
            "symptoms": ['No information available for this disease.'],
            "treatment": ['No information available for this disease.'],
            "links": [],
            "images": [],
        }
        dataEnglish = base.copy()
        dataUrdu = base.copy()
    return dataEnglish, dataUrdu


@app.route('/analyze_image', methods=['POST'])
def analyze_image():
    """
    Handles both initial analyze (retry=false) and retry flow (retry=true).
    """
    print("=== ANALYZE_IMAGE ENDPOINT CALLED ===")
    print(f"Request method: {request.method}")
    print(f"Request form data: {dict(request.form)}")
    print(f"Request files: {list(request.files.keys())}")
    
    # Read retry flag (default false)
    retry_flag = request.form.get('retry', 'false').strip().lower() in ('1', 'true', 'yes',True)
    print(f"Retry flag: {retry_flag}")
    
    try:
        # RETRY FLOW
        if retry_flag:
            print("=== RETRY FLOW ===")
            # Expect user_id & document_id
            user_id = request.form.get('user_id')
            document_id = request.form.get('document_id')
            print(f"User ID: {user_id}, Document ID: {document_id}")
            
            if not user_id or not document_id:
                print("ERROR: Missing user_id or document_id for retry")
                return jsonify({"error": "When retry=true you must provide user_id and document_id"}), 400

            print("Fetching analyze document from Firestore...")
            # Fetch analyze doc
            user_doc_ref = db.collection("users").document(user_id)
            analyze_doc_ref = user_doc_ref.collection("analyzes").document(document_id)
            analyze_snapshot = analyze_doc_ref.get()
            if not analyze_snapshot.exists:
                print("ERROR: Analyze document not found")
                return jsonify({"error": "Analyze document not found"}), 404
            analyze_data = analyze_snapshot.to_dict()
            print(f"Found analyze document: {analyze_data.keys()}")

            # Determine image source: new uploaded image (preferred) or stored image_url
            new_image_file = request.files.get('image')  # optional: client can supply fresh image to retry
            image_bytes = None
            new_image_uploaded = False
            new_image_path = None
            new_image_url = None

            if new_image_file:
                print("Using new uploaded image for retry")
                # Read new file bytes and prepare to replace old Supabase object
                image_bytes = new_image_file.read()
                new_image_uploaded = True
            else:
                print("Using existing image from analyze_data")
                # try to download the existing image from analyze_data['image_url'] if present
                existing_url = analyze_data.get('image_url')
                print(f"Existing image URL: {existing_url}")
                if existing_url:
                    try:
                        print("Downloading existing image...")
                        resp = requests.get(existing_url, timeout=10, headers={"User-Agent": "PlantAI/1.0"})
                        resp.raise_for_status()
                        image_bytes = resp.content
                        print(f"Downloaded {len(image_bytes)} bytes")
                    except Exception as e:
                        print(f"ERROR: Failed to download existing image: {str(e)}")
                        return jsonify({"error": f"Failed to download existing image for retry: {str(e)}"}), 500
                else:
                    print("ERROR: No image provided and no stored image_url")
                    return jsonify({"error": "No image provided and no stored image_url to retry on"}), 400

            print("Running inference on image...")
            # Run inference on the image bytes
            pil_img = Image.open(io.BytesIO(image_bytes)).convert("RGB")
            new_result_data, new_result_dataUrdu = _run_inference_on_pil_image(pil_img)
            if new_result_data is None:
                print("ERROR: All models failed (e.g. 502); analysis temporarily unavailable")
                return jsonify({"error": "Analysis temporarily unavailable. Please try again."}), 503
            print(f"Inference result: {new_result_data}")

            # If the client uploaded a new image, delete old image from Supabase and upload the new one
            if new_image_uploaded:
                print("Processing new uploaded image...")
                # delete old file if we have stored path
                old_path = analyze_data.get("image_path")
                if old_path:
                    try:
                        print(f"Deleting old image: {old_path}")
                        _delete_image_from_supabase(old_path)
                    except Exception as e:
                        # don't fail entirely on delete; log and continue
                        print(f"Warning: could not delete old image from Supabase: {e}")

                # create a unique dest path (e.g. users/{user_id}/{timestamp}_{filename})
                orig_name = getattr(new_image_file, "filename", "image.jpg")
                timestamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
                dest_path = f"users/{user_id}/{timestamp}_{orig_name}"
                print(f"Uploading new image to: {dest_path}")
                try:
                    public_url, stored_path = _upload_image_to_supabase(image_bytes, dest_path)
                    new_image_url = public_url
                    new_image_path = stored_path
                    print(f"New image uploaded successfully: {public_url}")
                except Exception as e:
                    print(f"ERROR: Failed to upload new image: {str(e)}")
                    return jsonify({"error": f"Failed to upload new image to Supabase: {str(e)}"}), 500

            # If no new upload, keep previous image_url/path (if available)
            if not new_image_uploaded:
                new_image_url = analyze_data.get("image_url")
                new_image_path = analyze_data.get("image_path")
                print(f"Keeping existing image URL: {new_image_url}")

            # Prepare update payload: merge old data with new prediction results and image info
            update_payload = analyze_data.copy()
            update_payload.update({
                "analysis_result": new_result_data,
                "analysis_result_urdu": new_result_dataUrdu,
                "last_analyzed": datetime.datetime.utcnow(),
                "image_url": new_image_url,
                "image_path": new_image_path,
            })

            print("Updating Firestore document...")
            # Optionally keep history: push previous result into a history key (not required)
            # Update the Firestore document
            analyze_doc_ref.update(update_payload)
            print("Firestore document updated successfully")

            return jsonify({"document_id": document_id}), 200

        # NON-RETRY FLOW: process image, upload to supabase, save doc under users/{user_id}/analyzes/
        else:
            print("=== NON-RETRY FLOW ===")
            # required fields: image & user_id
            if 'image' not in request.files:
                print("ERROR: No image file provided")
                return jsonify({"error": "No image file provided"}), 400
            image_file = request.files['image']
            user_id = request.form.get('user_id')
            print(f"User ID: {user_id}")
            print(f"Image file: {getattr(image_file, 'filename', 'unknown')}")
            
            if not user_id:
                print("ERROR: user_id is required")
                return jsonify({"error": "user_id is required for saving analyze documents"}), 400

            # Run inference on uploaded image
            try:
                print("Running inference on uploaded image...")
                pil_img = Image.open(image_file.stream).convert("RGB")
                result_data, result_dataUrdu = _run_inference_on_pil_image(pil_img)
                if result_data is None:
                    print("ERROR: All models failed (e.g. 502); analysis temporarily unavailable")
                    return jsonify({"error": "Analysis temporarily unavailable. Please try again."}), 503
                print(f"Inference result: {result_data}")
            except Exception as e:
                print(f"ERROR: Roboflow inference failed: {str(e)}")
                return jsonify({"error": f"Roboflow inference failed: {str(e)}"}), 500

            if "name" in result_data and result_data["name"] == "No Plant Found":
                print("No plant found in image")
                return jsonify({"error": 'No Plant Found'}), 200

            print("Uploading image to Supabase...")
            # Upload the image to Supabase
            image_file.stream.seek(0)
            image_bytes = image_file.read()
            orig_name = getattr(image_file, "filename", f"image_{datetime.datetime.utcnow().strftime('%Y%m%d%H%M%S')}.jpg")
            timestamp = datetime.datetime.utcnow().strftime("%Y%m%dT%H%M%S")
            dest_path = f"users/{user_id}/{timestamp}_{orig_name}"
            print(f"Uploading to path: {dest_path}")
            
            try:
                public_url, stored_path = _upload_image_to_supabase(image_bytes, dest_path)
                print(f"Image uploaded successfully: {public_url}")
            except Exception as e:
                print(f'ERROR: Failed to upload image to Supabase: {str(e)}')
                return jsonify({"error": f"Failed to upload image to Supabase: {str(e)}"}), 500

            # Build Firestore analyze doc payload
            try:
                print("Building Firestore payload...")
                analyze_payload = {
                "created_at": datetime.datetime.utcnow(),
                "last_analyzed": datetime.datetime.utcnow(),
                "image_url": public_url,
                "image_path": stored_path,
                "analysis_result": result_data,
                "analysis_result_urdu": result_dataUrdu,
            }
                print(f"Payload created successfully: {list(analyze_payload.keys())}")
            except Exception as e:
                print(f'ERROR building payload: {e}')
                
            print(f"Analyze payload: {analyze_payload}")
            print(f"User ID for Firestore: {user_id}")
            
            print("Saving to Firestore...")
            # Save to Firestore under users/{user_id}/analyzes/
            user_doc_ref = db.collection("users").document(user_id)
            analyzes_col = user_doc_ref.collection("analyzes")
            new_doc_ref = analyzes_col.document()  # auto-id
            new_doc_ref.set(analyze_payload)
            print(f"Document saved with ID: {new_doc_ref.id}")

            return jsonify({"document_id": new_doc_ref.id}), 200

    except Exception as e:
        print(f'=== SERVER ERROR ===')
        print(f'Error type: {type(e).__name__}')
        print(f'Error message: {str(e)}')
        import traceback
        print(f'Traceback: {traceback.format_exc()}')
        return jsonify({"error": f"Server error: {str(e)}"}), 500

if __name__ == "__main__":
    port = int(os.getenv("PORT", 5000))
    app.run(host="0.0.0.0", port=port)
