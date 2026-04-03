"""
Supabase client with graceful local-storage fallback.

If SUPABASE_URL and SUPABASE_KEY are set in the environment, all uploads and
database writes go to Supabase.  Otherwise, images and PDFs are stored under
./local_storage/ and database calls are silently skipped.
"""

import io
import os
import uuid
import logging
from datetime import datetime, timezone
from pathlib import Path

logger = logging.getLogger("retinal-a-eye.supabase")

# ── Supabase initialisation ──────────────────────────────────────────

_supabase = None
_SUPABASE_AVAILABLE = False

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

SUPABASE_URL = os.getenv("SUPABASE_URL", "")
SUPABASE_KEY = os.getenv("SUPABASE_KEY", "")

if SUPABASE_URL and SUPABASE_KEY:
    try:
        from supabase import create_client
        _supabase = create_client(SUPABASE_URL, SUPABASE_KEY)
        _SUPABASE_AVAILABLE = True
        logger.info("Supabase client initialised successfully.")
    except Exception as exc:
        logger.warning(f"Failed to initialise Supabase client: {exc}")
else:
    logger.warning(
        "SUPABASE_URL / SUPABASE_KEY not set — running in local-storage mode."
    )

# ── Local-storage directories ────────────────────────────────────────

LOCAL_IMAGE_DIR = Path("local_storage/images")
LOCAL_REPORT_DIR = Path("local_storage/reports")
LOCAL_IMAGE_DIR.mkdir(parents=True, exist_ok=True)
LOCAL_REPORT_DIR.mkdir(parents=True, exist_ok=True)

# ── Storage bucket names ─────────────────────────────────────────────

IMAGE_BUCKET = "fundus-images"
REPORT_BUCKET = "reports"


def is_supabase_available() -> bool:
    return _SUPABASE_AVAILABLE


# ── Ensure storage buckets exist ─────────────────────────────────────

def _ensure_buckets():
    """Create Supabase storage buckets if they don't already exist."""
    if not _SUPABASE_AVAILABLE:
        return
    try:
        existing = {b.name for b in _supabase.storage.list_buckets()}
        for bucket in (IMAGE_BUCKET, REPORT_BUCKET):
            if bucket not in existing:
                _supabase.storage.create_bucket(bucket, options={"public": True})
                logger.info(f"Created Supabase storage bucket: {bucket}")
    except Exception as exc:
        logger.warning(f"Bucket check/creation failed: {exc}")


_ensure_buckets()


# ── Ensure database tables exist ─────────────────────────────────────

def ensure_tables():
    """Create patients and reports tables via Supabase RPC / raw SQL if needed."""
    if not _SUPABASE_AVAILABLE:
        return

    try:
        # Quick probe — if the table exists this will succeed (even with 0 rows)
        _supabase.table("patients").select("id").limit(1).execute()
        _supabase.table("reports").select("id").limit(1).execute()
        logger.info("Database tables verified.")
    except Exception:
        logger.warning(
            "Could not verify tables. Please create 'patients' and 'reports' "
            "tables in the Supabase dashboard using the SQL provided in the README."
        )


ensure_tables()


# ── Upload helpers ───────────────────────────────────────────────────

def upload_image(image_bytes: bytes, filename: str | None = None) -> str:
    """
    Upload a fundus image.  Returns a public URL (Supabase) or local path.
    """
    ext = (filename or "").rsplit(".", 1)[-1] if filename else "jpg"
    unique_name = f"{uuid.uuid4().hex}.{ext}"

    if _SUPABASE_AVAILABLE:
        try:
            path = f"uploads/{unique_name}"
            _supabase.storage.from_(IMAGE_BUCKET).upload(
                path,
                image_bytes,
                file_options={"content-type": f"image/{ext}"},
            )
            url = _supabase.storage.from_(IMAGE_BUCKET).get_public_url(path)
            logger.info(f"Image uploaded to Supabase: {url}")
            return url
        except Exception as exc:
            logger.warning(f"Supabase image upload failed, falling back to local: {exc}")

    # Local fallback
    local_path = LOCAL_IMAGE_DIR / unique_name
    local_path.write_bytes(image_bytes)
    logger.info(f"Image saved locally: {local_path}")
    return str(local_path)


def upload_pdf(pdf_bytes: bytes, filename: str | None = None) -> str:
    """
    Upload a generated PDF report.  Returns a public URL or local path.
    """
    safe_name = filename or f"{uuid.uuid4().hex}.pdf"

    if _SUPABASE_AVAILABLE:
        try:
            path = f"generated/{safe_name}"
            _supabase.storage.from_(REPORT_BUCKET).upload(
                path,
                pdf_bytes,
                file_options={"content-type": "application/pdf"},
            )
            url = _supabase.storage.from_(REPORT_BUCKET).get_public_url(path)
            logger.info(f"PDF uploaded to Supabase: {url}")
            return url
        except Exception as exc:
            logger.warning(f"Supabase PDF upload failed, falling back to local: {exc}")

    # Local fallback
    local_path = LOCAL_REPORT_DIR / safe_name
    local_path.write_bytes(pdf_bytes)
    logger.info(f"PDF saved locally: {local_path}")
    return str(local_path)


# ── Database helpers ─────────────────────────────────────────────────

def insert_patient(name: str, age: int, gender: str) -> str | None:
    """
    Insert a patient record.  Returns the patient UUID or None.
    """
    if not _SUPABASE_AVAILABLE:
        logger.info("Supabase not available — skipping patient insert.")
        return None

    try:
        result = (
            _supabase.table("patients")
            .insert({
                "name": name,
                "age": age,
                "gender": gender,
            })
            .execute()
        )
        patient_id = result.data[0]["id"]
        logger.info(f"Patient inserted: {patient_id}")
        return patient_id
    except Exception as exc:
        logger.warning(f"Patient insert failed: {exc}")
        return None


def insert_report(
    patient_id: str | None,
    prediction: str,
    confidence: float,
    image_url: str,
) -> str | None:
    """
    Insert a report record.  Returns the report UUID or None.
    """
    if not _SUPABASE_AVAILABLE:
        logger.info("Supabase not available — skipping report insert.")
        return None

    try:
        row = {
            "prediction": prediction,
            "confidence": confidence,
            "image_url": image_url,
        }
        if patient_id:
            row["patient_id"] = patient_id

        result = _supabase.table("reports").insert(row).execute()
        report_id = result.data[0]["id"]
        logger.info(f"Report inserted: {report_id}")
        return report_id
    except Exception as exc:
        logger.warning(f"Report insert failed: {exc}")
        return None


def update_report_pdf(report_id: str, pdf_url: str) -> bool:
    """
    Update an existing report row with the generated PDF URL.
    """
    if not _SUPABASE_AVAILABLE or not report_id:
        return False

    try:
        _supabase.table("reports").update({"pdf_url": pdf_url}).eq("id", report_id).execute()
        logger.info(f"Report {report_id} updated with PDF URL.")
        return True
    except Exception as exc:
        logger.warning(f"Report PDF update failed: {exc}")
        return False
