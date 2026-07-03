"""
app/field_survey/service.py

The business logic for Module 1: counting images and registering a survey.
"""

from datetime import date, datetime
from pathlib import Path

from app.db import get_connection

# --- Fixed assumptions for this stage of the project ---
# Module 1's only input is {"survey_id": "..."} — so crop and field size
# are hardcoded for now. A later version could accept these as inputs.
CROP = "Tomato"
FIELD_SIZE = "10m x 10m"

# Where Module 1 looks for already-placed images.
# parent.parent.parent walks: service.py -> field_survey/ -> app/ -> SmartSpray/
IMAGES_ROOT = Path(__file__).resolve().parent.parent.parent / "data" / "images"

VALID_IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png"}


def count_images(survey_id: str) -> int:
    """
    Looks inside data/images/<survey_id>/ and counts the image files there.
    """
    survey_folder = IMAGES_ROOT / survey_id

    if not survey_folder.exists():
        raise FileNotFoundError(
            f"No folder found at data/images/{survey_id}/. "
            f"Create it and add 5-10 images before registering this survey."
        )

    image_files = [
        f for f in survey_folder.iterdir()
        if f.suffix.lower() in VALID_IMAGE_EXTENSIONS
    ]

    if len(image_files) == 0:
        raise ValueError(f"data/images/{survey_id}/ exists but has no images in it.")

    return len(image_files)


def survey_exists(survey_id: str) -> bool:
    """Checks if this survey_id is already in the database, so we can
    give a clear error instead of a confusing database crash."""
    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute("SELECT 1 FROM surveys WHERE survey_id = ?", (survey_id,))
    row = cursor.fetchone()
    connection.close()
    return row is not None


def register_survey(survey_id: str) -> dict:
    """
    The main entry point for Module 1.
    1. Refuse to register the same survey twice.
    2. Count the images in its folder.
    3. Save one row to the surveys table.
    4. Print a readable summary.
    5. Return a dict the API turns into JSON.
    """
    if survey_exists(survey_id):
        raise ValueError(f"Survey '{survey_id}' is already registered.")

    num_images = count_images(survey_id)

    capture_date = date.today().isoformat()     # e.g. "2026-06-24"
    created_at = datetime.now().isoformat()      # e.g. "2026-06-24T14:02:11"

    connection = get_connection()
    cursor = connection.cursor()
    cursor.execute(
        """
        INSERT INTO surveys (survey_id, capture_date, crop, field_size, num_images, created_at)
        VALUES (?, ?, ?, ?, ?, ?)
        """,
        (survey_id, capture_date, CROP, FIELD_SIZE, num_images, created_at),
    )
    connection.commit()
    connection.close()

    print("Survey Registered")
    print(f"Survey ID   : {survey_id}")
    print(f"Crop        : {CROP}")
    print(f"Field Size  : {FIELD_SIZE}")
    print(f"Images      : {num_images}")
    print("Database Updated : True")

    return {"status": "success", "survey_id": survey_id, "num_images": num_images}