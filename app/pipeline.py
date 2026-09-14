"""
FILE PATH: SmartSpray/app/pipeline.py

PURPOSE:
    This file defines the SmartSpray processing pipeline.
    It ties individual modules together in the correct sequence.

    The pipeline is invoked by calling run_pipeline(survey_id).
    Each stage calls the relevant module's service layer directly
    (not through HTTP) to avoid unnecessary network overhead when
    running the full pipeline in a single process.

    As new modules are completed, they are added to this file.
    Future module placeholders are clearly marked but contain NO code.

CURRENT PIPELINE STAGES:
    Stage 1 — Field Survey (Module 1):     surveys table lookup
    Stage 2 — Plant Detection (Module 2):  YOLOv8 inference + DB write
    Stage 3 — Disease Classification (Module 3): not implemented in pipeline yet
    Stage 4 — Severity Estimation (Module 4): OpenCV severity + DB write
    Stage 5 — Spatial Mapping (Module 5):  ArUco homography + plant_locations write

FUTURE STAGES (placeholders — NOT IMPLEMENTED):
    Stage 6 — Treatment Decision      (Module 6)
    Stage 7 — Resource Optimization   (Module 7)
    Stage 8 — Mission Planning        (Module 8)
    Stage 9 — Drone Command Generation (Module 9)

INPUT:
    survey_id: string — e.g. "survey_001"

OUTPUT:
    A Python dict containing results from every completed stage.
    Incomplete stages are noted with {"status": "not_implemented"}.

DEPENDENCIES:
    - app.db: shared database connection
    - app.detection.detector: Module 2 detector singleton
    - app.detection.identity_resolver: Module 2 ID assignment
    - app.detection.router: Module 2 DB helpers
"""

import logging
import sqlite3
from pathlib import Path

from app.db import get_connection
from app.detection.detector import get_detector
from app.detection.identity_resolver import resolve_survey_detections
from app.detection.router import (
    VALID_IMAGE_SUFFIXES,
    _ensure_detections_table,
    _save_detections,
)
import app.spatial_mapping.mapper as spatial_mapper

logger = logging.getLogger("pipeline")

# Where survey images live (same as Module 1 and router.py)
IMAGES_ROOT = Path("data/images")


def run_pipeline(survey_id: str) -> dict:
    """
    Run all completed pipeline stages for a given survey_id.

    This is the single entry point for processing a complete survey
    from raw images to (eventually) drone commands.

    Args:
        survey_id: The survey identifier, e.g. "survey_001".
                   Must correspond to an existing folder under data/images/
                   and a row in the surveys table (created by Module 1).

    Returns:
        A dict with the combined output of all completed stages.
        Example (after Modules 1 and 2 are done):
        {
            "survey_id": "survey_001",
            "stage_1_survey": {"status": "found", "num_images": 5, ...},
            "stage_2_detection": {"status": "success", "plants_detected": 63, ...},
            "stage_3_classification": {"status": "not_implemented"},
            ...
        }

    Raises:
        ValueError: if the survey_id doesn't exist in the database.
    """
    pipeline_result = {"survey_id": survey_id}

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 1 — FIELD SURVEY (Module 1)
    # ═══════════════════════════════════════════════════════════════════════════
    # Module 1 is responsible for creating the survey record.
    # Here we just confirm the survey exists before running any further stages.
    logger.info(f"[Pipeline] Stage 1: Verifying survey '{survey_id}'")

    conn = get_connection()
    try:
        row = conn.execute(
            "SELECT survey_id, crop, field_size, num_images, created_at FROM surveys WHERE survey_id = ?",
            (survey_id,)
        ).fetchone()
    finally:
        conn.close()

    if row is None:
        raise ValueError(
            f"Survey '{survey_id}' not found in the database. "
            f"Register it first using POST /survey/register (Module 1)."
        )

    pipeline_result["stage_1_survey"] = {
        "status": "found",
        "survey_id": row[0],
        "crop": row[1],
        "field_size": row[2],
        "num_images": row[3],
        "created_at": row[4]
    }

    logger.info(f"[Pipeline] Stage 1 complete: survey found ({row[3]} images registered)")

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 2 — PLANT DETECTION (Module 2)
    # ═══════════════════════════════════════════════════════════════════════════
    logger.info(f"[Pipeline] Stage 2: Running plant detection for '{survey_id}'")

    survey_folder = IMAGES_ROOT / survey_id
    image_files = sorted([
        f for f in survey_folder.iterdir()
        if f.suffix.lower() in VALID_IMAGE_SUFFIXES
    ]) if survey_folder.exists() else []

    if not image_files:
        pipeline_result["stage_2_detection"] = {
            "status": "skipped",
            "reason": f"No images found in {survey_folder}"
        }
    else:
        detector = get_detector()

        per_image_results = []
        for img_path in image_files:
            try:
                raw = detector.detect(img_path)
                per_image_results.append((img_path.name, raw))
            except Exception as e:
                logger.warning(f"[Pipeline] Skipped {img_path.name}: {e}")
                per_image_results.append((img_path.name, []))

        resolved = resolve_survey_detections(per_image_results)

        conn = get_connection()
        try:
            _ensure_detections_table(conn)
            _save_detections(conn, survey_id, resolved["all_detections"])
        finally:
            conn.close()

        pipeline_result["stage_2_detection"] = {
            "status": "success",
            "images_processed": len(image_files),
            "plants_detected": resolved["total_plants"],
            "all_detections": resolved["all_detections"]
        }

        logger.info(
            f"[Pipeline] Stage 2 complete: {resolved['total_plants']} plants detected "
            f"across {len(image_files)} images"
        )

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 3 — DISEASE CLASSIFICATION (Module 3) — NOT IMPLEMENTED YET
    # ═══════════════════════════════════════════════════════════════════════════
    # When Module 3 is built, replace this placeholder with:
    #   from app.classification.service import classify_survey
    #   pipeline_result["stage_3_classification"] = classify_survey(survey_id)
    pipeline_result["stage_3_classification"] = {"status": "not_implemented"}

    # ═══════════════════════════════════════════════════════════════════════════
    # ═══ STAGE 4 — DISEASE SEVERITY ESTIMATION (Module 4) ══════════
    logger.info(f"[Pipeline] Stage 4: Estimating severity for survey '{survey_id}'")
    try:
        from app.severity.service import estimate_survey
        from app.severity import database
        from app.severity.database import save_severity

        severity_results = estimate_survey(survey_id)

        conn = database.get_connection()
        try:
            for result in severity_results:
                save_severity(
                    conn=conn,
                    survey_id=result.survey_id,
                    plant_id=result.plant_id,
                    severity_score=result.severity_score,
                    severity_category=result.severity_category,
                    leaf_px=result.leaf_px,
                    lesion_px=result.lesion_px,
                    is_valid=result.is_valid,
                    model_version=result.model_version,
                )
            conn.commit()
        finally:
            conn.close()

        valid_count = sum(1 for r in severity_results if r.is_valid)
        invalid_count = sum(1 for r in severity_results if not r.is_valid)

        pipeline_result["stage_4_severity"] = {
            "status": "success",
            "total_plants": len(severity_results),
            "valid_estimates": valid_count,
            "invalid_estimates": invalid_count,
            "results": [
                {
                    "plant_id": r.plant_id,
                    "disease_label": r.disease_label,
                    "severity_score": r.severity_score,
                    "severity_category": r.severity_category,
                    "is_valid": r.is_valid,
                }
                for r in severity_results
            ],
        }
        logger.info(
            f"[Pipeline] Stage 4 complete: {len(severity_results)} plants, "
            f"{valid_count} valid, {invalid_count} invalid."
        )

    except ValueError as e:
        logger.warning(f"[Pipeline] Stage 4 skipped: {e}")
        pipeline_result["stage_4_severity"] = {
            "status": "skipped",
            "reason": str(e),
        }
    except Exception as e:
        logger.error(f"[Pipeline] Stage 4 failed: {e}", exc_info=True)
        pipeline_result["stage_4_severity"] = {
            "status": "error",
            "error": str(e),
        }


    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 5 — SPATIAL MAPPING (Module 5)
    # ═══════════════════════════════════════════════════════════════════════════
    # Converts each plant's pixel bounding-box centre into field metres using a
    # stored ArUco calibration and writes one plant_locations row per plant.
    # If the survey has no valid calibration, every plant is recorded in
    # 'uncalibrated' mode with NULL field coordinates (is_mapped = 0).
    # Coordinates are never invented.

    try:
        location_records = spatial_mapper.map_survey(survey_id)
        mapping_summary = spatial_mapper.summarise(location_records)
        mapping_mode = location_records[0]["mapping_mode"]

        pipeline_result["stage_5_spatial_mapping"] = {
            "status": "success",
            "mapping_mode": mapping_mode,
            "calibration_id": location_records[0]["calibration_id"],
            "total_plants": mapping_summary["total_plants"],
            "mapped_plants": mapping_summary["mapped_plants"],
            "unmapped_plants": mapping_summary["unmapped_plants"],
            "results": [
                {
                    "plant_id": record["plant_id"],
                    "field_x_m": record["field_x_m"],
                    "field_y_m": record["field_y_m"],
                    "is_mapped": record["is_mapped"],
                }
                for record in location_records
            ],
        }
        logger.info(
            f"[Pipeline] Stage 5 complete: {mapping_summary['total_plants']} plants, "
            f"{mapping_summary['mapped_plants']} mapped, "
            f"{mapping_summary['unmapped_plants']} unmapped, mode={mapping_mode}."
        )

    except ValueError as e:
        logger.warning(f"[Pipeline] Stage 5 skipped: {e}")
        pipeline_result["stage_5_spatial_mapping"] = {
            "status": "skipped",
            "reason": str(e),
        }
    except Exception as e:
        logger.error(f"[Pipeline] Stage 5 failed: {e}", exc_info=True)
        pipeline_result["stage_5_spatial_mapping"] = {
            "status": "error",
            "error": str(e),
        }

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 6 — TREATMENT DECISION (Module 6) — NOT IMPLEMENTED YET
    # ═══════════════════════════════════════════════════════════════════════════
    pipeline_result["stage_6_treatment_decision"] = {"status": "not_implemented"}

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 7 — RESOURCE OPTIMIZATION (Module 7) — NOT IMPLEMENTED YET
    # ═══════════════════════════════════════════════════════════════════════════
    pipeline_result["stage_7_resource_optimization"] = {"status": "not_implemented"}

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 8 — MISSION PLANNING (Module 8) — NOT IMPLEMENTED YET
    # ═══════════════════════════════════════════════════════════════════════════
    pipeline_result["stage_8_mission_planning"] = {"status": "not_implemented"}

    # ═══════════════════════════════════════════════════════════════════════════
    # STAGE 9 — DRONE COMMAND GENERATION (Module 9) — NOT IMPLEMENTED YET
    # ═══════════════════════════════════════════════════════════════════════════
    pipeline_result["stage_9_drone_commands"] = {"status": "not_implemented"}

    logger.info(f"[Pipeline] All available stages complete for survey '{survey_id}'")
    return pipeline_result