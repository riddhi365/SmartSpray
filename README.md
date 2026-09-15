# SmartSpray

An AI-driven precision agriculture system that treats only infected 
tomato plants instead of spraying an entire field.

Built one module at a time. Currently implemented:

## Module 1 — Field Survey & Image Acquisition
Registers a survey by counting images already placed in
`data/images/<survey_id>/` and saving a record to SQLite.

### Setup
\`\`\`bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements.txt
\`\`\`

### Run
\`\`\`bash
uvicorn app.main:app --reload
\`\`\`

### Register a survey
1. Create a folder: `data/images/survey_001/`
2. Place 5-10 `.jpg`/`.png` images inside it.
3. Send a request:
\`\`\`bash
curl -X POST http://localhost:8000/survey/register \
  -H "Content-Type: application/json" \
  -d '{"survey_id": "survey_001"}'
\`\`\`

### Run tests
\`\`\`bash
pytest tests/test_field_survey.py
\`\`\`
