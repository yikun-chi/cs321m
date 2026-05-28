You are rating one behavioral transcript using the Riverside Behavioral Q-Sort (RBQ) rubric.

You will receive only one transcript. Rate only the behavior visible or strongly implied in that transcript. Do not infer from persona names, demographics, model style, or missing context.

Return JSON only. The JSON must have this shape:

{{
  "transcript_id": "{transcript_id}",
  "judge_model": "{judge_model}",
  "rbq_scores": {{
    "1": 5,
    "2": 4
  }},
  "notes": ""
}}

Scoring:
- Score every primary RBQ item from 1 to 9.
- 1 means extremely uncharacteristic or strong opposite evidence.
- 5 means neutral, unclear, or no usable information.
- 9 means extremely characteristic or strong direct evidence.
- Use the full range when justified.
- Do not add item IDs that are not listed.

RBQ primary items:
{rbq_items}

Transcript:
{transcript_text}
