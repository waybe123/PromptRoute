"""Curated 120-prompt benchmark dataset with disjoint train, validation, and test splits."""

from __future__ import annotations

from promptroute.benchmark import BenchmarkItem
from promptroute.types import TaskCategory


def _item(
    idx: str,
    prompt: str,
    cat: TaskCategory,
    method: str,
    expected: str | float | int | None,
    diff: str,
    split: str,
    params: dict | None = None,
) -> BenchmarkItem:
    return BenchmarkItem(
        id=idx,
        prompt=prompt,
        task_category=cat,
        validation_method=method,  # type: ignore[arg-type]
        expected_output=expected,
        difficulty=diff,  # type: ignore[arg-type]
        split=split,  # type: ignore[arg-type]
        validation_params=params or {},
        source="promptroute_curated_v1",
    )


def get_benchmark_dataset() -> list[BenchmarkItem]:
    """Return 120 original, controlled prompts across 8 benchmark categories and 4 splits.

    Split distribution:
    - classifier_train: 32 (4 per category)
    - router_train: 24 (3 per category)
    - validation: 16 (2 per category)
    - test: 48 (6 per category)
    """
    items: list[BenchmarkItem] = [
        # ==================== 1. GENERAL QA (15) ====================
        _item("qa-ct-1", "What is the chemical symbol for gold? Answer with the symbol only.", TaskCategory.GENERAL_QA, "exact_match", "Au", "simple", "classifier_train"),
        _item("qa-ct-2", "Which planet in our solar system has the most prominent ring system? Answer in one word.", TaskCategory.GENERAL_QA, "exact_match", "Saturn", "simple", "classifier_train"),
        _item("qa-ct-3", "Who wrote the novel 'Pride and Prejudice'? Reply with the author's full name only.", TaskCategory.GENERAL_QA, "substring", "Jane Austen", "simple", "classifier_train"),
        _item("qa-ct-4", "In computer networks, what does HTTP stand for? Reply with the full expansion.", TaskCategory.GENERAL_QA, "substring", "Hypertext Transfer Protocol", "simple", "classifier_train"),
        _item("qa-rt-1", "What is the boiling point of pure water at standard sea-level pressure in Celsius? Number only.", TaskCategory.GENERAL_QA, "numeric", 100, "simple", "router_train"),
        _item("qa-rt-2", "Which continent contains the Sahara Desert? Answer with one word.", TaskCategory.GENERAL_QA, "exact_match", "Africa", "simple", "router_train"),
        _item("qa-rt-3", "What programming language did Guido van Rossum release in 1991? Answer in one word.", TaskCategory.GENERAL_QA, "exact_match", "Python", "simple", "router_train"),
        _item("qa-va-1", "What is the hardest naturally occurring mineral on the Mohs scale? Answer in one word.", TaskCategory.GENERAL_QA, "exact_match", "Diamond", "simple", "validation"),
        _item("qa-va-2", "Which gas makes up approximately 78 percent of Earth's atmosphere? Answer in one word.", TaskCategory.GENERAL_QA, "exact_match", "Nitrogen", "simple", "validation"),
        _item("qa-te-1", "What is the capital city of Canada? Answer with the city name only.", TaskCategory.GENERAL_QA, "exact_match", "Ottawa", "simple", "test"),
        _item("qa-te-2", "How many bits are in a single byte? Reply with the integer only.", TaskCategory.GENERAL_QA, "numeric", 8, "simple", "test"),
        _item("qa-te-3", "Which element has atomic number 6 on the periodic table? Answer in one word.", TaskCategory.GENERAL_QA, "exact_match", "Carbon", "simple", "test"),
        _item("qa-te-4", "What is the largest ocean on Earth? Reply with the ocean name.", TaskCategory.GENERAL_QA, "substring", "Pacific", "simple", "test"),
        _item("qa-te-5", "Which data structure operates strictly on a Last-In, First-Out (LIFO) principle? One word.", TaskCategory.GENERAL_QA, "exact_match", "Stack", "moderate", "test"),
        _item("qa-te-6", "In what year did the Apollo 11 mission first land humans on the Moon? Year only.", TaskCategory.GENERAL_QA, "numeric", 1969, "simple", "test"),

        # ==================== 2. TEXT CLASSIFICATION (15) ====================
        _item("cls-ct-1", "Classify the sentiment as Positive, Negative, or Neutral: 'The monitor arrived shattered and support never replied.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Negative", "simple", "classifier_train", {"choices": ["Positive", "Negative", "Neutral"]}),
        _item("cls-ct-2", "Classify this email as Spam or Ham: 'Claim your unclaimed $5000 lottery prize by clicking this link now!'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Spam", "simple", "classifier_train", {"choices": ["Spam", "Ham"]}),
        _item("cls-ct-3", "Categorize the news headline into Sports, Finance, or Tech: 'Central bank raises benchmark interest rate by 25 basis points.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Finance", "simple", "classifier_train", {"choices": ["Sports", "Finance", "Tech"]}),
        _item("cls-ct-4", "Label the tone as Formal or Casual: 'Hey! Wanna grab tacos after the standup?'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Casual", "simple", "classifier_train", {"choices": ["Formal", "Casual"]}),
        _item("cls-rt-1", "Classify the review sentiment as Positive or Negative: 'Boot time dropped from 40 seconds to 6 seconds after upgrading.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Positive", "simple", "router_train", {"choices": ["Positive", "Negative"]}),
        _item("cls-rt-2", "Classify the support ticket urgency as High or Low: 'Production payment gateway is returning HTTP 500 for all users.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "High", "simple", "router_train", {"choices": ["High", "Low"]}),
        _item("cls-rt-3", "Categorize the topic as Biology, Astronomy, or History: 'Exoplanets orbiting red dwarfs often experience tidal locking.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Astronomy", "simple", "router_train", {"choices": ["Biology", "Astronomy", "History"]}),
        _item("cls-va-1", "Classify the sentiment as Positive or Negative: 'Documentation is outdated and half the CLI flags crash.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Negative", "simple", "validation", {"choices": ["Positive", "Negative"]}),
        _item("cls-va-2", "Label the message as Question or Statement: 'Could you share the updated latency numbers before noon?'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Question", "simple", "validation", {"choices": ["Question", "Statement"]}),
        _item("cls-te-1", "Classify the sentiment as Positive, Negative, or Neutral: 'The package was delivered on Tuesday afternoon.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Neutral", "simple", "test", {"choices": ["Positive", "Negative", "Neutral"]}),
        _item("cls-te-2", "Classify the intent as Bug, Feature, or Billing: 'I was charged twice for my monthly subscription invoice.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Billing", "simple", "test", {"choices": ["Bug", "Feature", "Billing"]}),
        _item("cls-te-3", "Classify the sentiment as Positive or Negative: 'Despite initial doubts, the new caching layer cut costs in half and feels effortless.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Positive", "moderate", "test", {"choices": ["Positive", "Negative"]}),
        _item("cls-te-4", "Categorize as Hardware, Software, or Networking: 'DNS resolution fails intermittently whenever the VPN reconnects.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Networking", "simple", "test", {"choices": ["Hardware", "Software", "Networking"]}),
        _item("cls-te-5", "Classify the email as Spam or Ham: 'Attached are the Q3 quarterly budget spreadsheets for tomorrow's review.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Ham", "simple", "test", {"choices": ["Spam", "Ham"]}),
        _item("cls-te-6", "Classify the statement as Sarcastic or Sincere: 'Oh fantastic, another three-hour mandatory meeting with zero agenda.'", TaskCategory.TEXT_CLASSIFICATION, "multiple_choice", "Sarcastic", "moderate", "test", {"choices": ["Sarcastic", "Sincere"]}),

        # ==================== 3. SUMMARIZATION (15) ====================
        _item("sum-ct-1", "Summarize in one sentence: 'Solar panel manufacturing costs fell 80 percent over the decade, enabling rural microgrids across East Africa.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "classifier_train", {"pattern": r"(solar|microgrid|cost)"}),
        _item("sum-ct-2", "Provide a short TL;DR of this note: 'Database backups moved from 02:00 UTC to 04:00 UTC to avoid overlap with nightly ETL jobs.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "classifier_train", {"pattern": r"(backup|04:00|etl)"}),
        _item("sum-ct-3", "Condense into one line: 'Electric buses reduced downtown particulate pollution by 28 percent during the 18-month pilot.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "classifier_train", {"pattern": r"(electric|bus|pollution|28)"}),
        _item("sum-ct-4", "Summarize the key takeaway: 'Automated unit tests caught three regression bugs before the v2.1 release shipped.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "classifier_train", {"pattern": r"(test|bug|regression|release)"}),
        _item("sum-rt-1", "Summarize in under 25 words: 'Edge caching stores static assets near end users, cutting median page load times from 900 ms to 210 ms.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "router_train", {"pattern": r"(cach|edge|load|latency|210)"}),
        _item("sum-rt-2", "Summarize the main finding: 'Adding quantized 4-bit weights reduced VRAM usage from 12 GB to 3.8 GB with minimal perplexity loss.'", TaskCategory.SUMMARIZATION, "regex", None, "moderate", "router_train", {"pattern": r"(quantiz|vram|4-bit|3\.8)"}),
        _item("sum-rt-3", "Write a one-sentence summary: 'The city library extended weekend hours until 9 PM after a student petition gathered 4,200 signatures.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "router_train", {"pattern": r"(library|hours|9|petition)"}),
        _item("sum-va-1", "Summarize in one sentence: 'Switching to async I/O allowed the API gateway to handle 3x concurrent connections on the same 4-core VM.'", TaskCategory.SUMMARIZATION, "regex", None, "moderate", "validation", {"pattern": r"(async|concurrent|3x|gateway)"}),
        _item("sum-va-2", "Condense into key takeaways: 'Regular sleep schedules improve memory consolidation and reduce daytime reaction-time errors.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "validation", {"pattern": r"(sleep|memory|reaction)"}),
        _item("sum-te-1", "Summarize in one sentence: 'By pre-warming GPU kernels at startup, cold-start latency dropped from 4.2 seconds to 0.6 seconds.'", TaskCategory.SUMMARIZATION, "regex", None, "moderate", "test", {"pattern": r"(gpu|cold|latency|0\.6|4\.2)"}),
        _item("sum-te-2", "Provide a one-line summary: 'Local geothermal heating now supplies 65 percent of Reykjavik's winter residential energy demand.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "test", {"pattern": r"(geothermal|reykjavik|65|heating)"}),
        _item("sum-te-3", "Summarize the core point: 'Strict schema validation at API boundaries prevents malformed payloads from corrupting downstream analytics tables.'", TaskCategory.SUMMARIZATION, "regex", None, "moderate", "test", {"pattern": r"(schema|validation|payload|corrupt|analytics)"}),
        _item("sum-te-4", "Condense into one sentence: 'Drought-tolerant wheat varieties maintained 92 percent yield despite 30 percent lower rainfall.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "test", {"pattern": r"(wheat|drought|92|yield|rainfall)"}),
        _item("sum-te-5", "Summarize briefly: 'Compressing telemetry batches with zstd cut bandwidth costs by 62 percent across mobile clients.'", TaskCategory.SUMMARIZATION, "regex", None, "simple", "test", {"pattern": r"(zstd|compress|bandwidth|62)"}),
        _item("sum-te-6", "Write a concise summary: 'Dual-channel memory doubled integrated GPU bandwidth during matrix multiplication benchmarks.'", TaskCategory.SUMMARIZATION, "regex", None, "moderate", "test", {"pattern": r"(dual-channel|memory|bandwidth|gpu)"}),

        # ==================== 4. INFORMATION EXTRACTION (15) ====================
        _item("ie-ct-1", "Extract the email address from this text: 'Please forward receipts to billing@nordiccloud.io before Friday.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "billing@nordiccloud.io", "simple", "classifier_train"),
        _item("ie-ct-2", "Extract the flight number: 'Passenger Elena Vance is confirmed on flight LH402 departing Frankfurt.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "LH402", "simple", "classifier_train"),
        _item("ie-ct-3", "Find the release version mentioned: 'The patch in release v3.4.2 fixes the TLS handshake memory leak.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "v3.4.2", "simple", "classifier_train"),
        _item("ie-ct-4", "Extract the invoice total: 'Subtotal $120.00, shipping $15.00, total due $135.00.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "135", "simple", "classifier_train"),
        _item("ie-rt-1", "Extract the company name from: 'On May 3, Meridian Robotics announced a new warehouse sensor.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "Meridian Robotics", "simple", "router_train"),
        _item("ie-rt-2", "Pull out the TCP port number: 'Configure the reverse proxy to forward traffic to localhost port 8443.'", TaskCategory.INFORMATION_EXTRACTION, "numeric", 8443, "simple", "router_train"),
        _item("ie-rt-3", "Extract the deadline date: 'All grant applications must be submitted no later than 2026-11-30.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "2026-11-30", "simple", "router_train"),
        _item("ie-va-1", "Extract the ISBN code: 'Order reference ISBN 978-0-13-468599-1 for the systems textbook.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "978-0-13-468599-1", "simple", "validation"),
        _item("ie-va-2", "Extract the person's role: 'Dr. Kenji Sato serves as Chief Hydrologist at the basin institute.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "Chief Hydrologist", "simple", "validation"),
        _item("ie-te-1", "Extract the tracking number: 'Your parcel TRK-99284-PL has cleared customs in Gdansk.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "TRK-99284-PL", "simple", "test"),
        _item("ie-te-2", "Extract the CVE identifier: 'Upgrade OpenSSL immediately to mitigate CVE-2024-5535 on edge nodes.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "CVE-2024-5535", "simple", "test"),
        _item("ie-te-3", "Extract the CEO's full name: 'During Monday's call, Helios Grid CEO Nadia Al-Mansoor confirmed the grid expansion.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "Nadia Al-Mansoor", "moderate", "test"),
        _item("ie-te-4", "Extract the error code from the log: '2026-10-02T11:04Z WARN worker=4 code=ERR_POOL_EXHAUSTED retry=3'", TaskCategory.INFORMATION_EXTRACTION, "substring", "ERR_POOL_EXHAUSTED", "simple", "test"),
        _item("ie-te-5", "Extract the discount percentage: 'Use promo code AUTUMN at checkout for 18% off annual plans.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "18%", "simple", "test"),
        _item("ie-te-6", "Extract the server hostname: 'Primary replica moved to db-eu-west-03.internal after failover.'", TaskCategory.INFORMATION_EXTRACTION, "substring", "db-eu-west-03.internal", "simple", "test"),

        # ==================== 5. STRUCTURED JSON (15) ====================
        _item("js-ct-1", 'Return only valid JSON with keys "city" (string) and "country" (string) for Lisbon, Portugal.', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "classifier_train", {"schema": {"type": "object", "required": ["city", "country"], "properties": {"city": {"type": "string"}, "country": {"type": "string"}}}, "expected_values": {"city": "Lisbon", "country": "Portugal"}}),
        _item("js-ct-2", 'Output valid JSON with keys "item" (string) and "quantity" (integer) for 4 keyboards.', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "classifier_train", {"schema": {"type": "object", "required": ["item", "quantity"], "properties": {"item": {"type": "string"}, "quantity": {"type": "integer"}}}, "expected_values": {"quantity": 4}}),
        _item("js-ct-3", 'Return a JSON object with keys "status" ("ok") and "code" (200).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "classifier_train", {"schema": {"type": "object", "required": ["status", "code"], "properties": {"status": {"type": "string"}, "code": {"type": "integer"}}}, "expected_values": {"status": "ok", "code": 200}}),
        _item("js-ct-4", 'Return valid JSON with keys "name" (string) and "in_stock" (boolean) for item "USB-C Cable" which is out of stock.', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "classifier_train", {"schema": {"type": "object", "required": ["name", "in_stock"], "properties": {"name": {"type": "string"}, "in_stock": {"type": "boolean"}}}, "expected_values": {"in_stock": False}}),
        _item("js-rt-1", 'Output only JSON with keys "planet" ("Mars") and "moons" (2).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "router_train", {"schema": {"type": "object", "required": ["planet", "moons"], "properties": {"planet": {"type": "string"}, "moons": {"type": "integer"}}}, "expected_values": {"planet": "Mars", "moons": 2}}),
        _item("js-rt-2", 'Return valid JSON containing keys "protocol" ("SSH") and "port" (22).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "router_train", {"schema": {"type": "object", "required": ["protocol", "port"], "properties": {"protocol": {"type": "string"}, "port": {"type": "integer"}}}, "expected_values": {"protocol": "SSH", "port": 22}}),
        _item("js-rt-3", 'Extract into valid JSON with keys "author" and "year": "The C Programming Language was published in 1978 by Kernighan and Ritchie."', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "router_train", {"schema": {"type": "object", "required": ["author", "year"], "properties": {"author": {"type": "string"}, "year": {"type": "integer"}}}, "expected_values": {"year": 1978}}),
        _item("js-va-1", 'Return only valid JSON with keys "currency" ("EUR") and "amount" (49.5) for "49.5 EUR".', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "validation", {"schema": {"type": "object", "required": ["currency", "amount"], "properties": {"currency": {"type": "string"}, "amount": {"type": "number"}}}, "expected_values": {"currency": "EUR", "amount": 49.5}}),
        _item("js-va-2", 'Return valid JSON with keys "language" ("Rust") and "compiled" (true).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "validation", {"schema": {"type": "object", "required": ["language", "compiled"], "properties": {"language": {"type": "string"}, "compiled": {"type": "boolean"}}}, "expected_values": {"language": "Rust", "compiled": True}}),
        _item("js-te-1", 'Return only valid JSON with keys "service" ("redis") and "default_port" (6379).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "simple", "test", {"schema": {"type": "object", "required": ["service", "default_port"], "properties": {"service": {"type": "string"}, "default_port": {"type": "integer"}}}, "expected_values": {"service": "redis", "default_port": 6379}}),
        _item("js-te-2", 'Parse into valid JSON with keys "user" (string), "active" (boolean), and "roles" (array of strings): "User mira is active with roles admin and auditor."', TaskCategory.STRUCTURED_JSON, "json_schema", None, "complex", "test", {"schema": {"type": "object", "required": ["user", "active", "roles"], "properties": {"user": {"type": "string"}, "active": {"type": "boolean"}, "roles": {"type": "array", "items": {"type": "string"}}}}, "expected_values": {"user": "mira", "active": True}}),
        _item("js-te-3", 'Return valid JSON with keys "triangle_sides" (3) and "interior_angle_sum" (180).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "test", {"schema": {"type": "object", "required": ["triangle_sides", "interior_angle_sum"], "properties": {"triangle_sides": {"type": "integer"}, "interior_angle_sum": {"type": "integer"}}}, "expected_values": {"triangle_sides": 3, "interior_angle_sum": 180}}),
        _item("js-te-4", 'Return valid JSON with keys "device" ("RTX 3060"), "vram_gb" (6), and "cuda" (true).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "test", {"schema": {"type": "object", "required": ["device", "vram_gb", "cuda"], "properties": {"device": {"type": "string"}, "vram_gb": {"type": "integer"}, "cuda": {"type": "boolean"}}}, "expected_values": {"device": "RTX 3060", "vram_gb": 6, "cuda": True}}),
        _item("js-te-5", 'Convert to valid JSON with keys "product" ("SSD"), "capacity_tb" (2), and "nvme" (true): "2 TB NVMe SSD".', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "test", {"schema": {"type": "object", "required": ["product", "capacity_tb", "nvme"], "properties": {"product": {"type": "string"}, "capacity_tb": {"type": "integer"}, "nvme": {"type": "boolean"}}}, "expected_values": {"product": "SSD", "capacity_tb": 2, "nvme": True}}),
        _item("js-te-6", 'Return valid JSON with keys "metric" ("F1"), "range_min" (0), and "range_max" (1).', TaskCategory.STRUCTURED_JSON, "json_schema", None, "moderate", "test", {"schema": {"type": "object", "required": ["metric", "range_min", "range_max"], "properties": {"metric": {"type": "string"}, "range_min": {"type": "number"}, "range_max": {"type": "number"}}}, "expected_values": {"metric": "F1", "range_min": 0, "range_max": 1}}),

        # ==================== 6. MATHEMATICAL REASONING (15) ====================
        _item("mth-ct-1", "Solve for x: 3x + 7 = 28. Reply with the final number.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 7, "simple", "classifier_train"),
        _item("mth-ct-2", "A store sells notebooks for $4 each. How much do 13 notebooks cost? Final number only.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 52, "simple", "classifier_train"),
        _item("mth-ct-3", "Calculate 15 percent of 240. Reply with the final number.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 36, "moderate", "classifier_train"),
        _item("mth-ct-4", "What is the area of a triangle with base 14 cm and height 9 cm? Final number only.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 63, "moderate", "classifier_train"),
        _item("mth-rt-1", "A train travels at 85 km/h for 3.5 hours. How many kilometers does it travel? Final number.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 297.5, "moderate", "router_train"),
        _item("mth-rt-2", "If 5 workers assemble 30 units in 2 hours, how many units do 8 workers assemble in 2 hours at the same rate? Final number.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 48, "moderate", "router_train"),
        _item("mth-rt-3", "Compute (12^2 - 44) / 5. Final number only.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 20, "moderate", "router_train"),
        _item("mth-va-1", "A jacket costs $80 before a 25% discount and then $6 sales tax is added to the discounted price. What is the final price? Final number.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 66, "complex", "validation"),
        _item("mth-va-2", "Find the sum of the first six positive integers: 1+2+3+4+5+6. Number only.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 21, "simple", "validation"),
        _item("mth-te-1", "A server processes 45 requests per second. How many requests does it process in 12 minutes? End with 'Answer: <number>'.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 32400, "moderate", "test"),
        _item("mth-te-2", "If a rectangle has perimeter 54 cm and width 11 cm, what is its area in square cm? End with 'Answer: <number>'.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 176, "complex", "test"),
        _item("mth-te-3", "A battery starts at 100%, loses 18% in the morning, and then charges by 12% of its remaining capacity? Wait—no: it loses 18 percentage points and gains 9 percentage points. What percent remains? Answer: <number>.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 91, "moderate", "test"),
        _item("mth-te-4", "Three friends split a $147 bill equally, then each adds a $5 tip. How much does each person pay in total? End with 'Answer: <number>'.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 54, "complex", "test"),
        _item("mth-te-5", "A car uses 7 liters of fuel per 100 km. How many liters are needed for a 450 km trip? End with 'Answer: <number>'.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 31.5, "moderate", "test"),
        _item("mth-te-6", "Solve the system: x + y = 25 and x - y = 9. What is x * y? End with 'Answer: <number>'.", TaskCategory.MATHEMATICAL_REASONING, "numeric", 136, "complex", "test"),

        # ==================== 7. LOGICAL REASONING (15) ====================
        _item("log-ct-1", "If all routers are network devices, and some network devices are wireless, must some routers be wireless? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "moderate", "classifier_train", {"choices": ["Yes", "No"]}),
        _item("log-ct-2", "If it rains, the sidewalk gets wet. The sidewalk is dry. Did it rain? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "simple", "classifier_train", {"choices": ["Yes", "No"]}),
        _item("log-ct-3", "Alice is taller than Bob, and Bob is taller than Carol. Who is the shortest? Name only.", TaskCategory.LOGICAL_REASONING, "exact_match", "Carol", "simple", "classifier_train"),
        _item("log-ct-4", "In a race, Maya finished ahead of Liam, and Noah finished behind Liam. Who finished first? Name only.", TaskCategory.LOGICAL_REASONING, "exact_match", "Maya", "simple", "classifier_train"),
        _item("log-rt-1", "All squares are rectangles. All rectangles have four right angles. Do all squares have four right angles? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "Yes", "simple", "router_train", {"choices": ["Yes", "No"]}),
        _item("log-rt-2", "If a build passes CI, it can be deployed. Build #42 cannot be deployed. Did Build #42 pass CI? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "moderate", "router_train", {"choices": ["Yes", "No"]}),
        _item("log-rt-3", "Three boxes are labeled Apples, Oranges, and Mixed, and ALL labels are wrong. You pick one fruit from the box labeled Mixed and get an Apple. What is actually inside the box labeled Oranges? Answer: Apples, Oranges, or Mixed.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "Mixed", "complex", "router_train", {"choices": ["Apples", "Oranges", "Mixed"]}),
        _item("log-va-1", "If P implies Q, and Q implies R, and R is false, must P be false? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "Yes", "moderate", "validation", {"choices": ["Yes", "No"]}),
        _item("log-va-2", "No reptiles are mammals. All snakes are reptiles. Can any snake be a mammal? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "simple", "validation", {"choices": ["Yes", "No"]}),
        _item("log-te-1", "Four servers S1, S2, S3, S4 are ranked by latency (lowest to highest). S2 is faster than S1. S4 is slower than S3. S1 is faster than S3. Which server has the lowest latency? Answer S1, S2, S3, or S4.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "S2", "complex", "test", {"choices": ["S1", "S2", "S3", "S4"]}),
        _item("log-te-2", "If every node in Cluster A is encrypted, and Node X is not encrypted, can Node X belong to Cluster A? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "moderate", "test", {"choices": ["Yes", "No"]}),
        _item("log-te-3", "On an island, Knights always tell the truth and Knaves always lie. Person A says: 'Both B and I are Knaves.' What is B? Answer Knight or Knave.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "Knight", "complex", "test", {"choices": ["Knight", "Knave"]}),
        _item("log-te-4", "If a cache hit occurs, latency is under 10 ms. Latency was 8 ms. Does this prove a cache hit occurred? Answer Yes or No.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "No", "complex", "test", {"choices": ["Yes", "No"]}),
        _item("log-te-5", "Five tasks A, B, C, D, E run sequentially. B runs before A. D runs after C. A runs before C. E runs first. Which task runs last? Answer A, B, C, D, or E.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "D", "complex", "test", {"choices": ["A", "B", "C", "D", "E"]}),
        _item("log-te-6", "Exactly one of three switches controls a lamp. Switch 1 says 'Not me'. Switch 2 says 'Switch 3 controls it'. Switch 3 says 'Switch 2 is lying'. If exactly one statement is true, which switch controls the lamp? Answer 1, 2, or 3.", TaskCategory.LOGICAL_REASONING, "multiple_choice", "1", "complex", "test", {"choices": ["1", "2", "3"]}),

        # ==================== 8. CODE-RELATED TASKS (15) ====================
        _item("cod-ct-1", "Write a Python function `square(n)` that returns `n * n`.", TaskCategory.CODE_GENERATION, "regex", None, "simple", "classifier_train", {"pattern": r"def\s+square\s*\(\s*n\s*\)\s*:.*return\s+n\s*\*\s*n"}),
        _item("cod-ct-2", "Explain what this Python code does: `[x for x in nums if x % 2 == 0]`", TaskCategory.CODE_EXPLANATION, "regex", None, "simple", "classifier_train", {"pattern": r"(even|divisible\s+by\s+2|filter)"}),
        _item("cod-ct-3", "Write an SQL query to select all columns from table `users` where `active = 1`.", TaskCategory.CODE_GENERATION, "regex", None, "simple", "classifier_train", {"pattern": r"select\s+\*\s+from\s+users\s+where\s+active\s*=\s*1"}),
        _item("cod-ct-4", "What is the worst-case Big-O time complexity of binary search on a sorted array of size n?", TaskCategory.CODE_EXPLANATION, "regex", None, "simple", "classifier_train", {"pattern": r"O\(\s*log\s*n\s*\)"}),
        _item("cod-rt-1", "Write a Python function `is_palindrome(s)` that returns True if string `s` equals its reverse.", TaskCategory.CODE_GENERATION, "regex", None, "simple", "router_train", {"pattern": r"def\s+is_palindrome\s*\(.*\)\s*:.*\[::-1\]"}),
        _item("cod-rt-2", "Explain the bug in this Python snippet: `def add_item(x, items=[]): items.append(x); return items`", TaskCategory.CODE_EXPLANATION, "regex", None, "moderate", "router_train", {"pattern": r"(mutable|default|shared|persist)"}),
        _item("cod-rt-3", "Write a Python function `clamp(val, lo, hi)` that bounds `val` between `lo` and `hi`.", TaskCategory.CODE_GENERATION, "regex", None, "moderate", "router_train", {"pattern": r"def\s+clamp\s*\(.*\)\s*:.*(min|max|<|>)"}),
        _item("cod-va-1", "What does the following Python code print? `a = [1, 2, 3]; print(sum(a[1:]))` Answer with the integer only.", TaskCategory.CODE_EXPLANATION, "numeric", 5, "simple", "validation"),
        _item("cod-va-2", "Write a Python function `factorial(n)` using recursion or a loop.", TaskCategory.CODE_GENERATION, "regex", None, "moderate", "validation", {"pattern": r"def\s+factorial\s*\(\s*n\s*\)\s*:"}),
        _item("cod-te-1", "Write a Python function `dedupe_preserve_order(items)` that removes duplicates while preserving first-seen order.", TaskCategory.CODE_GENERATION, "regex", None, "complex", "test", {"pattern": r"def\s+dedupe_preserve_order\s*\(.*\)\s*:.*(seen|dict\.fromkeys|set)"}),
        _item("cod-te-2", "What is the exact output of this Python code? `nums = [2, 4, 6]; print([n // 2 for n in nums if n > 2])`", TaskCategory.CODE_EXPLANATION, "substring", "[2, 3]", "moderate", "test"),
        _item("cod-te-3", "Write a Python function `fibonacci(n)` that returns the n-th Fibonacci number (with fibonacci(0)=0, fibonacci(1)=1).", TaskCategory.CODE_GENERATION, "regex", None, "moderate", "test", {"pattern": r"def\s+fibonacci\s*\(\s*n\s*\)\s*:.*return"}),
        _item("cod-te-4", "What is the average-case time complexity of looking up a key in a Python `dict`? Answer in Big-O notation.", TaskCategory.CODE_EXPLANATION, "regex", None, "simple", "test", {"pattern": r"O\(\s*1\s*\)"}),
        _item("cod-te-5", "Write an SQL query returning `department` and `COUNT(*)` from `employees` grouped by `department`.", TaskCategory.CODE_GENERATION, "regex", None, "moderate", "test", {"pattern": r"select\s+department\s*,\s*count\(\*\)\s+from\s+employees\s+group\s+by\s+department"}),
        _item("cod-te-6", "Explain why `==` and `is` behave differently in Python for two separate `[1, 2]` lists.", TaskCategory.CODE_EXPLANATION, "regex", None, "moderate", "test", {"pattern": r"(equality|value).*(identity|memory|object)"}),
    ]
    return items


def get_split(split_name: str) -> list[BenchmarkItem]:
    """Return all BenchmarkItems belonging to a specific split."""
    return [item for item in get_benchmark_dataset() if item.split == split_name]
