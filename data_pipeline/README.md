# Data Pipeline Module

**SEC EDGAR 10-K Filing Acquisition and Processing**

This module handles downloading, extracting, and cleaning SEC 10-K filings for all S&P 500 companies.

---

## 📋 Overview

The data pipeline consists of three stages:

```
Download (SEC EDGAR) → Extract (Item 1A) → Clean (Text Processing)
```

| Stage | Input | Output | Time |
|-------|-------|--------|------|
| Download | Ticker list | Raw HTML filings | ~1.5 hours |
| Extract | HTML files | Item 1A text | ~5 minutes |
| Clean | Raw text | Clean paragraphs | ~5 minutes |

---

## 🚀 Quick Start

### Run Complete Pipeline

```bash
python scripts/run_data_pipeline.py
```

### Run Individual Stages

```bash
# Download only
python scripts/run_data_pipeline.py --stage download

# Extract only (requires downloaded files)
python scripts/run_data_pipeline.py --stage extract

# Clean only (requires extracted files)
python scripts/run_data_pipeline.py --stage clean
```

### Check Progress

```bash
python scripts/run_data_pipeline.py --stats
```

### Process Specific Tickers

```bash
python scripts/run_data_pipeline.py --tickers AAPL MSFT GOOGL AMZN
```

---

## 📁 Output Structure

```
data/
├── raw/{TICKER}/{YEAR}/
│   └── 10k_raw.html          # Original SEC filing
│
├── processed/{TICKER}/{YEAR}/
│   ├── item_1a.txt           # Extracted Item 1A text
│   └── metadata.json         # Filing metadata
│
├── cleaned/{TICKER}/{YEAR}/
│   ├── cleaned.txt           # Cleaned, ready for chunking
│   └── cleaning_report.json  # Cleaning statistics
│
└── progress/
    ├── download_progress.json
    ├── extraction_progress.json
    └── cleaning_progress.json
```

---

## 📦 Module Components

### `sec_downloader.py`

Downloads 10-K filings from SEC EDGAR.

**Key Functions:**

```python
from data_pipeline.sec_downloader import (
    build_cik_registry,    # Build ticker→CIK mapping
    get_cik,               # Get CIK for a ticker
    get_latest_10k,        # Find latest 10-K filing
    download_10k,          # Download filing content
    download_batch,        # Batch download
)

# Example: Download single ticker
from data_pipeline.sec_downloader import download_single
from data_pipeline.utils import ProgressTracker

progress = ProgressTracker("download")
result = download_single("AAPL", progress)
print(result)  # {'success': True, 'ticker': 'AAPL', 'path': '...', 'year': 2024}
```

**Rate Limiting:**
- SEC EDGAR limits to 10 requests/second
- The module automatically handles rate limiting
- Progress is saved periodically for resume capability

### `item_extractor.py`

Extracts Item 1A (Risk Factors) from HTML filings.

**Extraction Strategies:**
1. **Anchor-based**: Uses HTML IDs and anchors to find Item 1A boundaries
2. **Regex-based**: Pattern matching for "Item 1A" headers

```python
from data_pipeline.item_extractor import extract_item_1a

html_content = open("10k_raw.html").read()
text, strategy = extract_item_1a(html_content)

print(f"Extracted {len(text)} chars using {strategy} strategy")
```

### `text_cleaner.py`

Deep cleaning of extracted text.

**Cleaning Steps:**
1. Remove residual HTML tags
2. Normalize Unicode characters
3. Handle/remove tables
4. Remove legal boilerplate
5. Normalize section headers
6. Process and filter paragraphs
7. Deduplicate near-identical paragraphs

```python
from data_pipeline.text_cleaner import clean_document

text = open("item_1a.txt").read()
cleaned, report = clean_document(text, "AAPL")

print(f"Reduced from {report['original_chars']} to {report['cleaned_chars']} chars")
print(f"Reduction: {report['reduction_ratio']:.1%}")
```

### `pipeline.py`

Main orchestration module.

```python
from data_pipeline import (
    run_full_pipeline,      # Run all stages
    run_download_stage,     # Download only
    run_extraction_stage,   # Extract only
    run_cleaning_stage,     # Clean only
    get_pipeline_stats,     # Get statistics
    validate_data,          # Validate output
)

# Run full pipeline
result = run_full_pipeline()
print(f"Downloaded: {result['download']['complete']}")
print(f"Extracted: {result['extraction']['complete']}")
print(f"Cleaned: {result['cleaning']['complete']}")
```

### `utils.py`

Utility functions and progress tracking.

```python
from data_pipeline.utils import (
    ProgressTracker,        # Track and resume progress
    get_cleaned_tickers,    # Get list of cleaned tickers
    get_cleaned_text,       # Get cleaned text for a ticker
    get_rate_limiter,       # SEC rate limiter
)

# Get all processed tickers
tickers = get_cleaned_tickers()
print(f"Available: {len(tickers)} tickers")

# Get text for a ticker
text = get_cleaned_text("AAPL")
print(f"AAPL: {len(text)} characters")
```

---

## ⚙️ Configuration

Configuration is in `config/data_config.py`:

```python
# SEC EDGAR settings
SEC_BASE_URL = "https://www.sec.gov"
SEC_HEADERS = {
    "User-Agent": "Your Name your@email.com",  # Required by SEC
}

# Extraction settings
MIN_ITEM_1A_LENGTH = 1000   # Minimum valid extraction
MAX_ITEM_1A_LENGTH = 500000 # Maximum to prevent runaway

# Cleaning settings
CLEANING_CONFIG = {
    "table_strategy": "summarize",  # "keep", "remove", "summarize"
    "remove_legal_boilerplate": True,
    "normalize_headers": True,
    "deduplicate_paragraphs": True,
    "min_paragraph_length": 50,
    "max_paragraph_length": 5000,
}
```

---

## 📊 Progress Tracking

The pipeline saves progress after each ticker, allowing resume:

```python
from data_pipeline.utils import ProgressTracker

# Check download progress
progress = ProgressTracker("download")
print(progress.get_summary())
# {'complete': 450, 'failed': 15, 'pending': 38}

# Get completed tickers
completed = progress.get_complete_tickers()

# Get failed tickers with errors
failed = progress.get_failed()
for ticker, error in failed.items():
    print(f"{ticker}: {error}")
```

---

## 🔍 Validation

Validate processed data:

```bash
python scripts/run_data_pipeline.py --validate
```

Or programmatically:

```python
from data_pipeline import validate_data

result = validate_data()
print(f"Valid: {result['valid']}")
print(f"Checked: {result['checked_tickers']} tickers")

if result['issues']:
    for issue in result['issues']:
        print(f"  - {issue}")
```

---

## 📝 S&P 500 Tickers

The module includes all S&P 500 tickers organized by sector in `config/base_config.py`:

```python
from config.base_config import (
    SP500_TICKERS,          # Dict by sector
    SP500_TICKER_LIST,      # Flat list (503 tickers)
    get_sector,             # Get sector for ticker
    get_sector_tickers,     # Get tickers in sector
)

# Get technology tickers
tech_tickers = get_sector_tickers("technology")
print(f"Technology: {len(tech_tickers)} tickers")

# Get sector for a ticker
sector = get_sector("AAPL")
print(f"AAPL is in: {sector}")
```

---

## ⚠️ Troubleshooting

### SEC Rate Limiting
If downloads fail with 429 errors, the rate limiter will automatically wait. You can also add delays in `config/data_config.py`:

```python
SEC_RATE_LIMIT_DELAY = 0.15  # 150ms between requests
```

### Missing CIK
Some tickers may not be found in SEC database:
- Class shares (e.g., GOOGL vs GOOG)
- Recently IPO'd companies
- Name changes

### Small Extractions
If extraction produces very short text (<1000 chars):
- Check if filing uses non-standard HTML structure
- Manually inspect the raw file
- The extraction logs the strategy used

### Encoding Issues
The cleaner handles most encoding issues using `ftfy`. If problems persist:
- Check the raw file encoding
- Install optional ftfy: `pip install ftfy`

