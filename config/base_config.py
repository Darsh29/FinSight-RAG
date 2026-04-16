import os, logging
from pathlib import Path
from dotenv import load_dotenv

load_dotenv()

BASE_DIR = Path(__file__).parent.parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"
LOGS_DIR = BASE_DIR / "logs"

RAW_DATA_DIR = DATA_DIR / "raw"
PROCESSED_DATA_DIR = DATA_DIR / "processed"
CLEANED_DATA_DIR = DATA_DIR / "cleaned"
CHUNKS_DIR = DATA_DIR / "chunks"
EMBEDDINGS_DIR = DATA_DIR / "embeddings"
CACHE_DIR = DATA_DIR / "cache"
PROGRESS_DIR = DATA_DIR / "progress"

CHUNKING_RESULTS_DIR = RESULTS_DIR / "chunking"
EMBEDDING_RESULTS_DIR = RESULTS_DIR / "embedding"
RETRIEVAL_RESULTS_DIR = RESULTS_DIR / "retrieval"
RAG_RESULTS_DIR = RESULTS_DIR / "rag"
REPORTS_DIR = RESULTS_DIR / "reports"

ALL_DIRS = [
    RAW_DATA_DIR, PROCESSED_DATA_DIR, CLEANED_DATA_DIR, CHUNKS_DIR,
    EMBEDDINGS_DIR, CACHE_DIR, PROGRESS_DIR, LOGS_DIR,
    CHUNKING_RESULTS_DIR, EMBEDDING_RESULTS_DIR, RETRIEVAL_RESULTS_DIR,
    RAG_RESULTS_DIR, REPORTS_DIR,
    CHUNKS_DIR / "fixed", CHUNKS_DIR / "semantic", CHUNKS_DIR / "recursive",
    CHUNKS_DIR / "hybrid", CHUNKS_DIR / "late",
]

for dir_path in ALL_DIRS:
    dir_path.mkdir(parents=True, exist_ok=True)

def setup_logging(module_name: str = "finsight", level: int = logging.INFO):
    """Configure logging for a module."""
    from datetime import datetime
    log_file = LOGS_DIR / f"{module_name}_{datetime.now().strftime('%Y%m%d_%H%M%S')}.log"
    formatter = logging.Formatter("%(asctime)s - %(name)s - %(levelname)s - %(message)s", datefmt="%Y-%m-%d %H:%M:%S")
    file_handler = logging.FileHandler(log_file, encoding="utf-8")
    file_handler.setLevel(logging.DEBUG)
    file_handler.setFormatter(formatter)
    console_handler = logging.StreamHandler()
    console_handler.setLevel(level)
    console_handler.setFormatter(formatter)
    logger = logging.getLogger(module_name)
    logger.setLevel(logging.DEBUG)
    logger.handlers = []
    logger.addHandler(file_handler)
    logger.addHandler(console_handler)
    return logger

SP500_TICKERS = {
    "technology": [
        "AAPL", "MSFT", "NVDA", "AVGO", "ORCL", "CRM", "CSCO", "AMD", "ACN", "ADBE",
        "IBM", "TXN", "QCOM", "INTU", "AMAT", "NOW", "PANW", "MU", "LRCX", "ADI",
        "KLAC", "SNPS", "CDNS", "CRWD", "FTNT", "APH", "MSI", "MCHP", "ROP", "NXPI",
        "ADSK", "TEL", "ON", "MPWR", "HPQ", "HPE", "CTSH", "IT", "GLW", "ANSS",
        "KEYS", "CDW", "TYL", "FSLR", "ZBRA", "TDY", "STX", "WDC", "NTAP", "PTC",
        "TRMB", "GEN", "SWKS", "AKAM", "JNPR", "EPAM", "QRVO", "FFIV", "ENPH",
    ],
    "financials": [
        "JPM", "V", "MA", "BAC", "WFC", "GS", "MS", "SPGI", "BLK", "AXP",
        "SCHW", "C", "PGR", "CB", "MMC", "BX", "ICE", "CME", "AON", "USB",
        "MCO", "PNC", "AJG", "TFC", "MET", "AIG", "AFL", "TRV", "ALL", "PRU",
        "MSCI", "AMP", "COF", "DFS", "FIS", "BK", "FITB", "STT", "MTB", "NDAQ",
        "HBAN", "RJF", "CINF", "RF", "WRB", "KEY", "TROW", "NTRS", "CFG", "BRO",
        "EG", "FDS", "CBOE", "SYF", "L", "WTW", "HIG", "ACGL", "IVZ", "JKHY",
        "RE", "GL", "AIZ", "BEN", "MKTX", "ZION", "CMA",
    ],
    "healthcare": [
        "UNH", "LLY", "JNJ", "MRK", "ABBV", "TMO", "PFE", "ABT", "DHR", "AMGN",
        "BMY", "ISRG", "MDT", "VRTX", "SYK", "GILD", "REGN", "BSX", "ELV", "CI",
        "CVS", "HCA", "MCK", "ZTS", "BDX", "EW", "HUM", "A", "IQV", "COR",
        "IDXX", "CAH", "GEHC", "RMD", "MTD", "DXCM", "WST", "ZBH", "BAX", "ALGN",
        "STE", "HOLX", "COO", "MOH", "PODD", "RVTY", "VTRS", "CRL", "TECH", "INCY",
        "LH", "DGX", "HSIC", "UHS", "DVA", "CNC", "MRNA", "BIIB", "ILMN", "TFX",
        "XRAY", "OGN",
    ],
    "consumer_discretionary": [
        "AMZN", "TSLA", "HD", "MCD", "NKE", "LOW", "BKNG", "SBUX", "TJX", "CMG",
        "ORLY", "MAR", "AZO", "ROST", "DHI", "GM", "HLT", "F", "LEN", "YUM",
        "DECK", "TSCO", "ULTA", "PHM", "RCL", "DRI", "NVR", "EXPE", "GPC", "APTV",
        "LVS", "CCL", "BBY", "EBAY", "POOL", "GRMN", "DPZ", "WYNN", "MGM", "KMX",
        "LULU", "BWA", "LKQ", "TPR", "CZR", "HAS", "WHR", "NWL", "MHK", "RL",
        "PVH", "VFC", "NCLH", "ETSY",
    ],
    "communication_services": [
        "GOOGL", "GOOG", "META", "NFLX", "DIS", "CMCSA", "VZ", "T", "TMUS", "CHTR",
        "EA", "WBD", "TTWO", "OMC", "LYV", "IPG", "MTCH", "NWSA", "NWS", "FOXA",
        "FOX",
    ],
    "industrials": [
        "CAT", "GE", "RTX", "HON", "UNP", "BA", "UPS", "DE", "LMT", "ADP",
        "ETN", "GD", "ITW", "NOC", "WM", "FDX", "CSX", "NSC", "EMR", "PH",
        "JCI", "CTAS", "TT", "PCAR", "CARR", "GWW", "CMI", "AME", "VRSK", "RSG",
        "CPRT", "ODFL", "FAST", "PWR", "OTIS", "IR", "ROK", "XYL", "LHX", "PAYX",
        "HUBB", "EFX", "DOV", "WAB", "IEX", "GPN", "FTV", "HWM", "EXPD", "BR",
        "J", "NDSN", "LDOS", "TXT", "BLDR", "SNA", "PNR", "JBHT", "CHRW", "SWK",
        "ALLE", "MAS", "GNRC", "AOS", "PAYC", "DAY", "RHI", "HII", "AXON",
    ],
    "consumer_staples": [
        "PG", "KO", "PEP", "COST", "WMT", "PM", "MO", "MDLZ", "CL", "TGT",
        "ADM", "KMB", "STZ", "GIS", "SYY", "HSY", "KHC", "MNST", "KDP", "KR",
        "EL", "CHD", "K", "CLX", "MKC", "CAG", "TSN", "SJM", "HRL", "LW",
        "TAP", "BG", "CPB", "WBA", "DG", "DLTR",
    ],
    "energy": [
        "XOM", "CVX", "COP", "SLB", "EOG", "MPC", "PSX", "VLO", "OXY", "WMB",
        "HES", "KMI", "DVN", "HAL", "BKR", "FANG", "OKE", "TRGP", "CTRA", "MRO",
        "EQT", "APA",
    ],
    "utilities": [
        "NEE", "SO", "DUK", "CEG", "SRE", "AEP", "D", "PCG", "EXC", "XEL",
        "ED", "EIX", "WEC", "AWK", "DTE", "ETR", "PPL", "ES", "FE", "AEE",
        "CMS", "ATO", "CNP", "NI", "EVRG", "LNT", "PNW", "NRG",
    ],
    "real_estate": [
        "PLD", "AMT", "EQIX", "WELL", "SPG", "PSA", "DLR", "O", "CCI", "VICI",
        "SBAC", "AVB", "EQR", "WY", "ARE", "EXR", "CBRE", "MAA", "VTR", "IRM",
        "INVH", "SUI", "ESS", "HST", "KIM", "REG", "CPT", "UDR", "BXP", "DOC",
    ],
    "materials": [
        "LIN", "APD", "SHW", "FCX", "ECL", "NEM", "NUE", "CTVA", "DOW", "DD",
        "VMC", "MLM", "PPG", "STLD", "IFF", "ALB", "BALL", "CF", "PKG", "IP",
        "FMC", "MOS", "CE", "EMN", "AVY", "AMCR", "SEE", "WRK",
    ],
}

def get_all_tickers() -> list:
    """Return flat list of all tickers."""
    all_tickers = []
    for tickers in SP500_TICKERS.values():
        all_tickers.extend(tickers)
    return list(set(all_tickers))

def get_sector(ticker: str) -> str:
    """Get sector for a ticker."""
    ticker = ticker.upper().strip()
    for sector, tickers in SP500_TICKERS.items():
        if ticker in tickers:
            return sector
    return "unknown"

def get_sector_tickers(sector: str) -> list:
    """Get all tickers for a sector."""
    return SP500_TICKERS.get(sector.lower(), [])

def get_sector_stats() -> dict:
    """Get ticker count by sector."""
    return {sector: len(tickers) for sector, tickers in SP500_TICKERS.items()}

SP500_TICKER_LIST = get_all_tickers()
TOTAL_TICKERS = len(SP500_TICKER_LIST)

HF_TOKEN = os.getenv("HF_TOKEN", "")
HF_TOKEN_AVAILABLE = bool(HF_TOKEN)

RANDOM_SEED = 42
