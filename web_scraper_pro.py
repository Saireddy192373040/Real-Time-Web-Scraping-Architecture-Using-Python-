"""
╔══════════════════════════════════════════════════════════════════════════════╗
║          REAL-TIME WEB SCRAPING PIPELINE  —  Production Grade               ║
║          Domain: Data Science  |  Python 3.10+                              ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Stack  : requests · BeautifulSoup4 · lxml · pandas                         ║
║  Target : books.toscrape.com  (public scraping sandbox)                     ║
║  Output : books_dataset.csv  (title, price, rating, availability, url)      ║
╠══════════════════════════════════════════════════════════════════════════════╣
║  Pipeline:  Fetch → Parse → Extract → Validate → Clean → Export             ║
╚══════════════════════════════════════════════════════════════════════════════╝

INSTALL DEPENDENCIES (once):
    pip install requests beautifulsoup4 lxml pandas

RUN:
    python web_scraper_pro.py

CONFIGURATION  (edit the CONFIG block ~line 60 before running):
    BASE_URL   — root catalogue URL
    START_URL  — first page to scrape
    MAX_PAGES  — how many pages to collect (site has 50 total)
    DELAY_SEC  — polite crawl delay between requests
    OUTPUT_CSV — path for the final dataset

CUSTOMISATION:
    To scrape a different site, update the CSS selectors in
    BookParser._extract_book() to match the target site's HTML structure.
    Use your browser's DevTools (F12 → Inspector) to identify the correct
    class names, tag names, and attribute names.
"""

from __future__ import annotations

import csv
import logging
import os
import re
import sys
import time
from dataclasses import dataclass, fields
from datetime import datetime
from typing import Iterator, Optional

# ── Third-party imports ────────────────────────────────────────────────────────
try:
    import requests
    from bs4 import BeautifulSoup
    import pandas as pd
except ImportError as e:
    sys.exit(
        f"\n[ERROR] Missing dependency: {e}\n"
        "Run:  pip install requests beautifulsoup4 lxml pandas\n"
    )

# ══════════════════════════════════════════════════════════════════════════════
#  CONFIGURATION  — edit these values before running
# ══════════════════════════════════════════════════════════════════════════════

CONFIG = {
    "BASE_URL"   : "https://books.toscrape.com/catalogue/",
    "START_URL"  : "https://books.toscrape.com/catalogue/page-1.html",
    "MAX_PAGES"  : 10,           # pages to scrape  (50 available on the site)
    "DELAY_SEC"  : 1.2,          # seconds between requests — be polite!
    "TIMEOUT_SEC": 15,           # request timeout
    "MAX_RETRIES": 3,            # retry attempts on transient failures
    "RETRY_DELAY": 2.5,          # seconds between retries
    "OUTPUT_CSV" : "books_dataset.csv",
    "LOG_LEVEL"  : logging.INFO,
}

# ══════════════════════════════════════════════════════════════════════════════
#  LOGGING
# ══════════════════════════════════════════════════════════════════════════════

logging.basicConfig(
    level=CONFIG["LOG_LEVEL"],
    format="%(asctime)s  %(levelname)-8s  %(message)s",
    datefmt="%H:%M:%S",
    handlers=[
        logging.StreamHandler(sys.stdout),
        logging.FileHandler("scraper.log", encoding="utf-8"),
    ],
)
log = logging.getLogger("scraper")

# ══════════════════════════════════════════════════════════════════════════════
#  DATA MODEL
# ══════════════════════════════════════════════════════════════════════════════

@dataclass
class Book:
    """
    Represents one scraped book record.

    All fields default to None so that parsing errors for individual
    fields don't prevent the rest of the record from being stored.
    """
    title        : Optional[str]   = None
    price_gbp    : Optional[float] = None
    rating       : Optional[int]   = None   # 1–5 stars
    availability : Optional[str]   = None   # "In stock" / "Out of stock"
    genre        : Optional[str]   = None   # category from breadcrumb
    url          : Optional[str]   = None   # full absolute product URL
    scraped_at   : Optional[str]   = None   # ISO timestamp

    def to_dict(self) -> dict:
        return {f.name: getattr(self, f.name) for f in fields(self)}

    @property
    def is_valid(self) -> bool:
        """A record is valid if it has at least a title and a price."""
        return self.title is not None and self.price_gbp is not None


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 1 — HTTP REQUEST ENGINE  (fetcher)
# ══════════════════════════════════════════════════════════════════════════════

class HTTPFetcher:
    """
    Handles all HTTP communication with the target server.

    Features
    --------
    - Realistic browser-like headers to avoid trivial bot-blocking.
    - Status-code validation via raise_for_status() before returning HTML.
    - Automatic retry with exponential-ish backoff on 5xx / network errors.
    - Session reuse: a single requests.Session keeps the TCP connection alive
      across pages, reducing connection overhead.
    """

    # Mimic a real Chrome browser so the server doesn't block bot traffic
    HEADERS = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/124.0.0.0 Safari/537.36"
        ),
        "Accept"          : "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language" : "en-GB,en;q=0.9",
        "Accept-Encoding" : "gzip, deflate, br",
        "Connection"      : "keep-alive",
        "Cache-Control"   : "no-cache",
    }

    def __init__(self, timeout: int, max_retries: int, retry_delay: float) -> None:
        self.timeout     = timeout
        self.max_retries = max_retries
        self.retry_delay = retry_delay

        # Session reuses the TCP connection — much faster than a new connection per page
        self.session = requests.Session()
        self.session.headers.update(self.HEADERS)

        # Track basic stats for the final report
        self.total_requests  = 0
        self.failed_requests = 0

    # ── public ────────────────────────────────────────────────────────────────

    def get(self, url: str) -> Optional[str]:
        """
        Fetch the HTML content at `url`.

        Returns the raw HTML string on success, or None after all retries
        are exhausted — so the caller can skip the page without crashing.
        """
        for attempt in range(1, self.max_retries + 1):
            try:
                log.debug("  GET  %s  (attempt %d/%d)", url, attempt, self.max_retries)
                self.total_requests += 1

                response = self.session.get(url, timeout=self.timeout)

                # ── Status-code check ────────────────────────────────────────
                # Converts 4xx / 5xx HTTP codes to Python exceptions.
                # Without this, a 404 page would be silently parsed as data.
                response.raise_for_status()

                log.debug("  HTTP %d — %.1f KB", response.status_code,
                          len(response.content) / 1024)
                return response.text

            except requests.HTTPError as exc:
                status = exc.response.status_code if exc.response is not None else "?"
                # 4xx = bad URL or access denied — retrying won't help
                if isinstance(status, int) and status < 500:
                    log.error("  Client error %s — skipping: %s", status, url)
                    self.failed_requests += 1
                    return None
                # 5xx = server error — worth retrying after a pause
                log.warning("  Server error %s on attempt %d", status, attempt)

            except requests.Timeout:
                log.warning("  Timeout on attempt %d (limit: %ds)", attempt, self.timeout)

            except requests.ConnectionError as exc:
                log.warning("  Connection error on attempt %d: %s", attempt, exc)

            except requests.RequestException as exc:
                log.warning("  Request error on attempt %d: %s", attempt, exc)

            # Exponential backoff before the next retry
            if attempt < self.max_retries:
                wait = self.retry_delay * attempt
                log.info("  Retrying in %.1fs ...", wait)
                time.sleep(wait)

        log.error("  All %d attempts failed — skipping: %s", self.max_retries, url)
        self.failed_requests += 1
        return None

    def close(self) -> None:
        """Release the underlying TCP connection pool."""
        self.session.close()


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 2 — HTML PARSING & DATA TARGETING  (parser)
# ══════════════════════════════════════════════════════════════════════════════

class BookParser:
    """
    Transforms raw HTML into a list of Book dataclass instances.

    CSS selector reference (books.toscrape.com):
      - Book cards  : article.product_pod
      - Title       : h3 > a[title]          (full title in the 'title' attr)
      - Price       : p.price_color           (text contains "£12.99")
      - Rating      : p.star-rating           (class includes e.g. "Three")
      - Availability: p.availability          (text "In stock" / "Out of stock")
      - Genre       : ul.breadcrumb > li:nth-child(3) > a
      - Next page   : li.next > a[href]
    """

    # Maps the word-based star-rating class to an integer
    _RATING_WORDS: dict[str, int] = {
        "one": 1, "two": 2, "three": 3, "four": 4, "five": 5,
    }

    def __init__(self, base_url: str) -> None:
        self.base_url = base_url   # needed to build absolute product URLs

    # ── public ────────────────────────────────────────────────────────────────

    def parse_page(self, html: str) -> tuple[list[Book], Optional[str]]:
        """
        Parse one catalogue page of HTML.

        Returns
        -------
        (books, next_page_relative_url)
            books                 — list of Book records found on this page
            next_page_relative_url — relative URL of the next page, or None
        """
        soup = BeautifulSoup(html, "lxml")
        articles = soup.select("article.product_pod")
        log.debug("  Found %d product articles.", len(articles))

        genre = self._extract_genre(soup)

        books: list[Book] = []
        for article in articles:
            book = self._extract_book(article, genre)
            if book and book.is_valid:
                books.append(book)
            elif book:
                log.debug("  Discarding invalid record (missing title/price): %s", book)

        next_url = self._extract_next_page(soup)
        return books, next_url

    # ── private field extractors ──────────────────────────────────────────────

    def _extract_book(self, article: BeautifulSoup, genre: Optional[str]) -> Optional[Book]:
        """
        Extract all fields from one <article class="product_pod"> element.

        Every field is extracted in its own try/except block.
        If the HTML structure changes for one field, we still capture
        the others instead of losing the whole record.
        """
        book = Book(genre=genre, scraped_at=datetime.utcnow().isoformat())

        # ── Title ──────────────────────────────────────────────────────────────
        # The visible text is often truncated; the 'title' HTML attribute
        # always holds the complete title.
        try:
            anchor = article.select_one("h3 a")
            book.title = anchor["title"].strip() if anchor else None
        except Exception as exc:
            log.debug("  title extraction failed: %s", exc)

        # ── Price ──────────────────────────────────────────────────────────────
        # Looks like "£12.99" in the DOM — strip the £ and cast to float.
        try:
            price_tag = article.select_one("p.price_color")
            raw = price_tag.get_text(strip=True) if price_tag else ""
            book.price_gbp = self._parse_price(raw)
        except Exception as exc:
            log.debug("  price extraction failed: %s", exc)

        # ── Star rating ────────────────────────────────────────────────────────
        # The star rating is encoded as a CSS class, e.g.:
        #   <p class="star-rating Three">
        # We grab the second class token and map it to an integer.
        try:
            rating_tag = article.select_one("p.star-rating")
            if rating_tag:
                classes = rating_tag.get("class", [])
                word = (classes[1] if len(classes) > 1 else "").lower()
                book.rating = self._RATING_WORDS.get(word)
        except Exception as exc:
            log.debug("  rating extraction failed: %s", exc)

        # ── Availability ───────────────────────────────────────────────────────
        try:
            avail_tag = article.select_one("p.availability")
            if avail_tag:
                # Normalise: remove excess whitespace and newlines
                book.availability = " ".join(avail_tag.get_text().split())
        except Exception as exc:
            log.debug("  availability extraction failed: %s", exc)

        # ── Product URL ────────────────────────────────────────────────────────
        # The href in the catalogue is relative; we make it absolute here.
        try:
            anchor = article.select_one("h3 a")
            if anchor and anchor.get("href"):
                relative = anchor["href"].lstrip("../")
                book.url = self.base_url + relative
        except Exception as exc:
            log.debug("  url extraction failed: %s", exc)

        return book

    def _extract_genre(self, soup: BeautifulSoup) -> Optional[str]:
        """
        Extract the genre/category from the breadcrumb navigation.
        The breadcrumb looks like: Home > Books > Mystery > ...
        We want the third item ("Mystery").
        """
        try:
            crumbs = soup.select("ul.breadcrumb li")
            # Index 2 = third breadcrumb = genre (0=Home, 1=Books, 2=Genre)
            if len(crumbs) >= 3:
                return crumbs[2].get_text(strip=True)
        except Exception:
            pass
        return None

    def _extract_next_page(self, soup: BeautifulSoup) -> Optional[str]:
        """Return the relative href of the 'next' button, or None on the last page."""
        try:
            next_li = soup.select_one("li.next a")
            return next_li["href"] if next_li else None
        except Exception:
            return None

    @staticmethod
    def _parse_price(raw: str) -> Optional[float]:
        """
        Convert a price string like '£12.99' or 'Â£53.74' to a float.

        The site occasionally has encoding artefacts (Â£) — the regex
        approach strips every non-numeric character except the decimal
        point, making it robust to encoding quirks.
        """
        numeric = re.sub(r"[^\d.]", "", raw)
        if not numeric:
            return None
        try:
            return float(numeric)
        except ValueError:
            return None


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 3 — DATA VALIDATION, CLEANING & EXPORT  (storage)
# ══════════════════════════════════════════════════════════════════════════════

class DataStore:
    """
    Accumulates scraped records in memory, then writes a cleaned CSV.

    Cleaning steps applied before export:
      1. Convert raw list of Book objects to a Pandas DataFrame.
      2. Enforce column order and target dtypes.
      3. Drop fully-duplicate rows (same title + price).
      4. Trim leading/trailing whitespace from string columns.
      5. Normalise availability text to "In stock" / "Out of stock" / NaN.
      6. Log a per-column NaN audit so data quality is visible.
      7. Export to UTF-8 CSV with no index column.
    """

    # Target dtypes for the final DataFrame
    _DTYPE_MAP: dict[str, str] = {
        "title"       : "string",
        "price_gbp"   : "float64",
        "rating"      : "Int64",    # capital I = nullable integer (pandas extension)
        "availability": "string",
        "genre"       : "string",
        "url"         : "string",
        "scraped_at"  : "string",
    }

    def __init__(self) -> None:
        self._records: list[dict] = []

    # ── public ────────────────────────────────────────────────────────────────

    def add(self, books: list[Book]) -> None:
        """Append a batch of Book objects to the in-memory store."""
        self._records.extend(b.to_dict() for b in books)

    @property
    def count(self) -> int:
        return len(self._records)

    def save(self, path: str) -> Optional[str]:
        """
        Validate, clean, and export the accumulated records to a CSV file.

        Returns the absolute path of the written file, or None on failure.
        """
        if not self._records:
            log.warning("No records to save.")
            return None

        log.info("── Data cleaning & export ──────────────────────────────")

        # 1. Build raw DataFrame
        df = pd.DataFrame(self._records)
        log.info("  Raw shape: %d rows × %d columns", *df.shape)

        # 2. Reindex — add any columns that are missing (e.g. genre on old sites)
        for col in self._DTYPE_MAP:
            if col not in df.columns:
                df[col] = pd.NA

        df = df[list(self._DTYPE_MAP.keys())]  # enforce column order

        # 3. Type casting
        for col, dtype in self._DTYPE_MAP.items():
            try:
                df[col] = df[col].astype(dtype)
            except (ValueError, TypeError) as exc:
                log.warning("  Could not cast '%s' → %s: %s", col, dtype, exc)

        # 4. Deduplication
        before = len(df)
        df.drop_duplicates(subset=["title", "price_gbp"], keep="first", inplace=True)
        dupes = before - len(df)
        if dupes:
            log.info("  Removed %d duplicate rows.", dupes)

        # 5. String normalisation
        for col in ["title", "availability", "genre"]:
            if col in df.columns:
                df[col] = df[col].str.strip()

        # Normalise availability to a consistent vocabulary
        in_stock_pattern = r"(?i)in\s*stock"
        df["availability"] = df["availability"].apply(
            lambda v: "In stock" if pd.notna(v) and re.search(in_stock_pattern, str(v))
            else ("Out of stock" if pd.notna(v) else pd.NA)
        )

        # 6. NaN audit
        self._nan_audit(df)

        # 7. Write CSV
        os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
        df.to_csv(path, index=False, encoding="utf-8")
        abs_path = os.path.abspath(path)
        log.info("  Saved %d rows → %s", len(df), abs_path)

        self._print_summary(df)
        return abs_path

    # ── private ───────────────────────────────────────────────────────────────

    @staticmethod
    def _nan_audit(df: pd.DataFrame) -> None:
        total = len(df)
        log.info("  NaN audit (%d rows):", total)
        for col in df.columns:
            n = int(df[col].isna().sum())
            pct = n / total * 100 if total else 0
            icon = "⚠" if n > 0 else "✓"
            log.info("    %s  %-14s  %3d missing  (%.1f%%)", icon, col, n, pct)

    @staticmethod
    def _print_summary(df: pd.DataFrame) -> None:
        sep = "─" * 72
        print(f"\n{sep}")
        print("  DATASET SUMMARY")
        print(sep)
        print(f"  Total records   : {len(df)}")
        print(f"  Price range     : £{df['price_gbp'].min():.2f} – £{df['price_gbp'].max():.2f}")
        print(f"  Avg price       : £{df['price_gbp'].mean():.2f}")
        print(f"  Avg rating      : {df['rating'].mean():.2f} ★")
        print(f"  In stock        : {(df['availability']=='In stock').sum()}")
        print(f"  Out of stock    : {(df['availability']=='Out of stock').sum()}")
        if df["genre"].notna().any():
            top_genres = df["genre"].value_counts().head(5).to_dict()
            print(f"  Top genres      : {top_genres}")
        print(sep)
        print("\n  SAMPLE (first 8 rows):")
        preview_cols = ["title", "price_gbp", "rating", "availability", "genre"]
        print(df[preview_cols].head(8).to_string(index=False))
        print(f"\n{sep}\n")


# ══════════════════════════════════════════════════════════════════════════════
#  MODULE 4 — PAGINATION ITERATOR
# ══════════════════════════════════════════════════════════════════════════════

def page_iterator(
    fetcher: HTTPFetcher,
    start_url: str,
    base_url: str,
    max_pages: int,
    delay: float,
) -> Iterator[tuple[int, str]]:
    """
    Generator that yields (page_number, html) tuples for each catalogue page.

    Handles:
      - Building the absolute next-page URL from the relative href.
      - Enforcing the MAX_PAGES limit.
      - Polite crawl delay between requests.
      - Clean exit when there are no more pages or fetching fails.

    This is separated from the parser so the pagination logic is testable
    independently of HTML parsing.
    """
    url      = start_url
    page_num = 0
    parser   = BookParser(base_url)   # only used here to peek at the next-page link

    while url and page_num < max_pages:
        page_num += 1
        html = fetcher.get(url)
        if html is None:
            log.warning("Page %d fetch failed — stopping pagination.", page_num)
            break

        yield page_num, html

        # Peek at the next-page link without storing this page's books twice
        _, next_relative = parser.parse_page(html)
        url = (base_url + next_relative) if next_relative else None

        if url and page_num < max_pages:
            log.debug("  Waiting %.1fs before next request ...", delay)
            time.sleep(delay)


# ══════════════════════════════════════════════════════════════════════════════
#  PIPELINE ORCHESTRATOR
# ══════════════════════════════════════════════════════════════════════════════

def run_pipeline(config: dict) -> None:
    """
    Main entry point.  Wires together all modules and runs the full pipeline:

        Fetch → Parse → Extract → Validate → Clean → Export

    Progress and statistics are printed at every stage so you can monitor
    the scrape in real time.
    """
    # ── Banner ─────────────────────────────────────────────────────────────────
    print("\n" + "═" * 72)
    print("  WEB SCRAPING PIPELINE  —  starting")
    print("═" * 72)
    print(f"  Target      : {config['BASE_URL']}")
    print(f"  Max pages   : {config['MAX_PAGES']}")
    print(f"  Crawl delay : {config['DELAY_SEC']}s")
    print(f"  Output      : {config['OUTPUT_CSV']}")
    print("═" * 72 + "\n")

    start_time = time.time()

    # ── Initialise modules ─────────────────────────────────────────────────────
    fetcher = HTTPFetcher(
        timeout     = config["TIMEOUT_SEC"],
        max_retries = config["MAX_RETRIES"],
        retry_delay = config["RETRY_DELAY"],
    )
    parser    = BookParser(base_url=config["BASE_URL"])
    datastore = DataStore()

    # ── Main scrape loop ───────────────────────────────────────────────────────
    try:
        for page_num, html in page_iterator(
            fetcher   = fetcher,
            start_url = config["START_URL"],
            base_url  = config["BASE_URL"],
            max_pages = config["MAX_PAGES"],
            delay     = config["DELAY_SEC"],
        ):
            # STEP 2 + 3: Parse HTML and extract book records
            books, _ = parser.parse_page(html)

            # STEP 4: Add to store (validation is done inside Book.is_valid)
            datastore.add(books)

            log.info(
                "Page %2d/%-2d  →  %2d books extracted  (cumulative: %d)",
                page_num, config["MAX_PAGES"], len(books), datastore.count,
            )

    except KeyboardInterrupt:
        log.warning("\nInterrupted by user — saving whatever was collected so far.")

    finally:
        fetcher.close()

    # ── STEP 5: Save ───────────────────────────────────────────────────────────
    if datastore.count == 0:
        log.error("No data collected. Check your URL and network connection.")
        sys.exit(1)

    output_path = datastore.save(config["OUTPUT_CSV"])

    # ── Final stats ────────────────────────────────────────────────────────────
    elapsed = time.time() - start_time
    print(f"  Total time       : {elapsed:.1f}s")
    print(f"  Requests made    : {fetcher.total_requests}")
    print(f"  Failed requests  : {fetcher.failed_requests}")
    print(f"  Records saved    : {datastore.count}")
    print(f"  Log file         : scraper.log")
    if output_path:
        print(f"  CSV output       : {output_path}")
    print("\n" + "═" * 72 + "\n")


# ══════════════════════════════════════════════════════════════════════════════
#  ENTRY POINT
# ══════════════════════════════════════════════════════════════════════════════

if __name__ == "__main__":
    run_pipeline(CONFIG)
