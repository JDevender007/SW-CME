#!/usr/bin/env python3
"""
SDO/AIA FITS Daily Downloader (00:00 UTC)
Downloads AIA 193Å and 211Å FITS files at 00:00 UTC from Stanford JSOC archive.
Date range: 2010-05-01 to 2025-12-31
"""

import os
import sys
import csv
import time
import logging
import threading
import argparse
from pathlib import Path
from datetime import date, timedelta, datetime
from typing import List, Dict, Optional, Tuple
from dataclasses import dataclass, field
from urllib.parse import urljoin

import requests
from requests.adapters import HTTPAdapter
from urllib3.util.retry import Retry

try:
    from astropy.io import fits
    ASTROPY_AVAILABLE = True
except ImportError:
    ASTROPY_AVAILABLE = False
    print("WARNING: astropy not available. FITS validation will be skipped.")


@dataclass
class FITSFile:
    """Represents a FITS file to download."""
    filename: str
    url: str
    channel: str  # '193' or '211'
    date_str: str  # YYYY-MM-DD
    expected_size: int = 0
    local_path: Path = field(default_factory=Path)
    status: str = "pending"
    downloaded_size: int = 0
    error: str = ""
    retries: int = 0


@dataclass
class DownloadStats:
    """Tracks download statistics."""
    total_discovered: int = 0
    total_downloaded: int = 0
    total_verified: int = 0
    total_skipped: int = 0
    total_failed: int = 0
    total_bytes: int = 0
    start_time: float = field(default_factory=time.time)
    lock: threading.Lock = field(default_factory=threading.Lock)

    def increment(self, attr: str, value: int = 1):
        with self.lock:
            setattr(self, attr, getattr(self, attr) + value)

    def elapsed(self) -> float:
        return time.time() - self.start_time


class ProgressDisplay:
    """Live progress display for downloads."""

    def __init__(self, stats: DownloadStats, files: List[FITSFile]):
        self.stats = stats
        self.files = files
        self.running = False
        self.thread: Optional[threading.Thread] = None
        self.lock = threading.Lock()
        self.current_file_idx = 0
        self.is_windows = os.name == 'nt'

    def start(self):
        self.running = True
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def stop(self):
        self.running = False
        if self.thread:
            self.thread.join(timeout=2)

    def update_current(self, idx: int):
        with self.lock:
            self.current_file_idx = idx

    def _run(self):
        while self.running:
            self._render()
            time.sleep(0.5)
        self._render(final=True)

    def _render(self, final: bool = False):
        with self.lock:
            os.system('cls' if os.name == 'nt' else 'clear')
            print("=" * 80)
            print("SDO/AIA FITS Daily Downloader (00:00 UTC)")
            print(f"Date Range: 2010-05-01 to 2025-12-31")
            print(f"Channels: AIA 193 A, AIA 211 A")
            print("=" * 80)
            print()

            completed = sum(1 for f in self.files if f.status in ('completed', 'verified'))
            downloading = [f for f in self.files if f.status == 'downloading']
            waiting = sum(1 for f in self.files if f.status == 'pending')

            for i, f in enumerate(downloading[:5]):
                pct = (f.downloaded_size / f.expected_size * 100) if f.expected_size > 0 else 0
                bar_len = 30
                filled = int(bar_len * pct / 100)
                if self.is_windows:
                    bar = '#' * filled + '-' * (bar_len - filled)
                else:
                    bar = '\u2588' * filled + '\u2591' * (bar_len - filled)
                status_str = f"{pct:5.1f}% DOWNLOADING"
                print(f"[{completed + i + 1}/{self.stats.total_discovered}] {f.filename:<40} |{bar}| {status_str}")
                print(f"     Date: {f.date_str} | Channel: AIA {f.channel} A | {self._fmt_size(f.downloaded_size)} / {self._fmt_size(f.expected_size)}")

            if waiting > 0:
                print(f"     ... and {waiting} files waiting")

            print()
            print("-" * 80)
            elapsed = self.stats.elapsed()
            rate = self.stats.total_bytes / elapsed if elapsed > 0 else 0
            print(f"Overall progress: {completed}/{self.stats.total_discovered} files completed")
            if downloading:
                current_pct = (downloading[0].downloaded_size / downloading[0].expected_size * 100) if downloading[0].expected_size > 0 else 0
                print(f"Current file progress: {current_pct:.1f}%")
            print(f"Downloaded: {self.stats.total_downloaded} files")
            print(f"Verified:   {self.stats.total_verified} files")
            print(f"Skipped:    {self.stats.total_skipped} files")
            print(f"Failed:     {self.stats.total_failed} files")
            print(f"Data:       {self._fmt_size(self.stats.total_bytes)} ({self._fmt_size(rate)}/s)")
            print(f"Elapsed:    {elapsed:.0f}s")

            if final:
                print()
                print("=" * 80)
                print("DOWNLOAD COMPLETE")
                print("=" * 80)

    @staticmethod
    def _fmt_size(size: int) -> str:
        for unit in ['B', 'KB', 'MB', 'GB']:
            if size < 1024:
                return f"{size:.1f} {unit}"
            size /= 1024
        return f"{size:.1f} TB"


class SDODailyDownloader:
    """Daily 00:00 UTC downloader for 2010-05-01 to 2025-12-31."""

    BASE_URL = "https://jsoc1.stanford.edu/data/aia/synoptic/"
    TARGET_CHANNELS = ['0193', '0211']
    START_DATE = date(2010, 5, 1)  # AIA synoptic starts May 2010
    END_DATE = date(2025, 12, 31)

    def __init__(
        self,
        output_root: Path,
        max_workers: int = 4,
        max_retries: int = 3,
        timeout: int = 60,
        chunk_size: int = 8192,
        verify_fits: bool = True,
        resume: bool = True,
        start_date: Optional[date] = None,
        end_date: Optional[date] = None,
        test_mode: bool = False
    ):
        self.output_root = Path(output_root)
        self.max_workers = max_workers
        self.max_retries = max_retries
        self.timeout = timeout
        self.chunk_size = chunk_size
        self.verify_fits = verify_fits and ASTROPY_AVAILABLE
        self.resume = resume
        self.test_mode = test_mode
        
        # Override dates if provided
        if start_date:
            self.START_DATE = start_date
        if end_date:
            self.END_DATE = end_date

        self.raw_193 = self.output_root / "raw" / "aia_193_daily"
        self.raw_211 = self.output_root / "raw" / "aia_211_daily"
        self.raw_193.mkdir(parents=True, exist_ok=True)
        self.raw_211.mkdir(parents=True, exist_ok=True)

        self.log_dir = self.output_root / "logs"
        self.log_dir.mkdir(parents=True, exist_ok=True)

        self.manifest_path = self.output_root / "download_manifest_daily.csv"
        self.log_path = self.log_dir / "download_daily.log"

        self._setup_logging()
        self.session = self._create_session()
        self.files: List[FITSFile] = []
        self.stats = DownloadStats()
        self.progress = ProgressDisplay(self.stats, self.files)
        self._file_lock = threading.Lock()

    def _setup_logging(self):
        logging.basicConfig(
            level=logging.INFO,
            format='%(asctime)s - %(levelname)s - %(message)s',
            handlers=[
                logging.FileHandler(self.log_path),
                logging.StreamHandler(sys.stdout)
            ]
        )
        self.logger = logging.getLogger(__name__)

    def _create_session(self) -> requests.Session:
        session = requests.Session()
        retry_strategy = Retry(
            total=self.max_retries,
            backoff_factor=2,
            status_forcelist=[429, 500, 502, 503, 504],
            allowed_methods=["HEAD", "GET", "OPTIONS"]
        )
        adapter = HTTPAdapter(max_retries=retry_strategy)
        session.mount("http://", adapter)
        session.mount("https://", adapter)
        session.headers.update({'User-Agent': 'SDO-AIA-Daily-Downloader/1.0'})
        return session

    def _get_month_dirs(self) -> List[Tuple[int, int]]:
        """Generate list of (year, month) tuples in date range."""
        months = []
        current = date(self.START_DATE.year, self.START_DATE.month, 1)
        end_month = date(self.END_DATE.year, self.END_DATE.month, 1)
        
        while current <= end_month:
            months.append((current.year, current.month))
            if current.month == 12:
                current = date(current.year + 1, 1, 1)
            else:
                current = date(current.year, current.month + 1, 1)
        return months

    def discover_files(self) -> List[FITSFile]:
        """Discover 00:00 UTC FITS files for date range."""
        self.logger.info(f"Discovering files from {self.START_DATE} to {self.END_DATE}...")
        files = []

        months = self._get_month_dirs()
        
        # Test mode: only first 2 months
        if self.test_mode:
            months = months[:2]
            self.logger.info("TEST MODE: Only discovering first 2 months")
        
        for year, month in months:
            month_str = f"{month:02d}"
            month_url = urljoin(self.BASE_URL, f"{year}/{month_str}/")
            
            try:
                resp = self.session.get(month_url, timeout=self.timeout)
                resp.raise_for_status()
            except Exception as e:
                self.logger.warning(f"Failed to fetch {month_url}: {e}")
                continue

            # Find day directories
            import re
            day_links = re.findall(r'href="(\d{2})/"', resp.text)
            
            for day_str in day_links:
                day = int(day_str)
                try:
                    current_date = date(year, month, day)
                except ValueError:
                    continue
                
                if current_date < self.START_DATE or current_date > self.END_DATE:
                    continue

                date_str = f"{year}{month_str}{day_str}"
                hour_url = urljoin(month_url, f"{day_str}/H0000/")

                try:
                    resp = self.session.get(hour_url, timeout=self.timeout)
                    resp.raise_for_status()
                except Exception as e:
                    self.logger.debug(f"Failed to fetch {hour_url}: {e}")
                    continue

                # Parse for 00:00 timeslot (0000) files
                for line in resp.text.split('\n'):
                    if f'AIA{date_str}_0000_' in line and '.fits' in line:
                        match = re.search(r'href="([^"]+\.fits)"', line)
                        if not match:
                            continue
                        filename = match.group(1)

                        for channel in self.TARGET_CHANNELS:
                            if f"_{channel}.fits" in filename:
                                size_match = re.search(r'(\d+)\s*$', line.strip())
                                expected_size = int(size_match.group(1)) if size_match else 0

                                if channel == '0193':
                                    local_path = self.raw_193 / filename
                                else:
                                    local_path = self.raw_211 / filename

                                files.append(FITSFile(
                                    filename=filename,
                                    url=urljoin(hour_url, filename),
                                    channel=channel,
                                    date_str=current_date.isoformat(),
                                    expected_size=expected_size,
                                    local_path=local_path
                                ))
                                break

        self.files = sorted(files, key=lambda f: (f.date_str, f.channel))
        self.stats.total_discovered = len(self.files)
        self.logger.info(f"Discovered {len(self.files)} files to download")
        return self.files

    def _check_existing(self, fits_file: FITSFile) -> bool:
        if not fits_file.local_path.exists():
            return False
        if not self.resume:
            return False

        actual_size = fits_file.local_path.stat().st_size
        if fits_file.expected_size > 0 and actual_size != fits_file.expected_size:
            self.logger.warning(f"Size mismatch for {fits_file.filename}: expected {fits_file.expected_size}, got {actual_size}")
            return False

        if self.verify_fits:
            try:
                with fits.open(fits_file.local_path) as hdul:
                    hdul.verify('fix')
                return True
            except Exception as e:
                self.logger.warning(f"FITS validation failed for {fits_file.filename}: {e}")
                return False
        return True

    def _validate_fits(self, filepath: Path) -> Tuple[bool, str]:
        if not self.verify_fits:
            return True, "skipped (astropy not available)"
        try:
            with fits.open(filepath) as hdul:
                hdul.verify('fix')
            return True, "valid"
        except Exception as e:
            return False, str(e)

    def _download_file(self, fits_file: FITSFile) -> bool:
        part_path = fits_file.local_path.with_suffix('.fits.part')
        temp_path = fits_file.local_path.with_suffix('.fits.tmp')

        headers = {}
        resume_pos = 0

        if self.resume and part_path.exists():
            resume_pos = part_path.stat().st_size
            if resume_pos > 0:
                headers['Range'] = f'bytes={resume_pos}-'
                self.logger.info(f"Resuming {fits_file.filename} from {resume_pos} bytes")

        try:
            response = self.session.get(
                fits_file.url,
                headers=headers,
                stream=True,
                timeout=self.timeout
            )
            response.raise_for_status()

            if response.status_code == 206:
                mode = 'ab'
                content_length = int(response.headers.get('Content-Length', 0)) + resume_pos
            elif response.status_code == 200:
                mode = 'wb'
                content_length = int(response.headers.get('Content-Length', 0))
                resume_pos = 0
            else:
                raise Exception(f"Unexpected status code: {response.status_code}")

            total_size = content_length or fits_file.expected_size

            with open(part_path, mode) as f:
                for chunk in response.iter_content(chunk_size=self.chunk_size):
                    if chunk:
                        f.write(chunk)
                        fits_file.downloaded_size = resume_pos + f.tell()
                        self.stats.increment('total_bytes', len(chunk))

            final_size = part_path.stat().st_size
            if total_size > 0 and final_size != total_size:
                raise Exception(f"Incomplete download: {final_size}/{total_size} bytes")

            is_valid, msg = self._validate_fits(part_path)
            if not is_valid:
                raise Exception(f"FITS validation failed: {msg}")

            part_path.rename(temp_path)
            temp_path.rename(fits_file.local_path)

            fits_file.status = "verified"
            fits_file.downloaded_size = final_size
            return True

        except Exception as e:
            fits_file.error = str(e)
            for p in [part_path, temp_path]:
                if p.exists():
                    try:
                        p.unlink()
                    except:
                        pass
            raise

    def _download_worker(self, fits_file: FITSFile):
        with self._file_lock:
            fits_file.status = "downloading"

        self.progress.update_current(self.files.index(fits_file))

        try:
            success = self._download_file(fits_file)
            if success:
                with self._file_lock:
                    fits_file.status = "verified"
                    self.stats.increment('total_downloaded')
                    self.stats.increment('total_verified')
                    self._write_manifest_row(fits_file)
            else:
                raise Exception("Download returned False")
        except Exception as e:
            with self._file_lock:
                fits_file.status = "failed"
                fits_file.error = str(e)
                fits_file.retries += 1
                self.stats.increment('total_failed')
                self.logger.error(f"Failed to download {fits_file.filename}: {e}")
                self._write_manifest_row(fits_file)

    def _write_manifest_row(self, fits_file: FITSFile):
        file_exists = self.manifest_path.exists()
        with open(self.manifest_path, 'a', newline='') as f:
            writer = csv.writer(f)
            if not file_exists:
                writer.writerow([
                    'filename', 'channel', 'date', 'url',
                    'expected_size', 'actual_size', 'status', 'error', 'timestamp'
                ])
            writer.writerow([
                fits_file.filename,
                fits_file.channel,
                fits_file.date_str,
                fits_file.url,
                fits_file.expected_size,
                fits_file.downloaded_size,
                fits_file.status,
                fits_file.error,
                datetime.utcnow().isoformat() + 'Z'
            ])

    def _load_manifest(self) -> Dict[str, str]:
        completed = {}
        if self.manifest_path.exists():
            with open(self.manifest_path, 'r') as f:
                reader = csv.DictReader(f)
                for row in reader:
                    if row['status'] == 'verified':
                        completed[row['filename']] = row['status']
        return completed

    def run(self):
        self.logger.info("Starting SDO/AIA FITS Daily (00:00 UTC) Downloader")
        self.logger.info(f"Output directory: {self.output_root}")
        self.logger.info(f"Date range: {self.START_DATE} to {self.END_DATE}")
        self.logger.info(f"Channels: {', '.join(self.TARGET_CHANNELS)} A")

        self.discover_files()

        completed = self._load_manifest()
        for f in self.files:
            if f.filename in completed:
                f.status = "skipped"
                self.stats.increment('total_skipped')
                self.stats.increment('total_verified')
            elif self._check_existing(f):
                f.status = "verified"
                f.downloaded_size = f.local_path.stat().st_size
                self.stats.increment('total_verified')
                self.stats.increment('total_bytes', f.downloaded_size)
                self._write_manifest_row(f)

        pending_files = [f for f in self.files if f.status == 'pending']
        self.logger.info(f"Files to download: {len(pending_files)} (skipped: {self.stats.total_skipped})")

        if not pending_files:
            self.logger.info("All files already downloaded and verified!")
            self.progress.start()
            self.progress.stop()
            self._print_summary()
            return

        self.progress.start()

        from concurrent.futures import ThreadPoolExecutor, as_completed
        from datetime import datetime

        with ThreadPoolExecutor(max_workers=self.max_workers) as executor:
            futures = {executor.submit(self._download_worker, f): f for f in pending_files}
            for future in as_completed(futures):
                pass

        self.progress.stop()
        self._print_summary()

    def _print_summary(self):
        print()
        print("=" * 80)
        print("DOWNLOAD SUMMARY")
        print("=" * 80)
        print(f"Total files discovered:  {self.stats.total_discovered}")
        print(f"Files downloaded:        {self.stats.total_downloaded}")
        print(f"Files verified:          {self.stats.total_verified}")
        print(f"Files skipped (existing):{self.stats.total_skipped}")
        print(f"Files failed:            {self.stats.total_failed}")
        print(f"Total data downloaded:   {ProgressDisplay._fmt_size(self.stats.total_bytes)}")
        print(f"Total time:              {self.stats.elapsed():.0f}s")
        print(f"Manifest:                {self.manifest_path}")
        print(f"Log file:                {self.log_path}")
        print("=" * 80)

        if self.stats.total_failed > 0:
            print("\nFAILED FILES:")
            for f in self.files:
                if f.status == 'failed':
                    print(f"  {f.filename}: {f.error}")
            sys.exit(1)


def main():
    parser = argparse.ArgumentParser(description="SDO/AIA FITS Daily (00:00 UTC) Downloader")
    parser.add_argument('--output', '-o', default='SDO_AIA_Daily_Dataset',
                        help='Output root directory (default: SDO_AIA_Daily_Dataset)')
    parser.add_argument('--workers', '-w', type=int, default=4,
                        help='Max concurrent downloads (default: 4)')
    parser.add_argument('--retries', '-r', type=int, default=3,
                        help='Max retries per file (default: 3)')
    parser.add_argument('--timeout', '-t', type=int, default=60,
                        help='Request timeout in seconds (default: 60)')
    parser.add_argument('--no-verify', action='store_true',
                        help='Skip FITS validation with astropy')
    parser.add_argument('--no-resume', action='store_true',
                        help='Do not resume partial downloads')
    parser.add_argument('--start', type=str, default='2010-05-01',
                        help='Start date YYYY-MM-DD (default: 2010-05-01)')
    parser.add_argument('--end', type=str, default='2025-12-31',
                        help='End date YYYY-MM-DD (default: 2025-12-31)')
    parser.add_argument('--test', action='store_true',
                        help='Test mode: only discover first 2 months')

    args = parser.parse_args()

    try:
        start_date = date.fromisoformat(args.start)
        end_date = date.fromisoformat(args.end)
    except ValueError as e:
        print(f"Invalid date format: {e}")
        sys.exit(1)

    if start_date > end_date:
        print("Start date must be before end date")
        sys.exit(1)

    output_root = Path(args.output).resolve()

    downloader = SDODailyDownloader(
        output_root=output_root,
        max_workers=args.workers,
        max_retries=args.retries,
        timeout=args.timeout,
        verify_fits=not args.no_verify,
        resume=not args.no_resume,
        start_date=start_date,
        end_date=end_date,
        test_mode=args.test
    )

    if args.test:
        print("TEST MODE: Only discovering first 2 months")

    try:
        downloader.run()
    except KeyboardInterrupt:
        print("\n\nInterrupted by user. Progress saved.")
        downloader.progress.stop()
        sys.exit(130)


if __name__ == '__main__':
    main()