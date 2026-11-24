# SDO/AIA FITS Data Downloader

Downloads Solar Dynamics Observatory (SDO) Atmospheric Imaging Assembly (AIA) FITS files for **AIA 193 Å** and **AIA 211 Å** channels from the official Stanford JSOC archive.

**Target Date:** 2011-01-01 (UTC)  
**Source:** https://jsoc1.stanford.edu/data/aia/synoptic/

---

## Requirements

- Python 3.8+
- Windows PowerShell (or any terminal)

---

## Installation

```powershell
# 1. Navigate to project directory
cd "E:\VSSC_Project\AIA 193 & 211"

# 2. Create virtual environment (recommended)
python -m venv .venv
.\.venv\Scripts\Activate.ps1

# 3. Install dependencies
pip install -r requirements.txt
```

---

## Usage

### Test Run (2 files per channel)
```powershell
python sdo_aia_downloader.py --test
```

### Full Download (all 1,440 files for 2011-01-01)
```powershell
python sdo_aia_downloader.py
```

### Custom Options
```powershell
# Custom output directory
python sdo_aia_downloader.py --output "D:\SDO_Data"

# More concurrent workers (faster, but more network load)
python sdo_aia_downloader.py --workers 8

# Skip FITS validation (faster, less safe)
python sdo_aia_downloader.py --no-verify

# Disable resume (re-download everything)
python sdo_aia_downloader.py --no-resume

# Increase timeout for slow connections
python sdo_aia_downloader.py --timeout 120
```

### All Options
```text
usage: sdo_aia_downloader.py [-h] [--output OUTPUT] [--workers WORKERS]
                             [--retries RETRIES] [--timeout TIMEOUT]
                             [--no-verify] [--no-resume] [--test]

SDO/AIA FITS Data Downloader

options:
  -h, --help            show this help message and exit
  --output OUTPUT, -o OUTPUT
                        Output root directory (default: SDO_AIA_Dataset)
  --workers WORKERS, -w WORKERS
                        Max concurrent downloads (default: 4)
  --retries RETRIES, -r RETRIES
                        Max retries per file (default: 3)
  --timeout TIMEOUT, -t TIMEOUT
                        Request timeout in seconds (default: 60)
  --no-verify           Skip FITS validation with astropy
  --no-resume           Do not resume partial downloads
  --test                Test mode: download only first 2 files per channel
```

---

## Output Structure

```
SDO_AIA_Dataset/
├── raw/
│   ├── aia_193/
│   │   └── 2011/01/01/
│   │       ├── AIA20110101_0000_0193.fits
│   │       ├── AIA20110101_0002_0193.fits
│   │       └── ... (720 files total)
│   └── aia_211/
│       └── 2011/01/01/
│           ├── AIA20110101_0000_0211.fits
│           ├── AIA20110101_0002_0211.fits
│           └── ... (720 files total)
├── logs/
│   └── download.log
└── download_manifest.csv
```

---

## Features

| Feature | Description |
|---------|-------------|
| **Live Progress** | Real-time terminal display with per-file progress bars |
| **Streaming Download** | Low memory usage via chunked streaming |
| **Resume Support** | Continues `.part` files on interruption |
| **Retry Logic** | Exponential backoff for transient errors |
| **FITS Validation** | Verifies file integrity with `astropy.io.fits` |
| **Skip Existing** | Skips already-verified files on re-run |
| **Manifest CSV** | Complete record of all files with status |
| **Detailed Logs** | Timestamped log file in `logs/download.log` |

---

## Progress Display Example

```text
SDO/AIA FITS Dataset Downloader
Date: 2011-01-01 (UTC)
Channels: AIA 193 Å, AIA 211 Å

[1/1440] AIA20110101_0000_0193.fits      |████████████████░░░░░░░░|  52.3% DOWNLOADING
     Channel: AIA 193 Å | Downloaded: 638.2 KB / 1.2 MB
[2/1440] AIA20110101_0000_0211.fits      |███████░░░░░░░░░░░░░░░░░░|  23.1% DOWNLOADING
     Channel: AIA 211 Å | Downloaded: 254.8 KB / 1.1 MB
     ... and 1438 files waiting

--------------------------------------------------------------------------------
Overall progress: 0/1440 files completed
Current file progress: 52.3%
Downloaded: 0 files
Verified:   0 files
Skipped:    0 files
Failed:     0 files
Data:       893.0 KB (1.2 MB/s)
Elapsed:    12s
```

---

## Manifest CSV Format

| Column | Description |
|--------|-------------|
| `filename` | Original filename from archive |
| `channel` | Wavelength channel (0193 or 0211) |
| `hour` | Hour directory (H0000–H2300) |
| `timeslot` | Time slot (0000, 0002, ..., 2358) |
| `url` | Full download URL |
| `expected_size` | Size from archive listing (bytes) |
| `actual_size` | Downloaded file size (bytes) |
| `status` | pending/downloading/completed/failed/skipped/verified |
| `error` | Error message if failed |
| `timestamp` | ISO 8601 UTC timestamp |

---

## File Naming Convention

Files follow the JSOC naming pattern:
```
AIA{YYYYMMDD}_{HHMM}_{WAVELENGTH}.fits
```

Examples:
- `AIA20110101_0000_0193.fits` — 2011-01-01 00:00 UTC, 193 Å
- `AIA20110101_1234_0211.fits` — 2011-01-01 12:34 UTC, 211 Å

**Time cadence:** Every 2 minutes (0000, 0002, 0004, ..., 2358)  
**Total per channel:** 24 hours × 30 slots = 720 files  
**Total both channels:** 1,440 files

---

## Troubleshooting

### "astropy not available" warning
```powershell
pip install astropy
```

### Connection timeouts
```powershell
python sdo_aia_downloader.py --timeout 120 --retries 5
```

### Resume interrupted download
Simply re-run the same command. The script will skip verified files and resume `.part` files.

### Check failed files
```powershell
# View manifest for failures
Import-Csv download_manifest.csv | Where-Object {$_.status -eq 'failed'} | Format-Table filename, error
```

---

## License

MIT License — Use freely for research and education.

---

## References

- [JSOC AIA Synoptic Data](https://jsoc1.stanford.edu/data/aia/synoptic/)
- [SDO/AIA Instrument](https://aia.lmsal.com/)
- [Astropy FITS Documentation](https://docs.astropy.org/en/stable/io/fits/)