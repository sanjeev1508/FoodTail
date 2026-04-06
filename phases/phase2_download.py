import os
import glob
import requests
import pandas as pd
from rich.console import Console

console = Console()


def convert_to_csv(df: pd.DataFrame, output_path: str) -> str:
    df.to_csv(output_path, index=False)
    return output_path


def download_kaggle_dataset(ds: dict, output_dir: str, csv_filename: str) -> bool:
    """Download a Kaggle dataset using Bearer token via REST API."""
    token = os.environ.get("KAGGLE_API_TOKEN", os.environ.get("KAGGLE_KEY", ""))
    if not token:
        console.print("  [red]No KAGGLE_API_TOKEN in environment[/red]")
        return False

    ref = ds['name']      # e.g. "owner/dataset-slug"
    console.print(f"  [dim]Downloading Kaggle dataset: {ref}[/dim]")
    temp_dir = os.path.join(output_dir, f"tmp_kaggle_{ref.replace('/', '_')}")
    os.makedirs(temp_dir, exist_ok=True)

    # Step 1: get download URL
    url = f"https://www.kaggle.com/api/v1/datasets/{ref}/download"
    resp = requests.get(
        url,
        headers={"Authorization": f"Bearer {token}"},
        stream=True,
        allow_redirects=True,
        timeout=120
    )
    console.print(f"  [dim]Download status: {resp.status_code}[/dim]")

    if resp.status_code == 401:
        console.print("  [red]Kaggle auth failed — check KAGGLE_API_TOKEN[/red]")
        return False
    if not resp.ok:
        console.print(f"  [red]Kaggle download error: {resp.text[:200]}[/red]")
        return False

    # Save zip
    zip_path = os.path.join(temp_dir, "dataset.zip")
    with open(zip_path, "wb") as f:
        for chunk in resp.iter_content(chunk_size=8192):
            f.write(chunk)

    # Unzip
    import zipfile
    try:
        with zipfile.ZipFile(zip_path, 'r') as z:
            z.extractall(temp_dir)
        os.remove(zip_path)
    except Exception as e:
        console.print(f"  [red]Unzip error: {e}[/red]")
        return False

    # Find the largest CSV
    csvs = glob.glob(os.path.join(temp_dir, "**", "*.csv"), recursive=True)
    if not csvs:
        csvs = glob.glob(os.path.join(temp_dir, "**", "*.json"), recursive=True)
    if not csvs:
        console.print("  [red]No CSV/JSON files found in downloaded archive[/red]")
        return False

    largest = max(csvs, key=os.path.getsize)
    try:
        ext = os.path.splitext(largest)[1].lower()
        if ext == '.csv':
            df = pd.read_csv(largest, on_bad_lines='skip', low_memory=False)
        else:
            df = pd.read_json(largest)
    except Exception as e:
        console.print(f"  [red]Read error: {e}[/red]")
        return False

    df.to_csv(csv_filename, index=False)
    console.print(f"  [green]✓ Saved Kaggle dataset: {csv_filename} ({len(df)} rows)[/green]")
    return True


def download_hf_dataset(ds: dict, csv_filename: str) -> bool:
    """Download HuggingFace dataset using datasets-server rows API."""
    name = ds['name']
    token = os.environ.get("HUGG_TOKEN", os.environ.get("HUGGINGFACE_TOKEN", ""))
    headers = {"Authorization": f"Bearer {token}"} if token else {}
    
    console.print(f"  [dim]Fetching HuggingFace dataset via rows API: {name}[/dim]")

    # Use HuggingFace datasets-server API
    resp = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params={"dataset": name, "config": "default", "split": "train", "offset": 0, "limit": 5000},
        headers=headers,
        timeout=60
    )
    console.print(f"  [dim]HF rows status: {resp.status_code}[/dim]")

    if resp.ok:
        data = resp.json()
        rows_data = [r["row"] for r in data.get("rows", [])]
        if rows_data:
            df = pd.DataFrame(rows_data)
            df.to_csv(csv_filename, index=False)
            console.print(f"  [green]✓ Saved HF dataset: {csv_filename} ({len(df)} rows)[/green]")
            return True

    # Fallback: try huggingface_hub library
    try:
        from datasets import load_dataset
        console.print(f"  [dim]Trying datasets library for {name}...[/dim]")
        ds_hf = load_dataset(name, token=token, trust_remote_code=True)
        split = list(ds_hf.keys())[0]
        df = ds_hf[split].to_pandas()
        df.to_csv(csv_filename, index=False)
        console.print(f"  [green]✓ Saved HF dataset via library: {csv_filename} ({len(df)} rows)[/green]")
        return True
    except Exception as e:
        console.print(f"  [red]HuggingFace download failed: {e}[/red]")
        return False


def download_nvd_dataset(ds: dict, csv_filename: str) -> bool:
    """Download NVD CPE or CVE records."""
    query = ds.get('query', '')
    is_cpe = ds.get('isCPE', False)
    endpoint = "cpes" if is_cpe else "cves"

    console.print(f"  [cyan]Downloading NVD {endpoint.upper()} for: '{query}'[/cyan]")

    all_rows = []
    start = 0
    page_size = 500

    while len(all_rows) < 2000:
        try:
            resp = requests.get(
                f"https://services.nvd.nist.gov/rest/json/{endpoint}/2.0",
                params={"keywordSearch": query, "resultsPerPage": page_size, "startIndex": start},
                headers={"User-Agent": "ML-Dataset-Agent/1.0"},
                timeout=30
            )
            if not resp.ok:
                break
            data = resp.json()
            total = data.get("totalResults", 0)

            if is_cpe:
                for p in data.get("products", []):
                    cpe = p.get("cpe", {})
                    all_rows.append({
                        "cpe_name": cpe.get("cpeName", ""),
                        "title": cpe.get("titles", [{}])[0].get("title", "") if cpe.get("titles") else "",
                        "deprecated": cpe.get("deprecated", False),
                        "last_modified": cpe.get("lastModified", ""),
                        "created": cpe.get("created", ""),
                    })
            else:
                for v in data.get("vulnerabilities", []):
                    cve = v.get("cve", {})
                    desc = next((d["value"] for d in cve.get("descriptions", []) if d.get("lang") == "en"), "")
                    m31 = cve.get("metrics", {}).get("cvssMetricV31", [{}])
                    cvss = m31[0].get("cvssData", {}) if m31 else {}
                    all_rows.append({
                        "cve_id": cve.get("id", ""),
                        "description": desc,
                        "published": cve.get("published", ""),
                        "last_modified": cve.get("lastModified", ""),
                        "vuln_status": cve.get("vulnStatus", ""),
                        "cvss_v3_score": cvss.get("baseScore", ""),
                        "cvss_v3_severity": cvss.get("baseSeverity", ""),
                        "attack_vector": cvss.get("attackVector", ""),
                    })

            start += page_size
            if start >= total:
                break
            import time; time.sleep(0.7)  # NVD rate limit

        except Exception as e:
            console.print(f"  [red]NVD page error: {e}[/red]")
            break

    if not all_rows:
        return False

    df = pd.DataFrame(all_rows)
    df.to_csv(csv_filename, index=False)
    console.print(f"  [green]✓ Saved NVD dataset: {csv_filename} ({len(df)} rows)[/green]")
    return True


def download_openml_dataset(ds: dict, csv_filename: str) -> bool:
    """Download an OpenML dataset via its REST API."""
    openml_id = ds.get('openml_id', '')
    if not openml_id:
        return False
    try:
        console.print(f"  [dim]Downloading OpenML dataset id={openml_id}[/dim]")
        # Get dataset features/qualities first
        resp = requests.get(
            f"https://www.openml.org/api/v1/json/data/{openml_id}",
            headers={"Content-Type": "application/json"},
            timeout=15
        )
        if not resp.ok:
            return False
        data = resp.json().get('data_set_description', {})
        file_url = data.get('url', '')
        if not file_url:
            # Try ARFF download endpoint
            file_url = f"https://api.openml.org/data/v1/download/{openml_id}"

        # Download ARFF file
        dl = requests.get(file_url, timeout=60)
        if not dl.ok:
            return False

        content = dl.text
        # Simple ARFF to CSV converter
        lines = content.split('\n')
        data_idx = next((i for i, l in enumerate(lines) if l.strip().upper() == '@DATA'), None)
        if data_idx is None:
            return False

        attrs = [l.split()[1] for l in lines[:data_idx]
                 if l.strip().upper().startswith('@ATTRIBUTE')]
        data_rows = [l.strip() for l in lines[data_idx+1:] if l.strip() and not l.startswith('%')]
        
        parsed = []
        for row in data_rows:
            values = row.split(',')
            if len(values) == len(attrs):
                parsed.append(dict(zip(attrs, values)))
        
        if not parsed:
            return False
        df = pd.DataFrame(parsed)
        df.to_csv(csv_filename, index=False)
        console.print(f"  [green]✓ Saved OpenML dataset: {csv_filename} ({len(df)} rows)[/green]")
        return True
    except Exception as e:
        console.print(f"  [red]OpenML download error: {e}[/red]")
        return False


def download_uci_dataset(ds: dict, csv_filename: str) -> bool:
    """Download a UCI ML Repository dataset using their REST API."""
    uci_id = ds.get('uci_id', '')
    if not uci_id:
        return False
    try:
        console.print(f"  [dim]Downloading UCI dataset id={uci_id}[/dim]")
        # Get download URL from UCI API
        resp = requests.get(
            f"https://archive.ics.uci.edu/api/datasets/{uci_id}",
            headers={"Accept": "application/json"},
            timeout=15
        )
        if not resp.ok:
            return False
        data = resp.json().get('data', {})
        # UCI often provides a zip file
        dl_url = data.get('intro_paper', {}).get('url', '')
        # Try the direct data endpoint
        fetch = requests.get(
            f"https://archive.ics.uci.edu/static/public/{uci_id}/{data.get('slug','dataset')}.zip",
            timeout=60, stream=True
        )
        if fetch.ok:
            import zipfile, io
            z = zipfile.ZipFile(io.BytesIO(fetch.content))
            csvs = [n for n in z.namelist() if n.endswith('.csv')]
            if csvs:
                with z.open(csvs[0]) as f:
                    df = pd.read_csv(f, on_bad_lines='skip')
                df.to_csv(csv_filename, index=False)
                console.print(f"  [green]✓ Saved UCI dataset: {csv_filename} ({len(df)} rows)[/green]")
                return True
        return False
    except Exception as e:
        console.print(f"  [red]UCI download error: {e}[/red]")
        return False


def download_github_dataset(ds: dict, csv_filename: str) -> bool:
    """Download the largest CSV file from a GitHub repository."""
    repo = ds.get('repo_full_name', '')
    branch = ds.get('default_branch', 'main')
    if not repo:
        return False
    try:
        console.print(f"  [dim]Searching GitHub repo for CSV: {repo}[/dim]")
        # Get repo tree to find CSV files
        tree_url = f"https://api.github.com/repos/{repo}/git/trees/{branch}?recursive=1"
        resp = requests.get(
            tree_url,
            headers={"Accept": "application/vnd.github.v3+json"},
            timeout=15
        )
        if not resp.ok:
            return False
        files = resp.json().get('tree', [])
        csvs = [f for f in files if f.get('path', '').endswith('.csv')]
        if not csvs:
            return False
        # Pick the largest CSV by blob size
        csvs.sort(key=lambda x: x.get('size', 0), reverse=True)
        target = csvs[0]
        raw_url = f"https://raw.githubusercontent.com/{repo}/{branch}/{target['path']}"
        console.print(f"  [dim]Downloading: {raw_url}[/dim]")
        dl = requests.get(raw_url, timeout=60)
        if not dl.ok:
            return False
        import io
        df = pd.read_csv(io.StringIO(dl.text), on_bad_lines='skip', low_memory=False)
        df.to_csv(csv_filename, index=False)
        console.print(f"  [green]✓ Saved GitHub dataset: {csv_filename} ({len(df)} rows)[/green]")
        return True
    except Exception as e:
        console.print(f"  [red]GitHub download error: {e}[/red]")
        return False


def download_datasets(datasets: list, output_dir: str) -> list:
    """Download top datasets and convert to CSV."""
    os.makedirs(output_dir, exist_ok=True)
    processed = []

    for i, ds in enumerate(datasets):
        name_safe = ds['name'].replace("/", "_").replace(" ", "_")[:60]
        csv_filename = os.path.join(output_dir, f"dataset_{i+1}_{name_safe}.csv")

        if os.path.exists(csv_filename):
            console.print(f"  [dim]Skipping — already exists: {csv_filename}[/dim]")
            processed.append(csv_filename)
            continue

        success = False
        source = ds.get('source', '')

        if source == 'Kaggle':
            success = download_kaggle_dataset(ds, output_dir, csv_filename)
        elif source == 'HuggingFace':
            success = download_hf_dataset(ds, csv_filename)
        elif source == 'NVD':
            success = download_nvd_dataset(ds, csv_filename)
        elif source == 'OpenML':
            success = download_openml_dataset(ds, csv_filename)
        elif source == 'UCI':
            success = download_uci_dataset(ds, csv_filename)
        elif source == 'GitHub':
            success = download_github_dataset(ds, csv_filename)

        if success:
            processed.append(csv_filename)

    return processed
