import os
import requests
from rich.console import Console

console = Console()

def classify_query(idea: str) -> dict:
    """Classify query using pure keyword matching — no LLM needed."""
    idea_lower = idea.lower()
    
    nvd_keywords = ['cpe', 'cve', 'nvd', 'vulnerability', 'vulnerabilities', 'exploit', 'cvss', 'nist']
    apple_keywords = ['apple', 'iphone', 'ios', 'macos', 'macbook', 'ipad']
    
    is_nvd   = any(k in idea_lower for k in nvd_keywords)
    is_apple = any(k in idea_lower for k in apple_keywords)

    stopwords = {
        'using','only','data','dataset','datasets','for','the','with','and',
        'predict','prediction','model','machine','learning','prepare','build',
        'building','string','strings','use','latest','version','create','generate',
        'based','make','want','need'
    }
    words = [w.strip(',.') for w in idea_lower.split()
             if w.strip(',.') not in stopwords and len(w.strip(',.')) > 2]
    keywords = words[:4] if words else idea.split()[:3]

    return {
        "domain": "cybersecurity" if is_nvd else "mobile" if is_apple else "general",
        "useSpecializedSource": is_nvd,
        "specializedSource": "NVD" if is_nvd else None,
        "searchKeywords": keywords,
        "filterHints": {"brand": "Apple" if is_apple else None, "region": "global"}
    }


def search_kaggle_rest(query: str) -> list:
    """Search Kaggle via direct REST API using KGAT Bearer token."""
    token = os.environ.get("KAGGLE_API_TOKEN", os.environ.get("KAGGLE_KEY", ""))
    if not token:
        console.print("  [red]No KAGGLE_API_TOKEN in environment[/red]")
        return []
    try:
        resp = requests.get(
            "https://www.kaggle.com/api/v1/datasets/list",
            params={"search": query, "page": 1, "pageSize": 10},
            headers={"Authorization": f"Bearer {token}"},
            timeout=15
        )
        console.print(f"  [dim]Kaggle REST status: {resp.status_code}[/dim]")
        if not resp.ok:
            console.print(f"  [red]Kaggle error: {resp.text[:200]}[/red]")
            return []
        data = resp.json()
        results = []
        for i, d in enumerate(data[:5]):
            results.append({
                'name': d.get('ref', d.get('id', '')),
                'title': d.get('title', ''),
                'source': 'Kaggle',
                'url': f"https://www.kaggle.com/datasets/{d.get('ref','')}",
                'relevance': 100 - i * 10
            })
        return results
    except Exception as e:
        console.print(f"  [red]Kaggle REST error: {e}[/red]")
        return []


def search_huggingface(query: str) -> list:
    """Search HuggingFace datasets API."""
    token = os.environ.get("HUGG_TOKEN", os.environ.get("HUGGINGFACE_TOKEN", ""))
    headers = {}
    if token:
        headers["Authorization"] = f"Bearer {token}"
    try:
        resp = requests.get(
            "https://huggingface.co/api/datasets",
            params={"search": query, "limit": 10, "sort": "downloads"},
            headers=headers,
            timeout=15
        )
        console.print(f"  [dim]HuggingFace status: {resp.status_code}[/dim]")
        if not resp.ok:
            return []
        data = resp.json()
        results = []
        for i, d in enumerate(data[:5]):
            results.append({
                'name': d.get('id', ''),
                'title': d.get('id', ''),
                'source': 'HuggingFace',
                'url': f"https://huggingface.co/datasets/{d.get('id','')}",
                'relevance': 90 - i * 10
            })
        return results
    except Exception as e:
        console.print(f"  [red]HuggingFace error: {e}[/red]")
        return []


def check_nvd(query: str, is_cpe: bool) -> list:
    """Query the NVD REST API (no key needed)."""
    try:
        endpoint = "cpes" if is_cpe else "cves"
        url = f"https://services.nvd.nist.gov/rest/json/{endpoint}/2.0"
        resp = requests.get(
            url,
            params={"keywordSearch": query, "resultsPerPage": 10},
            headers={"User-Agent": "ML-Dataset-Agent/1.0"},
            timeout=20
        )
        console.print(f"  [dim]NVD {endpoint.upper()} status: {resp.status_code}[/dim]")
        if not resp.ok:
            return []
        data = resp.json()
        total = data.get("totalResults", 0)
        if total > 0:
            return [{
                'name': f"nvd_{endpoint}_{query.replace(' ','_')}",
                'title': f"NVD {endpoint.upper()} — {total} records for '{query}'",
                'source': 'NVD',
                'url': 'https://nvd.nist.gov',
                'relevance': 100,
                'isCPE': is_cpe,
                'query': query
            }]
    except Exception as e:
        console.print(f"  [red]NVD error: {e}[/red]")
    return []


def filter_brand(datasets: list, brand: str) -> list:
    if not brand:
        return datasets
    brand_lower = brand.lower()
    filtered = [d for d in datasets
                if brand_lower in d.get('name','').lower()
                or brand_lower in d.get('title','').lower()]
    return filtered if filtered else datasets


# ─── Internet Fallback Sources ────────────────────────────────────────────────

def search_openml(query: str) -> list:
    """Search OpenML — free public REST API, no auth needed."""
    try:
        resp = requests.get(
            "https://www.openml.org/api/v1/json/data/list",
            params={"data_name": query, "limit": 10, "offset": 0},
            headers={"Content-Type": "application/json"},
            timeout=15
        )
        console.print(f"  [dim]OpenML status: {resp.status_code}[/dim]")
        if not resp.ok:
            return []
        raw = resp.json().get('data', {}).get('dataset', [])
        if not isinstance(raw, list):
            raw = [raw]
        results = []
        for i, d in enumerate(raw[:5]):
            did = d.get('did', '')
            results.append({
                'name': f"openml_{did}",
                'title': d.get('name', f'OpenML {did}'),
                'source': 'OpenML',
                'url': f"https://www.openml.org/d/{did}",
                'relevance': 75 - i * 5,
                'openml_id': did
            })
        return results
    except Exception as e:
        console.print(f"  [red]OpenML error: {e}[/red]")
        return []


def search_uci(query: str) -> list:
    """Search UCI ML Repository — free public API."""
    try:
        resp = requests.get(
            "https://archive.ics.uci.edu/api/datasets",
            params={"search": query, "skip": 0, "take": 5,
                    "orderBy": "NumHits", "orderByDir": "desc"},
            headers={"Accept": "application/json"},
            timeout=15
        )
        console.print(f"  [dim]UCI status: {resp.status_code}[/dim]")
        if not resp.ok:
            return []
        items = resp.json().get('data', [])
        if not isinstance(items, list):
            items = []
        results = []
        for i, d in enumerate(items[:5]):
            uid = d.get('id', '')
            results.append({
                'name': f"uci_{uid}",
                'title': d.get('name', f'UCI dataset {uid}'),
                'source': 'UCI',
                'url': f"https://archive.ics.uci.edu/dataset/{uid}",
                'relevance': 70 - i * 5,
                'uci_id': uid
            })
        return results
    except Exception as e:
        console.print(f"  [red]UCI error: {e}[/red]")
        return []


def search_github_datasets(query: str) -> list:
    """Search GitHub for CSV dataset repositories (public API, no auth)."""
    try:
        resp = requests.get(
            "https://api.github.com/search/repositories",
            params={
                "q": f"{query} dataset csv in:name,description",
                "sort": "stars",
                "order": "desc",
                "per_page": 5
            },
            headers={"Accept": "application/vnd.github.v3+json"},
            timeout=15
        )
        console.print(f"  [dim]GitHub status: {resp.status_code}[/dim]")
        if not resp.ok:
            return []
        results = []
        for i, repo in enumerate(resp.json().get('items', [])[:5]):
            results.append({
                'name': f"github_{repo['full_name'].replace('/', '_')}",
                'title': (repo.get('description') or repo['full_name'])[:80],
                'source': 'GitHub',
                'url': repo['html_url'],
                'relevance': 60 - i * 5,
                'repo_full_name': repo['full_name'],
                'default_branch': repo.get('default_branch', 'main')
            })
        return results
    except Exception as e:
        console.print(f"  [red]GitHub search error: {e}[/red]")
        return []

def discover_datasets(idea: str) -> list:
    """
    Classify the query then search Kaggle, HuggingFace, NVD,
    and — if nothing found — fall back to OpenML, UCI and GitHub.
    """
    clf = classify_query(idea)
    query = " ".join(clf["searchKeywords"])
    brand = clf["filterHints"].get("brand")

    console.print(f"  [bold cyan]Query classification:[/bold cyan] {clf}")
    console.print(f"  [dim]Search terms: '{query}'[/dim]")

    datasets = []

    # ── Intercept for NVD ──────────────────────────────────────────────────────
    if clf.get("specializedSource") == "NVD":
        console.print("  [cyan]➜ Routing to NVD (National Vulnerability Database)[/cyan]")
        is_cpe = "cpe" in idea.lower()
        nvd_results = check_nvd(query, is_cpe)
        if nvd_results:
            return nvd_results

    # ── Primary: Kaggle + HuggingFace ──────────────────────────────────────────
    console.print("  [dim]Searching Kaggle...[/dim]")
    datasets += search_kaggle_rest(query)

    console.print("  [dim]Searching HuggingFace...[/dim]")
    datasets += search_huggingface(query)

    # Apply brand filter
    if brand:
        datasets = filter_brand(datasets, brand)

    # ── Fallback: OpenML → UCI → GitHub ───────────────────────────────────────
    if not datasets:
        console.print("  [yellow]⚠ No results from Kaggle/HuggingFace — searching internet sources...[/yellow]")

        console.print("  [dim]Searching OpenML...[/dim]")
        datasets += search_openml(query)

        if not datasets:
            console.print("  [dim]Searching UCI ML Repository...[/dim]")
            datasets += search_uci(query)

        if not datasets:
            console.print("  [dim]Searching GitHub datasets...[/dim]")
            datasets += search_github_datasets(query)

        if not datasets:
            console.print("  [red]No datasets found across all sources.[/red]")
            return []

        console.print(f"  [green]✓ Found {len(datasets)} dataset(s) from internet fallback[/green]")
    
    datasets.sort(key=lambda x: x['relevance'], reverse=True)
    top5 = datasets[:5]

    if top5:
        from rich.table import Table
        t = Table(title="Discovered Datasets")
        t.add_column("Rank", justify="right", style="cyan")
        t.add_column("Name", style="magenta")
        t.add_column("Source", style="green")
        for i, ds in enumerate(top5):
            t.add_row(str(i+1), ds.get('title', ds['name'])[:60], ds['source'])
        console.print(t)

    return top5
