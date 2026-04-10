"""
verification.py
----------------
Queries the NCBI PubMed API to fetch peer-reviewed citations that
support the generated answer. Falls back gracefully on network errors.
"""

import requests
import logging
from typing import List, Dict

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')

ESEARCH_URL  = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esearch.fcgi"
ESUMMARY_URL = "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/esummary.fcgi"
TIMEOUT      = 8   # seconds


def get_pubmed_citations(query: str, max_results: int = 3) -> List[Dict]:
    """
    Return up to `max_results` PubMed citation dicts for the given query.
    Each dict has keys: pmid, title, authors, journal, date, url.
    Returns an empty list on any error so the API response is never blocked.
    """
    # ── Step 1: search for PMIDs ──────────────────────────────────────────────
    try:
        search_resp = requests.get(
            ESEARCH_URL,
            params={
                'db':      'pubmed',
                'term':    query,
                'retmode': 'json',
                'retmax':  max_results,
                'sort':    'relevance',
            },
            timeout=TIMEOUT,
        )
        search_resp.raise_for_status()
        id_list = search_resp.json().get('esearchresult', {}).get('idlist', [])
    except Exception as e:
        logging.warning(f"PubMed search failed: {e}")
        return []

    if not id_list:
        return []

    # ── Step 2: fetch summaries ───────────────────────────────────────────────
    try:
        summary_resp = requests.get(
            ESUMMARY_URL,
            params={
                'db':      'pubmed',
                'id':      ','.join(id_list),
                'retmode': 'json',
            },
            timeout=TIMEOUT,
        )
        summary_resp.raise_for_status()
        result_dict = summary_resp.json().get('result', {})
    except Exception as e:
        logging.warning(f"PubMed summary fetch failed: {e}")
        return []

    # ── Step 3: parse results ─────────────────────────────────────────────────
    citations = []
    for pmid in id_list:
        article = result_dict.get(pmid, {})
        if not article:
            continue

        authors = article.get('authors', [])
        author_str = ', '.join(a['name'] for a in authors[:3])
        if len(authors) > 3:
            author_str += ' et al.'

        citations.append({
            'pmid':    pmid,
            'title':   article.get('title', 'No title'),
            'authors': author_str,
            'journal': article.get('source', ''),
            'date':    article.get('pubdate', ''),
            'url':     f"https://pubmed.ncbi.nlm.nih.gov/{pmid}/",
        })

    return citations


# ── CLI smoke-test ────────────────────────────────────────────────────────────
if __name__ == '__main__':
    cits = get_pubmed_citations("breast cancer treatment", max_results=3)
    if cits:
        for c in cits:
            print(f"[{c['pmid']}] {c['title']} — {c['journal']} ({c['date']})")
            print(f"  {c['url']}\n")
    else:
        print("No citations returned (check your internet connection).")
