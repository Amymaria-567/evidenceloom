"""Search providers. All are free public services that need no account.

Any subject:  journal papers and other academic work (both from OpenAlex), Wikipedia, web pages
              (Marginalia Search), news (GDELT)
One field:    Europe PMC (medicine and biology), arXiv (physics, mathematics, computing),
              IEEE and ACM papers (computing and engineering, found through OpenAlex)
Each provider returns records with: provider, title, url, doi, year, authors, text.
Academic records also have: author_list, venue, volume, issue, pages, publisher, and paper, which is
"journal", "conference" or None. Their text is the abstract: the full papers are not read.
"""
from __future__ import annotations

import hashlib
import html
import ipaddress
import json
import os
import re
import socket
import threading
import time
import xml.etree.ElementTree as ET
import urllib.robotparser
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any, Callable
from urllib.parse import urljoin, urlsplit

import requests
from bs4 import BeautifulSoup

from . import tables

USER_AGENT = "research-platform/0.1 (student research prototype)"
_MIN_INTERVAL = {"arxiv.org": 15, "eutils.ncbi.nlm.nih.gov": .4, "export.arxiv.org": 3.1, "api.gdeltproject.org": 6, "api2.marginalia-search.com": 1.5, "api.crossref.org": 1}
_last_call: dict[str, float] = {}
_skip_until: dict[str, float] = {}      # hosts that refused or timed out are left alone for a while
_locks: dict[str, threading.Semaphore] = {}
_AT_ONCE = {"api.openalex.org": 4, "en.wikipedia.org": 3}      # other hosts get one request at a time
_locks_guard = threading.Lock()


class SourceError(RuntimeError):
    pass


def _get(url: str, params: dict[str, Any], cache_dir: Path, headers: dict | None = None,
         attempts: int = 3) -> str:
    """GET with a disk cache, so a run can be repeated on the same evidence."""
    key = hashlib.sha256((url + json.dumps(params, sort_keys=True)).encode()).hexdigest()[:32]
    path = cache_dir / f"{key}.txt"
    if path.exists():
        return path.read_text(encoding="utf-8")
    host = url.split("/")[2]
    if time.time() < _skip_until.get(host, 0):
        raise SourceError(f"{host}: skipped for a while after an earlier failure")
    with _locks_guard:
        lock = _locks.setdefault(host, threading.Semaphore(_AT_ONCE.get(host, 1)))
    with lock:
        error, pause = "", 120
        for attempt in range(attempts):
            wait = _last_call.get(host, 0) + _MIN_INTERVAL.get(host, 0.2) - time.time()
            if wait > 0:
                time.sleep(wait)
            try:
                r = requests.get(url, params=params, headers={"User-Agent": USER_AGENT, **(headers or {})},
                                 timeout=40)
                _last_call[host] = time.time()
                if r.ok:
                    r.encoding = "utf-8"
                    cache_dir.mkdir(parents=True, exist_ok=True)
                    path.write_text(r.text, encoding="utf-8")
                    return r.text
                error = f"HTTP {r.status_code}"
                pause = r.headers.get("Retry-After", "")
                pause = int(pause) if pause.isdigit() else 120
                if r.status_code == 429 and pause <= 5 and attempt + 1 < attempts:
                    time.sleep(pause)
                    continue
                if r.status_code not in (500, 502, 503, 504):
                    break
            except requests.RequestException as e:
                _last_call[host] = time.time()
                error = type(e).__name__
                if "Timeout" in error:
                    break
            if attempt + 1 < attempts:
                time.sleep(2 * (attempt + 1))
        if error == "HTTP 429" or error in ("ReadTimeout", "ConnectTimeout"):
            _skip_until[host] = time.time() + min(pause, 600)
    raise SourceError(f"{host}: {error}")


def _clean(text: str | None) -> str:
    text = html.unescape(re.sub(r"<[^>]+>", " ", re.sub(r"</?(?:sub|sup|i|b|em)>", "", text or "")))
    text = re.sub(r"</?(?:sub|sup|i|b|em|strong|scp)>", "", text)      # some services escape these twice
    return re.sub(r"[ \t\r\f\v]+", " ", text).strip()


def _flat(text: str | None) -> str:
    return re.sub(r"\s+", " ", _clean(text)).strip()


def _title(text: str | None) -> str:
    """Some records carry the whole abstract in the title field."""
    title = _flat(text)
    return re.split(r"\s(?:Abstract|Background:|BACKGROUND)", title)[0] if len(title) > 250 else title


def wikipedia(query: str, n: int, cache: Path) -> list[dict]:
    """The opening section of the best n articles in one request, and the full text of the first three."""
    api = "https://en.wikipedia.org/w/api.php"
    data = json.loads(_get(api, {
        "action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": n, "prop": "extracts|info",
        "inprop": "url", "exintro": 1, "explaintext": 1, "exlimit": "max", "format": "json", "formatversion": 2}, cache))
    pages = sorted(data.get("query", {}).get("pages", []), key=lambda p: p["index"])

    def full(p: dict) -> str:
        try:
            r = json.loads(_get(api, {"action": "query", "prop": "extracts", "explaintext": 1, "exsectionformat": "plain",
                                      "pageids": p["pageid"], "format": "json", "formatversion": 2}, cache))
            return r["query"]["pages"][0].get("extract") or ""
        except SourceError:
            return ""

    def table_rows(p: dict) -> list[dict]:      # the plain text above has no tables
        try:
            r = json.loads(_get(api, {"action": "parse", "pageid": p["pageid"], "prop": "text", "format": "json",
                                      "formatversion": 2}, cache))
            return tables.read(r["parse"]["text"])
        except (SourceError, KeyError):
            return []

    with ThreadPoolExecutor(max_workers=5) as pool:
        rows = pool.map(table_rows, pages[:2])
        texts = list(pool.map(full, pages[:3])) + [""] * len(pages)
        rows = list(rows) + [[]] * len(pages)
    out = []
    for p, text, found in zip(pages, texts, rows):
        text = "\n".join(line.strip() for line in _clean(text or p.get("extract")).split("\n") if line.strip())
        out.append({"provider": "wikipedia", "title": p["title"], "url": p["fullurl"], "doi": None,
                    "year": None, "authors": "Wikipedia contributors", "text": text[:20000], "tables": found})
    return out


def journals(query: str, n: int, cache: Path) -> list[dict]:
    """Articles published in journals, in any field."""
    return openalex(query, n, cache, ",type:article|review,primary_location.source.type:journal")


def ieee(query: str, n: int, cache: Path) -> list[dict]:
    """IEEE journal and conference papers. 10.1109 is the DOI prefix of IEEE."""
    return openalex(query, n, cache, ",doi_starts_with:10.1109")


def acm(query: str, n: int, cache: Path) -> list[dict]:
    """ACM journal and conference papers. 10.1145 is the DOI prefix of ACM."""
    return openalex(query, n, cache, ",doi_starts_with:10.1145")


def _openalex_key() -> str | None:
    """An optional free OpenAlex key, from the environment or data/openalex_key.txt."""
    path = Path(__file__).parent.parent / "data" / "openalex_key.txt"
    return os.environ.get("OPENALEX_KEY") or (path.read_text(encoding="utf-8-sig").strip() if path.exists() else None)


refused = 0     # how often OpenAlex could not be searched, so that an evaluation can notice it


def openalex_ready() -> bool:
    """Whether OpenAlex answers now, or has used up today's free searches. Costs one search when it answers."""
    key = _openalex_key()
    try:
        return requests.get("https://api.openalex.org/works", params={"search": "test", "per-page": 1}, timeout=20, headers={
            "User-Agent": USER_AGENT, **({"Authorization": f"Bearer {key}"} if key else {})}).ok
    except requests.RequestException:
        return False


def openalex(query: str, n: int, cache: Path, extra: str = "") -> list[dict]:
    """Without a key, OpenAlex allows about 100 searches a day. After that, Crossref is asked instead."""
    global refused
    key = _openalex_key()
    try:
        data = json.loads(_get("https://api.openalex.org/works", {
            "search": query, "per-page": n, "filter": "has_abstract:true,is_retracted:false" + extra}, cache,
            {"Authorization": f"Bearer {key}"} if key else None))
    except SourceError:
        refused += 1
        return crossref(query, n, cache, extra)
    out = []
    for w in data.get("results", []):
        words = [(pos, word) for word, places in (w.get("abstract_inverted_index") or {}).items()
                 for pos in places]
        doi = (w.get("doi") or "").replace("https://doi.org/", "") or None
        names = [a["author"]["display_name"] for a in w.get("authorships", [])]
        place = w.get("primary_location") or {}
        venue = place.get("source") or {}
        paper = ("conference" if w.get("type") == "conference-paper" or venue.get("type") == "conference" else
                 "journal" if venue.get("type") == "journal" and w.get("type") in ("article", "review") else None)
        name = (place.get("raw_source_name") if paper == "conference" else None) or venue.get("display_name")
        publisher = ("IEEE" if (doi or "").startswith("10.1109/") else "ACM" if (doi or "").startswith("10.1145/")
                     else venue.get("host_organization_name"))
        b = w.get("biblio") or {}
        pages = "-".join(dict.fromkeys(p for p in (b.get("first_page"), b.get("last_page")) if p))
        out.append({"provider": "openalex", "author_list": names, "venue": _flat(name) or None,
                    "volume": b.get("volume"), "issue": b.get("issue"), "pages": pages or None,
                    "publisher": publisher, "paper": paper,
                    "title": _title(w.get("title")), "url": w.get("doi") or w["id"],
                    "doi": doi, "year": w.get("publication_year"), "authors": _authors(names),
                    "text": _flat(" ".join(word for _, word in sorted(words)))})
    return out


def crossref(query: str, n: int, cache: Path, extra: str = "") -> list[dict]:
    """The same kinds of paper from Crossref, which needs no account. IEEE and ACM records often have
    no abstract there; those papers can be listed as further reading, but give no evidence."""
    prefix = re.search(r"doi_starts_with:([\d.]+)", extra)
    data = json.loads(_get("https://api.crossref.org/works", {
        "query.bibliographic": query, "rows": n,
        "filter": f"prefix:{prefix.group(1)}" if prefix else "type:journal-article,has-abstract:true",
        "select": "DOI,title,author,abstract,container-title,publisher,type,issued,volume,issue,page"}, cache))
    out = []
    for w in data["message"]["items"]:
        if not w.get("title") or w.get("type") not in ("journal-article", "proceedings-article"):
            continue
        names = [" ".join(x for x in (a.get("given"), a.get("family")) if x) or a.get("name", "") for a in w.get("author", [])]
        out.append({"provider": "openalex", "index": "Crossref", "author_list": names,
                    "venue": _flat((w.get("container-title") or [""])[0]) or None, "volume": w.get("volume"),
                    "issue": w.get("issue"), "pages": w.get("page"),
                    "publisher": {"10.1109": "IEEE", "10.1145": "ACM"}.get(w["DOI"].split("/")[0], w.get("publisher")),
                    "paper": "journal" if w["type"] == "journal-article" else "conference",
                    "title": _title(w["title"][0]), "url": "https://doi.org/" + w["DOI"], "doi": w["DOI"],
                    "year": (w.get("issued", {}).get("date-parts") or [[None]])[0][0], "authors": _authors(names),
                    "text": re.sub(r"^Abstract\s+", "", _flat(w.get("abstract")))[:5000]})
    return out


def europepmc(query: str, n: int, cache: Path) -> list[dict]:
    data = json.loads(_get("https://www.ebi.ac.uk/europepmc/webservices/rest/search", {
        "query": f"({query}) AND HAS_ABSTRACT:Y", "format": "json", "pageSize": n,
        "resultType": "core"}, cache))
    out = []
    for r in data.get("resultList", {}).get("result", []):
        doi = r.get("doi")
        names = [a.get("fullName", "") for a in r.get("authorList", {}).get("author", [])]
        info = r.get("journalInfo") or {}
        out.append({"provider": "europepmc", "author_list": names,
                    "pmcid": r.get("pmcid") if r.get("isOpenAccess") == "Y" else None,
                    "venue": (info.get("journal") or {}).get("title"), "volume": info.get("volume"),
                    "issue": info.get("issue"), "pages": r.get("pageInfo"),
                    "paper": "journal" if info.get("journal") and r.get("source") != "PPR" else None,
                    "title": _flat(r.get("title")).rstrip("."),
                    "url": f"https://doi.org/{doi}" if doi else
                           f"https://europepmc.org/article/{r['source']}/{r['id']}",
                    "doi": doi, "year": int(r["pubYear"]) if r.get("pubYear") else None,
                    "authors": _authors(names), "text": _flat(r.get("abstractText"))})
    return out


def arxiv(query: str, n: int, cache: Path) -> list[dict]:
    terms = re.findall(r"[A-Za-z0-9\-]+", query)[:6]
    if not terms:
        return []
    root = ET.fromstring(_get("https://export.arxiv.org/api/query", {
        "search_query": " AND ".join(f"all:{t}" for t in terms), "max_results": n,
        "sortBy": "relevance"}, cache))
    ns = {"a": "http://www.w3.org/2005/Atom"}
    out = []
    for e in root.findall("a:entry", ns):
        names = [x.text or "" for x in e.findall("a:author/a:name", ns)]
        out.append({"provider": "arxiv", "author_list": names, "venue": "arXiv preprint", "paper": None,
                    "title": _flat(e.findtext("a:title", "", ns)),
                    "url": e.findtext("a:id", "", ns).replace("http://", "https://"), "doi": None,
                    "year": int(e.findtext("a:published", "0", ns)[:4]), "authors": _authors(names),
                    "text": _flat(e.findtext("a:summary", "", ns))})
    return out


def _public(url: str) -> bool:
    """True for a normal web address. Refuses this computer and private networks."""
    parts = urlsplit(url)
    if parts.scheme not in ("http", "https") or not parts.hostname:
        return False
    try:
        found = {info[4][0] for info in socket.getaddrinfo(parts.hostname, None)}
    except OSError:
        return False
    return bool(found) and all(ipaddress.ip_address(a.split("%")[0]).is_global for a in found)


def _allowed(url: str, robots: dict[str, Any]) -> bool:
    root = "{0.scheme}://{0.netloc}".format(urlsplit(url))
    if root not in robots:
        parser = urllib.robotparser.RobotFileParser()
        try:
            r = requests.get(root + "/robots.txt", headers={"User-Agent": USER_AGENT}, timeout=4, allow_redirects=False)
            parser.parse(r.text.splitlines() if r.ok else [])
        except requests.RequestException:
            parser.parse([])
        robots[root] = parser
    return robots[root].can_fetch(USER_AGENT, url)


def _decode(markup: bytes, encoding: str | None) -> str:
    """A page's characters: as the server says, else UTF-8, else the page's own charset tag or a guess."""
    try:
        return markup.decode(encoding or "utf-8")
    except (UnicodeDecodeError, LookupError):
        return str(BeautifulSoup(markup, "html.parser"))


def page_text(markup: str | bytes, encoding: str | None = None) -> str:
    """The paragraphs of a web page, one to a line, without menus and other page furniture."""
    soup = BeautifulSoup(_decode(markup, encoding) if isinstance(markup, bytes) else markup, "html.parser")
    for tag in soup(["script", "style", "nav", "header", "footer", "aside", "form", "noscript"]):
        tag.decompose()
    lines = (re.sub(r"\s+", " ", p.get_text(" ")).strip() for p in soup.find_all(["p", "li", "blockquote"]))
    return "\n".join(dict.fromkeys(re.sub(r" ([.,;:)])", r"\1", x) for x in lines if len(x) >= 60))[:20000]


def _page(url: str, cache_dir: Path) -> tuple[str, list[dict]]:
    """Text and tables of a public web page, or nothing when it cannot or should not be read."""
    path = cache_dir / f"page-{hashlib.sha256(url.encode()).hexdigest()[:32]}.json"
    if path.exists():
        return tuple(json.loads(path.read_text(encoding="utf-8")))
    robots: dict[str, Any] = {}
    text, rows = "", []
    try:
        for _ in range(4):      # follow redirects by hand, so each address is checked
            if not _public(url) or not _allowed(url, robots):
                break
            with requests.get(url, headers={"User-Agent": USER_AGENT}, timeout=6, stream=True,
                              allow_redirects=False) as r:
                if r.is_redirect:
                    url = urljoin(url, r.headers["Location"])
                    continue
                if r.ok and "html" in r.headers.get("Content-Type", ""):
                    body = r.raw.read(2_000_000, decode_content=True)
                    declared = r.encoding if "charset" in r.headers.get("Content-Type", "").lower() else None
                    text, rows = page_text(body, declared), tables.read(_decode(body, declared))
            break
    except (requests.RequestException, OSError, LookupError, ValueError):
        return "", []
    cache_dir.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps([text, rows], ensure_ascii=False), encoding="utf-8")
    return text, rows


def paper_tables(source: dict[str, Any], cache: Path) -> list[dict]:
    """Table rows and figure captions of an open-access paper on PubMed Central or arXiv, both of which
    offer papers for this. Papers on publisher sites are never opened."""
    if source.get("pmcid"):
        return tables.read(_get("https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi",
                                {"db": "pmc", "id": source["pmcid"].removeprefix("PMC"), "retmode": "xml"}, cache))
    found = re.search(r"arxiv\.org/abs/([\w.\-/]+)", source.get("url") or "")
    if found and _allowed(url := "https://arxiv.org/html/" + found.group(1), {}):
        return tables.read(_get(url, {}, cache, attempts=1))
    return []


# Wikipedia and arXiv have their own provider. Papers on publisher sites are never opened: their
# abstracts come from the open indexes, and the reference links to the publisher's page.
_NOT_READ = ("wikipedia.org", "arxiv.org", "doi.org", "ieee.org", "acm.org", "sciencedirect.com", "springer.com",
             "wiley.com", "tandfonline.com", "sagepub.com", "jstor.org", "nature.com", "oup.com",
             # Anyone can publish there without review.
             "substack.com", "medium.com", "blogspot.com", "wordpress.com", "tumblr.com", "reddit.com", "quora.com")


def _read_pages(provider: str, hits: list[tuple[str, str, int | None]], n: int, cache: Path) -> list[dict]:
    """Read (url, title, year) hits, one per site, and keep the first n with enough text."""
    sites, chosen = set(), []
    for url, title, year in hits:
        site = (urlsplit(url).hostname or "").removeprefix("www.")
        if site and site not in sites and not site.endswith(_NOT_READ):
            sites.add(site)
            chosen.append((url, title, year, site))
    chosen = chosen[:n * 2]
    # One slow site must not hold up the answer: go on once enough pages are in, or after 5 s with two.
    pool = ThreadPoolExecutor(max_workers=10)
    jobs = [pool.submit(_page, c[0], cache) for c in chosen]
    start, good = time.time(), 0
    while good < n and not all(j.done() for j in jobs) and time.time() - start < (5 if good >= 2 else 10):
        time.sleep(.05)
        good = sum(j.done() and len(j.result()[0]) >= 300 for j in jobs)
    pool.shutdown(wait=False, cancel_futures=True)
    texts = [j.result() if j.done() and not j.cancelled() else ("", []) for j in jobs]
    return [{"provider": provider, "title": _flat(title) or site, "url": url, "doi": None, "year": year,
             "authors": site, "text": text, "tables": rows}
            for (url, title, year, site), (text, rows) in zip(chosen, texts) if len(text) >= 300][:n]


def web(query: str, n: int, cache: Path) -> list[dict]:
    """Pages from the open web: a search engine first, then pages that Wikipedia articles cite."""
    found: list[dict] = []
    try:    # "public" is the shared key Marginalia offers for trying its API; it is often busy
        data = json.loads(_get("https://api2.marginalia-search.com/search", {"query": query, "count": 20}, cache,
                               {"API-Key": os.environ.get("MARGINALIA_KEY", "public")}, attempts=1))
        found = _read_pages("web", [(r["url"], r.get("title") or "", None) for r in data.get("results", [])],
                            n, cache)
    except SourceError:
        pass
    return found or cited_pages(query, n, cache)


_CITE = re.compile(r"\{\{\s*cite (?:web|news|magazine|encyclopedia|report|journal)\b(.*?)\}\}", re.I | re.S)


def cited_pages(query: str, n: int, cache: Path) -> list[dict]:
    """Web pages cited by the best Wikipedia articles, those closest to the query first.

    Each record keeps the article in "via", because the two are not independent evidence.
    """
    api = "https://en.wikipedia.org/w/api.php"
    data = json.loads(_get(api, {"action": "query", "generator": "search", "gsrsearch": query, "gsrlimit": 3,
                                 "prop": "revisions|info", "inprop": "url", "rvprop": "content", "rvslots": "main",
                                 "format": "json", "formatversion": 2}, cache))
    words = {w[:5].lower() for w in re.findall(r"[A-Za-z0-9]{3,}", query)}
    hits, via = [], {}
    for page in data.get("query", {}).get("pages", []):
        for body in _CITE.findall(page["revisions"][0]["slots"]["main"]["content"]):
            fields = {k.strip().lower(): v.strip() for k, _, v in (f.partition("=") for f in body.split("|"))}
            url, title = fields.get("url", ""), re.sub(r"[\[\]']", "", fields.get("title", ""))
            if url.startswith("http") and title and "archive.org" not in url:
                overlap = len(words & {w[:5].lower() for w in re.findall(r"[A-Za-z0-9]{3,}", title)})
                year = re.search(r"\b(1[89]|20)\d\d\b", fields.get("date", "") + " " + fields.get("year", ""))
                if overlap:
                    hits.append((overlap, url, title, int(year.group()) if year else None))
                    via[url] = page["fullurl"]
    hits.sort(key=lambda h: -h[0])
    return [{**r, "via": via[r["url"]]} for r in _read_pages("web", [h[1:] for h in hits], n, cache)]


def news(query: str, n: int, cache: Path) -> list[dict]:
    """Recent English-language news from the GDELT index, which covers about three months."""
    raw = _get("https://api.gdeltproject.org/api/v2/doc/doc", {
        "query": f"{query} sourcelang:english", "mode": "artlist", "maxrecords": 20, "format": "json",
        "sort": "hybridrel"}, cache)
    try:
        articles = json.loads(raw, strict=False).get("articles", [])
    except json.JSONDecodeError as e:       # GDELT reports a bad query as plain text
        raise SourceError("gdelt: " + _flat(raw)[:120]) from e
    return _read_pages("news", [(a["url"], a["title"], int(a["seendate"][:4])) for a in articles], n, cache)


def _authors(names: list[str]) -> str:
    names = [n for n in names if n]
    return ", ".join(names[:3]) + (" et al." if len(names) > 3 else "")


def reference(source: dict[str, Any]) -> str:
    """Authors and year, as they open a reference."""
    names = source.get("author_list") or [source.get("authors") or "Unknown author"]
    who = ", ".join(names[:6]) + (" et al." if len(names) > 6 else "")
    return f"{who} ({source.get('year') or 'n.d.'})"


def venue(source: dict[str, Any]) -> str:
    """Journal or conference, volume(issue), pages, publisher. Empty when the source gave none."""
    if not source.get("venue"):
        return ""
    number = (source.get("volume") or "") + (f"({source['issue']})" if source.get("issue") else "")
    return ", ".join(x for x in (source["venue"], number, source.get("pages"), source.get("publisher")) if x)


# Journals come first, so a work found by several providers keeps its journal details.
PROVIDERS: dict[str, Callable[[str, int, Path], list[dict]]] = {
    "journals": journals, "ieee": ieee, "acm": acm, "wikipedia": wikipedia, "web": web, "news": news, "openalex": openalex, "europepmc": europepmc,
    "arxiv": arxiv}

# Which providers suit which subject. News is added for questions about current events.
SUBJECTS = {
    "medicine_biology": ["journals", "wikipedia", "web", "openalex", "europepmc"],
    "science_technology": ["journals", "ieee", "acm", "wikipedia", "web", "openalex", "arxiv"],
    "society_history_economics": ["journals", "wikipedia", "web", "openalex"],
    "culture_everyday": ["journals", "wikipedia", "web"]}
# Descriptions that a question is compared with to find its subject.
SUBJECT_TEXT = {
    "medicine_biology": ["disease, treatment, patients and health", "medicine, nutrition and the human body",
                         "animals, plants, genes and cells"],
    "science_technology": ["physics, chemistry and mathematics", "computers, software and artificial intelligence",
                           "engineering, machines and electronics"],
    "society_history_economics": ["history, wars, religion and empires", "politics, law and government",
                                  "economics, business, prices and jobs", "society, education and geography"],
    "culture_everyday": ["films, television, music and books", "sport and games",
                         "food, travel, hobbies and daily life"]}
ANY_SUBJECT = ["journals", "wikipedia", "web", "openalex"]
KIND = {"journals": "academic", "ieee": "academic", "acm": "academic", "wikipedia": "encyclopedia", "web": "web page", "news": "news", "openalex": "academic",
        "europepmc": "academic", "arxiv": "academic"}
