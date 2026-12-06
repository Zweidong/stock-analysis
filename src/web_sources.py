"""Credential-free, read-only sources for the loopback web page."""

from datetime import datetime, timedelta, timezone
from html.parser import HTMLParser
import json
import re
from time import monotonic
from urllib.parse import unquote, urlsplit
from xml.etree import ElementTree

import requests

from src.intel_fetcher import (
    GAMMA_SEARCH_URL, fetch_macro_polymarket_signals, fetch_polymarket_signals,
    resolve_entity_queries,
)
from src.pm_quant import parse_pm_markets


PROVIDERS = {
    "polymarket": "Polymarket Gamma",
    "reddit": "Arctic Shift 公开 Reddit 档案",
    "tiktok": "Bing 视频公开索引",
    "news": "Google 新闻 RSS",
}
LINKS = {
    "polymarket": ({"polymarket.com", "www.polymarket.com"}, r"/event/[a-z0-9-]+/?"),
    "reddit": ({"reddit.com", "www.reddit.com", "old.reddit.com"},
               r"/r/[A-Za-z0-9_]+/comments/[a-z0-9]+(?:/[A-Za-z0-9_-]+)?/?"),
    "tiktok": ({"www.tiktok.com", "tiktok.com"}, r"/@[A-Za-z0-9_.]+/video/[0-9]{10,24}/?"),
    "news": ({"news.google.com"}, r"/(?:rss/)?articles/[A-Za-z0-9_-]+/?"),
}


def source_link(source, raw):
    if not isinstance(raw, str) or re.search(r"[\s\\\x00-\x1f]", raw):
        return None
    try:
        url = urlsplit(raw)
        hosts, path_pattern = LINKS[source]
        path = unquote(url.path)
        if url.scheme == "https" and url.netloc.lower() in hosts and re.fullmatch(path_pattern, path):
            if not re.search(r"[\s\\\x00-\x1f]", path):
                return f"https://{url.netloc.lower()}{url.path}"
    except ValueError:
        pass
    return None


def timestamp():
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


class PublicSearch:
    def __init__(self, session):
        self.session = session
        self.deadline = monotonic() + 18
        self.errors = set()

    def get(self, url, params):
        remaining = self.deadline - monotonic()
        if remaining <= 0:
            self.errors.add("查询达到时限")
            return None
        try:
            with self.session.get(
                url, params=params, timeout=min(6, remaining), allow_redirects=False, stream=True,
                headers={"User-Agent": "DailyStockAnalysis-LocalWeb/1.0"},
            ) as reply:
                if reply.status_code != 200:
                    self.errors.add(f"提供方返回 HTTP {reply.status_code}")
                    return None
                data = bytearray()
                for chunk in reply.iter_content(32768):
                    data.extend(chunk)
                    if monotonic() > self.deadline:
                        self.errors.add("查询达到时限")
                        return None
                    if len(data) > 6_000_000:
                        self.errors.add("提供方响应超出大小限制")
                        return None
                return data.decode("utf-8", errors="replace")
        except requests.Timeout:
            self.errors.add("查询超时")
        except requests.RequestException:
            self.errors.add("无法连接到提供方")
        return None

    def rows(self, url, params, field):
        data = self.get(url, params)
        if data is None:
            return []
        try:
            payload = json.loads(data)
            rows = payload.get(field)
            if (field == "events" and rows is None and isinstance(payload.get("pagination"), dict)):
                return []
            if isinstance(rows, list) and all(isinstance(row, dict) for row in rows):
                return rows
        except (ValueError, AttributeError):
            pass
        self.errors.add("提供方返回的响应格式不可用")
        return []

    def gamma(self, query, limit):
        return self.rows(GAMMA_SEARCH_URL, {"q": query, "limit_per_type": limit}, "events")


def polymarket_items(search, code, name, market, options, price):
    if not code:
        response = fetch_macro_polymarket_signals(market, search=search.gamma)
    else:
        response = fetch_polymarket_signals(
            code, name, market, extra_keywords=options.get("pm_keywords"), search=search.gamma,
        )
    cards = response["markets"] + response.get("auxiliary_proxy_markets", [])
    # Reuse the project's price/event parser and its gossip and spread gates. The
    # page publishes odds for reference and retains the original RACPE intervals.
    parsed = parse_pm_markets(cards, price or 0, None, timestamp()[:10])
    dropped = {(item["slug"], item.get("label")) for item in parsed["dropped"]}
    items = []
    for card in cards:
        link = source_link("polymarket", card["url"])
        if not link or (card["slug"], None) in dropped:
            continue
        outcomes = [
            {**item, "outcome": item.get("outcome") or item["label"]}
            for item in card["outcomes"]
            if (card["slug"], item["label"]) not in dropped and 0 <= item["prob_pct"] <= 100
        ]
        if outcomes:
            items.append({
                "title": card["title"], "url": link, "ends": card["close_date"],
                "scope": card["scope"], "tag": card.get("macro_tag"), "outcomes": outcomes,
            })
    return items


def epoch_time(value):
    try:
        return datetime.fromtimestamp(float(value), timezone.utc).isoformat(timespec="seconds")
    except (TypeError, ValueError, OverflowError, OSError):
        return None


def entity_pattern(aliases):
    return re.compile(r"(?<!\w)(?:" + "|".join(map(re.escape, aliases)) + r")(?!\w)", re.I)


def reddit_items(search, term, aliases, limit, subreddit):
    after = (datetime.now(timezone.utc) - timedelta(days=30)).date().isoformat()
    items = {}
    relevant = entity_pattern(aliases)
    rows = search.rows("https://arctic-shift.photon-reddit.com/api/posts/search", {
        "subreddit": subreddit, "after": after, "limit": 8 if limit == 4 else 12, "sort": "desc",
        "fields": "id,title,subreddit,created_utc",
    }, "data")
    for row in rows:
        community = row.get("subreddit")
        post_id = row.get("id")
        if not isinstance(community, str) or not isinstance(post_id, str):
            continue
        url = source_link("reddit", f"https://www.reddit.com/r/{community}/comments/{post_id}/")
        title = row.get("title")
        if url and isinstance(title, str) and relevant.search(title):
            items[url] = {"title": title, "url": url, "time": epoch_time(row.get("created_utc"))}
    if not items and search.errors:
        for row in search.rows("https://api.pullpush.io/reddit/search/submission/", {
            "q": term, "subreddit": subreddit, "size": min(limit, 6),
        }, "data"):
            path = row.get("permalink")
            title = row.get("title")
            url = source_link("reddit", "https://www.reddit.com" + path) if isinstance(path, str) and path.startswith("/") else None
            if url and isinstance(title, str) and relevant.search(title):
                items[url] = {"title": title, "url": url, "time": epoch_time(row.get("created_utc")),
                              "publisher": "PullPush 公开 Reddit 档案"}
    return sorted(items.values(), key=lambda item: item["time"] or "", reverse=True)[:limit]


class BingVideos(HTMLParser):
    """Read video result cards and publisher-supplied titles from the public index."""

    def __init__(self):
        super().__init__()
        self.results = {}
        self.recognized = False
        self.url = None
        self.in_date = False

    def handle_starttag(self, tag, attrs):
        attributes = dict(attrs)
        classes = (attributes.get("class") or "").split()
        if "b_no" in classes or "dgControl" in classes:
            self.recognized = True
        if "mc_vtvc" in classes:
            self.recognized = True
            self.url = None
            self.in_date = False
            try:
                video = json.loads(attributes.get("mmeta") or "{}")
                self.url = source_link("tiktok", video.get("pgurl"))
            except (ValueError, AttributeError):
                pass
        if self.url and "mc_vtvc_title" in classes and attributes.get("title"):
            self.results[self.url] = {"title": attributes["title"], "url": self.url, "time": None}
        if self.url in self.results and "meta_pd_content" in classes:
            self.in_date = True

    def handle_data(self, data):
        if self.in_date and data.strip():
            self.results[self.url]["time"] = data.strip()

    def handle_endtag(self, tag):
        if tag == "span":
            self.in_date = False


def tiktok_items(search, term, aliases, limit):
    html = search.get("https://www.bing.com/videos/search", {"q": f"site:tiktok.com {term} stock"})
    if html is None:
        return []
    parser = BingVideos()
    parser.feed(html)
    if not parser.recognized:
        search.errors.add("视频索引页面未返回可识别的查询结果")
    relevant = entity_pattern(aliases)
    return [item for item in parser.results.values() if relevant.search(item["title"])][:limit]


def news_items(search, term, market, trade_date):
    domestic = market in ("cn", "hk", "tw")
    locale = {"hl": "zh-TW", "gl": "TW", "ceid": "TW:zh-Hant"} if domestic else {
        "hl": "en-US", "gl": "US", "ceid": "US:en",
    }
    if market == "cn":
        locale.update(hl="zh-CN", gl="CN", ceid="CN:zh-Hans")
    session = ""
    if isinstance(trade_date, str) and re.fullmatch(r"\d{4}-\d{2}-\d{2}", trade_date):
        try:
            day = datetime.fromisoformat(trade_date).date()
            session = f" after:{day - timedelta(days=1)} before:{day + timedelta(days=2)}"
        except ValueError:
            pass
    if not session:
        session = " when:7d"
    if domestic:
        policy = {"cn": "A股 国常会 OR 央行 OR 证监会 OR 财政",
                  "hk": "港股 香港金管局 OR 港交所 OR 恒生指數",
                  "tw": "台股 台灣央行 OR 台灣證交所 OR 加權指數"}[market]
        movement = "大涨 OR 大跌 OR 涨停 OR 股价异动"
        company = "财报 OR 订单 OR 回购 OR 减持 OR 监管 OR 诉讼"
    else:
        policy = "US stock market Fed OR White House OR tariffs OR sector" if market == "us" else f"{market.upper()} stock market policy"
        movement = "stock price OR shares rise OR shares fall"
        company = "earnings OR guidance OR buybacks OR filing OR litigation"
    items = {}
    for label, query in (
        ("市场与政策", f"{policy} when:2d"),
        ("个股异动", f'"{term}" ({movement}){session}'),
        ("公司财务与风险", f'"{term}" ({company}) when:30d'),
    ):
        feed = search.get("https://news.google.com/rss/search", {
            "q": query, **locale,
        })
        if feed is None:
            continue
        try:
            channel = ElementTree.fromstring(feed).find("channel")
            rows = channel.findall("item")
        except (ElementTree.ParseError, AttributeError):
            search.errors.add("新闻索引响应无法读取")
            continue
        for row in rows[:6]:
            url = source_link("news", row.findtext("link"))
            title = row.findtext("title")
            if url and title:
                items.setdefault(url, {
                    "title": title, "url": url, "time": row.findtext("pubDate"),
                    "publisher": row.findtext("source"), "category": label,
                })
    return list(items.values())


def search_source(source, code, name, market, options, price=None):
    with requests.Session() as session:
        session.trust_env = False
        search = PublicSearch(session)
        if source == "polymarket":
            items = polymarket_items(search, code, name, market, options, price)
        else:
            entity = resolve_entity_queries(code, name, market)
            term = entity["primary"] or code
            if term == code and name and name != code:
                term = name[:80]
            aliases = list(dict.fromkeys([term, code, *entity["aliases"]]))
            limit = 4 if options.get("social_depth") == "quick" else 10
            if source == "reddit":
                items = reddit_items(search, term, aliases, limit, entity["subreddits"][0])
            elif source == "tiktok":
                query = f"{term} {code}" if code != term else term
                items = tiktok_items(search, query, aliases, limit)
            else:
                items = news_items(search, term, market, options.get("trade_date"))
    if search.errors:
        status = "partial" if items else "unavailable"
    else:
        status = "results" if items else "empty"
    return {
        "provider": (items[0].get("publisher") or PROVIDERS[source]) if source == "reddit" and items else PROVIDERS[source],
        "status": status, "items": items,
        "time": timestamp(), "message": "；".join(sorted(search.errors)) or None,
    }
