"""
E-Ticaret Ürün Linkinden Kıyafet Çekme ve Kalıp Çözümleyici (Faz 3)
- Girilen ürün URL'sinden veya doğrudan görsel URL'sinden kıyafet görsellerini indirir.
- JSON-LD (schema.org/Product), OpenGraph (og:image, og:title) ve ürün galeri etiketlerini ayrıştırır.
- Ürün başlığından/açıklamasından kesim/kalıp bilgisini (Oversize, Slim, Crop, Regular) otomatik çıkarır.
"""

import json
import re
from io import BytesIO
from typing import Dict, List, Optional, Tuple
from urllib.parse import urljoin, urlparse

import requests
from PIL import Image


DEFAULT_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/128.0.0.0 Safari/537.36"
    ),
    "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,image/avif,image/webp,*/*;q=0.8",
    "Accept-Language": "tr-TR,tr;q=0.9,en-US;q=0.8,en;q=0.7",
}

IMAGE_EXTS = (".jpg", ".jpeg", ".png", ".webp", ".avif")


def detect_garment_cut_from_text(text: str) -> str:
    """Ürün başlığı veya açıklamasından kalıp türünü otomatik tespit eder."""
    t = (text or "").lower()
    if any(k in t for k in ("oversize", "bol kesim", "relaxed", "boxy", "geniş kalıp", "genis kalip")):
        return "Oversize"
    if any(k in t for k in ("crop", "kısa kesim", "kisa kesim", "göbek üstü")):
        return "Crop"
    if any(k in t for k in ("slim", "dar kesim", "bodycon", "fitted", "skinny", "vücudu saran")):
        return "Slim"
    return "Regular"


def _is_direct_image_url(url: str, content_type: str = "") -> bool:
    if content_type.lower().startswith("image/"):
        return True
    path = urlparse(url).path.lower()
    return any(path.endswith(ext) for ext in IMAGE_EXTS)


def _download_pil_image(img_url: str, referer: str = "", timeout: int = 10) -> Optional[Image.Image]:
    attempts = []
    if referer:
        h1 = dict(DEFAULT_HEADERS)
        h1["Referer"] = referer
        attempts.append(h1)
    attempts.append(dict(DEFAULT_HEADERS))

    for headers in attempts:
        try:
            resp = requests.get(img_url, headers=headers, timeout=timeout)
            if resp.status_code != 200 or len(resp.content) < 2500:
                continue
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            w_i, h_i = img.size
            if min(w_i, h_i) < 120:
                continue
            # Aşırı yatay reklam/banner görsellerini ele
            if float(w_i) / max(float(h_i), 1.0) > 2.8:
                continue
            return img
        except Exception:
            continue
    return None


def _extract_json_ld_products(html: str) -> Tuple[str, List[str]]:
    title = ""
    imgs: List[str] = []
    scripts = re.findall(
        r'<script[^>]*type=["\']application/ld\+json["\'][^>]*>(.*?)</script>',
        html,
        flags=re.IGNORECASE | re.DOTALL,
    )
    for raw in scripts:
        try:
            data = json.loads(raw.strip())
        except Exception:
            continue
        items = data if isinstance(data, list) else [data]
        for obj in items:
            if not isinstance(obj, dict):
                continue
            if "@graph" in obj and isinstance(obj["@graph"], list):
                items.extend(obj["@graph"])
            typ = str(obj.get("@type", "")).lower()
            if "product" in typ:
                if not title and obj.get("name"):
                    title = str(obj["name"]).strip()
                im = obj.get("image")
                if isinstance(im, str):
                    imgs.append(im)
                elif isinstance(im, list):
                    for x in im:
                        if isinstance(x, str):
                            imgs.append(x)
                        elif isinstance(x, dict) and x.get("url"):
                            imgs.append(str(x["url"]))
                elif isinstance(im, dict) and im.get("url"):
                    imgs.append(str(im["url"]))
    return title, imgs


def _extract_meta_and_img_tags(html: str, base_url: str) -> Tuple[str, List[str]]:
    title = ""
    imgs: List[str] = []

    m_title = re.search(
        r'<meta[^>]+property=["\']og:title["\'][^>]+content=["\']([^"\']+)["\']',
        html,
        flags=re.IGNORECASE,
    )
    if m_title:
        title = m_title.group(1).strip()
    if not title:
        t_match = re.search(r"<title[^>]*>(.*?)</title>", html, flags=re.IGNORECASE | re.DOTALL)
        if t_match:
            title = re.sub(r"\s+", " ", t_match.group(1)).strip()

    for prop in ("og:image", "og:image:secure_url", "twitter:image"):
        for m in re.finditer(
            rf'<meta[^>]+(?:property|name)=["\']{prop}["\'][^>]+content=["\']([^"\']+)["\']',
            html,
            flags=re.IGNORECASE,
        ):
            imgs.append(urljoin(base_url, m.group(1).strip()))

    # Yüksek çözünürlüklü ürün görselleri için <img src=...> / data-src / srcset taraması
    for m in re.finditer(
        r'<img[^>]+(?:src|data-src|data-original|data-zoom-image)=["\']([^"\']+)["\']',
        html,
        flags=re.IGNORECASE,
    ):
        u = m.group(1).strip()
        if any(bad in u.lower() for bad in ("logo", "icon", "sprite", "avatar", "badge", "swatch", ".svg", "data:image")):
            continue
        full_u = urljoin(base_url, u)
        if _is_direct_image_url(full_u) or "cdn" in full_u.lower() or "product" in full_u.lower():
            imgs.append(full_u)

    # srcset / data-srcset içindeki en yüksek çözünürlüklü görselleri çek
    for m in re.finditer(
        r'(?:srcset|data-srcset)=["\']([^"\']+)["\']',
        html,
        flags=re.IGNORECASE,
    ):
        parts = [p.strip().split()[0] for p in m.group(1).split(",") if p.strip()]
        if parts:
            # Genellikle son eleman en yüksek çözünürlüklüdür
            for p_u in reversed(parts):
                if not any(bad in p_u.lower() for bad in ("logo", "icon", "sprite", ".svg", "data:image")):
                    imgs.append(urljoin(base_url, p_u))
                    break

    # React / Next.js / Redux script state içindeki ham görsel URL'lerini yakala (ör. Trendyol, Zara, Mango, H&M)
    unescaped_html = html.replace("\\/", "/").replace("\\u002F", "/")
    raw_matches = re.findall(
        r'https?://[^\s"\'<>\\]+\.(?:jpg|jpeg|png|webp)(?:\?[^\s"\'<>\\]*)?',
        unescaped_html,
        flags=re.IGNORECASE,
    )
    bad_kw = (
        "logo", "icon", "favicon", "sprite", "avatar", "badge", "banner",
        "swatch", "flag", "payment", "visa", "mastercard", "1x1", "pixel",
        "placeholder", "social", "app-store", "google-play",
    )
    for raw_u in raw_matches:
        low_u = raw_u.lower()
        if any(b in low_u for b in bad_kw):
            continue
        imgs.append(raw_u)

    return title, imgs


def fetch_cloth_from_url(url: str, max_images: int = 6) -> Dict:
    """
    Verilen ürün sayfası veya doğrudan görsel URL'sinden kıyafet görsellerini ve meta bilgileri çeker.
    Döndürür:
        {
            "success": bool,
            "title": str,
            "garment_cut": str,
            "images": List[Image.Image],
            "image_urls": List[str],
            "error": str,
        }
    """
    url = (url or "").strip()
    if not url or not url.startswith(("http://", "https://")):
        return {
            "success": False,
            "title": "",
            "garment_cut": "Regular",
            "images": [],
            "image_urls": [],
            "error": "Lütfen http:// veya https:// ile başlayan geçerli bir bağlantı girin.",
        }

    # 1. Doğrudan görsel bağlantısı mı?
    if _is_direct_image_url(url):
        img = _download_pil_image(url)
        if img is not None:
            return {
                "success": True,
                "title": "Doğrudan Görsel",
                "garment_cut": detect_garment_cut_from_text(url),
                "images": [img],
                "image_urls": [url],
                "error": "",
            }

    # 2. HTML ürün sayfasını çek
    try:
        resp = requests.get(url, headers=DEFAULT_HEADERS, timeout=12, allow_redirects=True)
    except Exception as exc:
        return {
            "success": False,
            "title": "",
            "garment_cut": "Regular",
            "images": [],
            "image_urls": [],
            "error": f"Bağlantıya erişilemedi: {exc}",
        }

    ctype = resp.headers.get("Content-Type", "")
    if _is_direct_image_url(resp.url, ctype):
        try:
            img = Image.open(BytesIO(resp.content)).convert("RGB")
            return {
                "success": True,
                "title": "Ürün Görseli",
                "garment_cut": "Regular",
                "images": [img],
                "image_urls": [resp.url],
                "error": "",
            }
        except Exception:
            pass

    if resp.status_code in (403, 429, 503):
        return {
            "success": False,
            "title": "",
            "garment_cut": "Regular",
            "images": [],
            "image_urls": [],
            "error": (
                f"Site otomatik erişimi engelledi (HTTP {resp.status_code}). "
                "Ürün görseline sağ tıklayıp 'Görsel adresini kopyala' diyerek doğrudan görsel linkini yapıştırabilir veya dosyayı yükleyebilirsiniz."
            ),
        }

    html = resp.text or ""
    ld_title, ld_imgs = _extract_json_ld_products(html)
    meta_title, meta_imgs = _extract_meta_and_img_tags(html, resp.url)

    title = ld_title or meta_title or "Linkten Çekilen Ürün"
    garment_cut = detect_garment_cut_from_text(title + " " + url)

    # Tekrarları temizle ve sırala
    seen = set()
    candidate_urls: List[str] = []
    for u in ld_imgs + meta_imgs:
        full_u = urljoin(resp.url, u)
        if full_u not in seen and full_u.startswith(("http://", "https://")):
            seen.add(full_u)
            candidate_urls.append(full_u)

    downloaded_imgs: List[Image.Image] = []
    downloaded_urls: List[str] = []
    for u in candidate_urls[:24]:
        img = _download_pil_image(u, referer=resp.url)
        if img is not None:
            downloaded_imgs.append(img)
            downloaded_urls.append(u)
            if len(downloaded_imgs) >= max_images:
                break

    if not downloaded_imgs:
        is_challenge = any(
            k in html.lower()
            for k in ("cf-browser-verification", "just a moment", "enable javascript", "captcha", "akamai")
        )
        err_msg = (
            "Site bot/JS koruması (Cloudflare/Akamai) nedeniyle sayfa içeriğini gizliyor. "
            "Tarayıcıda ürün fotoğrafına sağ tıklayıp **'Görsel adresini kopyala'** diyerek doğrudan görsel linkini yapıştırabilir veya görseli bilgisayarınıza indirip yükleyebilirsiniz."
            if is_challenge
            else "Sayfadan uygun ürün görseli çıkarılamadı (dinamik JS veya koruma olabilir). Ürün görseline sağ tıklayıp **'Görsel adresini kopyala'** diyerek doğrudan görsel linkini yapıştırmayı deneyebilirsiniz."
        )
        return {
            "success": False,
            "title": title,
            "garment_cut": garment_cut,
            "images": [],
            "image_urls": [],
            "error": err_msg,
        }

    return {
        "success": True,
        "title": title,
        "garment_cut": garment_cut,
        "images": downloaded_imgs,
        "image_urls": downloaded_urls,
        "error": "",
    }

